//! Timecode burn-in, broadcast slate cards and safe-area guides.
//!
//! The work is opt-in. A job asks for the burn-in by name before any overlay
//! is drawn, the shipped defaults keep the burn-in off, and a request that
//! leaves the gate shut is refused rather than quietly doing nothing.
//!
//! The overlays are drawn by the product's own code, so the same request
//! always gives the same picture: a seven-segment clock for the timecode
//! (using `:` for non-drop-frame and `;` for drop-frame), a five-by-seven
//! face for the words, and the title and action safe areas as measured
//! rectangles. High-bit-depth sources (10/12/16-bit) preserve their precision
//! end to end through burn, slate and guides.

use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::{Path, PathBuf};

#[path = "timecode_slate_media.rs"]
mod media;
#[path = "timecode_slate_render.rs"]
mod render;

pub type R<T> = Result<T, String>;

pub(crate) fn accelerators_enabled_by_policy() -> bool {
    media::accelerators_enabled_by_policy()
}

/// The actions the operation runs.
pub const ACTIONS: &[&str] = &["burn", "slate", "guides"];

/// The positions the timecode may be drawn at.
pub use disc_library::settings_registry::TIMECODE_SLATE_POSITIONS as POSITIONS;

/// The ways a safe area may be drawn.
pub use disc_library::settings_registry::TIMECODE_SLATE_GUIDE_STYLES as GUIDE_STYLES;

/// The backgrounds a slate card may carry.
pub use disc_library::settings_registry::TIMECODE_SLATE_BACKGROUNDS as SLATE_BACKGROUNDS;

/// The output bit depths the operation accepts.
pub use disc_library::settings_registry::TIMECODE_SLATE_OUTPUT_DEPTHS as OUTPUT_DEPTHS;

/// The output video codecs the operation accepts.
pub use disc_library::settings_registry::TIMECODE_SLATE_CODECS as CODECS;

/// The video rate-control modes the operation accepts.
pub use disc_library::settings_registry::TIMECODE_SLATE_RATE_CONTROLS as RATE_CONTROLS;

/// Default H.264 quality (CRF/CQP) when rate control uses quality targeting without an explicit level.
pub const DEFAULT_QUALITY: u8 = 18;

/// Maximum ITU-T H.264 8-bit quantizer / CRF quality value.
pub const MAX_QUALITY: u8 = 51;

/// Video codec requested for burned video exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodecChoice {
    /// Automatic: 8-bit H.264/AVC for 8-bit exports, 16-bit lossless QuickTime PNG for >8-bit.
    Auto,
    /// 8-bit H.264/AVC (`avc1`) in `.mp4` or `.mov`.
    H264,
    /// 10-bit 4:2:2 SMPTE RDD 36 ProRes HQ (`apch`) in `.mov`.
    ProRes,
    /// 10-bit 4:4:4 SMPTE RDD 36 ProRes 4444 (`ap4h`) in `.mov`.
    ProRes4444,
    /// 10-bit 4:4:4 SMPTE RDD 36 ProRes 4444 XQ (`ap4x`) in `.mov`.
    ProRes4444Xq,
    /// Lossless QuickTime PNG (`png `) in `.mov`.
    Png,
}

impl VideoCodecChoice {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "auto" => Ok(Self::Auto),
            "h264" => Ok(Self::H264),
            "prores" => Ok(Self::ProRes),
            "prores_4444" | "ap4h" => Ok(Self::ProRes4444),
            "prores_4444_xq" | "ap4x" => Ok(Self::ProRes4444Xq),
            "png" => Ok(Self::Png),
            other => Err(format!(
                "The codec {other:?} is not one of {}",
                CODECS.join(", ")
            )),
        }
    }
}

/// Video rate-control mode requested for H.264 burned video exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoRateControl {
    /// Automatic: honors explicit quality (CRF), explicit bitrate (hardware or CPU VBR), or sensible defaults (hardware proportional bitrate or CPU CRF 18).
    Auto,
    /// Constant Rate Factor (CPU `RealH264Encoder`, quality 0..=51).
    Crf,
    /// Constant Quantizer (CPU `RealH264Encoder`, quality 0..=51).
    Cqp,
    /// Variable Bitrate targeting `bitrate_kbps` (or proportional auto bitrate).
    Vbr,
    /// Constant Bitrate targeting `bitrate_kbps` (or proportional auto bitrate).
    Cbr,
}

impl VideoRateControl {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "auto" => Ok(Self::Auto),
            "crf" => Ok(Self::Crf),
            "cqp" => Ok(Self::Cqp),
            "vbr" => Ok(Self::Vbr),
            "cbr" => Ok(Self::Cbr),
            other => Err(format!(
                "The rate_control {other:?} is not one of {}",
                RATE_CONTROLS.join(", ")
            )),
        }
    }
}

/// The fields every action reads.
const COMMON_FIELDS: &[&str] = &[
    "action",
    "output",
    "report",
    "burn_in",
    "width",
    "height",
    "output_depth",
    "timecode_position",
    "timecode_height_pct",
    "timecode_box",
    "timecode_opacity",
    "timecode_colour",
    "slate_frames",
    "slate_title",
    "slate_subtitle",
    "slate_reel",
    "slate_date",
    "slate_operator",
    "slate_notes",
    "slate_background",
    "slate_title_pct",
    "slate_text_pct",
    "safe_areas",
    "action_safe_width_pct",
    "action_safe_height_pct",
    "title_safe_width_pct",
    "title_safe_height_pct",
    "guide_style",
    "guide_width_pct",
    "guide_opacity",
    "guide_colour",
    "workers",
    "yolo",
];

/// The fields that name the clock the timecode is counted by.
const CLOCK_FIELDS: &[&str] = &[
    "frame_rate_num",
    "frame_rate_den",
    "frame_rate_source",
    "drop_frame",
    "start_frame",
    "start_timecode",
];

/// The fields the burn action reads on top of the common ones.
const BURN_FIELDS: &[&str] = &[
    "source",
    "codec",
    "bitrate_kbps",
    "rate_control",
    "quality",
    "gop",
];

/// The fields the guides action reads.
const GUIDE_FIELDS: &[&str] = &[
    "action",
    "output",
    "report",
    "burn_in",
    "width",
    "height",
    "output_depth",
    "safe_areas",
    "action_safe_width_pct",
    "action_safe_height_pct",
    "title_safe_width_pct",
    "title_safe_height_pct",
    "guide_style",
    "guide_width_pct",
    "guide_opacity",
    "guide_colour",
    "workers",
    "yolo",
];

/// Fields that belong to an individual job and are never persisted as saved defaults.
const REQUEST_ONLY_DEFAULT_FIELDS: &[&str] = &["action", "source", "output", "report"];

/// The fields a request may carry for the named action.
pub fn allowed_fields_for_action(action: &str) -> R<Vec<&'static str>> {
    let mut fields = match action {
        "burn" => {
            let mut all = COMMON_FIELDS.to_vec();
            all.extend_from_slice(CLOCK_FIELDS);
            all.extend_from_slice(BURN_FIELDS);
            all
        }
        "slate" => {
            let mut all = COMMON_FIELDS.to_vec();
            all.extend_from_slice(CLOCK_FIELDS);
            all
        }
        "guides" => GUIDE_FIELDS.to_vec(),
        other => {
            return Err(format!(
                "The action {other:?} is not one of {}",
                ACTIONS.join(", ")
            ))
        }
    };
    fields.sort_unstable();
    fields.dedup();
    Ok(fields)
}

/// The whole number of frames a second a clock counts by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRate {
    /// The frames the clock counts in a second, as a fraction.
    pub numerator: u32,
    /// The parts of a second the numerator is measured in.
    pub denominator: u32,
}

impl FrameRate {
    /// A frame rate, refusing a rate that cannot be counted.
    pub fn new(numerator: u32, denominator: u32) -> R<FrameRate> {
        if numerator == 0 {
            return Err("A frame rate needs a numerator above zero".into());
        }
        if denominator == 0 {
            return Err("A frame rate needs a denominator above zero".into());
        }
        Ok(FrameRate {
            numerator,
            denominator,
        })
    }

    /// Reduces the fraction to lowest terms (for example `90000/3003` -> `30000/1001`,
    /// `1000/40` -> `25/1`).
    pub fn reduced(&self) -> FrameRate {
        let mut a = self.numerator;
        let mut b = self.denominator;
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        let g = a.max(1);
        FrameRate {
            numerator: self.numerator / g,
            denominator: self.denominator / g,
        }
    }

    /// The whole number of frames the clock counts in a second.
    ///
    /// A clock counts by the whole second, so a rate of 30000/1001 counts by
    /// thirty frames and not by the fraction it is really measured at.
    pub fn nominal(&self) -> u32 {
        let nominal = ((self.numerator as f64) / (self.denominator as f64))
            .round()
            .max(1.0);
        if nominal >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            (nominal as u32).max(1)
        }
    }

    /// Whether this rate counts by the drop-frame rule.
    ///
    /// Only the two rates that are a little short of a whole number of frames
    /// a second (30000/1001 and 60000/1001, including unreduced equivalents
    /// such as 90000/3003 or 60000/2002) drop their frame numbers.
    pub fn is_drop_frame(&self) -> bool {
        let num = u64::from(self.numerator);
        let den = u64::from(self.denominator);
        num.checked_mul(1001) == den.checked_mul(30_000)
            || num.checked_mul(1001) == den.checked_mul(60_000)
    }

    /// The frames a second this rate really runs at.
    pub fn frames_per_second(&self) -> f64 {
        (self.numerator as f64) / (self.denominator as f64)
    }
}

/// The reading of a clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timecode {
    /// The hours of the reading.
    pub hours: u32,
    /// The minutes of the reading.
    pub minutes: u32,
    /// The seconds of the reading.
    pub seconds: u32,
    /// The frames of the reading.
    pub frames: u32,
}

impl Timecode {
    /// The reading formatted as non-drop-frame (`HH:MM:SS:FF`).
    pub fn format(&self) -> String {
        format!(
            "{:02}:{:02}:{:02}:{:02}",
            self.hours, self.minutes, self.seconds, self.frames
        )
    }

    /// The reading formatted as drop-frame (`HH:MM:SS;FF`).
    pub fn format_drop_frame(&self) -> String {
        format!(
            "{:02}:{:02}:{:02};{:02}",
            self.hours, self.minutes, self.seconds, self.frames
        )
    }

    /// The reading formatted for the active clock rate and drop-frame mode:
    /// `HH:MM:SS;FF` when drop-frame counting is active for `rate`, and
    /// `HH:MM:SS:FF` otherwise.
    pub fn format_for(&self, rate: &FrameRate, drop_frame: bool) -> String {
        if drop_frame && rate.is_drop_frame() {
            self.format_drop_frame()
        } else {
            self.format()
        }
    }

    /// Reads a clock written as `HH:MM:SS:FF` or `HH:MM:SS;FF`.
    #[allow(dead_code)]
    pub fn parse(text: &str) -> R<Timecode> {
        Self::parse_with_separator(text).map(|(reading, _)| reading)
    }

    /// Reads a clock written as `HH:MM:SS:FF` or `HH:MM:SS;FF` and reports
    /// whether the frame separator was a semicolon (`;`).
    pub fn parse_with_separator(text: &str) -> R<(Timecode, bool)> {
        let trimmed = text.trim();
        let (hms, frames_part, uses_semicolon) =
            if let Some((left, right)) = trimmed.rsplit_once(';') {
                if left.contains(';') {
                    return Err(format!(
                        "The timecode {text:?} uses ';' outside the frames separator"
                    ));
                }
                (left, right, true)
            } else if let Some((left, right)) = trimmed.rsplit_once(':') {
                (left, right, false)
            } else {
                return Err(format!(
                    "The timecode {text:?} is not written as four groups separated by colons"
                ));
            };
        let mut parts = hms.split(':').collect::<Vec<_>>();
        parts.push(frames_part);
        if parts.len() != 4 {
            return Err(format!(
                "The timecode {text:?} is not written as four groups separated by colons"
            ));
        }
        let mut values = [0u32; 4];
        for (index, part) in parts.iter().enumerate() {
            if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(format!(
                    "The timecode {text:?} carries a group that is not a whole number"
                ));
            }
            values[index] = part
                .parse::<u32>()
                .map_err(|_| format!("The timecode {text:?} carries a group that is too large"))?;
        }
        if values[0] > 23 {
            return Err(format!(
                "The timecode {text:?} carries more than twenty-three hours"
            ));
        }
        if values[1] > 59 {
            return Err(format!(
                "The timecode {text:?} carries more than fifty-nine minutes"
            ));
        }
        if values[2] > 59 {
            return Err(format!(
                "The timecode {text:?} carries more than fifty-nine seconds"
            ));
        }
        Ok((
            Timecode {
                hours: values[0],
                minutes: values[1],
                seconds: values[2],
                frames: values[3],
            },
            uses_semicolon,
        ))
    }

    /// Validates that this reading is legal for `rate` and `drop_frame`:
    /// refuses out-of-range frame numbers (`>= nominal`) and skipped
    /// drop-frame labels (`00..drop_count` at non-tenth minutes when
    /// `seconds == 0`).
    pub fn validate_for(&self, rate: &FrameRate, drop_frame: bool) -> R<()> {
        let nominal = rate.nominal();
        if self.frames >= nominal {
            return Err(format!(
                "The timecode {} carries frame {}, which is outside 0..{} for frame rate {}/{}",
                self.format_for(rate, drop_frame),
                self.frames,
                nominal,
                rate.numerator,
                rate.denominator
            ));
        }
        if drop_frame && rate.is_drop_frame() {
            let dropped = drop_count(nominal);
            if self.seconds == 0 && self.minutes % 10 != 0 && self.frames < dropped {
                return Err(format!(
                    "The timecode {} is a skipped drop-frame reading at {}/{} (frames 00..{:02} do not exist at non-tenth minutes)",
                    self.format_drop_frame(),
                    rate.numerator,
                    rate.denominator,
                    dropped
                ));
            }
        }
        Ok(())
    }
}

/// The number of frames a drop-frame clock leaves out in every minute it
/// leaves them out of.
fn drop_count(nominal: u32) -> u32 {
    match nominal {
        30 => 2,
        60 => 4,
        other => {
            let count = (other as f64 * 0.066_666).round();
            (count.max(0.0) as u32).min(other.saturating_sub(1))
        }
    }
}

/// The clock reading at a frame number.
///
/// A clock that drops its frame numbers leaves two numbers out of every
/// minute except every tenth minute (four at 60000/1001), so the frame number
/// is turned into the number the clock counts by before it is read.
pub fn timecode_at(frame: u64, rate: &FrameRate, drop_frame: bool) -> Timecode {
    let nominal = rate.nominal();
    let count = if drop_frame && rate.is_drop_frame() {
        drop_count(nominal)
    } else {
        0
    };
    let frames_per_minute = nominal as u64 * 60 - count as u64;
    let frames_per_ten_minutes = nominal as u64 * 60 * 10 - count as u64 * 9;
    let mut number = frame;
    if count > 0 && frames_per_minute > 0 && frames_per_ten_minutes > 0 {
        let tens = frame / frames_per_ten_minutes;
        let rest = frame % frames_per_ten_minutes;
        number = frame + count as u64 * 9 * tens;
        if rest >= count as u64 {
            number += count as u64 * ((rest - count as u64) / frames_per_minute);
        }
    }
    let nominal = nominal as u64;
    let frames = (number % nominal) as u32;
    let seconds = ((number / nominal) % 60) as u32;
    let minutes = ((number / (nominal * 60)) % 60) as u32;
    let hours = ((number / (nominal * 3600)) % 24) as u32;
    Timecode {
        hours,
        minutes,
        seconds,
        frames,
    }
}

/// The frame number a clock reading sits at, refusing invalid or skipped
/// drop-frame readings instead of silently renumbering them.
pub fn frame_at(reading: &Timecode, rate: &FrameRate, drop_frame: bool) -> R<u64> {
    reading.validate_for(rate, drop_frame)?;
    let nominal = rate.nominal() as u64;
    let count = if drop_frame && rate.is_drop_frame() {
        drop_count(nominal as u32) as u64
    } else {
        0
    };
    let total_minutes = (reading.hours as u64) * 60 + reading.minutes as u64;
    let dropped = count * (total_minutes - total_minutes / 10);
    Ok(((total_minutes * 60 + reading.seconds as u64) * nominal) + reading.frames as u64 - dropped)
}

/// Parses an optional `output_depth` field (`"source"`, `"8"`, `"10"`, `"12"`,
/// `"16"`, or integer `8`, `10`, `12`, `16`).
fn output_depth_of(input: &Value) -> R<Option<u8>> {
    match input.get("output_depth") {
        None => Ok(None),
        Some(Value::Null) => Err("output_depth carries null, which is not a bit depth".into()),
        Some(Value::String(text)) => match text.trim() {
            "source" => Ok(None),
            "8" => Ok(Some(8)),
            "10" => Ok(Some(10)),
            "12" => Ok(Some(12)),
            "16" => Ok(Some(16)),
            other => Err(format!(
                "The output_depth {other:?} is not one of {}",
                OUTPUT_DEPTHS.join(", ")
            )),
        },
        Some(Value::Number(value)) => match value.as_i64() {
            Some(8) => Ok(Some(8)),
            Some(10) => Ok(Some(10)),
            Some(12) => Ok(Some(12)),
            Some(16) => Ok(Some(16)),
            _ => Err(format!(
                "The output_depth {value} is not one of {}",
                OUTPUT_DEPTHS.join(", ")
            )),
        },
        Some(value) => Err(format!(
            "output_depth carries {value}, which is not one of {}",
            OUTPUT_DEPTHS.join(", ")
        )),
    }
}

/// The settings one request carries.
pub struct Settings {
    /// The file the request reads.
    pub source: Option<PathBuf>,
    /// The file the request writes.
    pub output: PathBuf,
    /// The file the request writes its report to.
    pub report: Option<PathBuf>,
    /// Whether the job asked for the burn-in.
    pub burn_in: bool,
    /// The width of a picture the request makes on its own.
    pub width: u32,
    /// The height of a picture the request makes on its own.
    pub height: u32,
    /// Optional explicit output bit depth (`None` preserves source depth, or 8
    /// for standalone slate/guides).
    pub output_depth: Option<u8>,
    /// Output video codec for video burn exports (`auto`, `h264`, `prores`, `png`).
    pub codec: VideoCodecChoice,
    /// Target video bitrate in kbps (`0` = proportional auto with no artificial floor).
    pub bitrate_kbps: u32,
    /// H.264 video rate-control mode (`auto`, `crf`, `cqp`, `vbr`, `cbr`).
    pub rate_control: VideoRateControl,
    /// Optional explicit H.264 CRF/CQP quality level (`0..=51`; `None` defaults to 18 when quality-targeted).
    pub quality: Option<u8>,
    /// Keyframe interval (GOP) in frames (`0` = rounded frame rate).
    pub gop: u32,
    /// The rate the clock counts by.
    pub rate: FrameRate,
    /// Whether the clock takes its rate from the source.
    pub follow_source_rate: bool,
    /// Whether the clock leaves its frame numbers out.
    pub drop_frame: bool,
    /// The frame number the first picture carries.
    pub start_frame: u64,
    /// The clock reading the first picture carries.
    pub start_timecode: Option<Timecode>,
    /// Whether `start_timecode` used a semicolon (`;`) drop-frame separator.
    pub start_timecode_uses_semicolon: bool,
    /// Where the timecode is drawn.
    pub timecode_position: String,
    /// The height of the timecode as a share of the picture.
    pub timecode_height_pct: f64,
    /// Whether a box is drawn behind the timecode.
    pub timecode_box: bool,
    /// How much of the timecode is painted.
    pub timecode_opacity: f64,
    /// The colour of the timecode.
    pub timecode_colour: [u8; 3],
    /// The pictures of slate the job leads with.
    pub slate_frames: u32,
    /// The words the slate carries.
    pub slate: render::SlateCard,
    /// The background of the slate.
    pub slate_background: [u8; 3],
    /// The height of the slate headline as a share of the picture.
    pub slate_title_pct: f64,
    /// The height of the slate detail lines as a share of the picture.
    pub slate_text_pct: f64,
    /// Whether the safe areas are drawn.
    pub safe_areas: bool,
    /// The width of the action safe area as a share of the picture.
    pub action_safe_width_pct: f64,
    /// The height of the action safe area as a share of the picture.
    pub action_safe_height_pct: f64,
    /// The width of the title safe area as a share of the picture.
    pub title_safe_width_pct: f64,
    /// The height of the title safe area as a share of the picture.
    pub title_safe_height_pct: f64,
    /// The way the safe areas are drawn.
    pub guide_style: render::GuideStyle,
    /// The thickness of the safe areas as a share of the picture height.
    pub guide_width_pct: f64,
    /// How much of the safe areas is painted.
    pub guide_opacity: f64,
    /// The colour of the safe areas.
    pub guide_colour: [u8; 3],
    /// The workers the job runs at.
    pub workers: usize,
    /// Whether the job runs without a ceiling on its resources.
    pub yolo: bool,
}

impl Settings {
    /// Reads the settings a request carries.
    pub fn read(input: &Value) -> R<Settings> {
        let source = path_of(input, "source")?;
        let output = required_write_path(input, "output")?;
        let report = path_of(input, "report")?;
        let frame_rate_num = match int_of(input, "frame_rate_num")? {
            Some(v) => u32::try_from(v).map_err(|_| {
                format!(
                    "The frame rate numerator of {v} is outside the range 1 to {}",
                    u32::MAX
                )
            })?,
            None => 25,
        };
        let frame_rate_den = match int_of(input, "frame_rate_den")? {
            Some(v) => u32::try_from(v).map_err(|_| {
                format!(
                    "The frame rate denominator of {v} is outside the range 1 to {}",
                    u32::MAX
                )
            })?,
            None => 1,
        };
        let rate = FrameRate::new(frame_rate_num, frame_rate_den)?;
        let (start_timecode, start_timecode_uses_semicolon) =
            match text_of(input, "start_timecode")? {
                Some(text) if text.trim().is_empty() => (None, false),
                Some(text) => {
                    let (tc, semi) = Timecode::parse_with_separator(&text)?;
                    (Some(tc), semi)
                }
                None => (None, false),
            };
        let guide_style = match text_of(input, "guide_style")?.as_deref() {
            None | Some("outline") => render::GuideStyle::Outline,
            Some("corners") => render::GuideStyle::Corners,
            Some("crosshair") => render::GuideStyle::Crosshair,
            Some(other) => {
                return Err(format!(
                    "The guide style {other:?} is not one of {}",
                    GUIDE_STYLES.join(", ")
                ))
            }
        };
        let slate_background = render::slate_background(
            text_of(input, "slate_background")?
                .as_deref()
                .unwrap_or("black"),
        )?;
        let output_depth = output_depth_of(input)?;
        let codec = match text_of(input, "codec")? {
            Some(text) => VideoCodecChoice::parse(&text)?,
            None => VideoCodecChoice::Auto,
        };
        let bitrate_kbps = match int_of(input, "bitrate_kbps")? {
            Some(v) => u32::try_from(v).map_err(|_| {
                format!(
                    "The bitrate_kbps of {v} is outside the valid range 0 to {}",
                    u32::MAX
                )
            })?,
            None => 0,
        };
        let rate_control = match text_of(input, "rate_control")? {
            Some(text) => VideoRateControl::parse(&text)?,
            None => VideoRateControl::Auto,
        };
        let quality = match int_of(input, "quality")? {
            Some(v) if (0..=i64::from(MAX_QUALITY)).contains(&v) => Some(v as u8),
            Some(v) => {
                return Err(format!(
                    "The quality of {v} is outside the range 0 to {MAX_QUALITY}"
                ))
            }
            None => None,
        };
        let gop = match int_of(input, "gop")? {
            Some(v) => u32::try_from(v).map_err(|_| {
                format!(
                    "The gop of {v} is outside the valid range 0 to {}",
                    u32::MAX
                )
            })?,
            None => 0,
        };
        let width = match int_of(input, "width")? {
            Some(v) => u32::try_from(v).map_err(|_| {
                format!(
                    "The width of {v} is outside the valid range 16 to {}",
                    u32::MAX
                )
            })?,
            None => 1920,
        };
        let height = match int_of(input, "height")? {
            Some(v) => u32::try_from(v).map_err(|_| {
                format!(
                    "The height of {v} is outside the valid range 16 to {}",
                    u32::MAX
                )
            })?,
            None => 1080,
        };
        let slate_frames = match int_of(input, "slate_frames")? {
            Some(v) => u32::try_from(v).map_err(|_| {
                format!(
                    "The slate frame count of {v} is outside the valid range 0 to {}",
                    u32::MAX
                )
            })?,
            None => 0,
        };
        let start_frame = match int_of(input, "start_frame")? {
            Some(v) => {
                u64::try_from(v).map_err(|_| format!("The start frame of {v} is negative"))?
            }
            None => 0,
        };
        let workers = match int_of(input, "workers")? {
            Some(v) => {
                usize::try_from(v).map_err(|_| format!("The worker count of {v} is negative"))?
            }
            None => 0,
        };
        Ok(Settings {
            source,
            output,
            report,
            burn_in: bool_of(input, "burn_in")?.unwrap_or(false),
            width,
            height,
            output_depth,
            codec,
            bitrate_kbps,
            rate_control,
            quality,
            gop,
            rate,
            follow_source_rate: bool_of(input, "frame_rate_source")?.unwrap_or(true),
            drop_frame: bool_of(input, "drop_frame")?.unwrap_or(false),
            start_frame,
            start_timecode,
            start_timecode_uses_semicolon,
            timecode_position: text_of(input, "timecode_position")?
                .unwrap_or_else(|| "bottom_left".to_string()),
            timecode_height_pct: number_of(input, "timecode_height_pct")?.unwrap_or(8.0),
            timecode_box: bool_of(input, "timecode_box")?.unwrap_or(true),
            timecode_opacity: number_of(input, "timecode_opacity")?.unwrap_or(1.0),
            timecode_colour: render::parse_colour(
                text_of(input, "timecode_colour")?
                    .as_deref()
                    .unwrap_or("#FFFFFF"),
            )?,
            slate_frames,
            slate: render::SlateCard {
                title: text_of(input, "slate_title")?.unwrap_or_default(),
                subtitle: text_of(input, "slate_subtitle")?.unwrap_or_default(),
                reel: text_of(input, "slate_reel")?.unwrap_or_default(),
                date: text_of(input, "slate_date")?.unwrap_or_default(),
                operator: text_of(input, "slate_operator")?.unwrap_or_default(),
                notes: text_of(input, "slate_notes")?.unwrap_or_default(),
            },
            slate_background,
            slate_title_pct: number_of(input, "slate_title_pct")?.unwrap_or(12.0),
            slate_text_pct: number_of(input, "slate_text_pct")?.unwrap_or(6.0),
            safe_areas: bool_of(input, "safe_areas")?.unwrap_or(true),
            action_safe_width_pct: number_of(input, "action_safe_width_pct")?.unwrap_or(93.0),
            action_safe_height_pct: number_of(input, "action_safe_height_pct")?.unwrap_or(93.0),
            title_safe_width_pct: number_of(input, "title_safe_width_pct")?.unwrap_or(90.0),
            title_safe_height_pct: number_of(input, "title_safe_height_pct")?.unwrap_or(80.0),
            guide_style,
            guide_width_pct: number_of(input, "guide_width_pct")?.unwrap_or(0.3),
            guide_opacity: number_of(input, "guide_opacity")?.unwrap_or(0.85),
            guide_colour: render::parse_colour(
                text_of(input, "guide_colour")?
                    .as_deref()
                    .unwrap_or("#00FF00"),
            )?,
            workers,
            yolo: bool_of(input, "yolo")?.unwrap_or(false),
        })
    }

    /// Resolves the effective worker count: multicore host CPU baseline by
    /// default (`workers == 0`), bounded against oversubscription outside YOLO
    /// mode, and uncapped when YOLO mode is active.
    pub fn effective_workers(&self) -> usize {
        let host = crate::memory_budget::host_cpu_cores().max(1);
        let uncapped = self.yolo || crate::memory_budget::shared_config().mode.is_yolo();
        if self.workers == 0 {
            host
        } else if uncapped {
            self.workers
        } else {
            self.workers.min(host)
        }
    }

    /// The clock the job counts by.
    pub fn clock(&self, source_rate: Option<FrameRate>) -> FrameRate {
        if self.follow_source_rate {
            if let Some(rate) = source_rate {
                return rate;
            }
        }
        self.rate
    }

    /// Whether drop-frame counting is active for `rate`.
    pub fn effective_drop_frame(&self, rate: &FrameRate) -> bool {
        self.drop_frame && rate.is_drop_frame()
    }

    /// Resolves the output bit depth from explicit `output_depth`, optional
    /// `source_depth`, or default 8-bit.
    pub fn resolved_depth(&self, source_depth: Option<u8>) -> u8 {
        self.output_depth.or(source_depth).unwrap_or(8)
    }

    /// The frame number the first picture carries, refusing invalid or
    /// skipped drop-frame readings for `rate`.
    pub fn first_frame(&self, rate: &FrameRate) -> R<u64> {
        match &self.start_timecode {
            Some(reading) => {
                if self.start_timecode_uses_semicolon && !self.effective_drop_frame(rate) {
                    return Err(format!(
                        "The timecode {} uses the drop-frame separator ';' while drop-frame mode is inactive for {}/{}",
                        reading.format_drop_frame(),
                        rate.numerator,
                        rate.denominator
                    ));
                }
                frame_at(reading, rate, self.drop_frame)
            }
            None => Ok(self.start_frame),
        }
    }
}

/// Refuses a request that does not ask for the burn-in.
///
/// The burn-in is off until a job asks for it by name, so a request that
/// leaves the gate shut is turned away rather than quietly producing a file
/// with no overlay on it.
fn require_opt_in(settings: &Settings) -> R<()> {
    if settings.burn_in {
        return Ok(());
    }
    Err("The timecode burn-in is off by default and this job did not ask for it. Set \"burn_in\" to true to burn the overlays into this job.".into())
}

/// Validates a request strictly before the defaults are merged or the job
/// runs, and returns the action it names.
pub fn validate_request(input: &Value) -> R<String> {
    let map = match input.as_object() {
        Some(map) => map,
        None => return Err("A request must be an object".into()),
    };
    let action = match map.get("action") {
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!(
                "The action {other} is not text naming the work to do"
            ))
        }
        None => return Err("The request carries no action".into()),
    };
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "The action {action:?} is not one of {}",
            ACTIONS.join(", ")
        ));
    }
    let allowed = allowed_fields_for_action(&action)?;
    refuse_unknown_keys(map, &allowed, "The request", "the action")?;
    let settings = Settings::read(input)?;
    require_opt_in(&settings)?;
    validate_values(input)?;
    // When the clock rate is already known without probing a video file,
    // validate start_timecode against it immediately.
    let rate_known_now = action == "slate"
        || !settings.follow_source_rate
        || settings
            .source
            .as_deref()
            .is_some_and(media::is_picture_path);
    if rate_known_now {
        let rate = settings.clock(None);
        settings.first_frame(&rate)?;
    }
    Ok(action)
}

/// Validates the saved defaults of the operation before they are written or
/// loaded.
///
/// The gate that turns the burn-in on belongs to each job, so a saved
/// default may not carry it: a default that turned the burn-in on for every
/// job would make the feature on by default. Request-specific paths and
/// actions (`action`, `source`, `output`, `report`) are likewise refused so
/// persisted settings can never redirect a job to another file.
pub fn validate_defaults(input: &Value) -> R<()> {
    let map = match input.as_object() {
        Some(map) => map,
        None => return Err("The saved defaults must be an object".into()),
    };
    if map.contains_key("burn_in") {
        return Err("The burn-in is asked for by each job and not by a saved default. Remove \"burn_in\" from the saved defaults of the operation.".into());
    }
    for field in REQUEST_ONLY_DEFAULT_FIELDS {
        if map.contains_key(*field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    let allowed: Vec<&'static str> = allowed_fields_for_action("burn")?
        .into_iter()
        .filter(|field| *field != "burn_in" && !REQUEST_ONLY_DEFAULT_FIELDS.contains(field))
        .collect();
    refuse_unknown_keys(map, &allowed, "The saved defaults", "the operation")?;
    validate_values(input)?;
    Ok(())
}

/// Checks the values a request carries, field by field.
fn validate_values(input: &Value) -> R<()> {
    if let Some(position) = text_of(input, "timecode_position")? {
        if !POSITIONS.contains(&position.as_str()) {
            return Err(format!(
                "The timecode position {position:?} is not one of {}",
                POSITIONS.join(", ")
            ));
        }
    }
    if let Some(style) = text_of(input, "guide_style")? {
        if !GUIDE_STYLES.contains(&style.as_str()) {
            return Err(format!(
                "The guide style {style:?} is not one of {}",
                GUIDE_STYLES.join(", ")
            ));
        }
    }
    if let Some(background) = text_of(input, "slate_background")? {
        if !SLATE_BACKGROUNDS.contains(&background.as_str()) {
            return Err(format!(
                "The slate background {background:?} is not one of {}",
                SLATE_BACKGROUNDS.join(", ")
            ));
        }
    }
    let _ = output_depth_of(input)?;
    if let Some(codec) = text_of(input, "codec")? {
        VideoCodecChoice::parse(&codec)?;
    }
    if let Some(value) = int_of(input, "bitrate_kbps")? {
        if value < 0 || value > i64::from(u32::MAX) {
            return Err(format!(
                "The bitrate_kbps of {value} is outside the valid range 0 to {}",
                u32::MAX
            ));
        }
    }
    if let Some(rc) = text_of(input, "rate_control")? {
        VideoRateControl::parse(&rc)?;
    }
    if let Some(value) = int_of(input, "quality")? {
        if value < 0 || value > i64::from(MAX_QUALITY) {
            return Err(format!(
                "The quality of {value} is outside the range 0 to {MAX_QUALITY}"
            ));
        }
    }
    if let Some(value) = int_of(input, "gop")? {
        if value < 0 || value > i64::from(u32::MAX) {
            return Err(format!(
                "The gop of {value} is outside the valid range 0 to {}",
                u32::MAX
            ));
        }
    }
    for key in ["width", "height"] {
        if let Some(value) = int_of(input, key)? {
            if value < 16 || value > i64::from(u32::MAX) {
                return Err(format!(
                    "The {key} of {value} is outside the valid range 16 to {}",
                    u32::MAX
                ));
            }
        }
    }
    if let Some(value) = int_of(input, "slate_frames")? {
        if value < 0 || value > i64::from(u32::MAX) {
            return Err(format!(
                "The slate frame count of {value} is outside the valid range 0 to {}",
                u32::MAX
            ));
        }
    }
    if let Some(value) = int_of(input, "start_frame")? {
        if value < 0 {
            return Err(format!("The start frame of {value} is negative"));
        }
    }
    if let Some(value) = int_of(input, "workers")? {
        if value < 0 {
            return Err(format!("The worker count of {value} is negative"));
        }
    }
    if let Some(value) = int_of(input, "frame_rate_num")? {
        if value < 1 || value > i64::from(u32::MAX) {
            return Err(format!(
                "The frame rate numerator of {value} is outside the range 1 to {}",
                u32::MAX
            ));
        }
    }
    if let Some(value) = int_of(input, "frame_rate_den")? {
        if value < 1 || value > i64::from(u32::MAX) {
            return Err(format!(
                "The frame rate denominator of {value} is outside the range 1 to {}",
                u32::MAX
            ));
        }
    }
    for key in [
        "timecode_height_pct",
        "timecode_opacity",
        "slate_title_pct",
        "slate_text_pct",
        "action_safe_width_pct",
        "action_safe_height_pct",
        "title_safe_width_pct",
        "title_safe_height_pct",
        "guide_width_pct",
        "guide_opacity",
    ] {
        if let Some(value) = number_of(input, key)? {
            if !value.is_finite() {
                return Err(format!("The {key} of {value} is not a finite number"));
            }
            if !(0.0..=100.0).contains(&value) {
                return Err(format!(
                    "The {key} of {value} is outside the range 0 to 100"
                ));
            }
        }
    }
    for key in ["timecode_opacity", "guide_opacity"] {
        if let Some(value) = number_of(input, key)? {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("The {key} of {value} is outside the range 0 to 1"));
            }
        }
    }
    for key in ["timecode_colour", "guide_colour"] {
        if let Some(text) = text_of(input, key)? {
            render::parse_colour(&text)?;
        }
    }
    if let Some(text) = text_of(input, "start_timecode")? {
        if !text.trim().is_empty() {
            Timecode::parse_with_separator(&text)?;
        }
    }
    Ok(())
}

/// Refuses any key outside `allowed`, naming every offending key in sorted
/// order.
fn refuse_unknown_keys(
    map: &Map<String, Value>,
    allowed: &[&str],
    subject: &str,
    target: &str,
) -> R<()> {
    let mut names = map
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect::<Vec<_>>();
    if names.is_empty() {
        return Ok(());
    }
    names.sort_unstable();
    Err(format!(
        "{subject} carries {}, which {target} does not read. It reads {}.",
        names.join(", "),
        allowed.join(", ")
    ))
}

/// The text a request carries for a field, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not text")),
        Some(Value::String(text)) => {
            if text.chars().any(char::is_control) {
                return Err(format!("{key} carries a control character"));
            }
            Ok(Some(text.clone()))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The path a request carries for a field, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The switch a request carries for a field, when it carries one.
fn bool_of(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a switch")),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(value) => Err(format!("{key} carries {value}, which is not a switch")),
    }
}

/// The whole number a request carries for a field, when it carries one.
fn int_of(input: &Value, key: &str) -> R<Option<i64>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a whole number")),
        Some(Value::Number(value)) => match value.as_i64() {
            Some(number) => Ok(Some(number)),
            None => Err(format!(
                "{key} carries {value}, which is not a whole number"
            )),
        },
        Some(value) => Err(format!(
            "{key} carries {value}, which is not a whole number"
        )),
    }
}

/// The number a request carries for a field, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a number")),
        Some(Value::Number(value)) => match value.as_f64() {
            Some(number) if number.is_finite() => Ok(Some(number)),
            _ => Err(format!(
                "{key} carries {value}, which is not a finite number"
            )),
        },
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// Refuses parent-directory traversal on a destination path.
fn refuse_parent_traversal(path: &Path, key: &str) -> R<()> {
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
        || path
            .to_str()
            .is_some_and(|raw| raw.split(['/', '\\']).any(|segment| segment == ".."))
    {
        return Err(format!(
            "{key} carries parent-directory traversal ('..'), which is refused: {}",
            path.display()
        ));
    }
    Ok(())
}

/// The destination path a request carries for a write field, refusing `..`.
fn write_path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    let Some(path) = path_of(input, key)? else {
        return Ok(None);
    };
    refuse_parent_traversal(&path, key)?;
    Ok(Some(path))
}

/// The destination path a request must carry for a write field, refusing `..`.
fn required_write_path(input: &Value, key: &str) -> R<PathBuf> {
    write_path_of(input, key)?.ok_or_else(|| format!("The request carries no {key}"))
}

/// Enforces one of `allowed` case-insensitive file extensions on a
/// destination path before any file is created or written.
fn require_named_extensions<'a>(
    path: &Path,
    key: &str,
    allowed: &[&'a str],
    description: &str,
) -> R<&'a str> {
    let expected = allowed
        .iter()
        .map(|ext| format!(".{ext}"))
        .collect::<Vec<_>>()
        .join(" or ");
    let raw = path.as_os_str().to_string_lossy();
    if raw.ends_with(['/', '\\']) {
        return Err(format!(
            "{key} at {} names a directory rather than a {expected} file",
            path.display()
        ));
    }
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(text) => {
            for &candidate in allowed {
                if text.eq_ignore_ascii_case(candidate) {
                    return Ok(candidate);
                }
            }
            Err(format!(
                "{key} at {} has unsupported extension '.{text}'; {description} require a {expected} {key} path",
                path.display()
            ))
        }
        None => Err(format!(
            "{key} at {} has no {expected} file extension; {description} require a {expected} {key} path",
            path.display()
        )),
    }
}

/// Refuses to overwrite any existing regular file, directory or symlink.
fn refuse_existing_destination(path: &Path, key: &str) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(format!(
            "The {key} at {} already exists; existing files and symlinks are never overwritten",
            path.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            if !parent.is_dir() {
                return Err(format!(
                    "The {key} directory {} does not exist or is inaccessible",
                    parent.display()
                ));
            }
            Ok(())
        }
        Err(error) => Err(format!(
            "The {key} destination at {} could not be created: {error}",
            path.display()
        )),
    }
}

/// A file that is written beside its destination and only takes its place
/// when it is whole.
struct Staged {
    temporary: PathBuf,
    destination: PathBuf,
}

impl Drop for Staged {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.temporary);
    }
}

impl Staged {
    fn new(path: &Path, key: &str, write: impl FnOnce(&mut std::fs::File) -> R<()>) -> R<Staged> {
        refuse_existing_destination(path, key)?;
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).map_err(|e| format!("Cannot allocate temporary name: {e}"))?;
        let temporary = path.with_file_name(format!(
            ".timecode-slate-{:032x}.part",
            u128::from_ne_bytes(nonce)
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|e| format!("Cannot stage {key} at {}: {e}", path.display()))?;
        let stage = Staged {
            temporary,
            destination: path.to_owned(),
        };
        write(&mut file).map_err(|e| format!("Cannot write {key} at {}: {e}", path.display()))?;
        file.sync_all()
            .map_err(|e| format!("Cannot sync {key} at {}: {e}", path.display()))?;
        drop(file);
        Ok(stage)
    }

    fn publish(self) -> R<()> {
        crate::queue::publish(&self.temporary, &self.destination).map_err(|e| {
            format!(
                "Cannot publish {} without overwriting: {e}",
                self.destination.display()
            )
        })
    }
}

/// Writes the report of a finished job beside its output.
fn write_report(path: &Path, result: &Value) -> R<()> {
    Staged::new(path, "report", |file| {
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, result).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())
    })?
    .publish()
}

/// The unit the seven-segment clock is drawn at for a picture of the given
/// height.
fn timecode_unit(height_pct: f64, height: u32) -> u32 {
    let unit = ((height as f64) * height_pct / 100.0 / 9.0).round();
    (unit.max(1.0) as u32).max(1)
}

/// The thickness of the safe-area guides for a picture of the given height.
fn guide_thickness(width_pct: f64, height: u32) -> u32 {
    let thickness = ((height as f64) * width_pct / 100.0).round();
    (thickness.max(1.0) as u32).max(1)
}

/// Where the timecode is drawn on a picture of the given size.
fn timecode_origin(
    position: &str,
    width: u32,
    height: u32,
    box_width: u32,
    box_height: u32,
    margin: u32,
) -> (i64, i64) {
    let width = width as i64;
    let height = height as i64;
    let margin = margin as i64;
    let box_width = box_width as i64;
    let box_height = box_height as i64;
    let left = margin;
    let right = width - margin - box_width;
    let top = margin;
    let bottom = height - margin - box_height;
    match position {
        "top_left" => (left, top),
        "top_right" => (right, top),
        "top_center" => ((width - box_width) / 2, top),
        "bottom_left" => (left, bottom),
        "bottom_right" => (right, bottom),
        "bottom_center" => ((width - box_width) / 2, bottom),
        "center" => ((width - box_width) / 2, (height - box_height) / 2),
        _ => (left, bottom),
    }
}

/// Draws the safe areas on a picture.
fn draw_safe_areas(picture: &mut render::Picture, settings: &Settings) {
    if !settings.safe_areas {
        return;
    }
    let thickness = guide_thickness(settings.guide_width_pct, picture.height);
    let action = render::safe_area(
        picture.width,
        picture.height,
        settings.action_safe_width_pct,
        settings.action_safe_height_pct,
    );
    render::draw_safe_area(
        picture,
        &action,
        settings.guide_style,
        thickness,
        settings.guide_colour,
        settings.guide_opacity,
    );
    let title = render::safe_area(
        picture.width,
        picture.height,
        settings.title_safe_width_pct,
        settings.title_safe_height_pct,
    );
    render::draw_safe_area(
        picture,
        &title,
        settings.guide_style,
        thickness,
        settings.guide_colour,
        settings.guide_opacity,
    );
}

/// Draws the timecode on a picture using the drop-frame (`;`) or
/// non-drop-frame (`:`) separator appropriate for `rate`.
pub fn draw_timecode(
    picture: &mut render::Picture,
    settings: &Settings,
    reading: &Timecode,
    rate: &FrameRate,
) {
    let unit = timecode_unit(settings.timecode_height_pct, picture.height);
    let text = reading.format_for(rate, settings.drop_frame);
    let box_width = picture.timecode_width(unit);
    let box_height = picture.timecode_height(unit);
    let margin = ((picture.height as f64) * 0.04).round() as u32;
    let (x, y) = timecode_origin(
        &settings.timecode_position,
        picture.width,
        picture.height,
        box_width,
        box_height,
        margin,
    );
    if settings.timecode_box {
        let pad = unit as i64;
        picture.rectangle(
            x - pad,
            y - pad,
            box_width + (2 * pad) as u32,
            box_height + (2 * pad) as u32,
            [0, 0, 0],
            settings.timecode_opacity,
        );
    }
    picture.timecode(
        x,
        y,
        unit,
        &text,
        settings.timecode_colour,
        settings.timecode_opacity,
    );
}

/// Draws the safe areas and the timecode on a picture.
fn apply_overlays(
    picture: &mut render::Picture,
    settings: &Settings,
    reading: &Timecode,
    rate: &FrameRate,
) {
    draw_safe_areas(picture, settings);
    draw_timecode(picture, settings, reading, rate);
}

/// Draws the slate card on a picture, with the safe areas and the timecode
/// over it.
fn apply_slate(
    picture: &mut render::Picture,
    settings: &Settings,
    reading: &Timecode,
    rate: &FrameRate,
) {
    let scale = render::SlateScale::for_height(
        picture.height,
        settings.slate_title_pct,
        settings.slate_text_pct,
    );
    render::draw_slate(
        picture,
        &settings.slate,
        &scale,
        settings.slate_background,
        render::slate_ink(settings.slate_background),
    );
    apply_overlays(picture, settings, reading, rate);
}

/// Runs one timecode burn-in, slate or safe-area request.
///
/// The answer carries what the operation actually did: the clock the job
/// counted by, the readings it drew, the pictures it wrote and the overlay
/// settings it used. An optional descriptive `report` path never blocks or
/// invalidates media execution: the primary media output is produced first,
/// and any report-write failure is recorded separately in `report_error`.
pub fn operation(input: &Value) -> R<Value> {
    let action = validate_request(input)?;
    let settings = Settings::read(input)?;
    let mut result = match action.as_str() {
        "burn" => burn(&settings),
        "slate" => slate(&settings),
        _ => guides(&settings),
    }?;
    if let Some(report) = &settings.report {
        let report_result = refuse_parent_traversal(report, "report")
            .and_then(|_| {
                if report == &settings.output {
                    Err("The report and the output are the same file".into())
                } else {
                    Ok(())
                }
            })
            .and_then(|_| {
                require_named_extensions(report, "report", &["json"], "JSON operation reports")
                    .map(|_| ())
            })
            .and_then(|_| write_report(report, &result));
        result["report"] = json!(report.to_string_lossy());
        match report_result {
            Ok(()) => {
                result["report_written"] = json!(true);
            }
            Err(error) => {
                result["report_written"] = json!(false);
                result["report_error"] = json!(error);
            }
        }
    }
    Ok(result)
}

/// Burns the overlays into a source video or picture.
fn burn(settings: &Settings) -> R<Value> {
    let source = settings
        .source
        .as_ref()
        .ok_or_else(|| "The burn action needs a source".to_string())?;
    if settings.source.as_deref() == Some(settings.output.as_path()) {
        return Err("The source and the output are the same file".into());
    }
    refuse_existing_destination(&settings.output, "output")?;
    if media::is_picture_path(source) {
        let rate = settings.clock(None);
        let first = settings.first_frame(&rate)?;
        let mut picture = media::read_picture(source, settings.yolo)?;
        picture.depth = settings.resolved_depth(Some(picture.depth));
        let reading = timecode_at(first, &rate, settings.drop_frame);
        apply_overlays(&mut picture, settings, &reading, &rate);
        let format = media::write_picture(&settings.output, &picture, false, settings.yolo)?;
        return Ok(json!({
            "action": "burn",
            "source": source.to_string_lossy(),
            "output": settings.output.to_string_lossy(),
            "output_format": format,
            "bit_depth": picture.depth,
            "width": picture.width,
            "height": picture.height,
            "frames": 1,
            "frame_rate": format!("{}/{}", rate.numerator, rate.denominator),
            "frames_per_second": rate.frames_per_second(),
            "drop_frame": settings.effective_drop_frame(&rate),
            "timecode": reading.format_for(&rate, settings.drop_frame),
            "timecode_position": settings.timecode_position,
            "safe_areas": settings.safe_areas,
            "workers": settings.effective_workers(),
        }));
    }
    let source_rate = media::source_frame_rate(source)?;
    let rate = settings.clock(Some(source_rate));
    let outcome = media::burn_video(settings, source, &source_rate, &rate)?;
    Ok(json!({
        "action": "burn",
        "source": source.to_string_lossy(),
        "output": settings.output.to_string_lossy(),
        "output_format": outcome.format,
        "codec": outcome.codec,
        "rate_control": outcome.rate_control,
        "bitrate_kbps": outcome.bitrate_kbps,
        "quality": outcome.quality,
        "gop": outcome.gop,
        "bit_depth": outcome.bit_depth,
        "width": outcome.width,
        "height": outcome.height,
        "frames": outcome.frames,
        "slate_frames": settings.slate_frames,
        "frame_rate": format!("{}/{}", rate.numerator, rate.denominator),
        "frames_per_second": rate.frames_per_second(),
        "drop_frame": settings.effective_drop_frame(&rate),
        "first_timecode": outcome.first_timecode,
        "last_timecode": outcome.last_timecode,
        "audio_tracks": outcome.audio_tracks,
        "timecode_position": settings.timecode_position,
        "safe_areas": settings.safe_areas,
        "workers": settings.effective_workers(),
        "accelerators_enabled": outcome.accelerators_enabled,
        "accelerators_policy_enabled": outcome.accelerators_policy_enabled,
        "hardware_accelerated": outcome.hardware_accelerated,
        "execution_device": outcome.execution_device,
        "execution_engine": outcome.execution_engine,
        "fallback_used": outcome.fallback_used,
        "fallback_reason": outcome.fallback_reason,
    }))
}

/// Writes the slate card on its own.
fn slate(settings: &Settings) -> R<Value> {
    refuse_existing_destination(&settings.output, "output")?;
    let rate = settings.clock(None);
    let first = settings.first_frame(&rate)?;
    let reading = timecode_at(first, &rate, settings.drop_frame);
    let depth = settings.resolved_depth(None);
    let mut picture =
        render::Picture::try_new(settings.width, settings.height, depth, settings.yolo)?;
    apply_slate(&mut picture, settings, &reading, &rate);
    let format = media::write_picture(&settings.output, &picture, false, settings.yolo)?;
    Ok(json!({
        "action": "slate",
        "output": settings.output.to_string_lossy(),
        "output_format": format,
        "bit_depth": picture.depth,
        "width": picture.width,
        "height": picture.height,
        "frame_rate": format!("{}/{}", rate.numerator, rate.denominator),
        "frames_per_second": rate.frames_per_second(),
        "drop_frame": settings.effective_drop_frame(&rate),
        "timecode": reading.format_for(&rate, settings.drop_frame),
        "timecode_position": settings.timecode_position,
        "safe_areas": settings.safe_areas,
        "workers": settings.effective_workers(),
    }))
}

/// Writes the safe-area guides on their own, over a transparent background.
fn guides(settings: &Settings) -> R<Value> {
    refuse_existing_destination(&settings.output, "output")?;
    let depth = settings.resolved_depth(None);
    let mut picture =
        render::Picture::try_transparent(settings.width, settings.height, depth, settings.yolo)?;
    draw_safe_areas(&mut picture, settings);
    let format = media::write_picture(&settings.output, &picture, true, settings.yolo)?;
    Ok(json!({
        "action": "guides",
        "output": settings.output.to_string_lossy(),
        "output_format": format,
        "bit_depth": picture.depth,
        "width": picture.width,
        "height": picture.height,
        "guide_style": settings.guide_style.name(),
        "action_safe_width_pct": settings.action_safe_width_pct,
        "action_safe_height_pct": settings.action_safe_height_pct,
        "title_safe_width_pct": settings.title_safe_width_pct,
        "title_safe_height_pct": settings.title_safe_height_pct,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clock_counts_the_frames_it_is_given() {
        let rate = FrameRate::new(25, 1).unwrap();
        assert_eq!(
            timecode_at(0, &rate, false).format_for(&rate, false),
            "00:00:00:00"
        );
        assert_eq!(
            timecode_at(24, &rate, false).format_for(&rate, false),
            "00:00:00:24"
        );
        assert_eq!(
            timecode_at(25, &rate, false).format_for(&rate, false),
            "00:00:01:00"
        );
        assert_eq!(
            timecode_at(1500, &rate, false).format_for(&rate, false),
            "00:01:00:00"
        );
        assert_eq!(
            timecode_at(90000, &rate, false).format_for(&rate, false),
            "01:00:00:00"
        );
    }

    #[test]
    fn a_drop_frame_clock_leaves_two_numbers_out_of_every_minute() {
        let rate = FrameRate::new(30000, 1001).unwrap();
        assert!(rate.is_drop_frame());
        assert_eq!(
            timecode_at(1799, &rate, true).format_for(&rate, true),
            "00:00:59;29"
        );
        assert_eq!(
            timecode_at(1800, &rate, true).format_for(&rate, true),
            "00:01:00;02"
        );
        assert_eq!(
            timecode_at(17981, &rate, true).format_for(&rate, true),
            "00:09:59;29"
        );
        assert_eq!(
            timecode_at(17982, &rate, true).format_for(&rate, true),
            "00:10:00;00"
        );
    }

    #[test]
    fn a_drop_frame_clock_reads_the_frame_number_it_was_given() {
        let rate = FrameRate::new(30000, 1001).unwrap();
        for frame in [0u64, 1, 1799, 1800, 1801, 17981, 17982, 18000, 107892] {
            let reading = timecode_at(frame, &rate, true);
            assert_eq!(
                frame_at(&reading, &rate, true).unwrap(),
                frame,
                "frame {frame}"
            );
        }
        let rate60 = FrameRate::new(60000, 1001).unwrap();
        for frame in [0u64, 1, 3599, 3600, 3601, 35963, 35964] {
            let reading = timecode_at(frame, &rate60, true);
            assert_eq!(
                frame_at(&reading, &rate60, true).unwrap(),
                frame,
                "60df frame {frame}"
            );
        }
    }

    #[test]
    fn invalid_and_skipped_drop_frame_readings_are_refused() {
        let rate30 = FrameRate::new(30000, 1001).unwrap();
        // Skipped labels at non-tenth minutes (:00 and :01 at 29.97 DF).
        for skipped in [
            "00:01:00:00",
            "00:01:00;00",
            "00:01:00:01",
            "00:01:00;01",
            "00:09:00;00",
        ] {
            let tc = Timecode::parse(skipped).unwrap();
            let err = frame_at(&tc, &rate30, true).unwrap_err();
            assert!(
                err.contains("skipped drop-frame"),
                "{skipped} must be refused as skipped drop-frame: {err}"
            );
        }
        // Tenth minutes do NOT skip :00 or :01.
        for valid in ["00:00:00;00", "00:10:00;00", "00:10:00;01", "00:01:00;02"] {
            let tc = Timecode::parse(valid).unwrap();
            let f = frame_at(&tc, &rate30, true).unwrap();
            assert_eq!(timecode_at(f, &rate30, true), tc);
        }
        // 59.94 DF skips 00..03 at non-tenth minutes.
        let rate60 = FrameRate::new(60000, 1001).unwrap();
        for skipped in ["00:01:00;00", "00:01:00;03"] {
            let tc = Timecode::parse(skipped).unwrap();
            assert!(frame_at(&tc, &rate60, true).is_err());
        }
        assert!(frame_at(&Timecode::parse("00:01:00;04").unwrap(), &rate60, true).is_ok());

        // Frame numbers >= nominal rate are always refused.
        let rate25 = FrameRate::new(25, 1).unwrap();
        assert!(frame_at(&Timecode::parse("00:00:00:25").unwrap(), &rate25, false).is_err());
        assert!(frame_at(&Timecode::parse("00:00:00:30").unwrap(), &rate30, true).is_err());
    }

    #[test]
    fn a_clock_reads_a_reading_back() {
        let rate = FrameRate::new(30, 1).unwrap();
        let reading = Timecode::parse("01:02:03:04").unwrap();
        assert_eq!(reading.format(), "01:02:03:04");
        assert_eq!(
            timecode_at(frame_at(&reading, &rate, false).unwrap(), &rate, false),
            reading
        );
    }

    #[test]
    fn a_reading_that_is_not_well_formed_is_refused() {
        assert!(Timecode::parse("01:02:03").is_err());
        assert!(Timecode::parse("aa:bb:cc:dd").is_err());
        assert!(Timecode::parse("24:00:00:00").is_err());
        assert!(Timecode::parse("00:60:00:00").is_err());
        assert!(Timecode::parse("00;01:00:00").is_err());
    }

    #[test]
    fn the_burn_in_is_off_until_a_job_asks_for_it() {
        let request = json!({
            "action": "slate",
            "output": "/tmp/slate.png",
            "width": 320,
            "height": 180,
        });
        let error = validate_request(&request).unwrap_err();
        assert!(error.contains("off by default"), "{error}");
        let asked = json!({
            "action": "slate",
            "output": "/tmp/slate.png",
            "width": 320,
            "height": 180,
            "burn_in": true,
        });
        assert_eq!(validate_request(&asked).unwrap(), "slate");
    }

    #[test]
    fn a_request_that_carries_a_field_the_action_does_not_read_is_refused() {
        let request = json!({
            "action": "guides",
            "output": "/tmp/guides.png",
            "burn_in": true,
            "slate_frames": 3,
        });
        let error = validate_request(&request).unwrap_err();
        assert!(error.contains("slate_frames"), "{error}");
    }

    #[test]
    fn unreduced_drop_frame_and_high_timescale_rates_are_supported() {
        let rate90k = FrameRate::new(90_000, 3_003).unwrap();
        assert!(
            rate90k.is_drop_frame(),
            "90000/3003 must recognize 29.97 drop-frame"
        );
        assert_eq!(rate90k.reduced(), FrameRate::new(30_000, 1_001).unwrap());
        assert_eq!(
            timecode_at(1800, &rate90k, true).format_for(&rate90k, true),
            "00:01:00;02"
        );

        let rate60_unreduced = FrameRate::new(120_000, 2_002).unwrap();
        assert!(
            rate60_unreduced.is_drop_frame(),
            "120000/2002 must recognize 59.94 drop-frame"
        );
        assert_eq!(
            rate60_unreduced.reduced(),
            FrameRate::new(60_000, 1_001).unwrap()
        );

        // High timescale above 1,000,000 must not hit an artificial ceiling.
        let rate10m = FrameRate::new(10_000_000, 400_000).unwrap();
        assert_eq!(rate10m.reduced(), FrameRate::new(25, 1).unwrap());
    }

    #[test]
    fn saved_defaults_refuse_burn_in_and_request_only_paths() {
        for forbidden in ["burn_in", "action", "source", "output", "report"] {
            let mut obj = Map::new();
            if forbidden == "burn_in" {
                obj.insert(forbidden.into(), json!(true));
            } else {
                obj.insert(forbidden.into(), json!("/tmp/x.ppm"));
            }
            let err = validate_defaults(&Value::Object(obj)).unwrap_err();
            assert!(
                err.contains(forbidden),
                "saved defaults must refuse {forbidden}: {err}"
            );
        }
        // Valid overlay defaults pass, including large uncapped worker counts.
        assert!(validate_defaults(&json!({
            "timecode_position": "top_right",
            "workers": 2048,
            "frame_rate_num": 10_000_000,
            "frame_rate_den": 400_000
        }))
        .is_ok());
    }

    #[test]
    fn per_frame_metadata_and_writer_durations_are_accounted_and_released() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let count = 1024usize;
        let scope_dur = "timecode_slate:test_durations";
        let scope_ord = "timecode_slate:test_order";

        let find_scope = |prefix: &str| -> Vec<(String, u64)> {
            let ledger = crate::memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            ledger
                .resident_modules()
                .into_iter()
                .filter(|m| m.name.starts_with(prefix))
                .map(|m| (m.name, m.system_bytes))
                .collect()
        };

        // 1. AccountedVec tracks actual live capacity for durations and order and releases on drop.
        {
            let mut durs: render::AccountedVec<u32> =
                render::AccountedVec::try_with_exact_capacity(
                    count,
                    scope_dur,
                    "test durations",
                    false,
                )
                .unwrap();
            let mut ord: render::AccountedVec<(i128, usize)> =
                render::AccountedVec::try_with_exact_capacity(
                    count,
                    scope_ord,
                    "test order",
                    false,
                )
                .unwrap();
            for i in 0..count {
                durs.push(100 + (i as u32 % 3) * 50).unwrap();
                ord.push((i128::from(i as u64 * 100), i)).unwrap();
            }
            let expected_dur_bytes = (durs.capacity() * std::mem::size_of::<u32>()) as u64;
            let expected_ord_bytes = (ord.capacity() * std::mem::size_of::<(i128, usize)>()) as u64;
            let dur_entries = find_scope(scope_dur);
            let ord_entries = find_scope(scope_ord);
            assert_eq!(dur_entries.len(), 1);
            assert_eq!(dur_entries[0].1, expected_dur_bytes);
            assert_eq!(ord_entries.len(), 1);
            assert_eq!(ord_entries[0].1, expected_ord_bytes);

            drop(ord);
            assert!(
                find_scope(scope_ord).is_empty(),
                "order reservation must be released immediately when order drops"
            );
            assert_eq!(find_scope(scope_dur).len(), 1);
        }
        assert!(
            find_scope(scope_dur).is_empty(),
            "durations reservation must be released when durations drops"
        );

        // 2. Mp4Writer accounts for ALL writer per-sample vectors (video sizes,
        //    keyframes, composition_offsets, durations, audio sizes, audio durations)
        //    and releases every reservation on finish/drop; read_tracks_budgeted
        //    accounts for all parsed per-sample metadata; inspect_tracks_streaming
        //    uses O(1) memory with zero per-sample ledger entries.
        let tmp = std::env::temp_dir().join(format!(
            "disc-library-writer-dur-acct-{}.mp4",
            std::process::id()
        ));
        {
            let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
                &tmp,
                64,
                64,
                25,
                &crate::media_pipeline::MediaTags::default(),
                &[],
            )
            .unwrap();
            writer.set_picture_rate(1000, 40).unwrap();
            let a_idx = writer.add_audio(crate::media_pipeline::mp4::AudioTrackSpec::aac(
                "Main",
                *b"eng",
                48_000,
                2,
                [0x11, 0x90],
            ));
            let dummy = [0u8, 0, 0, 1, 0x65];
            for _ in 0..count {
                writer.write_video_sample(&dummy, true).unwrap();
            }
            for _ in 0..count {
                writer
                    .write_audio_sample_with_duration(a_idx, &[0x21, 0x00, 0x49, 0x90], 1024)
                    .unwrap();
            }
            let durs = vec![40u32; count];
            writer.set_video_durations(&durs).unwrap();
            for prefix in [
                "mp4_writer:video_sizes:",
                "mp4_writer:video_keyframes:",
                "mp4_writer:video_composition_offsets:",
                "mp4_writer:video_durations:",
                "mp4_writer:audio_sizes:",
                "mp4_writer:audio_durations:",
            ] {
                let entries = find_scope(prefix);
                assert!(
                    entries
                        .iter()
                        .any(|(_, bytes)| *bytes >= (count * std::mem::size_of::<u32>()) as u64),
                    "Mp4Writer must account for {prefix}: {entries:?}"
                );
            }
            writer.finish().unwrap();
        }
        assert!(
            find_scope("mp4_writer:").is_empty(),
            "All Mp4Writer sample-table and moov reservations must release after finish: {:?}",
            find_scope("mp4_writer:")
        );

        // Source parsing with read_tracks_budgeted accounts for all live per-sample tables
        // and releases them on drop.
        {
            let budgeted = crate::media_pipeline::mp4::read_tracks_budgeted(&tmp, false).unwrap();
            assert_eq!(budgeted.len(), 2);
            assert!(
                budgeted.reserved_bytes() >= (count * (4 + 4 + 8 + 4) + count * (4 + 4 + 8)) as u64,
                "read_tracks_budgeted must account for all video+audio per-sample metadata, got {}",
                budgeted.reserved_bytes()
            );
            assert!(
                find_scope("mp4_reader:moov:").is_empty(),
                "raw moov buffer lease must release once track parsing finishes"
            );
            assert!(
                !find_scope("mp4_reader:sample_sizes:").is_empty()
                    && !find_scope("mp4_reader:sample_offsets:").is_empty()
                    && !find_scope("mp4_reader:sample_durations:").is_empty(),
                "parsed per-sample leases must stay live while BudgetedMp4Tracks lives"
            );
        }
        assert!(
            find_scope("mp4_reader:").is_empty(),
            "All mp4_reader reservations must release when BudgetedMp4Tracks drops: {:?}",
            find_scope("mp4_reader:")
        );

        // Streaming inspection verifies video + audio track summaries in O(1) memory
        // without creating any mp4_reader ledger reservations.
        let summaries = crate::media_pipeline::mp4::inspect_tracks_streaming(&tmp).unwrap();
        assert_eq!(summaries.len(), 2);
        let sv = summaries.iter().find(|t| t.is_video()).unwrap();
        let sa = summaries.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(sv.sample_count, count as u64);
        assert_eq!(sv.duration_ticks, (count as u64) * 40);
        assert!(!sv.has_zero_sample_size);
        assert_eq!(sa.sample_count, count as u64);
        assert!(!sa.has_zero_sample_size);
        assert!(
            find_scope("mp4_reader:").is_empty(),
            "inspect_tracks_streaming must not allocate per-sample budgeted tables"
        );

        // YOLO mode keeps read_tracks_budgeted uncapped with zero software ledger reservation.
        let yolo_tracks = crate::media_pipeline::mp4::read_tracks_budgeted(&tmp, true).unwrap();
        assert_eq!(yolo_tracks.reserved_bytes(), 0);
        drop(yolo_tracks);
        let _ = std::fs::remove_file(&tmp);

        // 3. YOLO mode leaves software budget caps uncapped while fallible allocation stays active.
        let yolo_vec: render::AccountedVec<u32> = render::AccountedVec::try_with_exact_capacity(
            count,
            "timecode_slate:test_yolo",
            "yolo durations",
            true,
        )
        .unwrap();
        assert!(
            find_scope("timecode_slate:test_yolo").is_empty(),
            "YOLO allocation must not impose a software budget reservation"
        );
        drop(yolo_vec);
    }

    #[test]
    fn video_encoding_controls_validate_across_requests_and_defaults() {
        // Valid burn request with low bitrate (below old 800 kbps floor), custom CRF, and GOP.
        let req = json!({
            "action": "burn",
            "burn_in": true,
            "source": "/tmp/in.mp4",
            "output": "/tmp/out.mp4",
            "codec": "h264",
            "bitrate_kbps": 120,
            "rate_control": "crf",
            "quality": 24,
            "gop": 12,
        });
        assert_eq!(validate_request(&req).unwrap(), "burn");
        let s = Settings::read(&req).unwrap();
        assert_eq!(s.codec, VideoCodecChoice::H264);
        assert_eq!(s.bitrate_kbps, 120);
        assert_eq!(s.rate_control, VideoRateControl::Crf);
        assert_eq!(s.quality, Some(24));
        assert_eq!(s.gop, 12);

        // Full 0..=51 quality range is accepted; out-of-range quality and invalid enums are refused.
        for q in [0, 18, 51] {
            let mut r = req.clone();
            r["quality"] = json!(q);
            assert_eq!(validate_request(&r).unwrap(), "burn");
        }
        for bad_q in [-1, 52] {
            let mut r = req.clone();
            r["quality"] = json!(bad_q);
            assert!(validate_request(&r).is_err(), "quality {bad_q} must fail");
        }
        for (field, bad_val) in [
            ("codec", json!("vp9")),
            ("rate_control", json!("bogus")),
            ("bitrate_kbps", json!(-1)),
            ("gop", json!(-5)),
        ] {
            let mut r = req.clone();
            r[field] = bad_val;
            assert!(validate_request(&r).is_err(), "{field} invalid must fail");
        }

        // Still-only actions (`slate` and `guides`) reject video encoding fields.
        for action in ["slate", "guides"] {
            for field in ["codec", "bitrate_kbps", "rate_control", "quality", "gop"] {
                let mut r = json!({
                    "action": action,
                    "burn_in": true,
                    "output": "/tmp/out.png",
                });
                r[field] = match field {
                    "codec" => json!("h264"),
                    "rate_control" => json!("crf"),
                    _ => json!(12),
                };
                let err = validate_request(&r).unwrap_err();
                assert!(
                    err.contains(field),
                    "{action} must refuse video encoding field {field}: {err}"
                );
            }
        }

        // Saved defaults accept all five video encoding controls without artificial caps or floors.
        assert!(validate_defaults(&json!({
            "codec": "prores",
            "bitrate_kbps": 50,
            "rate_control": "cqp",
            "quality": 28,
            "gop": 300,
        }))
        .is_ok());
    }
}
