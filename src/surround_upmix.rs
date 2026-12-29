//!
//! Surround upmixing: a mono or stereo programme becomes a surround
//! delivery.
//!
//! Everything here is plain safe Rust over the soundtrack types the
//! product already carries: there is no external program, no unsafe code,
//! and the same programme always produces the same output on every core
//! count.
//!
//! The module holds one matrix upmixer and the room around it.
//!
//! - the matrix splits the source into a mid and a side, routes the
//!   correlated mid to the centre as dialogue, and steers the side content
//!   into the surround pair;
//! - the decorrelator delays the surround pair against the front by a
//!   slowly modulated amount, so the two surround channels and the front
//!   carry different phase and the ambience does not collapse into one
//!   phantom image;
//! - the height channels carry the high band of the programme, spread
//!   across the top of the room;
//! - the low frequency channel carries the low band of the programme, or a
//!   generated sub octave under it, and bass management takes that band
//!   out of the other channels so the sub is heard once;
//! - the peak limiter keeps the sum of every channel inside the ceiling
//!   the delivery format carries, and it looks ahead, so it never shifts
//!   the programme against itself.
//!
//! The binaural renderer folds the same layout into two headphone channels
//! with an interaural delay, a head shadow and a pinna notch per speaker,
//! which is how a surround mix is heard on a pair of cans.
//!
//! The operation at the foot of the module carries its requests and its
//! reports as JSON, so the command line, the RPC surface and the settings
//! panel all speak the same document.

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::memory_budget::{BudgetConfig, BudgetPolicy, DispatchLease, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub type R<T> = Result<T, String>;

const PI: f64 = std::f64::consts::PI;

/// Fixed frame block size for deterministic parallel correlation and reductions.
const CORR_BLOCK_FRAMES: usize = 512;

/// Fixed chunk size for bounded-memory parallel binaural rendering.
const BINAURAL_CHUNK_FRAMES: usize = 4_096;

/// WAVEFORMATEXTENSIBLE speaker position mask bits.
pub const SPEAKER_FRONT_LEFT: u32 = 0x0000_0001;
pub const SPEAKER_FRONT_RIGHT: u32 = 0x0000_0002;
pub const SPEAKER_FRONT_CENTER: u32 = 0x0000_0004;
pub const SPEAKER_LOW_FREQUENCY: u32 = 0x0000_0008;
pub const SPEAKER_BACK_LEFT: u32 = 0x0000_0010;
pub const SPEAKER_BACK_RIGHT: u32 = 0x0000_0020;
pub const SPEAKER_BACK_CENTER: u32 = 0x0000_0100;
pub const SPEAKER_SIDE_LEFT: u32 = 0x0000_0200;
pub const SPEAKER_SIDE_RIGHT: u32 = 0x0000_0400;
pub const SPEAKER_TOP_FRONT_LEFT: u32 = 0x0000_1000;
pub const SPEAKER_TOP_FRONT_RIGHT: u32 = 0x0000_4000;
pub const SPEAKER_TOP_BACK_LEFT: u32 = 0x0000_8000;
pub const SPEAKER_TOP_BACK_RIGHT: u32 = 0x0002_0000;
pub const SPEAKER_TOP_SIDE_LEFT: u32 = 0x0004_0000;
pub const SPEAKER_TOP_SIDE_RIGHT: u32 = 0x0008_0000;

/// The side gain of the surround matrix.
///
/// The matrix steers the side signal into the surround pair at the factor
/// a phase-locked decoder spreads stereo across the back field, so the
/// coefficient is the square root of one half.
const SIDE_GAIN: f64 = 0.707_106_781_186_547_6;

/// The share of the mid signal the surround pair carries by default.
///
/// The surround bus is not only the steered side: it also carries a part
/// of the mid, which is the ambience a listener hears around the
/// programme rather than in front of it. The share is a parameter, so a
/// programme that wants a dry back field can have one.
const AMBIENCE_SHARE: f64 = 0.5;

/// The delay of the back channels behind the surround channels, in
/// milliseconds. The back of a room is further away than its sides.
const BACK_DELAY_MS: f64 = 8.0;

/// The share of the surround signal the back channels carry.
const BACK_SHARE: f64 = 0.6;

/// The delay of the height channels behind the front, in milliseconds.
const HEIGHT_DELAY_MS: f64 = 5.0;

/// The corner of the high pass the height channels carry, in hertz. The
/// heights take the air of the programme, not its dialogue.
const HEIGHT_CORNER_HZ: f64 = 2_000.0;

/// The depth of the surround delay modulation, in milliseconds. The delay
/// wanders so the surround field is never a fixed copy of the front.
const MODULATION_DEPTH_MS: f64 = 3.0;

/// The rate of the surround delay modulation, in hertz.
const MODULATION_HZ: f64 = 0.7;

/// The delay between the two surround channels, in milliseconds. The two
/// sides of the room are not the same distance from the listener.
const SURROUND_SIDE_OFFSET_MS: f64 = 1.3;

/// The share of the height bus each height group carries.
const HEIGHT_FRONT_SHARE: f64 = 1.0;
const HEIGHT_MIDDLE_SHARE: f64 = 0.6;
const HEIGHT_REAR_SHARE: f64 = 0.4;

/// The window the centre gate reads the correlation over, in milliseconds.
const CORRELATION_WINDOW_MS: f64 = 50.0;

/// The time constant the centre gate smooths the correlation over, in
/// milliseconds.
const CORRELATION_SMOOTH_MS: f64 = 30.0;

/// The look ahead of the peak limiter, in milliseconds.
const LIMITER_LOOKAHEAD_MS: f64 = 5.0;

/// The release of the peak limiter, in milliseconds.
const LIMITER_RELEASE_MS: f64 = 60.0;

/// The lowest fundamental the sub generator looks for, in hertz.
const SUB_FUNDAMENTAL_MIN_HZ: f64 = 40.0;

/// The highest fundamental the sub generator looks for, in hertz.
const SUB_FUNDAMENTAL_MAX_HZ: f64 = 160.0;

/// The window the sub generator reads the fundamental over, in samples.
const SUB_WINDOW: usize = 2_048;

/// The factor the low band is decimated by before the fundamental search.
const SUB_DECIMATION: usize = 4;

/// The window the sub generator reads the envelope over, in milliseconds.
const SUB_ENVELOPE_MS: f64 = 50.0;

/// The default depth of the binaural pinna notch filter.
const BINAURAL_NOTCH_DEPTH: f64 = 0.35;

// ---------------------------------------------------------------------------
// The fields the operation reads
// ---------------------------------------------------------------------------

/// Every field a request may carry.
pub const FIELDS: &[&str] = &[
    "source",
    "sources",
    "output",
    "output_directory",
    "report",
    "name_template",
    "format",
    "bitrate_kbps",
    "track",
    "layout",
    "mode",
    "center_extract",
    "center_gain_db",
    "correlation_window_ms",
    "correlation_smooth_ms",
    "surround_level",
    "surround_width",
    "surround_delay_ms",
    "surround_side_gain",
    "surround_crossfeed",
    "ambience",
    "modulation_depth_ms",
    "modulation_hz",
    "surround_side_offset_ms",
    "back_delay_ms",
    "back_share",
    "height_delay_ms",
    "height_corner_hz",
    "height_front_share",
    "height_middle_share",
    "height_rear_share",
    "lfe_source",
    "crossover_hz",
    "lfe_gain_db",
    "sub_amount",
    "sub_fundamental_min_hz",
    "sub_fundamental_max_hz",
    "sub_envelope_ms",
    "bass_management",
    "bass_rolloff_hz",
    "front_left_gain_db",
    "front_right_gain_db",
    "front_center_gain_db",
    "surround_left_gain_db",
    "surround_right_gain_db",
    "back_gain_db",
    "height_gain_db",
    "binaural",
    "binaural_distance",
    "binaural_notch_depth",
    "peak_ceiling_db",
    "limiter",
    "limiter_lookahead_ms",
    "limiter_release_ms",
    "overwrite",
    "strip_metadata",
    "workers",
    "resource_mode",
];

/// The fields the settings panel stores for the operation.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "layout",
    "mode",
    "center_extract",
    "center_gain_db",
    "correlation_window_ms",
    "correlation_smooth_ms",
    "surround_level",
    "surround_width",
    "surround_delay_ms",
    "surround_side_gain",
    "surround_crossfeed",
    "ambience",
    "modulation_depth_ms",
    "modulation_hz",
    "surround_side_offset_ms",
    "back_delay_ms",
    "back_share",
    "height_delay_ms",
    "height_corner_hz",
    "height_front_share",
    "height_middle_share",
    "height_rear_share",
    "lfe_source",
    "crossover_hz",
    "lfe_gain_db",
    "sub_amount",
    "sub_fundamental_min_hz",
    "sub_fundamental_max_hz",
    "sub_envelope_ms",
    "bass_management",
    "bass_rolloff_hz",
    "front_left_gain_db",
    "front_right_gain_db",
    "front_center_gain_db",
    "surround_left_gain_db",
    "surround_right_gain_db",
    "back_gain_db",
    "height_gain_db",
    "binaural",
    "binaural_distance",
    "binaural_notch_depth",
    "peak_ceiling_db",
    "limiter",
    "limiter_lookahead_ms",
    "limiter_release_ms",
    "format",
    "bitrate_kbps",
    "overwrite",
    "strip_metadata",
    "workers",
    "resource_mode",
    "name_template",
];

// ---------------------------------------------------------------------------
// The layout
// ---------------------------------------------------------------------------

/// One speaker in a surround layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speaker {
    FrontLeft,
    FrontRight,
    FrontCenter,
    LowFrequency,
    SurroundLeft,
    SurroundRight,
    BackLeft,
    BackRight,
    BackCenter,
    HeightFrontLeft,
    HeightFrontRight,
    HeightMiddleLeft,
    HeightMiddleRight,
    HeightRearLeft,
    HeightRearRight,
}

impl Speaker {
    /// The short name the report and the channel map carry.
    pub fn name(self) -> &'static str {
        match self {
            Speaker::FrontLeft => "FL",
            Speaker::FrontRight => "FR",
            Speaker::FrontCenter => "FC",
            Speaker::LowFrequency => "LFE",
            Speaker::SurroundLeft => "SL",
            Speaker::SurroundRight => "SR",
            Speaker::BackLeft => "BL",
            Speaker::BackRight => "BR",
            Speaker::BackCenter => "BC",
            Speaker::HeightFrontLeft => "HFL",
            Speaker::HeightFrontRight => "HFR",
            Speaker::HeightMiddleLeft => "HML",
            Speaker::HeightMiddleRight => "HMR",
            Speaker::HeightRearLeft => "HRL",
            Speaker::HeightRearRight => "HRR",
        }
    }

    /// The azimuth of the speaker around the listener, in degrees. Zero
    /// is straight ahead and positive is to the right.
    pub fn azimuth_deg(self) -> f64 {
        match self {
            Speaker::FrontLeft => -35.0,
            Speaker::FrontRight => 35.0,
            Speaker::FrontCenter => 0.0,
            Speaker::LowFrequency => 0.0,
            Speaker::SurroundLeft => -110.0,
            Speaker::SurroundRight => 110.0,
            Speaker::BackLeft => -150.0,
            Speaker::BackRight => 150.0,
            Speaker::BackCenter => 180.0,
            Speaker::HeightFrontLeft => -45.0,
            Speaker::HeightFrontRight => 45.0,
            Speaker::HeightMiddleLeft => -70.0,
            Speaker::HeightMiddleRight => 70.0,
            Speaker::HeightRearLeft => -150.0,
            Speaker::HeightRearRight => 150.0,
        }
    }

    /// The elevation of the speaker above the listener, in degrees.
    pub fn elevation_deg(self) -> f64 {
        match self {
            Speaker::HeightFrontLeft | Speaker::HeightFrontRight => 45.0,
            Speaker::HeightMiddleLeft | Speaker::HeightMiddleRight => 90.0,
            Speaker::HeightRearLeft | Speaker::HeightRearRight => 60.0,
            _ => 0.0,
        }
    }

    /// The WAVEFORMATEXTENSIBLE speaker bit for this role.
    ///
    /// In four-height layouts (`5.1.4`, `7.1.4`), the upper rear pair maps to
    /// `SPEAKER_TOP_BACK_LEFT` / `SPEAKER_TOP_BACK_RIGHT`; in six-height
    /// layouts (`5.1.6`, `7.1.6`) that already carry explicit rear heights,
    /// the middle overhead pair uses `SPEAKER_TOP_SIDE_LEFT` /
    /// `SPEAKER_TOP_SIDE_RIGHT` so every speaker carries a distinct bit.
    pub fn wave_mask_bit(self, has_rear_height: bool) -> u32 {
        match self {
            Speaker::FrontLeft => SPEAKER_FRONT_LEFT,
            Speaker::FrontRight => SPEAKER_FRONT_RIGHT,
            Speaker::FrontCenter => SPEAKER_FRONT_CENTER,
            Speaker::LowFrequency => SPEAKER_LOW_FREQUENCY,
            Speaker::SurroundLeft => SPEAKER_SIDE_LEFT,
            Speaker::SurroundRight => SPEAKER_SIDE_RIGHT,
            Speaker::BackLeft => SPEAKER_BACK_LEFT,
            Speaker::BackRight => SPEAKER_BACK_RIGHT,
            Speaker::BackCenter => SPEAKER_BACK_CENTER,
            Speaker::HeightFrontLeft => SPEAKER_TOP_FRONT_LEFT,
            Speaker::HeightFrontRight => SPEAKER_TOP_FRONT_RIGHT,
            Speaker::HeightMiddleLeft => {
                if has_rear_height {
                    SPEAKER_TOP_SIDE_LEFT
                } else {
                    SPEAKER_TOP_BACK_LEFT
                }
            }
            Speaker::HeightMiddleRight => {
                if has_rear_height {
                    SPEAKER_TOP_SIDE_RIGHT
                } else {
                    SPEAKER_TOP_BACK_RIGHT
                }
            }
            Speaker::HeightRearLeft => SPEAKER_TOP_BACK_LEFT,
            Speaker::HeightRearRight => SPEAKER_TOP_BACK_RIGHT,
        }
    }
}

/// A target layout: how many full range channels, one low frequency
/// channel and how many height channels the delivery carries.
///
/// The layout is written `full.lfe.height`, so `5.1` is five full range
/// channels and one low frequency channel, `5.1.2` adds a pair of height
/// channels, and `7.1.4` is the full room.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub full: usize,
    pub lfe: bool,
    pub height: usize,
    pub speakers: Vec<Speaker>,
}

impl Layout {
    /// Read a layout name into its speakers.
    pub fn parse(text: &str) -> R<Layout> {
        let trimmed = text.trim();
        let mut parts = trimmed.split('.');
        let full_text = parts.next().unwrap_or_default().trim();
        let full: usize = full_text.parse().map_err(|_| {
            format!(
                "Unknown layout {text:?}. It reads full.lfe.height, so 5.1, 7.1 and 5.1.2."
            )
        })?;
        let lfe = match parts.next() {
            None => false,
            Some(part) => match part.trim() {
                "0" => false,
                "1" => true,
                other => {
                    return Err(format!(
                        "Unknown layout {text:?}. The low frequency count reads 0 or 1, not {other:?}."
                    ))
                }
            },
        };
        let height = match parts.next() {
            None => 0,
            Some(part) => {
                let count: usize = part.trim().parse().map_err(|_| {
                    format!(
                        "Unknown layout {text:?}. The height count reads 0, 2, 4 or 6."
                    )
                })?;
                count
            }
        };
        if parts.next().is_some() {
            return Err(format!(
                "Unknown layout {text:?}. It reads full.lfe.height, so 5.1, 7.1 and 5.1.2."
            ));
        }
        Ok(Layout {
            full,
            lfe,
            height,
            speakers: {
                // The low frequency channel follows the front speakers, the
                // order the product's own channel map uses.
                let mut speakers = full_speakers(full)?;
                if lfe {
                    let front_end = speakers
                        .iter()
                        .position(|speaker| speaker.group() != Group::Front)
                        .unwrap_or(speakers.len());
                    speakers.insert(front_end, Speaker::LowFrequency);
                }
                speakers.extend(height_speakers(height)?);
                speakers
            },
        })
    }

    /// The name the report carries for the layout.
    pub fn name(&self) -> String {
        let mut name = self.full.to_string();
        name.push('.');
        name.push_str(if self.lfe { "1" } else { "0" });
        if self.height > 0 {
            name.push('.');
            name.push_str(&self.height.to_string());
        }
        name
    }

    /// How many channels the layout carries.
    pub fn channels(&self) -> usize {
        self.speakers.len()
    }

    /// The WAVEFORMATEXTENSIBLE channel mask matching every speaker in this layout.
    pub fn channel_mask(&self) -> u32 {
        let has_rear_height = self
            .speakers
            .iter()
            .any(|s| matches!(s, Speaker::HeightRearLeft | Speaker::HeightRearRight));
        self.speakers.iter().fold(0u32, |mask, speaker| {
            mask | speaker.wave_mask_bit(has_rear_height)
        })
    }

    /// The speakers of one group of the layout.
    pub fn group(&self, group: Group) -> Vec<Speaker> {
        self.speakers
            .iter()
            .copied()
            .filter(|speaker| speaker.group() == group)
            .collect()
    }
}

/// A group of speakers in a layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Front,
    Surround,
    Back,
    Height,
    LowFrequency,
}

impl Group {
    /// The name the report carries for the group.
    pub fn name(self) -> &'static str {
        match self {
            Group::Front => "front",
            Group::Surround => "surround",
            Group::Back => "back",
            Group::Height => "height",
            Group::LowFrequency => "low_frequency",
        }
    }
}

impl Speaker {
    /// The group the speaker belongs to.
    pub fn group(self) -> Group {
        match self {
            Speaker::FrontLeft | Speaker::FrontRight | Speaker::FrontCenter => Group::Front,
            Speaker::LowFrequency => Group::LowFrequency,
            Speaker::SurroundLeft | Speaker::SurroundRight => Group::Surround,
            Speaker::BackLeft | Speaker::BackRight | Speaker::BackCenter => Group::Back,
            Speaker::HeightFrontLeft
            | Speaker::HeightFrontRight
            | Speaker::HeightMiddleLeft
            | Speaker::HeightMiddleRight
            | Speaker::HeightRearLeft
            | Speaker::HeightRearRight => Group::Height,
        }
    }
}

/// The full range channels of a layout.
fn full_speakers(full: usize) -> R<Vec<Speaker>> {
    Ok(match full {
        2 => vec![Speaker::FrontLeft, Speaker::FrontRight],
        3 => vec![Speaker::FrontLeft, Speaker::FrontRight, Speaker::FrontCenter],
        4 => vec![
            Speaker::FrontLeft,
            Speaker::FrontRight,
            Speaker::SurroundLeft,
            Speaker::SurroundRight,
        ],
        5 => vec![
            Speaker::FrontLeft,
            Speaker::FrontRight,
            Speaker::FrontCenter,
            Speaker::SurroundLeft,
            Speaker::SurroundRight,
        ],
        6 => vec![
            Speaker::FrontLeft,
            Speaker::FrontRight,
            Speaker::FrontCenter,
            Speaker::SurroundLeft,
            Speaker::SurroundRight,
            Speaker::BackCenter,
        ],
        7 => vec![
            Speaker::FrontLeft,
            Speaker::FrontRight,
            Speaker::FrontCenter,
            Speaker::SurroundLeft,
            Speaker::SurroundRight,
            Speaker::BackLeft,
            Speaker::BackRight,
        ],
        _ => {
            return Err(format!(
                "Unknown layout. The full range count reads 2, 3, 4, 5, 6 or 7, not {full}."
            ))
        }
    })
}

/// The height channels of a layout.
fn height_speakers(height: usize) -> R<Vec<Speaker>> {
    Ok(match height {
        0 => Vec::new(),
        2 => vec![Speaker::HeightFrontLeft, Speaker::HeightFrontRight],
        4 => vec![
            Speaker::HeightFrontLeft,
            Speaker::HeightFrontRight,
            Speaker::HeightMiddleLeft,
            Speaker::HeightMiddleRight,
        ],
        6 => vec![
            Speaker::HeightFrontLeft,
            Speaker::HeightFrontRight,
            Speaker::HeightMiddleLeft,
            Speaker::HeightMiddleRight,
            Speaker::HeightRearLeft,
            Speaker::HeightRearRight,
        ],
        _ => {
            return Err(format!(
                "Unknown layout. The height count reads 0, 2, 4 or 6, not {height}."
            ))
        }
    })
}

// ---------------------------------------------------------------------------
// The modes
// ---------------------------------------------------------------------------

/// How the upmixer routes the programme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// The decorrelated phase-locked upmix: the centre is extracted from
    /// the correlated mid, the surround pair is steered and then delayed
    /// against the front, so the ambience is wide instead of a phantom
    /// copy.
    Dpl,
    /// The plain matrix upmix: the same routing without the decorrelation
    /// stage, so the surround pair stays in phase with the front.
    Matrix,
    /// No upmix at all: the source stays in the front channels and the
    /// rest of the layout stays silent.
    Passthrough,
}

impl Mode {
    /// Every mode the operation reads.
    pub const ALL: [Mode; 3] = [Mode::Dpl, Mode::Matrix, Mode::Passthrough];

    /// The name the report carries.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Dpl => "dpl",
            Mode::Matrix => "matrix",
            Mode::Passthrough => "passthrough",
        }
    }

    /// Read a mode name.
    pub fn parse(text: &str) -> Option<Mode> {
        match text.trim().to_ascii_lowercase().as_str() {
            "dpl" => Some(Mode::Dpl),
            "matrix" => Some(Mode::Matrix),
            "passthrough" => Some(Mode::Passthrough),
            _ => None,
        }
    }
}

/// Where the low frequency channel takes its content from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LfeSource {
    /// The low frequency channel stays silent.
    Off,
    /// The low frequency channel carries the low band of the programme.
    Extract,
    /// The low frequency channel carries the low band of the programme and
    /// a generated sub octave under it.
    Synthesize,
}

impl LfeSource {
    /// Every source the operation reads.
    pub const ALL: [LfeSource; 3] = [
        LfeSource::Off,
        LfeSource::Extract,
        LfeSource::Synthesize,
    ];

    /// The name the report carries.
    pub fn name(self) -> &'static str {
        match self {
            LfeSource::Off => "off",
            LfeSource::Extract => "extract",
            LfeSource::Synthesize => "synthesize",
        }
    }

    /// Read a source name.
    pub fn parse(text: &str) -> Option<LfeSource> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" => Some(LfeSource::Off),
            "extract" => Some(LfeSource::Extract),
            "synthesize" | "synthesise" => Some(LfeSource::Synthesize),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// The configuration and the report
// ---------------------------------------------------------------------------

/// The complete surround a request resolves to.
#[derive(Debug, Clone, PartialEq)]
pub struct UpmixConfig {
    pub layout: Layout,
    pub mode: Mode,
    pub center_extract: f64,
    pub center_gain_db: f64,
    pub correlation_window_ms: f64,
    pub correlation_smooth_ms: f64,
    pub surround_level: f64,
    pub surround_width: f64,
    pub surround_delay_ms: f64,
    pub surround_side_gain: f64,
    pub surround_crossfeed: f64,
    pub ambience: f64,
    pub modulation_depth_ms: f64,
    pub modulation_hz: f64,
    pub surround_side_offset_ms: f64,
    pub back_delay_ms: f64,
    pub back_share: f64,
    pub height_delay_ms: f64,
    pub height_corner_hz: f64,
    pub height_front_share: f64,
    pub height_middle_share: f64,
    pub height_rear_share: f64,
    pub lfe_source: LfeSource,
    pub crossover_hz: f64,
    pub lfe_gain_db: f64,
    pub sub_amount: f64,
    pub sub_fundamental_min_hz: f64,
    pub sub_fundamental_max_hz: f64,
    pub sub_envelope_ms: f64,
    pub bass_management: bool,
    pub bass_rolloff_hz: f64,
    pub front_left_gain_db: f64,
    pub front_right_gain_db: f64,
    pub front_center_gain_db: f64,
    pub surround_left_gain_db: f64,
    pub surround_right_gain_db: f64,
    pub back_gain_db: f64,
    pub height_gain_db: f64,
    pub binaural: bool,
    pub binaural_distance: f64,
    pub binaural_notch_depth: f64,
    pub peak_ceiling_db: f64,
    pub limiter: bool,
    pub limiter_lookahead_ms: f64,
    pub limiter_release_ms: f64,
}

impl Default for UpmixConfig {
    fn default() -> Self {
        Self {
            layout: Layout::parse("5.1").expect("the default layout parses"),
            mode: Mode::Dpl,
            center_extract: 0.5,
            center_gain_db: 0.0,
            correlation_window_ms: CORRELATION_WINDOW_MS,
            correlation_smooth_ms: CORRELATION_SMOOTH_MS,
            surround_level: 0.35,
            surround_width: 0.6,
            surround_delay_ms: 12.0,
            surround_side_gain: SIDE_GAIN,
            surround_crossfeed: 0.25,
            ambience: AMBIENCE_SHARE,
            modulation_depth_ms: MODULATION_DEPTH_MS,
            modulation_hz: MODULATION_HZ,
            surround_side_offset_ms: SURROUND_SIDE_OFFSET_MS,
            back_delay_ms: BACK_DELAY_MS,
            back_share: BACK_SHARE,
            height_delay_ms: HEIGHT_DELAY_MS,
            height_corner_hz: HEIGHT_CORNER_HZ,
            height_front_share: HEIGHT_FRONT_SHARE,
            height_middle_share: HEIGHT_MIDDLE_SHARE,
            height_rear_share: HEIGHT_REAR_SHARE,
            lfe_source: LfeSource::Extract,
            crossover_hz: 120.0,
            lfe_gain_db: -6.0,
            sub_amount: 0.35,
            sub_fundamental_min_hz: SUB_FUNDAMENTAL_MIN_HZ,
            sub_fundamental_max_hz: SUB_FUNDAMENTAL_MAX_HZ,
            sub_envelope_ms: SUB_ENVELOPE_MS,
            bass_management: true,
            bass_rolloff_hz: 200.0,
            front_left_gain_db: 0.0,
            front_right_gain_db: 0.0,
            front_center_gain_db: 0.0,
            surround_left_gain_db: 0.0,
            surround_right_gain_db: 0.0,
            back_gain_db: 0.0,
            height_gain_db: 0.0,
            binaural: false,
            binaural_distance: 1.0,
            binaural_notch_depth: BINAURAL_NOTCH_DEPTH,
            peak_ceiling_db: -1.0,
            limiter: true,
            limiter_lookahead_ms: LIMITER_LOOKAHEAD_MS,
            limiter_release_ms: LIMITER_RELEASE_MS,
        }
    }
}

impl UpmixConfig {
    /// The gain one speaker carries.
    pub fn speaker_gain_db(&self, speaker: Speaker) -> f64 {
        match speaker {
            Speaker::FrontLeft => self.front_left_gain_db,
            Speaker::FrontRight => self.front_right_gain_db,
            Speaker::FrontCenter => self.front_center_gain_db,
            Speaker::LowFrequency => self.lfe_gain_db,
            Speaker::SurroundLeft => self.surround_left_gain_db,
            Speaker::SurroundRight => self.surround_right_gain_db,
            Speaker::BackLeft | Speaker::BackRight | Speaker::BackCenter => self.back_gain_db,
            Speaker::HeightFrontLeft
            | Speaker::HeightFrontRight
            | Speaker::HeightMiddleLeft
            | Speaker::HeightMiddleRight
            | Speaker::HeightRearLeft
            | Speaker::HeightRearRight => self.height_gain_db,
        }
    }
}

/// What the engine did to one programme.
#[derive(Debug, Clone)]
pub struct UpmixReport {
    pub layout: String,
    pub channels: usize,
    pub channel_order: Vec<String>,
    pub channel_mask: u32,
    pub source_channels: usize,
    pub source_frames: usize,
    pub output_frames: usize,
    pub sample_rate: u32,
    pub mode: String,
    pub center_extract: f64,
    pub center_gain_db: f64,
    pub correlation_window_ms: f64,
    pub correlation_smooth_ms: f64,
    pub measured_correlation: f64,
    pub center_level_dbfs: f64,
    pub surround_level: f64,
    pub surround_width: f64,
    pub surround_delay_ms: f64,
    pub surround_side_gain: f64,
    pub surround_crossfeed: f64,
    pub ambience: f64,
    pub modulation_depth_ms: f64,
    pub modulation_hz: f64,
    pub surround_side_offset_ms: f64,
    pub back_delay_ms: f64,
    pub back_share: f64,
    pub height_delay_ms: f64,
    pub height_corner_hz: f64,
    pub height_front_share: f64,
    pub height_middle_share: f64,
    pub height_rear_share: f64,
    pub measured_surround_correlation: f64,
    pub lfe_source: String,
    pub crossover_hz: f64,
    pub lfe_gain_db: f64,
    pub lfe_level_dbfs: f64,
    pub sub_fundamental_min_hz: f64,
    pub sub_fundamental_max_hz: f64,
    pub sub_envelope_ms: f64,
    pub sub_fundamental_hz: Option<f64>,
    pub sub_level_dbfs: f64,
    pub bass_management: bool,
    pub bass_rolloff_hz: f64,
    pub channel_gains_db: Map<String, Value>,
    pub channel_groups: Map<String, Value>,
    pub binaural: bool,
    pub binaural_distance: f64,
    pub binaural_notch_depth: f64,
    pub binaural_channels: usize,
    pub peak_ceiling_db: f64,
    pub limiter: bool,
    pub limiter_lookahead_ms: f64,
    pub limiter_release_ms: f64,
    pub input_peak_dbfs: f64,
    pub output_peak_dbfs: f64,
    pub limiter_reduction_db: f64,
    pub resource_mode: String,
    pub workers: usize,
    pub processing_workers: usize,
    pub memory_budget_bytes: u64,
}

impl UpmixReport {
    /// The report as the JSON document the operation writes.
    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("layout".into(), json!(self.layout));
        map.insert("channels".into(), json!(self.channels));
        map.insert("channel_order".into(), json!(self.channel_order));
        map.insert("channel_mask".into(), json!(self.channel_mask));
        map.insert("source_channels".into(), json!(self.source_channels));
        map.insert("source_frames".into(), json!(self.source_frames));
        map.insert("output_frames".into(), json!(self.output_frames));
        map.insert("sample_rate".into(), json!(self.sample_rate));
        map.insert("mode".into(), json!(self.mode));
        map.insert("center_extract".into(), json!(self.center_extract));
        map.insert("center_gain_db".into(), json!(self.center_gain_db));
        map.insert(
            "correlation_window_ms".into(),
            json!(self.correlation_window_ms),
        );
        map.insert(
            "correlation_smooth_ms".into(),
            json!(self.correlation_smooth_ms),
        );
        map.insert(
            "measured_correlation".into(),
            json!(self.measured_correlation),
        );
        map.insert("center_level_dbfs".into(), json!(self.center_level_dbfs));
        map.insert("surround_level".into(), json!(self.surround_level));
        map.insert("surround_width".into(), json!(self.surround_width));
        map.insert("surround_delay_ms".into(), json!(self.surround_delay_ms));
        map.insert(
            "surround_side_gain".into(),
            json!(self.surround_side_gain),
        );
        map.insert(
            "surround_crossfeed".into(),
            json!(self.surround_crossfeed),
        );
        map.insert("ambience".into(), json!(self.ambience));
        map.insert(
            "modulation_depth_ms".into(),
            json!(self.modulation_depth_ms),
        );
        map.insert("modulation_hz".into(), json!(self.modulation_hz));
        map.insert(
            "surround_side_offset_ms".into(),
            json!(self.surround_side_offset_ms),
        );
        map.insert("back_delay_ms".into(), json!(self.back_delay_ms));
        map.insert("back_share".into(), json!(self.back_share));
        map.insert("height_delay_ms".into(), json!(self.height_delay_ms));
        map.insert("height_corner_hz".into(), json!(self.height_corner_hz));
        map.insert(
            "height_front_share".into(),
            json!(self.height_front_share),
        );
        map.insert(
            "height_middle_share".into(),
            json!(self.height_middle_share),
        );
        map.insert("height_rear_share".into(), json!(self.height_rear_share));
        map.insert(
            "measured_surround_correlation".into(),
            json!(self.measured_surround_correlation),
        );
        map.insert("lfe_source".into(), json!(self.lfe_source));
        map.insert("crossover_hz".into(), json!(self.crossover_hz));
        map.insert("lfe_gain_db".into(), json!(self.lfe_gain_db));
        map.insert("lfe_level_dbfs".into(), json!(self.lfe_level_dbfs));
        map.insert(
            "sub_fundamental_min_hz".into(),
            json!(self.sub_fundamental_min_hz),
        );
        map.insert(
            "sub_fundamental_max_hz".into(),
            json!(self.sub_fundamental_max_hz),
        );
        map.insert("sub_envelope_ms".into(), json!(self.sub_envelope_ms));
        map.insert(
            "sub_fundamental_hz".into(),
            json!(self.sub_fundamental_hz),
        );
        map.insert("sub_level_dbfs".into(), json!(self.sub_level_dbfs));
        map.insert("bass_management".into(), json!(self.bass_management));
        map.insert("bass_rolloff_hz".into(), json!(self.bass_rolloff_hz));
        map.insert(
            "channel_gains_db".into(),
            Value::Object(self.channel_gains_db.clone()),
        );
        map.insert(
            "channel_groups".into(),
            Value::Object(self.channel_groups.clone()),
        );
        map.insert("binaural".into(), json!(self.binaural));
        map.insert("binaural_distance".into(), json!(self.binaural_distance));
        map.insert(
            "binaural_notch_depth".into(),
            json!(self.binaural_notch_depth),
        );
        map.insert("binaural_channels".into(), json!(self.binaural_channels));
        map.insert("peak_ceiling_db".into(), json!(self.peak_ceiling_db));
        map.insert("limiter".into(), json!(self.limiter));
        map.insert(
            "limiter_lookahead_ms".into(),
            json!(self.limiter_lookahead_ms),
        );
        map.insert(
            "limiter_release_ms".into(),
            json!(self.limiter_release_ms),
        );
        map.insert("input_peak_dbfs".into(), json!(self.input_peak_dbfs));
        map.insert("output_peak_dbfs".into(), json!(self.output_peak_dbfs));
        map.insert(
            "limiter_reduction_db".into(),
            json!(self.limiter_reduction_db),
        );
        map.insert("resource_mode".into(), json!(self.resource_mode));
        map.insert("workers".into(), json!(self.workers));
        map.insert(
            "processing_workers".into(),
            json!(self.processing_workers),
        );
        map.insert(
            "memory_budget_bytes".into(),
            json!(self.memory_budget_bytes),
        );
        Value::Object(map)
    }
}

/// The full request, read and checked.
#[derive(Debug, Clone)]
struct Request {
    sources: Vec<PathBuf>,
    output: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    report: Option<PathBuf>,
    name_template: String,
    config: UpmixConfig,
    track: Option<usize>,
    format: Option<String>,
    resolved_format: Option<AudioFormat>,
    bitrate_kbps: u32,
    overwrite: bool,
    strip_metadata: bool,
    workers: usize,
    resource_mode: Option<ResourceMode>,
}

// ---------------------------------------------------------------------------
// The small filters
// ---------------------------------------------------------------------------

/// A one pole low pass, and the high pass built on it.
#[derive(Debug, Clone)]
struct OnePole {
    state: f64,
    coefficient: f64,
}

impl OnePole {
    fn lowpass(rate: u32, cutoff_hz: f64) -> Self {
        let cutoff = cutoff_hz.clamp(1.0, f64::from(rate) * 0.49);
        let coefficient = 1.0 - (-2.0 * PI * cutoff / f64::from(rate)).exp();
        Self {
            state: 0.0,
            coefficient,
        }
    }

    fn process(&mut self, input: f64) -> f64 {
        self.state += self.coefficient * (input - self.state);
        self.state
    }
}

/// A high pass of two one pole stages, so the low band falls away at
/// twelve decibels an octave rather than six. One stage on its own
/// leaves a quarter of the low band behind, and the sub is heard twice.
#[derive(Debug, Clone)]
struct HighPass {
    first: OnePole,
    second: OnePole,
}

impl HighPass {
    fn new(rate: u32, cutoff_hz: f64) -> Self {
        HighPass {
            first: OnePole::lowpass(rate, cutoff_hz),
            second: OnePole::lowpass(rate, cutoff_hz),
        }
    }

    fn process(&mut self, input: f64) -> f64 {
        let first = input - self.first.process(input);
        first - self.second.process(first)
    }
}

/// A delay line that reads at a fractional position.
#[derive(Debug, Clone)]
struct FractionalDelay {
    buffer: Vec<f64>,
    index: usize,
}

impl FractionalDelay {
    fn new(length: usize) -> Self {
        Self {
            buffer: vec![0.0; length.max(4)],
            index: 0,
        }
    }

    fn read(&self, index: isize) -> f64 {
        let length = self.buffer.len() as isize;
        let mut position = index % length;
        if position < 0 {
            position += length;
        }
        self.buffer[position as usize]
    }

    /// Write one sample and read the signal back `delay` samples late.
    fn process(&mut self, input: f64, delay: f64) -> f64 {
        self.buffer[self.index] = input;
        let whole = delay.floor();
        let fraction = delay - whole;
        let base = self.index as isize - whole as isize;
        let first = self.read(base);
        let second = self.read(base + 1);
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        first + (second - first) * fraction
    }
}

/// Compute the running correlation gate across fixed blocks so single-source
/// execution parallelizes across `workers` threads while remaining bit-exact
/// across all worker counts.
fn compute_correlation_gate(
    left: &[f64],
    right: &[f64],
    rate: u32,
    window_ms: f64,
    smooth_ms: f64,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<Vec<f64>> {
    let frames = left.len().min(right.len());
    let mut gate = try_vec_zeroed(frames, 0.0f64, "correlation gate buffer")?;
    if frames == 0 {
        return Ok(gate);
    }
    let window = (((window_ms.max(0.0) / 1000.0) * f64::from(rate)).round() as usize).max(8);
    let num_blocks = frames.div_ceil(CORR_BLOCK_FRAMES);
    let block_workers = workers.max(1).min(num_blocks);

    let compute_block = |block_idx: usize, dst: &mut [f64]| {
        let start = block_idx * CORR_BLOCK_FRAMES;
        let len = dst.len();
        if len == 0 {
            return;
        }
        let win_start = (start + 1).saturating_sub(window);
        let mut sum_lr = 0.0f64;
        let mut sum_ll = 0.0f64;
        let mut sum_rr = 0.0f64;
        for k in win_start..=start {
            let a = left[k];
            let b = right[k];
            sum_lr += a * b;
            sum_ll += a * a;
            sum_rr += b * b;
        }
        dst[0] = if sum_ll > 1e-12 && sum_rr > 1e-12 {
            (sum_lr / (sum_ll.sqrt() * sum_rr.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        for offset in 1..len {
            let i = start + offset;
            let a = left[i];
            let b = right[i];
            sum_lr += a * b;
            sum_ll += a * a;
            sum_rr += b * b;
            if i >= window {
                let old_a = left[i - window];
                let old_b = right[i - window];
                sum_lr -= old_a * old_b;
                sum_ll = (sum_ll - old_a * old_a).max(0.0);
                sum_rr = (sum_rr - old_b * old_b).max(0.0);
            }
            dst[offset] = if sum_ll > 1e-12 && sum_rr > 1e-12 {
                (sum_lr / (sum_ll.sqrt() * sum_rr.sqrt())).clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
    };

    if block_workers > 1 {
        let blocks_per_worker = num_blocks.div_ceil(block_workers);
        let chunk_frames = blocks_per_worker * CORR_BLOCK_FRAMES;
        std::thread::scope(|scope| {
            let handles: Vec<_> = gate
                .chunks_mut(chunk_frames)
                .enumerate()
                .map(|(worker_idx, slice)| {
                    let first_block = worker_idx * blocks_per_worker;
                    scope.spawn(move || {
                        trace.record();
                        for (rel_block, block_slice) in
                            slice.chunks_mut(CORR_BLOCK_FRAMES).enumerate()
                        {
                            compute_block(first_block + rel_block, block_slice);
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for (block_idx, block_slice) in gate.chunks_mut(CORR_BLOCK_FRAMES).enumerate() {
            compute_block(block_idx, block_slice);
        }
    }

    let smooth_samples = ((smooth_ms.max(1e-3) / 1000.0) * f64::from(rate)).max(1e-6);
    let smoothing = (-1.0 / smooth_samples).exp();
    let mut smoothed = gate[0];
    gate[0] = smoothed.max(0.0);
    for slot in gate.iter_mut().skip(1) {
        let raw = *slot;
        smoothed = raw + smoothing * (smoothed - raw);
        *slot = smoothed.max(0.0);
    }
    Ok(gate)
}

// ---------------------------------------------------------------------------
// The limiter
// ---------------------------------------------------------------------------

/// The gain the limiter applies to every frame of a programme.
///
/// The limiter looks ahead: the peak of the next few frames is known
/// before it arrives, so the gain falls across the window that leads to
/// the peak instead of stepping down on it. The gain then recovers slowly,
/// which keeps the programme from pumping. Because the gain is never
/// larger than the gain the ceiling needs, the output cannot pass the
/// ceiling, and because the window is read from the future rather than
/// held in a buffer, the programme is not delayed against itself.
fn limiter_gain(peaks: &[f64], ceiling: f64, lookahead: usize, release: usize) -> R<Vec<f64>> {
    let count = peaks.len();
    let mut gain = try_vec_zeroed(count, 1.0f64, "limiter gain buffer")?;
    if count == 0 || ceiling <= 0.0 {
        return Ok(gain);
    }
    let lookahead = lookahead.max(1);

    // The peak of every window that starts at a frame.
    let window_peak = forward_window_extreme(peaks, lookahead, true)?;
    // The gain the ceiling asks for at every frame.
    for (index, slot) in gain.iter_mut().enumerate() {
        let peak = window_peak[index];
        if peak > ceiling {
            *slot = ceiling / peak;
        }
    }
    drop(window_peak);
    // The gain may only recover at the release rate.
    let release_step = 1.0 / release.max(1) as f64;
    for index in 1..count {
        let previous = gain[index - 1];
        if gain[index] > previous + release_step {
            gain[index] = previous + release_step;
        }
    }
    // The gain ahead of a peak is the gain the peak needs, so the fall is
    // spread across the window that leads to it.
    forward_window_extreme(&gain, lookahead, false)
}

/// The extreme (largest or smallest) value in every forward window
/// `[index .. min(count, index + window)]`, computed in a single reverse pass
/// without reversing or duplicating the input series.
fn forward_window_extreme(values: &[f64], window: usize, largest: bool) -> R<Vec<f64>> {
    let count = values.len();
    let mut out = try_vec_zeroed(count, 0.0f64, "limiter window buffer")?;
    if count == 0 {
        return Ok(out);
    }
    let window = window.max(1);
    let mut queue: VecDeque<usize> = VecDeque::new();
    for index in (0..count).rev() {
        while let Some(&back) = queue.back() {
            let dominated = if largest {
                values[back] <= values[index]
            } else {
                values[back] >= values[index]
            };
            if dominated {
                queue.pop_back();
            } else {
                break;
            }
        }
        queue.push_back(index);
        while let Some(&front) = queue.front() {
            if front >= index + window {
                queue.pop_front();
            } else {
                break;
            }
        }
        if let Some(&front) = queue.front() {
            out[index] = values[front];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The sub octave generator
// ---------------------------------------------------------------------------

/// The fundamental of the low band, in hertz.
///
/// The search reads the decimated low band, so the lags it walks are the
/// ones the fundamental lives in, and the peak of the normalised
/// autocorrelation names the period.
fn detect_fundamental(band: &[f64], rate: u32, min_hz: f64, max_hz: f64) -> Option<f64> {
    let decimated_rate = f64::from(rate) / SUB_DECIMATION as f64;
    let lowest_lag = ((decimated_rate / max_hz.max(1.0)).floor() as usize).max(1);
    let highest_lag = (decimated_rate / min_hz.max(1.0)).ceil() as usize;
    let window = SUB_WINDOW.max(highest_lag + 64);
    if band.len() < window * 2 || highest_lag <= lowest_lag || highest_lag >= window {
        return None;
    }
    let mut best_lag = lowest_lag;
    let mut best_score = 0.0;
    for start in (0..band.len().saturating_sub(window * SUB_DECIMATION)).step_by(window) {
        let mut decimated = Vec::with_capacity(window);
        let mut index = start;
        while decimated.len() < window && index < band.len() {
            let mut sum = 0.0;
            for tap in 0..SUB_DECIMATION {
                if index + tap < band.len() {
                    sum += band[index + tap];
                }
            }
            decimated.push(sum / SUB_DECIMATION as f64);
            index += SUB_DECIMATION;
        }
        if decimated.len() < window {
            break;
        }
        let mut energy = 0.0;
        for value in &decimated {
            energy += value * value;
        }
        if energy <= 1e-12 {
            continue;
        }
        let mut best_local = 0.0;
        let mut best_local_lag = lowest_lag;
        for lag in lowest_lag..=highest_lag {
            let mut sum = 0.0;
            for offset in 0..window - lag {
                sum += decimated[offset] * decimated[offset + lag];
            }
            let score = sum / energy;
            if score > best_local {
                best_local = score;
                best_local_lag = lag;
            }
        }
        if best_local > best_score {
            best_score = best_local;
            best_lag = best_local_lag;
        }
    }
    if best_score < 0.2 {
        return None;
    }
    Some(decimated_rate / best_lag as f64)
}

/// The envelope of the low band, smoothed over one window.
fn band_envelope(band: &[f64], rate: u32, envelope_ms: f64) -> Vec<f64> {
    let window = ((envelope_ms.max(0.0) / 1000.0) * f64::from(rate)).round() as usize;
    let window = window.max(1);
    let mut out = vec![0.0; band.len()];
    let mut sum = 0.0;
    let mut count = 0usize;
    for index in 0..band.len() {
        sum += band[index] * band[index];
        count += 1;
        if count > window {
            let leaving = index - window;
            sum -= band[leaving] * band[leaving];
            count -= 1;
        }
        out[index] = (sum / count as f64).sqrt();
    }
    // One pole smoothing so the sub swells with the programme.
    let coefficient = 1.0 - (-2.0 * PI * 40.0 / f64::from(rate)).exp();
    let mut state = 0.0;
    for value in out.iter_mut() {
        state += coefficient * (*value - state);
        *value = state;
    }
    out
}

// ---------------------------------------------------------------------------
// The binaural renderer
// ---------------------------------------------------------------------------

/// The path one speaker takes to one ear.
#[derive(Debug, Clone, Copy)]
struct EarPath {
    gain: f64,
    delay_s: f64,
    lowpass_hz: f64,
}

/// The path one speaker takes to both ears.
fn ear_paths(speaker: Speaker, distance: f64) -> [EarPath; 2] {
    let azimuth = speaker.azimuth_deg().to_radians();
    let elevation = speaker.elevation_deg();
    let sideways = azimuth.sin();
    let lateral = sideways.abs();
    let behind = speaker.azimuth_deg().abs() > 90.0;

    // The far ear hears the source later and quieter, and the shadow
    // falls on the high frequencies first.
    let itd = -sideways * 0.00065 * distance;
    let shadow_gain = 1.0 - 0.45 * lateral * distance;
    let shadow_corner = 9_000.0 - 8_000.0 * lateral * distance;

    // The pinna notch sits lower for a source that is behind the listener
    // or above the head, which is how the ear tells the two apart.
    let notch_shift = if behind { 3_000.0 } else { 0.0 };
    let _notch = 8_000.0 - 2_500.0 * (elevation / 90.0).clamp(0.0, 1.0) - notch_shift;

    let near = EarPath {
        gain: 1.0,
        delay_s: 0.0,
        lowpass_hz: f64::from(20_000),
    };
    let far = EarPath {
        gain: shadow_gain.max(0.05),
        delay_s: itd,
        lowpass_hz: shadow_corner.max(500.0),
    };
    if sideways >= 0.0 {
        [near, far]
    } else {
        [far, near]
    }
}

/// The notch a speaker's pinna puts on its own path.
fn notch_delay(notch_hz: f64, rate: u32) -> usize {
    ((f64::from(rate) / notch_hz.max(500.0)).round() as usize).max(2)
}

// ---------------------------------------------------------------------------
// Memory budgeting and fallible allocation helpers (R16)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ThreadTrace<'a> {
    #[cfg(test)]
    seen: Option<&'a Mutex<std::collections::HashSet<std::thread::ThreadId>>>,
    #[cfg(not(test))]
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> ThreadTrace<'a> {
    const fn none() -> Self {
        Self {
            #[cfg(test)]
            seen: None,
            #[cfg(not(test))]
            _marker: std::marker::PhantomData,
        }
    }

    #[cfg(test)]
    fn recording(seen: &'a Mutex<std::collections::HashSet<std::thread::ThreadId>>) -> Self {
        Self { seen: Some(seen) }
    }

    #[inline]
    fn record(self) {
        #[cfg(test)]
        if let Some(seen) = self.seen {
            if let Ok(mut guard) = seen.lock() {
                guard.insert(std::thread::current().id());
            }
        }
        #[cfg(not(test))]
        let _ = self;
    }
}

fn try_vec_zeroed<T: Copy>(len: usize, zero: T, label: &str) -> R<Vec<T>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|err| {
        format!("surround_upmix: could not allocate {label} ({len} elements): {err}")
    })?;
    buf.resize(len, zero);
    Ok(buf)
}

fn try_vec_with_capacity<T>(cap: usize, label: &str) -> R<Vec<T>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(cap).map_err(|err| {
        format!("surround_upmix: could not reserve {label} ({cap} elements): {err}")
    })?;
    Ok(buf)
}

fn local_override_for(policy: &BudgetPolicy) -> Option<crate::memory_budget::LocalBudgetGuard> {
    if policy.mode == ResourceMode::Performance {
        Some(crate::memory_budget::enter_local_config(BudgetConfig {
            mode: policy.mode,
            ceiling: policy.ceiling,
            reserve: Some(policy.reserve),
        }))
    } else {
        None
    }
}

/// Reserve `host_bytes` against `policy` in Standard/Performance modes while
/// lifting software budget caps in YOLO mode (R16), without mutating global
/// `memory_budget` configuration.
fn reserve_for_policy(
    policy: &BudgetPolicy,
    host_bytes: u64,
    context: &str,
) -> R<Option<DispatchLease>> {
    if policy.mode.is_yolo() || host_bytes == 0 {
        return Ok(None);
    }
    let ceiling = policy.system_ceiling();
    if host_bytes > ceiling {
        return Err(format!(
            "surround_upmix: {context} requires {host_bytes} bytes which exceeds the {} memory ceiling ({ceiling} bytes)",
            policy.mode.key()
        ));
    }
    if policy.capacity.system_available != 0 && host_bytes > policy.capacity.system_available {
        return Err(format!(
            "surround_upmix: {context} requires {host_bytes} bytes which exceeds currently available memory ({} bytes)",
            policy.capacity.system_available
        ));
    }
    let _local = local_override_for(policy);
    crate::memory_budget::reserve_dispatch(policy, host_bytes, None)
        .map(Some)
        .map_err(|err| {
            format!(
                "surround_upmix: {context} exceeds {} memory budget: {err}",
                policy.mode.key()
            )
        })
}

fn resize_lease(
    lease: &mut Option<DispatchLease>,
    policy: &BudgetPolicy,
    host_bytes: u64,
    context: &str,
) -> R<()> {
    if policy.mode.is_yolo() {
        *lease = None;
        return Ok(());
    }
    if host_bytes == 0 {
        *lease = None;
        return Ok(());
    }
    let ceiling = policy.system_ceiling();
    if host_bytes > ceiling {
        return Err(format!(
            "surround_upmix: {context} requires {host_bytes} bytes which exceeds the {} memory ceiling ({ceiling} bytes)",
            policy.mode.key()
        ));
    }
    if let Some(active) = lease.as_mut() {
        let _local = local_override_for(policy);
        active.resize(policy, host_bytes).map_err(|err| {
            format!(
                "surround_upmix: {context} exceeds {} memory budget: {err}",
                policy.mode.key()
            )
        })
    } else {
        *lease = reserve_for_policy(policy, host_bytes, context)?;
        Ok(())
    }
}

/// Conservative exact upper-bound byte count of all working buffers retained
/// simultaneously during `apply_leased`, optionally including `source_bytes`
/// when the caller does not already hold a live lease for the input `Soundtrack`.
pub fn estimate_working_bytes(
    frames: usize,
    source_channels: usize,
    rate: u32,
    config: &UpmixConfig,
    include_source_bytes: bool,
) -> R<u64> {
    let f64_bytes = (frames as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| "surround_upmix: frame buffer byte count overflow".to_string())?;
    let f32_bytes = (frames as u64)
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| "surround_upmix: output sample byte count overflow".to_string())?;
    let source_bytes = if include_source_bytes {
        (source_channels.max(1) as u64)
            .checked_mul(f32_bytes)
            .ok_or_else(|| "surround_upmix: source sample byte count overflow".to_string())?
    } else {
        0
    };

    let has_back_lr = config
        .layout
        .speakers
        .iter()
        .any(|s| matches!(s, Speaker::BackLeft | Speaker::BackRight));
    let has_back_c = config
        .layout
        .speakers
        .iter()
        .any(|s| matches!(s, Speaker::BackCenter));
    let has_h_front = config
        .layout
        .speakers
        .iter()
        .any(|s| matches!(s, Speaker::HeightFrontLeft | Speaker::HeightFrontRight));
    let has_h_mid = config
        .layout
        .speakers
        .iter()
        .any(|s| matches!(s, Speaker::HeightMiddleLeft | Speaker::HeightMiddleRight));
    let has_h_rear = config
        .layout
        .speakers
        .iter()
        .any(|s| matches!(s, Speaker::HeightRearLeft | Speaker::HeightRearRight));
    let has_lfe = config
        .layout
        .speakers
        .iter()
        .any(|s| matches!(s, Speaker::LowFrequency));

    let layout_channels = config.layout.channels() as u64;
    let out_channels = if config.binaural { 2u64 } else { layout_channels };

    let fold_bytes = if source_channels > 2 {
        2u64.checked_mul(f32_bytes)
            .ok_or_else(|| "surround_upmix: stereo fold byte count overflow".to_string())?
    } else {
        0
    };

    let is_passthrough = config.mode == Mode::Passthrough;

    // Stage 1: source stereo extraction (+ mid/side/gate for upmix modes).
    let stage1_bufs = if is_passthrough { 2u64 } else { 5u64 };
    let stage1 = stage1_bufs
        .checked_mul(f64_bytes)
        .and_then(|v| v.checked_add(fold_bytes))
        .ok_or_else(|| "surround_upmix: stage 1 byte count overflow".to_string())?;

    // Stage 2: left, right, mid, side, gate + center, front_left, front_right (peak 8 buffers)
    // plus decorrelator delay lines.
    let stage2 = if is_passthrough {
        0
    } else {
        let depth = config.modulation_depth_ms.max(0.0) * config.surround_width.clamp(0.0, 1.0);
        let delay_len = (((config.surround_delay_ms.max(0.0)
            + depth
            + config.surround_side_offset_ms.max(0.0)
            + 1.0)
            / 1000.0)
            * f64::from(rate.max(1)))
        .ceil() as u64
            + 4;
        let decorrelate_delay_bytes =
            delay_len.saturating_mul(2 * std::mem::size_of::<f64>() as u64);
        8u64.checked_mul(f64_bytes)
            .and_then(|v| v.checked_add(decorrelate_delay_bytes))
            .ok_or_else(|| "surround_upmix: stage 2 byte count overflow".to_string())?
    };

    // Stage 3: mid, center, front_left, front_right, surround_left, surround_right (6)
    // + optional backs + optional heights + LFE/sub envelope.
    let height_bufs = if is_passthrough {
        0
    } else {
        (has_h_front as u64) + (has_h_mid as u64) + (has_h_rear as u64)
    };
    let stage3 = if is_passthrough {
        0
    } else {
        let back_bufs = (if has_back_lr { 2u64 } else { 0 }) + (if has_back_c { 1 } else { 0 });
        let lfe_bufs = match config.lfe_source {
            LfeSource::Off => has_lfe as u64,
            LfeSource::Extract => 1,
            LfeSource::Synthesize => 2,
        };
        let back_delay_len =
            (((config.back_delay_ms.max(0.0) / 1000.0) * f64::from(rate.max(1))).round() as u64)
                + 4;
        let height_delay_len =
            (((config.height_delay_ms.max(0.0) / 1000.0) * f64::from(rate.max(1))).round() as u64)
                + 4;
        let stage3_delay_bytes = (back_delay_len.saturating_mul(2)
            + height_delay_len.saturating_mul(3))
        .saturating_mul(std::mem::size_of::<f64>() as u64);
        (6u64 + back_bufs + height_bufs + lfe_bufs)
            .checked_mul(f64_bytes)
            .and_then(|v| v.checked_add(stage3_delay_bytes))
            .ok_or_else(|| "surround_upmix: stage 3 byte count overflow".to_string())?
    };

    // Stage 4: layout speaker buses (+ optional chunked binaural render).
    let non_lfe_speakers = config
        .layout
        .speakers
        .iter()
        .filter(|s| **s != Speaker::LowFrequency)
        .count() as u64;
    let binaural_scratch = if config.binaural {
        non_lfe_speakers
            .saturating_mul(2 * BINAURAL_CHUNK_FRAMES as u64 * std::mem::size_of::<f64>() as u64)
            .saturating_add(non_lfe_speakers.saturating_mul(4096))
    } else {
        0
    };
    let stage4_bufs = if config.binaural {
        layout_channels + 2
    } else {
        layout_channels + height_bufs
    };
    let stage4 = stage4_bufs
        .checked_mul(f64_bytes)
        .and_then(|v| v.checked_add(binaural_scratch))
        .ok_or_else(|| "surround_upmix: stage 4 byte count overflow".to_string())?;

    // Stage 5: output channels + limiter envelope, gain, and single forward-window buffer.
    let lookahead =
        (((config.limiter_lookahead_ms.max(0.0) / 1000.0) * f64::from(rate.max(1))).round() as u64)
            .max(1);
    let limiter_queue_bytes = if config.limiter {
        lookahead.saturating_mul(std::mem::size_of::<usize>() as u64)
    } else {
        0
    };
    let stage5 = (out_channels + if config.limiter { 3 } else { 0 })
        .checked_mul(f64_bytes)
        .and_then(|v| v.checked_add(limiter_queue_bytes))
        .ok_or_else(|| "surround_upmix: stage 5 byte count overflow".to_string())?;

    // Stage 6: output channels (f64) + interleaved output delivery (f32).
    let out_f32_bytes = out_channels
        .checked_mul(f32_bytes)
        .ok_or_else(|| "surround_upmix: output delivery byte count overflow".to_string())?;
    let stage6 = out_channels
        .checked_mul(f64_bytes)
        .and_then(|v| v.checked_add(out_f32_bytes))
        .ok_or_else(|| "surround_upmix: stage 6 byte count overflow".to_string())?;

    let peak_working = stage1
        .max(stage2)
        .max(stage3)
        .max(stage4)
        .max(stage5)
        .max(stage6);
    source_bytes
        .checked_add(peak_working)
        .ok_or_else(|| "surround_upmix: working-set byte count overflow".to_string())
}

// ---------------------------------------------------------------------------
// The upmixer
// ---------------------------------------------------------------------------

/// One upmixed programme.
#[derive(Debug, Clone)]
pub struct Upmixed {
    pub samples: Vec<f32>,
    pub channels: usize,
    pub channel_mask: u32,
    pub report: UpmixReport,
}

/// Turn a mono or stereo programme into the layout the request names using the
/// active process memory policy and multicore worker baseline.
#[allow(dead_code)]
pub fn apply(track: &Soundtrack, config: &UpmixConfig) -> R<Upmixed> {
    let policy = crate::memory_budget::shared_system_policy();
    let workers = effective_workers(0, &policy);
    apply_with_policy(track, config, &policy, workers)
}

/// Turn a mono or stereo programme into the layout the request names under an
/// explicit R16 [`BudgetPolicy`] and per-source worker budget.
#[allow(dead_code)]
pub fn apply_with_policy(
    track: &Soundtrack,
    config: &UpmixConfig,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<Upmixed> {
    let (upmixed, _lease, _peak) =
        apply_leased(track, config, policy, workers, true, ThreadTrace::none())?;
    Ok(upmixed)
}

fn apply_leased(
    track: &Soundtrack,
    config: &UpmixConfig,
    policy: &BudgetPolicy,
    workers: usize,
    include_source_bytes: bool,
    trace: ThreadTrace<'_>,
) -> R<(Upmixed, Option<DispatchLease>, u64)> {
    let rate = track.sample_rate.max(1);
    let frames = track.frames();
    let source_channels = track.channels.max(1);
    if frames == 0 {
        return Err("the programme carries no audio frames".to_string());
    }
    let proc_workers = workers.max(1);

    let working_bytes =
        estimate_working_bytes(frames, source_channels, rate, config, include_source_bytes)?;
    let mut lease = reserve_for_policy(policy, working_bytes, "surround upmix render")?;

    // Stage 1: source stereo extraction and full-programme correlation measurement.
    let (left, right) = source_stereo(track, proc_workers, trace)?;
    let measured_correlation = correlation_of_parallel(&left, &right, proc_workers, trace);

    let mut lfe_level_dbfs = -120.0f64;
    let mut sub_fundamental: Option<f64> = None;
    let mut sub_level_dbfs = -120.0f64;
    let center_level_dbfs: f64;
    let surround_correlation: f64;
    let mut buses: Vec<(Speaker, Vec<f64>)> = Vec::with_capacity(config.layout.speakers.len());

    if config.mode == Mode::Passthrough {
        // Passthrough mode: leave the source audio untouched in the front
        // left/right channels and leave every other channel in the layout silent.
        let mut opt_fl = Some(left);
        let mut opt_fr = Some(right);
        for speaker in config.layout.speakers.iter().copied() {
            let signal = match speaker {
                Speaker::FrontLeft => opt_fl.take().unwrap_or_default(),
                Speaker::FrontRight => opt_fr.take().unwrap_or_default(),
                _ => try_vec_zeroed(frames, 0.0f64, "passthrough silent speaker bus")?,
            };
            buses.push((speaker, signal));
        }
        drop(opt_fl);
        drop(opt_fr);
        center_level_dbfs = -120.0;
        surround_correlation = 0.0;
    } else {
        let (mid, side) = compute_mid_side(&left, &right, proc_workers, trace)?;
        let gate = compute_correlation_gate(
            &left,
            &right,
            rate,
            config.correlation_window_ms,
            config.correlation_smooth_ms,
            proc_workers,
            trace,
        )?;

        // Stage 2: centre extraction, front left/right, and surround matrix.
        let (mut center, mut front_left, mut front_right) = extract_fronts_and_center(
            &left,
            &right,
            &mid,
            &gate,
            config.center_extract,
            db_to_gain(config.center_gain_db),
            proc_workers,
            trace,
        )?;
        drop(left);
        drop(right);
        drop(gate);

        let (mut surround_left, mut surround_right) = build_surround_pair(
            &mid,
            &side,
            config.surround_level,
            config.surround_side_gain,
            config.surround_crossfeed,
            config.ambience,
            proc_workers,
            trace,
        )?;
        drop(side);

        // Stage 2b: in-place surround decorrelation (parallel across L/R).
        if config.mode == Mode::Dpl {
            decorrelate_in_place(
                &mut surround_left,
                &mut surround_right,
                rate,
                config.surround_delay_ms,
                config.surround_width,
                config.modulation_depth_ms,
                config.modulation_hz,
                config.surround_side_offset_ms,
                proc_workers,
                trace,
            );
        }

        // Stage 3: independent DSP buses (optional backs, optional heights, LFE/sub,
        // and front/centre bass management) executed concurrently up to `proc_workers`.
        let has_back_lr = config
            .layout
            .speakers
            .iter()
            .any(|s| matches!(s, Speaker::BackLeft | Speaker::BackRight));
        let has_back_c = config
            .layout
            .speakers
            .iter()
            .any(|s| matches!(s, Speaker::BackCenter));
        let has_h_front = config
            .layout
            .speakers
            .iter()
            .any(|s| matches!(s, Speaker::HeightFrontLeft | Speaker::HeightFrontRight));
        let has_h_mid = config
            .layout
            .speakers
            .iter()
            .any(|s| matches!(s, Speaker::HeightMiddleLeft | Speaker::HeightMiddleRight));
        let has_h_rear = config
            .layout
            .speakers
            .iter()
            .any(|s| matches!(s, Speaker::HeightRearLeft | Speaker::HeightRearRight));
        let has_lfe = config
            .layout
            .speakers
            .iter()
            .any(|s| matches!(s, Speaker::LowFrequency));
        let do_bass_mgmt = config.bass_management && config.lfe_source != LfeSource::Off;

        let mut back_left: Option<Vec<f64>> = None;
        let mut back_right: Option<Vec<f64>> = None;
        let mut back_center: Option<Vec<f64>> = None;
        let mut height_front: Option<Vec<f64>> = None;
        let mut height_middle: Option<Vec<f64>> = None;
        let mut height_rear: Option<Vec<f64>> = None;
        let mut lfe_vec: Option<Vec<f64>> = None;

        {
            let mid_ref = &mid;
            let sl_ref = &surround_left;
            let sr_ref = &surround_right;
            let mut tasks: Vec<Box<dyn FnOnce() -> R<()> + Send + '_>> = Vec::new();

            if has_back_lr || has_back_c {
                let bl_slot = &mut back_left;
                let br_slot = &mut back_right;
                let bc_slot = &mut back_center;
                let back_delay_ms = config.back_delay_ms;
                let back_share = config.back_share;
                tasks.push(Box::new(move || {
                    let (bl, br, bc) = build_backs(
                        sl_ref,
                        sr_ref,
                        rate,
                        back_delay_ms,
                        back_share,
                        has_back_lr,
                        has_back_c,
                    )?;
                    *bl_slot = bl;
                    *br_slot = br;
                    *bc_slot = bc;
                    Ok(())
                }));
            }

            if has_h_front || has_h_mid || has_h_rear {
                let hf_slot = &mut height_front;
                let hm_slot = &mut height_middle;
                let hr_slot = &mut height_rear;
                let height_delay_ms = config.height_delay_ms;
                let height_corner_hz = config.height_corner_hz;
                let height_front_share = config.height_front_share;
                let height_middle_share = config.height_middle_share;
                let height_rear_share = config.height_rear_share;
                tasks.push(Box::new(move || {
                    let (hf, hm, hr) = build_heights(
                        mid_ref,
                        rate,
                        height_delay_ms,
                        height_corner_hz,
                        height_front_share,
                        height_middle_share,
                        height_rear_share,
                        has_h_front,
                        has_h_mid,
                        has_h_rear,
                    )?;
                    *hf_slot = hf;
                    *hm_slot = hm;
                    *hr_slot = hr;
                    Ok(())
                }));
            }

            if config.lfe_source != LfeSource::Off || has_lfe {
                let lfe_slot = &mut lfe_vec;
                let lfe_db_slot = &mut lfe_level_dbfs;
                let sub_f_slot = &mut sub_fundamental;
                let sub_db_slot = &mut sub_level_dbfs;
                let lfe_source = config.lfe_source;
                let crossover_hz = config.crossover_hz;
                let sub_amount = config.sub_amount;
                let sub_min_hz = config.sub_fundamental_min_hz;
                let sub_max_hz = config.sub_fundamental_max_hz;
                let sub_envelope_ms = config.sub_envelope_ms;
                tasks.push(Box::new(move || {
                    let (lfe, lfe_db, sub_f, sub_db) = build_lfe(
                        mid_ref,
                        rate,
                        lfe_source,
                        crossover_hz,
                        sub_amount,
                        sub_min_hz,
                        sub_max_hz,
                        sub_envelope_ms,
                        has_lfe,
                    )?;
                    *lfe_slot = lfe;
                    *lfe_db_slot = lfe_db;
                    *sub_f_slot = sub_f;
                    *sub_db_slot = sub_db;
                    Ok(())
                }));
            }

            if do_bass_mgmt {
                let rolloff = config.bass_rolloff_hz;
                let fl_ref = &mut front_left;
                let fr_ref = &mut front_right;
                let c_ref = &mut center;
                tasks.push(Box::new(move || {
                    apply_highpass_in_place(fl_ref, rate, rolloff);
                    Ok(())
                }));
                tasks.push(Box::new(move || {
                    apply_highpass_in_place(fr_ref, rate, rolloff);
                    Ok(())
                }));
                tasks.push(Box::new(move || {
                    apply_highpass_in_place(c_ref, rate, rolloff);
                    Ok(())
                }));
            }

            run_scoped_tasks(tasks, proc_workers, trace)?;
        }

        drop(mid);

        if do_bass_mgmt {
            let rolloff = config.bass_rolloff_hz;
            let sl_ref = &mut surround_left;
            let sr_ref = &mut surround_right;
            let tasks: Vec<Box<dyn FnOnce() -> R<()> + Send + '_>> = vec![
                Box::new(move || {
                    apply_highpass_in_place(sl_ref, rate, rolloff);
                    Ok(())
                }),
                Box::new(move || {
                    apply_highpass_in_place(sr_ref, rate, rolloff);
                    Ok(())
                }),
            ];
            run_scoped_tasks(tasks, proc_workers, trace)?;
        }

        // Measure pre-speaker-gain report diagnostics before moving buses.
        center_level_dbfs = rms_dbfs(&center);
        surround_correlation =
            correlation_of_parallel(&surround_left, &surround_right, proc_workers, trace);

        // Stage 4: assemble speaker buses without unnecessary clones.
        let mut opt_fl = Some(front_left);
        let mut opt_fr = Some(front_right);
        let mut opt_fc = Some(center);
        let mut opt_sl = Some(surround_left);
        let mut opt_sr = Some(surround_right);

        for (idx, speaker) in config.layout.speakers.iter().copied().enumerate() {
            let remaining = &config.layout.speakers[idx + 1..];
            let signal = match speaker {
                Speaker::FrontLeft => opt_fl.take().unwrap_or_default(),
                Speaker::FrontRight => opt_fr.take().unwrap_or_default(),
                Speaker::FrontCenter => opt_fc.take().unwrap_or_default(),
                Speaker::LowFrequency => lfe_vec.take().unwrap_or_default(),
                Speaker::SurroundLeft => opt_sl.take().unwrap_or_default(),
                Speaker::SurroundRight => opt_sr.take().unwrap_or_default(),
                Speaker::BackLeft => back_left.take().unwrap_or_default(),
                Speaker::BackRight => back_right.take().unwrap_or_default(),
                Speaker::BackCenter => back_center.take().unwrap_or_default(),
                Speaker::HeightFrontLeft | Speaker::HeightFrontRight => {
                    if remaining
                        .iter()
                        .any(|s| matches!(s, Speaker::HeightFrontLeft | Speaker::HeightFrontRight))
                    {
                        clone_fallible(height_front.as_deref().unwrap_or(&[]), "height front bus")?
                    } else {
                        height_front.take().unwrap_or_default()
                    }
                }
                Speaker::HeightMiddleLeft | Speaker::HeightMiddleRight => {
                    if remaining.iter().any(|s| {
                        matches!(s, Speaker::HeightMiddleLeft | Speaker::HeightMiddleRight)
                    }) {
                        clone_fallible(
                            height_middle.as_deref().unwrap_or(&[]),
                            "height middle bus",
                        )?
                    } else {
                        height_middle.take().unwrap_or_default()
                    }
                }
                Speaker::HeightRearLeft | Speaker::HeightRearRight => {
                    if remaining
                        .iter()
                        .any(|s| matches!(s, Speaker::HeightRearLeft | Speaker::HeightRearRight))
                    {
                        clone_fallible(height_rear.as_deref().unwrap_or(&[]), "height rear bus")?
                    } else {
                        height_rear.take().unwrap_or_default()
                    }
                }
            };
            buses.push((speaker, signal));
        }
        drop(opt_fl);
        drop(opt_fr);
        drop(opt_fc);
        drop(opt_sl);
        drop(opt_sr);
        drop(lfe_vec);
        drop(back_left);
        drop(back_right);
        drop(back_center);
        drop(height_front);
        drop(height_middle);
        drop(height_rear);
    }

    apply_speaker_gains(&mut buses, config, proc_workers, trace);

    let channel_mask = if config.binaural {
        SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
    } else {
        config.layout.channel_mask()
    };

    let channel_order: Vec<String> = if config.binaural {
        vec!["ear_left".to_owned(), "ear_right".to_owned()]
    } else {
        buses
            .iter()
            .map(|(speaker, _)| speaker.name().to_owned())
            .collect()
    };

    let mut channels: Vec<Vec<f64>> = if config.binaural {
        let ears = binaural_render(
            &buses,
            rate,
            config.binaural_distance,
            config.binaural_notch_depth,
            proc_workers,
            trace,
        )?;
        drop(buses);
        ears
    } else {
        buses.into_iter().map(|(_, signal)| signal).collect()
    };

    // Stage 5: peak measurement and look-ahead peak limiter.
    let input_peak = peak_of_parallel(&channels, proc_workers, trace);
    let mut limiter_reduction = 0.0;
    if config.limiter {
        let lookahead =
            ((config.limiter_lookahead_ms.max(0.0) / 1000.0) * f64::from(rate)).round() as usize;
        let release =
            ((config.limiter_release_ms.max(0.0) / 1000.0) * f64::from(rate)).round() as usize;
        let ceiling = db_to_gain(config.peak_ceiling_db);
        let envelope = peak_envelope_parallel(&channels, frames, proc_workers, trace)?;
        let gain = limiter_gain(&envelope, ceiling, lookahead, release)?;
        drop(envelope);
        for value in &gain {
            let reduction = 20.0 * value.max(1e-9).log10();
            if reduction < limiter_reduction {
                limiter_reduction = reduction;
            }
        }
        apply_limiter_gain_parallel(&mut channels, &gain, proc_workers, trace);
    }
    let output_peak = peak_of_parallel(&channels, proc_workers, trace);

    // Stage 6: parallel interleave to delivery f32 samples.
    let channel_count = channels.len();
    let samples = interleave_parallel(&channels, frames, proc_workers, trace)?;
    drop(channels);

    // Shrink the live lease down to the retained output samples so the caller
    // can seamlessly transition into media serialization without a gap.
    let output_sample_bytes = (samples.len() as u64)
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| "surround_upmix: output byte count overflow".to_string())?;
    resize_lease(&mut lease, policy, output_sample_bytes, "retained output delivery")?;

    let mut gains = Map::new();
    for speaker in config.layout.speakers.iter().copied() {
        gains.insert(
            speaker.name().to_owned(),
            json!(round_to(config.speaker_gain_db(speaker), 4)),
        );
    }

    // The report says which speakers the layout carries, group by group.
    let mut channel_groups = Map::new();
    for group in [
        Group::Front,
        Group::Surround,
        Group::Back,
        Group::Height,
        Group::LowFrequency,
    ] {
        let speakers = config.layout.group(group);
        if !speakers.is_empty() {
            channel_groups.insert(
                group.name().to_owned(),
                json!(speakers
                    .iter()
                    .map(|speaker| speaker.name())
                    .collect::<Vec<&str>>()),
            );
        }
    }

    let report = UpmixReport {
        layout: config.layout.name(),
        channels: channel_count,
        channel_order,
        channel_mask,
        source_channels,
        source_frames: frames,
        output_frames: frames,
        sample_rate: rate,
        mode: config.mode.name().to_owned(),
        center_extract: config.center_extract,
        center_gain_db: config.center_gain_db,
        correlation_window_ms: config.correlation_window_ms,
        correlation_smooth_ms: config.correlation_smooth_ms,
        measured_correlation: round_to(measured_correlation, 6),
        center_level_dbfs: round_to(center_level_dbfs, 4),
        surround_level: config.surround_level,
        surround_width: config.surround_width,
        surround_delay_ms: config.surround_delay_ms,
        surround_side_gain: config.surround_side_gain,
        surround_crossfeed: config.surround_crossfeed,
        ambience: config.ambience,
        modulation_depth_ms: config.modulation_depth_ms,
        modulation_hz: config.modulation_hz,
        surround_side_offset_ms: config.surround_side_offset_ms,
        back_delay_ms: config.back_delay_ms,
        back_share: config.back_share,
        height_delay_ms: config.height_delay_ms,
        height_corner_hz: config.height_corner_hz,
        height_front_share: config.height_front_share,
        height_middle_share: config.height_middle_share,
        height_rear_share: config.height_rear_share,
        measured_surround_correlation: round_to(surround_correlation, 6),
        lfe_source: config.lfe_source.name().to_owned(),
        crossover_hz: config.crossover_hz,
        lfe_gain_db: config.lfe_gain_db,
        lfe_level_dbfs: round_to(lfe_level_dbfs, 4),
        sub_fundamental_min_hz: config.sub_fundamental_min_hz,
        sub_fundamental_max_hz: config.sub_fundamental_max_hz,
        sub_envelope_ms: config.sub_envelope_ms,
        sub_fundamental_hz: sub_fundamental.map(|value| round_to(value, 3)),
        sub_level_dbfs: round_to(sub_level_dbfs, 4),
        bass_management: config.bass_management,
        bass_rolloff_hz: config.bass_rolloff_hz,
        channel_gains_db: gains,
        channel_groups,
        binaural: config.binaural,
        binaural_distance: config.binaural_distance,
        binaural_notch_depth: config.binaural_notch_depth,
        binaural_channels: if config.binaural { 2 } else { 0 },
        peak_ceiling_db: config.peak_ceiling_db,
        limiter: config.limiter,
        limiter_lookahead_ms: config.limiter_lookahead_ms,
        limiter_release_ms: config.limiter_release_ms,
        input_peak_dbfs: round_to(peak_dbfs(input_peak), 4),
        output_peak_dbfs: round_to(peak_dbfs(output_peak), 4),
        limiter_reduction_db: round_to(limiter_reduction, 4),
        resource_mode: policy.mode.key().to_owned(),
        workers: proc_workers,
        processing_workers: proc_workers,
        memory_budget_bytes: working_bytes,
    };

    Ok((
        Upmixed {
            samples,
            channels: channel_count,
            channel_mask,
            report,
        },
        lease,
        working_bytes,
    ))
}

fn clone_fallible(src: &[f64], label: &str) -> R<Vec<f64>> {
    let mut dst = try_vec_with_capacity(src.len(), label)?;
    dst.extend_from_slice(src);
    Ok(dst)
}

/// Run a set of independent tasks bounded by `workers` threads without oversubscription.
fn run_scoped_tasks<'a>(
    tasks: Vec<Box<dyn FnOnce() -> R<()> + Send + 'a>>,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<()> {
    if tasks.is_empty() {
        return Ok(());
    }
    let worker_count = workers.max(1).min(tasks.len());
    if worker_count <= 1 {
        trace.record();
        for task in tasks {
            task()?;
        }
        return Ok(());
    }
    let queue = Mutex::new(VecDeque::from(tasks));
    let first_error: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                scope.spawn(|| {
                    trace.record();
                    loop {
                        let task = {
                            let mut guard = queue.lock().unwrap_or_else(|e| e.into_inner());
                            guard.pop_front()
                        };
                        let Some(task) = task else {
                            break;
                        };
                        if let Err(err) = task() {
                            let mut err_guard =
                                first_error.lock().unwrap_or_else(|e| e.into_inner());
                            if err_guard.is_none() {
                                *err_guard = Some(err);
                            }
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            let _ = handle.join();
        }
    });
    if let Some(err) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// The two source channels of a programme.
fn source_stereo(
    track: &Soundtrack,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<(Vec<f64>, Vec<f64>)> {
    let channels = track.channels.max(1);
    let frames = track.frames();
    let mut left = try_vec_zeroed(frames, 0.0f64, "source left buffer")?;
    let mut right = try_vec_zeroed(frames, 0.0f64, "source right buffer")?;
    let samples = &track.samples[..];

    if channels == 1 {
        let active = workers.max(1).min(frames.div_ceil(CORR_BLOCK_FRAMES).max(1));
        if active > 1 {
            let chunk = frames.div_ceil(active);
            std::thread::scope(|scope| {
                let handles: Vec<_> = left
                    .chunks_mut(chunk)
                    .zip(right.chunks_mut(chunk))
                    .enumerate()
                    .map(|(idx, (l_dst, r_dst))| {
                        let start = idx * chunk;
                        let src = &samples[start..start + l_dst.len()];
                        scope.spawn(move || {
                            trace.record();
                            for i in 0..l_dst.len() {
                                let v = f64::from(src[i]);
                                l_dst[i] = v;
                                r_dst[i] = v;
                            }
                        })
                    })
                    .collect();
                for handle in handles {
                    let _ = handle.join();
                }
            });
        } else {
            trace.record();
            for i in 0..frames {
                let v = f64::from(samples[i]);
                left[i] = v;
                right[i] = v;
            }
        }
        return Ok((left, right));
    }

    if channels == 2 {
        let active = workers.max(1).min(frames.div_ceil(CORR_BLOCK_FRAMES).max(1));
        if active > 1 {
            let chunk = frames.div_ceil(active);
            std::thread::scope(|scope| {
                let handles: Vec<_> = left
                    .chunks_mut(chunk)
                    .zip(right.chunks_mut(chunk))
                    .enumerate()
                    .map(|(idx, (l_dst, r_dst))| {
                        let start = idx * chunk;
                        let src = &samples[start * 2..(start + l_dst.len()) * 2];
                        scope.spawn(move || {
                            trace.record();
                            for i in 0..l_dst.len() {
                                l_dst[i] = f64::from(src[i * 2]);
                                r_dst[i] = f64::from(src[i * 2 + 1]);
                            }
                        })
                    })
                    .collect();
                for handle in handles {
                    let _ = handle.join();
                }
            });
        } else {
            trace.record();
            for i in 0..frames {
                left[i] = f64::from(samples[i * 2]);
                right[i] = f64::from(samples[i * 2 + 1]);
            }
        }
        return Ok((left, right));
    }

    // A programme that already carries more than two channels is folded
    // by the channel mapping the product already uses, so the downmix
    // stays one behaviour.
    let folded = crate::audio_ducking::remix_interleaved(samples, channels, 2)?;
    for i in 0..frames {
        left[i] = f64::from(folded[i * 2]);
        right[i] = f64::from(folded[i * 2 + 1]);
    }
    Ok((left, right))
}

fn compute_mid_side(
    left: &[f64],
    right: &[f64],
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<(Vec<f64>, Vec<f64>)> {
    let frames = left.len();
    let mut mid = try_vec_zeroed(frames, 0.0f64, "mid buffer")?;
    let mut side = try_vec_zeroed(frames, 0.0f64, "side buffer")?;
    let active = workers.max(1).min(frames.div_ceil(CORR_BLOCK_FRAMES).max(1));
    if active > 1 {
        let chunk = frames.div_ceil(active);
        std::thread::scope(|scope| {
            let handles: Vec<_> = mid
                .chunks_mut(chunk)
                .zip(side.chunks_mut(chunk))
                .enumerate()
                .map(|(idx, (m_dst, s_dst))| {
                    let start = idx * chunk;
                    let end = start + m_dst.len();
                    let l_src = &left[start..end];
                    let r_src = &right[start..end];
                    scope.spawn(move || {
                        trace.record();
                        for i in 0..m_dst.len() {
                            m_dst[i] = (l_src[i] + r_src[i]) * 0.5;
                            s_dst[i] = (l_src[i] - r_src[i]) * 0.5;
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for i in 0..frames {
            mid[i] = (left[i] + right[i]) * 0.5;
            side[i] = (left[i] - right[i]) * 0.5;
        }
    }
    Ok((mid, side))
}

fn extract_fronts_and_center(
    left: &[f64],
    right: &[f64],
    mid: &[f64],
    gate: &[f64],
    center_mix: f64,
    center_gain: f64,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let frames = mid.len();
    let mut center = try_vec_zeroed(frames, 0.0f64, "center buffer")?;
    let mut front_left = try_vec_zeroed(frames, 0.0f64, "front left buffer")?;
    let mut front_right = try_vec_zeroed(frames, 0.0f64, "front right buffer")?;
    let active = workers.max(1).min(frames.div_ceil(CORR_BLOCK_FRAMES).max(1));
    if active > 1 {
        let chunk = frames.div_ceil(active);
        std::thread::scope(|scope| {
            let handles: Vec<_> = center
                .chunks_mut(chunk)
                .zip(front_left.chunks_mut(chunk))
                .zip(front_right.chunks_mut(chunk))
                .enumerate()
                .map(|(idx, ((c_dst, fl_dst), fr_dst))| {
                    let start = idx * chunk;
                    let end = start + c_dst.len();
                    let l_src = &left[start..end];
                    let r_src = &right[start..end];
                    let m_src = &mid[start..end];
                    let g_src = &gate[start..end];
                    scope.spawn(move || {
                        trace.record();
                        for i in 0..c_dst.len() {
                            let extracted = center_mix * g_src[i] * m_src[i];
                            c_dst[i] = extracted * center_gain;
                            fl_dst[i] = l_src[i] - extracted * 0.5;
                            fr_dst[i] = r_src[i] - extracted * 0.5;
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for i in 0..frames {
            let extracted = center_mix * gate[i] * mid[i];
            center[i] = extracted * center_gain;
            front_left[i] = left[i] - extracted * 0.5;
            front_right[i] = right[i] - extracted * 0.5;
        }
    }
    Ok((center, front_left, front_right))
}

fn build_surround_pair(
    mid: &[f64],
    side: &[f64],
    surround_level: f64,
    side_gain: f64,
    surround_crossfeed: f64,
    ambience_share: f64,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<(Vec<f64>, Vec<f64>)> {
    let frames = mid.len();
    let mut surround_left = try_vec_zeroed(frames, 0.0f64, "surround left buffer")?;
    let mut surround_right = try_vec_zeroed(frames, 0.0f64, "surround right buffer")?;
    let active = workers.max(1).min(frames.div_ceil(CORR_BLOCK_FRAMES).max(1));
    if active > 1 {
        let chunk = frames.div_ceil(active);
        std::thread::scope(|scope| {
            let handles: Vec<_> = surround_left
                .chunks_mut(chunk)
                .zip(surround_right.chunks_mut(chunk))
                .enumerate()
                .map(|(idx, (sl_dst, sr_dst))| {
                    let start = idx * chunk;
                    let end = start + sl_dst.len();
                    let m_src = &mid[start..end];
                    let s_src = &side[start..end];
                    scope.spawn(move || {
                        trace.record();
                        for i in 0..sl_dst.len() {
                            let positive = s_src[i].max(0.0);
                            let negative = (-s_src[i]).max(0.0);
                            let amb = ambience_share * m_src[i];
                            sl_dst[i] = surround_level
                                * (side_gain * positive + surround_crossfeed * negative + amb);
                            sr_dst[i] = surround_level
                                * (side_gain * negative + surround_crossfeed * positive + amb);
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for i in 0..frames {
            let positive = side[i].max(0.0);
            let negative = (-side[i]).max(0.0);
            let amb = ambience_share * mid[i];
            surround_left[i] = surround_level
                * (side_gain * positive + surround_crossfeed * negative + amb);
            surround_right[i] = surround_level
                * (side_gain * negative + surround_crossfeed * positive + amb);
        }
    }
    Ok((surround_left, surround_right))
}

/// Delay the surround pair in-place against the front, running left and right
/// channels in parallel when `workers > 1`.
fn decorrelate_in_place(
    left: &mut [f64],
    right: &mut [f64],
    rate: u32,
    base_delay_ms: f64,
    width: f64,
    modulation_depth_ms: f64,
    modulation_hz: f64,
    side_offset_ms: f64,
    workers: usize,
    trace: ThreadTrace<'_>,
) {
    let depth = modulation_depth_ms.max(0.0) * width.clamp(0.0, 1.0);
    let base = base_delay_ms.max(0.0);
    let offset = side_offset_ms.max(0.0);
    let length = (((base + depth + offset + 1.0) / 1000.0) * f64::from(rate)).ceil() as usize + 4;
    let step = 2.0 * PI * modulation_hz.max(0.0) / f64::from(rate);
    let rate_f = f64::from(rate);

    let run_left = |buf: &mut [f64]| {
        trace.record();
        let mut delay = FractionalDelay::new(length);
        for (index, slot) in buf.iter_mut().enumerate() {
            let phase = step * index as f64;
            let wander = depth * phase.sin();
            let d = (base + wander).max(0.0) / 1000.0 * rate_f;
            *slot = delay.process(*slot, d);
        }
    };
    let run_right = |buf: &mut [f64]| {
        trace.record();
        let mut delay = FractionalDelay::new(length);
        for (index, slot) in buf.iter_mut().enumerate() {
            let phase = step * index as f64;
            let d = (base + depth * (phase + PI).sin() + offset).max(0.0) / 1000.0 * rate_f;
            *slot = delay.process(*slot, d);
        }
    };

    if workers > 1 {
        std::thread::scope(|scope| {
            let h1 = scope.spawn(|| run_left(left));
            let h2 = scope.spawn(|| run_right(right));
            let _ = h1.join();
            let _ = h2.join();
        });
    } else {
        run_left(left);
        run_right(right);
    }
}

fn build_backs(
    surround_left: &[f64],
    surround_right: &[f64],
    rate: u32,
    back_delay_ms: f64,
    back_share: f64,
    need_lr: bool,
    need_center: bool,
) -> R<(Option<Vec<f64>>, Option<Vec<f64>>, Option<Vec<f64>>)> {
    let frames = surround_left.len();
    let back_delay = ((back_delay_ms.max(0.0) / 1000.0) * f64::from(rate)).round() as usize;
    let mut delay_left = FractionalDelay::new(back_delay + 4);
    let mut delay_right = FractionalDelay::new(back_delay + 4);
    let mut bl = if need_lr {
        Some(try_vec_with_capacity(frames, "back left buffer")?)
    } else {
        None
    };
    let mut br = if need_lr {
        Some(try_vec_with_capacity(frames, "back right buffer")?)
    } else {
        None
    };
    let mut bc = if need_center {
        Some(try_vec_with_capacity(frames, "back center buffer")?)
    } else {
        None
    };
    for index in 0..frames {
        let l = delay_left.process(surround_left[index], back_delay as f64) * back_share;
        let r = delay_right.process(surround_right[index], back_delay as f64) * back_share;
        if let Some(ref mut v) = bl {
            v.push(l);
        }
        if let Some(ref mut v) = br {
            v.push(r);
        }
        if let Some(ref mut v) = bc {
            v.push((l + r) * 0.5);
        }
    }
    Ok((bl, br, bc))
}

#[allow(clippy::too_many_arguments)]
fn build_heights(
    mid: &[f64],
    rate: u32,
    height_delay_ms: f64,
    height_corner_hz: f64,
    front_share: f64,
    middle_share: f64,
    rear_share: f64,
    need_front: bool,
    need_middle: bool,
    need_rear: bool,
) -> R<(Option<Vec<f64>>, Option<Vec<f64>>, Option<Vec<f64>>)> {
    let frames = mid.len();
    let height_delay = ((height_delay_ms.max(0.0) / 1000.0) * f64::from(rate)).round() as usize;
    let mut air_filter = OnePole::lowpass(rate, height_corner_hz);
    let mut delay = FractionalDelay::new(height_delay + 4);
    let mut middle_delay = FractionalDelay::new(height_delay + 4);
    let mut rear_delay = FractionalDelay::new(height_delay + 4);
    let mut hf = if need_front {
        Some(try_vec_with_capacity(frames, "height front buffer")?)
    } else {
        None
    };
    let mut hm = if need_middle {
        Some(try_vec_with_capacity(frames, "height middle buffer")?)
    } else {
        None
    };
    let mut hr = if need_rear {
        Some(try_vec_with_capacity(frames, "height rear buffer")?)
    } else {
        None
    };
    for &m in mid {
        let air = high_pass(&mut air_filter, m);
        if let Some(ref mut v) = hf {
            v.push(delay.process(air, height_delay as f64) * front_share);
        }
        if let Some(ref mut v) = hm {
            v.push(middle_delay.process(air, height_delay as f64) * middle_share);
        }
        if let Some(ref mut v) = hr {
            v.push(rear_delay.process(air, height_delay as f64) * rear_share);
        }
    }
    Ok((hf, hm, hr))
}

#[allow(clippy::too_many_arguments)]
fn build_lfe(
    mid: &[f64],
    rate: u32,
    lfe_source: LfeSource,
    crossover_hz: f64,
    sub_amount: f64,
    sub_fundamental_min_hz: f64,
    sub_fundamental_max_hz: f64,
    sub_envelope_ms: f64,
    need_lfe_vec: bool,
) -> R<(Option<Vec<f64>>, f64, Option<f64>, f64)> {
    let frames = mid.len();
    if lfe_source == LfeSource::Off {
        let lfe = if need_lfe_vec {
            Some(try_vec_zeroed(frames, 0.0f64, "LFE silent buffer")?)
        } else {
            None
        };
        return Ok((lfe, -120.0, None, -120.0));
    }
    let mut filter = OnePole::lowpass(rate, crossover_hz);
    let mut low_band = try_vec_with_capacity(frames, "LFE low-band buffer")?;
    for &value in mid {
        low_band.push(filter.process(value));
    }
    let mut sub_fundamental = None;
    let mut sub_sq_sum = 0.0f64;
    if lfe_source == LfeSource::Synthesize {
        let fundamental = detect_fundamental(
            &low_band,
            rate,
            sub_fundamental_min_hz,
            sub_fundamental_max_hz,
        );
        sub_fundamental = fundamental.map(|value| value * 0.5);
        if let Some(sub_hz) = sub_fundamental {
            let envelope = band_envelope(&low_band, rate, sub_envelope_ms);
            let mut phase: f64 = 0.0;
            let step = 2.0 * PI * sub_hz / f64::from(rate);
            for index in 0..frames {
                let amplitude = envelope[index] * sub_amount * 0.5;
                let sub = amplitude * phase.sin();
                sub_sq_sum += sub * sub;
                low_band[index] += sub;
                phase += step;
                if phase > 2.0 * PI {
                    phase -= 2.0 * PI;
                }
            }
        }
    }
    let lfe_db = rms_dbfs(&low_band);
    let sub_db = if frames > 0 && sub_sq_sum > 0.0 {
        peak_dbfs((sub_sq_sum / frames as f64).sqrt())
    } else {
        -120.0
    };
    let out = if need_lfe_vec { Some(low_band) } else { None };
    Ok((out, lfe_db, sub_fundamental, sub_db))
}

fn apply_highpass_in_place(signal: &mut [f64], rate: u32, cutoff_hz: f64) {
    let mut filter = HighPass::new(rate, cutoff_hz);
    for slot in signal.iter_mut() {
        *slot = filter.process(*slot);
    }
}

fn apply_speaker_gains(
    buses: &mut [(Speaker, Vec<f64>)],
    config: &UpmixConfig,
    workers: usize,
    trace: ThreadTrace<'_>,
) {
    let active = workers.max(1).min(buses.len());
    if active > 1 {
        let chunk = buses.len().div_ceil(active);
        std::thread::scope(|scope| {
            let handles: Vec<_> = buses
                .chunks_mut(chunk)
                .map(|group| {
                    scope.spawn(move || {
                        trace.record();
                        for (speaker, signal) in group.iter_mut() {
                            let gain = db_to_gain(config.speaker_gain_db(*speaker));
                            for sample in signal.iter_mut() {
                                *sample *= gain;
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for (speaker, signal) in buses.iter_mut() {
            let gain = db_to_gain(config.speaker_gain_db(*speaker));
            for sample in signal.iter_mut() {
                *sample *= gain;
            }
        }
    }
}

/// Fold the layout into two headphone channels using bounded-memory parallel
/// speaker rendering and deterministic speaker summation order.
fn binaural_render(
    buses: &[(Speaker, Vec<f64>)],
    rate: u32,
    distance: f64,
    notch_depth: f64,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<Vec<Vec<f64>>> {
    let frames = buses.first().map(|(_, signal)| signal.len()).unwrap_or(0);
    let mut ears = vec![
        try_vec_zeroed(frames, 0.0f64, "binaural left ear buffer")?,
        try_vec_zeroed(frames, 0.0f64, "binaural right ear buffer")?,
    ];
    struct SpeakerState<'a> {
        signal: &'a [f64],
        paths: [EarPath; 2],
        notch: usize,
        notch_line: FractionalDelay,
        filters: [OnePole; 2],
        delays: [FractionalDelay; 2],
        chunk_ears: [Vec<f64>; 2],
    }
    let mut states: Vec<SpeakerState<'_>> = Vec::new();
    for (speaker, signal) in buses {
        if *speaker == Speaker::LowFrequency {
            continue;
        }
        let paths = ear_paths(*speaker, distance);
        let notch = notch_delay(
            8_000.0 - 2_500.0 * (speaker.elevation_deg() / 90.0).clamp(0.0, 1.0),
            rate,
        );
        let chunk_len = BINAURAL_CHUNK_FRAMES.min(frames.max(1));
        states.push(SpeakerState {
            signal: signal.as_slice(),
            paths,
            notch,
            notch_line: FractionalDelay::new(notch + 4),
            filters: [
                OnePole::lowpass(rate, paths[0].lowpass_hz),
                OnePole::lowpass(rate, paths[1].lowpass_hz),
            ],
            delays: [
                FractionalDelay::new(((paths[0].delay_s.abs() * f64::from(rate)).ceil() as usize) + 4),
                FractionalDelay::new(((paths[1].delay_s.abs() * f64::from(rate)).ceil() as usize) + 4),
            ],
            chunk_ears: [
                try_vec_zeroed(chunk_len, 0.0f64, "binaural chunk left")?,
                try_vec_zeroed(chunk_len, 0.0f64, "binaural chunk right")?,
            ],
        });
    }
    if states.is_empty() || frames == 0 {
        return Ok(ears);
    }

    let rate_f = f64::from(rate);
    let speaker_workers = workers.max(1).min(states.len());
    let mut start = 0usize;
    while start < frames {
        let len = BINAURAL_CHUNK_FRAMES.min(frames - start);
        if speaker_workers > 1 {
            let group_size = states.len().div_ceil(speaker_workers);
            std::thread::scope(|scope| {
                let handles: Vec<_> = states
                    .chunks_mut(group_size)
                    .map(|group| {
                        scope.spawn(move || {
                            trace.record();
                            for st in group.iter_mut() {
                                for offset in 0..len {
                                    let sample = st.signal[start + offset];
                                    let notched = sample
                                        - notch_depth
                                            * st.notch_line.process(sample, st.notch as f64);
                                    for ear in 0..2 {
                                        let filtered = st.filters[ear].process(notched);
                                        let delayed = st.delays[ear]
                                            .process(filtered, st.paths[ear].delay_s.abs() * rate_f);
                                        st.chunk_ears[ear][offset] = delayed * st.paths[ear].gain;
                                    }
                                }
                            }
                        })
                    })
                    .collect();
                for handle in handles {
                    let _ = handle.join();
                }
            });
        } else {
            trace.record();
            for st in states.iter_mut() {
                for offset in 0..len {
                    let sample = st.signal[start + offset];
                    let notched =
                        sample - notch_depth * st.notch_line.process(sample, st.notch as f64);
                    for ear in 0..2 {
                        let filtered = st.filters[ear].process(notched);
                        let delayed = st.delays[ear]
                            .process(filtered, st.paths[ear].delay_s.abs() * rate_f);
                        st.chunk_ears[ear][offset] = delayed * st.paths[ear].gain;
                    }
                }
            }
        }
        // Accumulate in deterministic speaker order so output is bit-identical
        // across all worker counts.
        for st in &states {
            for ear in 0..2 {
                let dst = &mut ears[ear][start..start + len];
                let src = &st.chunk_ears[ear][..len];
                for offset in 0..len {
                    dst[offset] += src[offset];
                }
            }
        }
        start += len;
    }
    Ok(ears)
}

fn peak_envelope_parallel(
    channels: &[Vec<f64>],
    frames: usize,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<Vec<f64>> {
    let mut envelope = try_vec_zeroed(frames, 0.0f64, "limiter envelope buffer")?;
    let active = workers.max(1).min(frames.div_ceil(CORR_BLOCK_FRAMES).max(1));
    if active > 1 {
        let chunk = frames.div_ceil(active);
        std::thread::scope(|scope| {
            let handles: Vec<_> = envelope
                .chunks_mut(chunk)
                .enumerate()
                .map(|(idx, dst)| {
                    let start = idx * chunk;
                    scope.spawn(move || {
                        trace.record();
                        for (offset, slot) in dst.iter_mut().enumerate() {
                            let i = start + offset;
                            let mut largest = 0.0f64;
                            for channel in channels {
                                largest = largest.max(channel[i].abs());
                            }
                            *slot = largest;
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for (i, slot) in envelope.iter_mut().enumerate() {
            let mut largest = 0.0f64;
            for channel in channels {
                largest = largest.max(channel[i].abs());
            }
            *slot = largest;
        }
    }
    Ok(envelope)
}

fn apply_limiter_gain_parallel(
    channels: &mut [Vec<f64>],
    gain: &[f64],
    workers: usize,
    trace: ThreadTrace<'_>,
) {
    let active = workers.max(1).min(channels.len().max(1));
    if active > 1 {
        let group = channels.len().div_ceil(active);
        std::thread::scope(|scope| {
            let handles: Vec<_> = channels
                .chunks_mut(group)
                .map(|slice| {
                    scope.spawn(move || {
                        trace.record();
                        for channel in slice.iter_mut() {
                            for (slot, &g) in channel.iter_mut().zip(gain.iter()) {
                                *slot *= g;
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for channel in channels.iter_mut() {
            for (slot, &g) in channel.iter_mut().zip(gain.iter()) {
                *slot *= g;
            }
        }
    }
}

fn peak_of_parallel(channels: &[Vec<f64>], workers: usize, trace: ThreadTrace<'_>) -> f64 {
    let active = workers.max(1).min(channels.len().max(1));
    if active > 1 {
        let group = channels.len().div_ceil(active);
        std::thread::scope(|scope| {
            let handles: Vec<_> = channels
                .chunks(group)
                .map(|slice| {
                    scope.spawn(move || {
                        trace.record();
                        let mut largest = 0.0f64;
                        for channel in slice {
                            for &v in channel {
                                largest = largest.max(v.abs());
                            }
                        }
                        largest
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(0.0))
                .fold(0.0f64, f64::max)
        })
    } else {
        trace.record();
        peak_of(channels)
    }
}

fn interleave_parallel(
    channels: &[Vec<f64>],
    frames: usize,
    workers: usize,
    trace: ThreadTrace<'_>,
) -> R<Vec<f32>> {
    let channel_count = channels.len();
    let total = frames
        .checked_mul(channel_count)
        .ok_or_else(|| "surround_upmix: interleaved sample count overflow".to_string())?;
    let mut samples = try_vec_zeroed(total, 0.0f32, "interleaved output buffer")?;
    if total == 0 {
        return Ok(samples);
    }
    let active = workers.max(1).min(frames.div_ceil(CORR_BLOCK_FRAMES).max(1));
    if active > 1 {
        let chunk_frames = frames.div_ceil(active);
        let chunk_samples = chunk_frames * channel_count;
        std::thread::scope(|scope| {
            let handles: Vec<_> = samples
                .chunks_mut(chunk_samples)
                .enumerate()
                .map(|(idx, dst)| {
                    let start_frame = idx * chunk_frames;
                    let local_frames = dst.len() / channel_count;
                    scope.spawn(move || {
                        trace.record();
                        for f in 0..local_frames {
                            let src_frame = start_frame + f;
                            let base = f * channel_count;
                            for c in 0..channel_count {
                                dst[base + c] = channels[c][src_frame] as f32;
                            }
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        trace.record();
        for f in 0..frames {
            let base = f * channel_count;
            for c in 0..channel_count {
                samples[base + c] = channels[c][f] as f32;
            }
        }
    }
    Ok(samples)
}

/// Deterministic fixed-block parallel correlation between two signals.
fn correlation_of_parallel(
    left: &[f64],
    right: &[f64],
    workers: usize,
    trace: ThreadTrace<'_>,
) -> f64 {
    let count = left.len().min(right.len());
    if count == 0 {
        return 0.0;
    }
    let num_blocks = count.div_ceil(CORR_BLOCK_FRAMES);
    let active = workers.max(1).min(num_blocks);
    let block_sums: Vec<(f64, f64, f64)> = if active > 1 {
        let blocks_per_worker = num_blocks.div_ceil(active);
        let parts: Vec<Vec<(f64, f64, f64)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..active)
                .map(|w| {
                    let b_start = w * blocks_per_worker;
                    let b_end = (b_start + blocks_per_worker).min(num_blocks);
                    scope.spawn(move || {
                        trace.record();
                        let mut local = Vec::with_capacity(b_end.saturating_sub(b_start));
                        for b in b_start..b_end {
                            let s = b * CORR_BLOCK_FRAMES;
                            let e = (s + CORR_BLOCK_FRAMES).min(count);
                            let mut lr = 0.0;
                            let mut ll = 0.0;
                            let mut rr = 0.0;
                            for i in s..e {
                                lr += left[i] * right[i];
                                ll += left[i] * left[i];
                                rr += right[i] * right[i];
                            }
                            local.push((lr, ll, rr));
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_default())
                .collect()
        });
        parts.into_iter().flatten().collect()
    } else {
        trace.record();
        (0..num_blocks)
            .map(|b| {
                let s = b * CORR_BLOCK_FRAMES;
                let e = (s + CORR_BLOCK_FRAMES).min(count);
                let mut lr = 0.0;
                let mut ll = 0.0;
                let mut rr = 0.0;
                for i in s..e {
                    lr += left[i] * right[i];
                    ll += left[i] * left[i];
                    rr += right[i] * right[i];
                }
                (lr, ll, rr)
            })
            .collect()
    };

    let mut sum_lr = 0.0;
    let mut sum_ll = 0.0;
    let mut sum_rr = 0.0;
    for (lr, ll, rr) in block_sums {
        sum_lr += lr;
        sum_ll += ll;
        sum_rr += rr;
    }
    if sum_ll <= 1e-12 || sum_rr <= 1e-12 {
        return 0.0;
    }
    (sum_lr / (sum_ll.sqrt() * sum_rr.sqrt())).clamp(-1.0, 1.0)
}

// ---------------------------------------------------------------------------
// The small measurements
// ---------------------------------------------------------------------------

fn high_pass(filter: &mut OnePole, input: f64) -> f64 {
    let low = filter.process(input);
    input - low
}

fn rms_dbfs(signal: &[f64]) -> f64 {
    if signal.is_empty() {
        return -120.0;
    }
    let sum: f64 = signal.iter().map(|value| value * value).sum();
    peak_dbfs((sum / signal.len() as f64).sqrt())
}

fn peak_of(channels: &[Vec<f64>]) -> f64 {
    let mut largest: f64 = 0.0;
    for channel in channels {
        for value in channel {
            largest = largest.max(value.abs());
        }
    }
    largest
}

fn peak_dbfs(value: f64) -> f64 {
    if value > 0.0 {
        20.0 * value.log10()
    } else {
        -120.0
    }
}

fn db_to_gain(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

fn round_to(value: f64, places: i32) -> f64 {
    let factor = 10f64.powi(places);
    (value * factor).round() / factor
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// The field a request carries as text, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The field a request carries as a path, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The field a request carries as a number, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} carries a number that is not finite")),
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a whole number, when it carries one.
fn count_of(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_u64() {
                Ok(Some(value))
            } else if let Some(value) = number.as_i64() {
                if value < 0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else {
                    Ok(Some(value as u64))
                }
            } else if let Some(value) = number.as_f64() {
                if !value.is_finite() {
                    Err(format!("{key} carries a number that is not finite"))
                } else if value < 0.0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else if value.fract() != 0.0 {
                    Err(format!("{key} carries {value}, which is not a whole number"))
                } else {
                    Ok(Some(value as u64))
                }
            } else {
                Err(format!("{key} carries a number that is not finite"))
            }
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a flag, when it carries one.
fn flag_of(input: &Value, key: &str, fallback: bool) -> R<bool> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(value) => Err(format!("{key} carries {value}, which is not a flag")),
    }
}

/// Refuse any key the operation does not read, naming every offending key.
fn refuse_unknown_keys(input: &Value) -> R<()> {
    let Some(map) = input.as_object() else {
        return Err("the request is not a JSON object".to_string());
    };
    let mut unknown = map
        .keys()
        .map(String::as_str)
        .filter(|key| !FIELDS.contains(key))
        .collect::<Vec<_>>();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    Err(format!(
        "Unknown surround_upmix field {}. It reads {}.",
        unknown.join(", "),
        FIELDS.join(", ")
    ))
}

/// Refuse a path that climbs out of its own directory, so a request cannot
/// reach outside the tree it names.
fn refuse_traversal(path: &Path, subject: &str) -> R<()> {
    crate::audio_io::refuse_parent_dir_segments(path, subject)
}

/// Refuse a number outside the range the engine accepts.
fn number_in_range(value: f64, key: &str, low: f64, high: f64) -> R<f64> {
    if !value.is_finite() {
        return Err(format!("{key} carries a number that is not finite"));
    }
    if value < low || value > high {
        return Err(format!(
            "{key} carries {value}, which is outside the range {low} to {high}"
        ));
    }
    Ok(value)
}

/// Read the surround a request names into a complete configuration.
fn config_of(input: &Value) -> R<UpmixConfig> {
    let mut config = UpmixConfig::default();

    if let Some(text) = text_of(input, "layout")? {
        config.layout = Layout::parse(&text)?;
    }
    if let Some(text) = text_of(input, "mode")? {
        config.mode = Mode::parse(&text).ok_or_else(|| {
            format!(
                "Unknown mode {text:?}. It reads {}.",
                Mode::ALL
                    .iter()
                    .map(|mode| mode.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    }
    if let Some(text) = text_of(input, "lfe_source")? {
        config.lfe_source = LfeSource::parse(&text).ok_or_else(|| {
            format!(
                "Unknown lfe_source {text:?}. It reads {}.",
                LfeSource::ALL
                    .iter()
                    .map(|source| source.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    }

    if let Some(value) = number_of(input, "center_extract")? {
        config.center_extract = number_in_range(value, "center_extract", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "center_gain_db")? {
        config.center_gain_db = number_in_range(value, "center_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "correlation_window_ms")? {
        config.correlation_window_ms =
            number_in_range(value, "correlation_window_ms", 1.0, 1_000.0)?;
    }
    if let Some(value) = number_of(input, "correlation_smooth_ms")? {
        config.correlation_smooth_ms =
            number_in_range(value, "correlation_smooth_ms", 0.1, 1_000.0)?;
    }
    if let Some(value) = number_of(input, "surround_level")? {
        config.surround_level = number_in_range(value, "surround_level", 0.0, 2.0)?;
    }
    if let Some(value) = number_of(input, "surround_width")? {
        config.surround_width = number_in_range(value, "surround_width", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "surround_delay_ms")? {
        config.surround_delay_ms = number_in_range(value, "surround_delay_ms", 0.0, 120.0)?;
    }
    if let Some(value) = number_of(input, "surround_side_gain")? {
        config.surround_side_gain = number_in_range(value, "surround_side_gain", 0.0, 4.0)?;
    }
    if let Some(value) = number_of(input, "surround_crossfeed")? {
        config.surround_crossfeed = number_in_range(value, "surround_crossfeed", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "ambience")? {
        config.ambience = number_in_range(value, "ambience", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "modulation_depth_ms")? {
        config.modulation_depth_ms =
            number_in_range(value, "modulation_depth_ms", 0.0, 100.0)?;
    }
    if let Some(value) = number_of(input, "modulation_hz")? {
        config.modulation_hz = number_in_range(value, "modulation_hz", 0.0, 20.0)?;
    }
    if let Some(value) = number_of(input, "surround_side_offset_ms")? {
        config.surround_side_offset_ms =
            number_in_range(value, "surround_side_offset_ms", 0.0, 100.0)?;
    }
    if let Some(value) = number_of(input, "back_delay_ms")? {
        config.back_delay_ms = number_in_range(value, "back_delay_ms", 0.0, 250.0)?;
    }
    if let Some(value) = number_of(input, "back_share")? {
        config.back_share = number_in_range(value, "back_share", 0.0, 2.0)?;
    }
    if let Some(value) = number_of(input, "height_delay_ms")? {
        config.height_delay_ms = number_in_range(value, "height_delay_ms", 0.0, 250.0)?;
    }
    if let Some(value) = number_of(input, "height_corner_hz")? {
        config.height_corner_hz = number_in_range(value, "height_corner_hz", 20.0, 20_000.0)?;
    }
    if let Some(value) = number_of(input, "height_front_share")? {
        config.height_front_share = number_in_range(value, "height_front_share", 0.0, 2.0)?;
    }
    if let Some(value) = number_of(input, "height_middle_share")? {
        config.height_middle_share = number_in_range(value, "height_middle_share", 0.0, 2.0)?;
    }
    if let Some(value) = number_of(input, "height_rear_share")? {
        config.height_rear_share = number_in_range(value, "height_rear_share", 0.0, 2.0)?;
    }
    if let Some(value) = number_of(input, "crossover_hz")? {
        config.crossover_hz = number_in_range(value, "crossover_hz", 20.0, 1_000.0)?;
    }
    if let Some(value) = number_of(input, "lfe_gain_db")? {
        config.lfe_gain_db = number_in_range(value, "lfe_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "sub_amount")? {
        config.sub_amount = number_in_range(value, "sub_amount", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "sub_fundamental_min_hz")? {
        config.sub_fundamental_min_hz =
            number_in_range(value, "sub_fundamental_min_hz", 15.0, 500.0)?;
    }
    if let Some(value) = number_of(input, "sub_fundamental_max_hz")? {
        config.sub_fundamental_max_hz =
            number_in_range(value, "sub_fundamental_max_hz", 20.0, 1_000.0)?;
    }
    if config.sub_fundamental_min_hz >= config.sub_fundamental_max_hz {
        return Err(format!(
            "sub_fundamental_min_hz ({}) must be strictly less than sub_fundamental_max_hz ({})",
            config.sub_fundamental_min_hz, config.sub_fundamental_max_hz
        ));
    }
    if let Some(value) = number_of(input, "sub_envelope_ms")? {
        config.sub_envelope_ms = number_in_range(value, "sub_envelope_ms", 1.0, 1_000.0)?;
    }
    if let Some(value) = number_of(input, "bass_rolloff_hz")? {
        config.bass_rolloff_hz = number_in_range(value, "bass_rolloff_hz", 20.0, 1_000.0)?;
    }
    if let Some(value) = number_of(input, "front_left_gain_db")? {
        config.front_left_gain_db = number_in_range(value, "front_left_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "front_right_gain_db")? {
        config.front_right_gain_db = number_in_range(value, "front_right_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "front_center_gain_db")? {
        config.front_center_gain_db =
            number_in_range(value, "front_center_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "surround_left_gain_db")? {
        config.surround_left_gain_db =
            number_in_range(value, "surround_left_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "surround_right_gain_db")? {
        config.surround_right_gain_db =
            number_in_range(value, "surround_right_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "back_gain_db")? {
        config.back_gain_db = number_in_range(value, "back_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "height_gain_db")? {
        config.height_gain_db = number_in_range(value, "height_gain_db", -60.0, 12.0)?;
    }
    if let Some(value) = number_of(input, "binaural_distance")? {
        config.binaural_distance = number_in_range(value, "binaural_distance", 0.25, 2.0)?;
    }
    if let Some(value) = number_of(input, "binaural_notch_depth")? {
        config.binaural_notch_depth = number_in_range(value, "binaural_notch_depth", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "peak_ceiling_db")? {
        config.peak_ceiling_db = number_in_range(value, "peak_ceiling_db", -24.0, 0.0)?;
    }
    if let Some(value) = number_of(input, "limiter_lookahead_ms")? {
        config.limiter_lookahead_ms =
            number_in_range(value, "limiter_lookahead_ms", 0.0, 100.0)?;
    }
    if let Some(value) = number_of(input, "limiter_release_ms")? {
        config.limiter_release_ms = number_in_range(value, "limiter_release_ms", 1.0, 5_000.0)?;
    }
    config.bass_management = flag_of(input, "bass_management", config.bass_management)?;
    config.binaural = flag_of(input, "binaural", config.binaural)?;
    config.limiter = flag_of(input, "limiter", config.limiter)?;

    Ok(config)
}

/// Read the whole request.
fn request_of(input: &Value) -> R<Request> {
    refuse_unknown_keys(input)?;

    let config = config_of(input)?;

    let mut sources = Vec::new();
    if let Some(text) = text_of(input, "source")? {
        sources.push(PathBuf::from(text));
    }
    if let Some(Value::Array(entries)) = input.get("sources") {
        for entry in entries {
            let text = entry.as_str().ok_or_else(|| {
                "the sources list carries an entry that is not a path".to_string()
            })?;
            sources.push(PathBuf::from(text));
        }
    }
    if sources.is_empty() {
        return Err("the request carries no source".to_string());
    }
    let output = path_of(input, "output")?;
    let output_directory = path_of(input, "output_directory")?;
    if output.is_some() && output_directory.is_some() {
        return Err("the request carries both output and output_directory".to_string());
    }
    if output.is_none() && output_directory.is_none() && sources.len() > 1 {
        return Err(
            "a batch of several sources needs output_directory, or one output for one source"
                .to_string(),
        );
    }

    let format = text_of(input, "format")?;
    let resolved_format = match format.as_deref() {
        Some(raw) => AudioFormat::parse_option(raw)?,
        None => None,
    };
    let name_template = text_of(input, "name_template")?.unwrap_or_else(|| "{name}".to_owned());
    let bitrate_kbps = count_of(input, "bitrate_kbps")?.unwrap_or(192) as u32;
    let workers = match count_of(input, "workers")? {
        Some(value) => usize::try_from(value)
            .map_err(|_| format!("workers carries {value}, which exceeds host addressable range"))?,
        None => 0,
    };
    let resource_mode = match text_of(input, "resource_mode")? {
        None => None,
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => None,
            "standard" => Some(ResourceMode::Standard),
            "performance" => Some(ResourceMode::Performance),
            "yolo" => Some(ResourceMode::Yolo),
            _ => {
                return Err(format!(
                    "Unknown resource_mode {raw:?}. It reads auto, standard, performance, yolo."
                ))
            }
        },
    };
    let track = match count_of(input, "track")? {
        Some(value) => Some(value as usize),
        None => None,
    };

    Ok(Request {
        sources,
        output,
        output_directory,
        report: path_of(input, "report")?,
        name_template,
        config,
        track,
        format,
        resolved_format,
        bitrate_kbps,
        overwrite: flag_of(input, "overwrite", false)?,
        strip_metadata: flag_of(input, "strip_metadata", false)?,
        workers,
        resource_mode,
    })
}

/// The output path of one source.
fn output_for(source: &Path, request: &Request) -> R<PathBuf> {
    if request.sources.len() == 1 {
        if let Some(output) = &request.output {
            return Ok(output.clone());
        }
    }
    let directory = request
        .output_directory
        .as_ref()
        .ok_or_else(|| "the batch carries no output directory".to_string())?;
    let stem = source
        .file_stem()
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("{} carries no file name", source.display()))?;
    let extension = request
        .resolved_format
        .map(|format| format.extension())
        .unwrap_or_else(|| {
            source
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or("wav")
        });
    let name = request.name_template.replace("{name}", stem);
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!(
            "the name template renders {name:?} for {}, which is not one file name",
            source.display()
        ));
    }
    Ok(directory.join(format!("{name}.{extension}")))
}

/// Write the report as one JSON document.
fn write_report(path: &Path, document: &Value) -> R<()> {
    refuse_traversal(path, "report")?;
    if path.exists() || path.symlink_metadata().is_ok() {
        return Err(format!(
            "the report must be a new path: {} already exists or is a dangling symlink",
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create the report directory: {error}"))?;
        }
    }
    let text = serde_json::to_string_pretty(document)
        .map_err(|error| format!("Cannot render the report: {error}"))?;
    std::fs::write(path, format!("{text}\n"))
        .map_err(|error| format!("Cannot write the report: {error}"))
}

/// The effective worker budget of the request.
fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    if requested > 0 {
        requested
    } else {
        policy.runtime_limits().parallel_encodes.max(1)
    }
}

/// Resolve an optional per-request `resource_mode` into a `BudgetPolicy`
/// without mutating global `memory_budget` state.
pub fn resolve_resource_policy(resource_mode: Option<ResourceMode>) -> BudgetPolicy {
    match resource_mode {
        Some(mode) => crate::memory_budget::system_policy_for(mode),
        None => crate::memory_budget::shared_system_policy(),
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Lightweight header-only WAV/RF64 probe so `process_source` can account for
/// full-program decode and upmix memory before reading audio bytes into RAM.
struct WaveHeaderInfo {
    sample_rate: u32,
    channels: usize,
    frames: usize,
    data_bytes: u64,
}

fn probe_wave_header(path: &Path) -> Option<WaveHeaderInfo> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 12];
    file.read_exact(&mut head).ok()?;
    let is_rf64 = &head[0..4] == b"RF64";
    if (!is_rf64 && &head[0..4] != b"RIFF") || &head[8..12] != b"WAVE" {
        return None;
    }
    let mut ds64_data_size: Option<u64> = None;
    let mut fmt_info: Option<(u16, usize, u32, u16)> = None;
    let mut data_bytes: Option<u64> = None;
    loop {
        let mut chunk = [0u8; 8];
        if file.read_exact(&mut chunk).is_err() {
            break;
        }
        let raw_size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let size = if is_rf64 && &chunk[0..4] == b"data" && raw_size == u32::MAX {
            ds64_data_size?
        } else {
            u64::from(raw_size)
        };
        let pad = size & 1;
        match &chunk[0..4] {
            b"ds64" if size >= 28 && size <= 64 * 1024 => {
                let mut body = vec![0u8; size as usize];
                file.read_exact(&mut body).ok()?;
                ds64_data_size = Some(u64::from_le_bytes([
                    body[8], body[9], body[10], body[11], body[12], body[13], body[14], body[15],
                ]));
                if pad == 1 {
                    let _ = file.seek(SeekFrom::Current(1));
                }
            }
            b"fmt " if size >= 16 && size <= 64 * 1024 => {
                let mut body = vec![0u8; size as usize];
                file.read_exact(&mut body).ok()?;
                let mut code = u16::from_le_bytes([body[0], body[1]]);
                let channels = usize::from(u16::from_le_bytes([body[2], body[3]]));
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                let bits = u16::from_le_bytes([body[14], body[15]]);
                if code == 0xfffe && body.len() >= 26 {
                    code = u16::from_le_bytes([body[24], body[25]]);
                }
                fmt_info = Some((code, channels, rate, bits));
                if pad == 1 {
                    let _ = file.seek(SeekFrom::Current(1));
                }
            }
            b"data" => {
                data_bytes = Some(size);
                if fmt_info.is_some() {
                    break;
                }
                file.seek(SeekFrom::Current((size + pad) as i64)).ok()?;
            }
            _ => {
                file.seek(SeekFrom::Current((size + pad) as i64)).ok()?;
            }
        }
        if fmt_info.is_some() && data_bytes.is_some() {
            break;
        }
    }
    let (code, channels, rate, bits) = fmt_info?;
    let data_bytes = data_bytes?;
    if channels == 0 || rate == 0 {
        return None;
    }
    let stride: u64 = match (code, bits) {
        (1, 8) => 1,
        (1, 16) => 2,
        (1, 24) => 3,
        (1, 32) | (3, 32) => 4,
        (3, 64) => 8,
        _ => return None,
    };
    let frame_bytes = stride.checked_mul(channels as u64)?;
    let frames = usize::try_from(data_bytes / frame_bytes).ok()?;
    Some(WaveHeaderInfo {
        sample_rate: rate,
        channels,
        frames,
        data_bytes,
    })
}

fn media_program_resident_bytes(program: &MediaProgram) -> u64 {
    let audio_bytes: u64 = program.audio.iter().fold(0u64, |acc, track| {
        acc.saturating_add(
            (track.samples.len() as u64).saturating_mul(std::mem::size_of::<f32>() as u64),
        )
    });
    let compressed_video_bytes: u64 = program
        .video_compressed
        .as_ref()
        .map(|v| {
            v.samples
                .iter()
                .fold(v.config_record.len() as u64, |acc, s| {
                    acc.saturating_add(s.len() as u64)
                })
        })
        .unwrap_or(0);
    let decoded_video_bytes: u64 = program
        .video_decoded
        .as_ref()
        .map(|v| {
            v.frames
                .iter()
                .fold(0u64, |acc, f| acc.saturating_add(f.len() as u64))
        })
        .unwrap_or(0);
    audio_bytes
        .saturating_add(compressed_video_bytes)
        .saturating_add(decoded_video_bytes)
}

/// Upmix every source the request names.
///
/// The delivery is written beside the source under a new name, so a source
/// is never replaced by its own upmix.
fn process_source(
    source: &Path,
    output: &Path,
    request: &Request,
    policy: &BudgetPolicy,
    total_workers: usize,
    per_file_workers: usize,
) -> R<(Value, UpmixReport)> {
    refuse_traversal(source, "source")?;
    refuse_traversal(output, "output")?;
    if source == output {
        return Err(format!(
            "the output must not be the source: {} is the programme itself",
            source.display()
        ));
    }
    if output.exists() && !request.overwrite {
        return Err(format!(
            "the output must be a new path: {} already exists; name another output or set `overwrite`",
            output.display()
        ));
    }

    // Account for decode memory BEFORE reading the full source into RAM.
    let mut peak_accounted_bytes = 0u64;
    let mut source_lease: Option<DispatchLease> = None;
    if let Ok(meta) = std::fs::metadata(source) {
        let file_bytes = meta.len();
        if let Some(info) = probe_wave_header(source) {
            let decoded_bytes = (info.frames as u64)
                .saturating_mul(info.channels as u64)
                .saturating_mul(std::mem::size_of::<f32>() as u64);
            let decode_peak_bytes = file_bytes
                .saturating_add(info.data_bytes)
                .saturating_add(decoded_bytes);
            if info.frames > 0 {
                let est_apply = estimate_working_bytes(
                    info.frames,
                    info.channels,
                    info.sample_rate,
                    &request.config,
                    true,
                )?;
                let preflight = decode_peak_bytes.max(est_apply);
                let _preflight_check =
                    reserve_for_policy(policy, preflight, "full-programme surround upmix")?;
                peak_accounted_bytes = peak_accounted_bytes.max(preflight);
            }
            source_lease = reserve_for_policy(policy, decode_peak_bytes, "source decode")?;
            peak_accounted_bytes = peak_accounted_bytes.max(decode_peak_bytes);
        } else if file_bytes > 0 {
            source_lease = reserve_for_policy(policy, file_bytes, "source decode")?;
            peak_accounted_bytes = peak_accounted_bytes.max(file_bytes);
        }
    }

    let mut program = audio_io::read_media(source)?;
    let decoded_program_bytes = media_program_resident_bytes(&program);
    resize_lease(
        &mut source_lease,
        policy,
        decoded_program_bytes,
        "decoded programme residency",
    )?;
    peak_accounted_bytes = peak_accounted_bytes.max(decoded_program_bytes);

    if program.audio.is_empty() {
        return Err(format!("{} carries no decodable audio track", source.display()));
    }
    let index = request.track.unwrap_or(0);
    if index >= program.audio.len() {
        return Err(format!(
            "{} carries {} audio tracks, so track {index} does not exist",
            source.display(),
            program.audio.len()
        ));
    }
    // Retain only the selected audio track and release any other tracks/video.
    let track = program.audio.swap_remove(index);
    drop(program);

    let track_bytes = (track.samples.len() as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64);
    resize_lease(
        &mut source_lease,
        policy,
        track_bytes,
        "retained source track",
    )?;
    let source_pcm_bits = track.source_pcm_bits;

    let (mut upmixed, mut output_lease, apply_peak_bytes) = apply_leased(
        &track,
        &request.config,
        policy,
        per_file_workers,
        false,
        ThreadTrace::none(),
    )?;
    peak_accounted_bytes = peak_accounted_bytes.max(track_bytes.saturating_add(apply_peak_bytes));

    // Drop the decoded input track and its lease before allocating output
    // serialization buffers.
    drop(track);
    drop(source_lease);

    let output_sample_bytes = (upmixed.samples.len() as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64);
    // Account for `delivery`, `write_media`'s internal track clone, and
    // encoded output / verification buffers retained during `write_media`.
    let write_peak_bytes = output_sample_bytes
        .saturating_mul(3)
        .saturating_add(256);
    resize_lease(
        &mut output_lease,
        policy,
        write_peak_bytes,
        "delivery serialization",
    )?;
    peak_accounted_bytes = peak_accounted_bytes.max(write_peak_bytes);

    upmixed.report.resource_mode = policy.mode.key().to_owned();
    upmixed.report.workers = total_workers;
    upmixed.report.processing_workers = per_file_workers;
    upmixed.report.memory_budget_bytes = peak_accounted_bytes;

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create the output directory: {error}"))?;
        }
    }
    let mut delivery_track = Soundtrack::new(
        upmixed.report.sample_rate,
        upmixed.channels,
        upmixed.samples,
    );
    delivery_track.source_pcm_bits = source_pcm_bits;
    delivery_track.channel_mask = Some(upmixed.channel_mask);
    if request.strip_metadata {
        delivery_track.name = String::new();
        delivery_track.language = *b"und";
    }
    let delivery = MediaProgram::audio_only(vec![delivery_track]);
    // The writer refuses to touch a path that already stands there, so a
    // delivery that is asked to replace one is written beside it and moved
    // into place once it is complete.
    let staging = if output.exists() {
        let stem = output
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("delivery");
        let extension = output
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("");
        let mut staging = output.to_path_buf();
        if extension.is_empty() {
            staging.set_file_name(format!(".{stem}.upmix-staging"));
        } else {
            staging.set_file_name(format!(".{stem}.upmix-staging.{extension}"));
        }
        Some(staging)
    } else {
        None
    };
    let destination = staging.as_deref().unwrap_or(output);
    let receipt = audio_io::write_media(
        destination,
        &delivery,
        request.format.as_deref(),
        request.bitrate_kbps,
    )?;
    drop(delivery);
    drop(output_lease);
    if let Some(staging) = &staging {
        std::fs::rename(staging, output).map_err(|error| {
            format!(
                "Cannot move the finished delivery into {}: {error}",
                output.display()
            )
        })?;
    }
    let bytes = std::fs::metadata(output).map(|meta| meta.len()).unwrap_or(0);
    let document = json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "bytes": bytes,
        "format": receipt.format.extension(),
        "report": upmixed.report.to_json(),
    });
    Ok((document, upmixed.report))
}

/// Upmix every source the request names.
///
/// The effective worker budget is partitioned across files and per-file DSP
/// stages so both single-source runs and multi-file batches execute across
/// multiple CPU cores without oversubscription, and results assemble in
/// deterministic source order.
fn run_batch(request: &Request, policy: &BudgetPolicy) -> R<(Vec<(Value, UpmixReport)>, usize)> {
    let total = request.sources.len();
    let total_workers = effective_workers(request.workers, policy);
    let batch_workers = total_workers.clamp(1, total);
    let per_file_workers = (total_workers / batch_workers).max(1);

    if batch_workers <= 1 {
        let mut out = Vec::with_capacity(total);
        for source in &request.sources {
            let output = output_for(source, request)?;
            out.push(process_source(
                source,
                &output,
                request,
                policy,
                total_workers,
                per_file_workers,
            )?);
        }
        return Ok((out, total_workers));
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let batches: Vec<Vec<(usize, R<(Value, UpmixReport)>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..batch_workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if index >= total {
                            break;
                        }
                        let source = &request.sources[index];
                        let output = match output_for(source, request) {
                            Ok(output) => output,
                            Err(error) => {
                                mine.push((index, Err(error)));
                                continue;
                            }
                        };
                        mine.push((
                            index,
                            process_source(
                                source,
                                &output,
                                request,
                                policy,
                                total_workers,
                                per_file_workers,
                            ),
                        ));
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_default())
            .collect()
    });

    let mut ordered: Vec<Option<(Value, UpmixReport)>> = vec![None; total];
    for batch in batches {
        for (index, outcome) in batch {
            ordered[index] = Some(outcome?);
        }
    }
    Ok((
        ordered
            .into_iter()
            .map(|entry| entry.expect("every source produced a delivery"))
            .collect(),
        total_workers,
    ))
}

/// The operation the command line, the RPC surface and the settings panel
/// all call.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let policy = resolve_resource_policy(request.resource_mode);
    let (documents, workers) = run_batch(&request, &policy)?;

    let summary = json!({
        "processed": documents.len(),
        "action": "render",
        "layout": request.config.layout.name(),
        "mode": request.config.mode.name(),
        "resource_mode": policy.mode.key(),
        "workers": workers,
        "files": documents.into_iter().map(|(document, _)| document).collect::<Vec<_>>(),
    });
    if let Some(path) = &request.report {
        write_report(path, &summary)?;
    }
    Ok(summary)
}

// ---------------------------------------------------------------------------
// The saved defaults
// ---------------------------------------------------------------------------

/// Check the saved defaults of the operation against the engine.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown surround_upmix saved default field {key:?}. It reads {}.",
                SAVED_DEFAULT_FIELDS.join(", ")
            ));
        }
    }
    let config = config_of(&Value::Object(values.clone()))?;
    if config.layout.channels() < 2 {
        return Err("the layout carries fewer than two channels".to_string());
    }
    if config.mode == Mode::Passthrough && config.layout.channels() < 2 {
        return Err("the passthrough mode needs a layout of at least two channels".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stereo_tone(frames: usize, rate: u32) -> Soundtrack {
        let mut samples = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            let t = index as f64 / f64::from(rate);
            let left = (2.0 * PI * 440.0 * t).sin() * 0.5;
            let right = (2.0 * PI * 440.0 * t).sin() * 0.5;
            samples.push(left as f32);
            samples.push(right as f32);
        }
        Soundtrack::new(rate, 2, samples)
    }

    fn default_config() -> UpmixConfig {
        UpmixConfig::default()
    }

    #[test]
    fn layouts_read_their_speakers() {
        let layout = Layout::parse("5.1").expect("5.1 parses");
        assert_eq!(
            layout.speakers,
            vec![
                Speaker::FrontLeft,
                Speaker::FrontRight,
                Speaker::FrontCenter,
                Speaker::LowFrequency,
                Speaker::SurroundLeft,
                Speaker::SurroundRight,
            ]
        );
        assert_eq!(layout.channels(), 6);

        let layout = Layout::parse("7.1.4").expect("7.1.4 parses");
        assert_eq!(layout.channels(), 12);
        assert_eq!(layout.name(), "7.1.4");
        assert_eq!(
            layout.group(Group::Height).len(),
            4,
            "7.1.4 carries four height channels"
        );
    }

    #[test]
    fn unknown_layouts_are_refused() {
        for text in ["", "five", "5.2", "5.1.3", "9.1", "5.1.2.1"] {
            assert!(
                Layout::parse(text).is_err(),
                "{text:?} should not parse"
            );
        }
    }

    #[test]
    fn the_centre_takes_the_correlated_mid() {
        let track = stereo_tone(4_800, 48_000);
        let config = default_config();
        let upmixed = apply(&track, &config).expect("the upmix runs");
        assert_eq!(upmixed.channels, 6);
        assert_eq!(upmixed.report.output_frames, track.frames());
        assert_eq!(
            upmixed.report.source_frames,
            track.frames(),
            "the delivery keeps the frame count of the source"
        );
        assert!(
            upmixed.report.measured_correlation > 0.9,
            "a duplicated tone correlates: {}",
            upmixed.report.measured_correlation
        );
        assert!(
            upmixed.report.center_level_dbfs > -30.0,
            "the centre carries the dialogue: {}",
            upmixed.report.center_level_dbfs
        );
    }

    #[test]
    fn the_surround_pair_is_decorrelated() {
        let track = stereo_tone(48_000, 48_000);
        let mut config = default_config();
        config.mode = Mode::Dpl;
        let upmixed = apply(&track, &config).expect("the upmix runs");
        assert!(
            upmixed.report.measured_surround_correlation < 0.9,
            "the surround pair decorrelates: {}",
            upmixed.report.measured_surround_correlation
        );
    }

    #[test]
    fn the_limiter_holds_the_ceiling() {
        let track = stereo_tone(24_000, 48_000);
        let mut config = default_config();
        config.peak_ceiling_db = -3.0;
        config.limiter = true;
        let upmixed = apply(&track, &config).expect("the upmix runs");
        assert!(
            upmixed.report.output_peak_dbfs <= -2.99,
            "the ceiling holds: {}",
            upmixed.report.output_peak_dbfs
        );
    }

    #[test]
    fn the_binaural_renderer_folds_to_two_channels() {
        let track = stereo_tone(9_600, 48_000);
        let mut config = default_config();
        config.binaural = true;
        let upmixed = apply(&track, &config).expect("the upmix runs");
        assert_eq!(upmixed.channels, 2);
        assert_eq!(upmixed.report.output_frames, track.frames());
        assert_eq!(upmixed.report.channel_order, vec!["ear_left", "ear_right"]);
    }

    #[test]
    fn the_limiter_gain_never_passes_the_ceiling() {
        let ceiling = 0.5;
        let peaks: Vec<f64> = (0..2_000)
            .map(|index| if index == 1_000 { 1.0 } else { 0.1 })
            .collect();
        let gain = limiter_gain(&peaks, ceiling, 64, 128).expect("limiter gain");
        for index in 0..peaks.len() {
            assert!(
                gain[index] * peaks[index] <= ceiling + 1e-9,
                "frame {index} passes the ceiling: {}",
                gain[index] * peaks[index]
            );
        }
        assert!(
            gain.iter().all(|value| *value <= 1.0),
            "the gain never rises above unity"
        );
    }

    #[test]
    fn layout_channel_masks_match_requested_speakers_and_round_trip_in_wav() {
        let cases: &[(&str, usize, u32)] = &[
            ("2.0", 2, 0x0000_0003),
            ("2.1", 3, 0x0000_000B),
            ("3.0", 3, 0x0000_0007),
            ("3.1", 4, 0x0000_000F),
            ("4.0", 4, 0x0000_0603),
            ("4.1", 5, 0x0000_060B),
            ("5.0", 5, 0x0000_0607),
            ("5.1", 6, 0x0000_060F),
            ("6.0", 6, 0x0000_0707),
            ("6.1", 7, 0x0000_070F),
            ("7.0", 7, 0x0000_0637),
            ("7.1", 8, 0x0000_063F),
            ("5.1.2", 8, 0x0000_560F),
            ("5.1.4", 10, 0x0002_D60F),
            ("5.1.6", 12, 0x000E_D60F),
            ("7.1.2", 10, 0x0000_563F),
            ("7.1.4", 12, 0x0002_D63F),
            ("7.1.6", 14, 0x000E_D63F),
        ];
        for &(name, channels, expected_mask) in cases {
            let layout = Layout::parse(name).expect("layout parses");
            assert_eq!(layout.channels(), channels, "{name} channel count");
            let mask = layout.channel_mask();
            assert_eq!(
                mask, expected_mask,
                "{name} mask mismatch: got 0x{mask:08X}, expected 0x{expected_mask:08X}"
            );
            assert_eq!(
                mask.count_ones() as usize,
                channels,
                "{name} mask bit count must equal channel count"
            );
        }
        // Same-channel-count layouts must serialize distinct masks.
        assert_ne!(
            Layout::parse("7.1").unwrap().channel_mask(),
            Layout::parse("5.1.2").unwrap().channel_mask()
        );
        assert_ne!(
            Layout::parse("7.1.4").unwrap().channel_mask(),
            Layout::parse("5.1.6").unwrap().channel_mask()
        );

        // Verify Soundtrack + write_wave + read_wave preserves the requested layout mask.
        let dir = std::env::temp_dir().join(format!(
            "surround-upmix-mask-unit-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let source = stereo_tone(4_800, 48_000);
        for &(name, expected_mask) in &[
            ("5.1", 0x0000_060F),
            ("7.1", 0x0000_063F),
            ("5.1.2", 0x0000_560F),
            ("7.1.4", 0x0002_D63F),
        ] {
            let mut config = default_config();
            config.layout = Layout::parse(name).unwrap();
            let upmixed = apply(&source, &config).expect("upmix succeeds");
            assert_eq!(upmixed.channel_mask, expected_mask, "{name}");
            assert_eq!(upmixed.report.channel_mask, expected_mask, "{name}");

            let mut out_track = Soundtrack::new(48_000, upmixed.channels, upmixed.samples);
            out_track.channel_mask = Some(upmixed.channel_mask);
            let path = dir.join(format!("{name}.wav"));
            crate::audio_mastering::write_wave(
                &path,
                &out_track,
                crate::audio_mastering::WaveFormat::Float32,
            )
            .expect("write_wave succeeds");
            let read_back = crate::audio_mastering::read_wave(&path).expect("read_wave succeeds");
            assert_eq!(
                read_back.channel_mask,
                Some(expected_mask),
                "{name} WAV header must preserve requested dwChannelMask"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn standard_memory_budget_accounts_for_full_programme_and_yolo_lifts_ceiling() {
        let before_cfg = crate::memory_budget::shared_config();
        let track = stereo_tone(48_000, 48_000);
        let mut config = default_config();
        config.layout = Layout::parse("7.1.4").unwrap();

        let total_needed = estimate_working_bytes(
            track.frames(),
            track.channels,
            track.sample_rate,
            &config,
            true,
        )
        .expect("estimate computes");
        let raw_io = (track.samples.len() * std::mem::size_of::<f32>()
            + track.frames() * 12 * std::mem::size_of::<f32>()) as u64;
        assert!(
            total_needed > raw_io,
            "full-programme accounting ({total_needed}) must exceed raw input+output ({raw_io})"
        );

        let cap = crate::memory_budget::measure_system();
        // A Standard ceiling even 1 byte below the full working set must refuse before allocating.
        let tight_standard = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            0,
            crate::memory_budget::Ceiling::Bytes(total_needed.saturating_sub(1)),
        );
        let err = apply_with_policy(&track, &config, &tight_standard, 2)
            .expect_err("tight Standard ceiling must refuse before allocation");
        assert!(
            err.contains("memory") && err.contains("standard"),
            "refusal should name standard memory budget: {err}"
        );

        // An adequate Standard ceiling succeeds, holds a live lease matching the
        // retained output bytes, and releases cleanly on drop.
        let adequate_standard = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            0,
            crate::memory_budget::Ceiling::Bytes(total_needed.saturating_add(64 * 1024 * 1024)),
        );
        let (std_ok, std_lease, peak_bytes) = apply_leased(
            &track,
            &config,
            &adequate_standard,
            2,
            true,
            ThreadTrace::none(),
        )
        .expect("adequate Standard ceiling succeeds");
        assert_eq!(std_ok.report.resource_mode, "standard");
        assert_eq!(std_ok.report.memory_budget_bytes, total_needed);
        assert_eq!(peak_bytes, total_needed);
        let expected_output_bytes = (std_ok.samples.len() * std::mem::size_of::<f32>()) as u64;
        let lease = std_lease.expect("Standard mode holds a live DispatchLease for retained output");
        assert_eq!(
            lease.host_bytes(),
            expected_output_bytes,
            "retained lease must match exact retained output sample bytes"
        );
        assert!(
            crate::memory_budget::shared_reserved_host_bytes() >= expected_output_bytes,
            "live lease must be visible in shared_ledger"
        );
        drop(lease);

        // A per-request YOLO policy lifts the exact same tight ceiling without mutating global state.
        let yolo_over_tight = BudgetPolicy::with_ceiling(
            ResourceMode::Yolo,
            cap,
            0,
            crate::memory_budget::Ceiling::Bytes(64 * 1024),
        );
        let yolo_ok = apply_with_policy(&track, &config, &yolo_over_tight, 2)
            .expect("YOLO lifts software ceiling");
        assert_eq!(yolo_ok.report.resource_mode, "yolo");
        assert_eq!(yolo_ok.report.memory_budget_bytes, total_needed);
        assert_eq!(yolo_ok.samples, std_ok.samples);

        assert_eq!(resolve_resource_policy(Some(ResourceMode::Yolo)).mode, ResourceMode::Yolo);
        assert_eq!(
            resolve_resource_policy(Some(ResourceMode::Performance)).mode,
            ResourceMode::Performance
        );
        assert_eq!(
            resolve_resource_policy(Some(ResourceMode::Standard)).mode,
            ResourceMode::Standard
        );
        assert_eq!(
            crate::memory_budget::shared_config(),
            before_cfg,
            "per-request resource_mode must never mutate global memory_budget state"
        );
    }

    #[test]
    fn single_source_parallel_processing_uses_multiple_threads_and_is_bit_exact() {
        let track = stereo_tone(48_000, 48_000);
        let policy = crate::memory_budget::system_policy_for(ResourceMode::Yolo);

        // Verify explicit worker count is never clamped and YOLO auto uses all host cores.
        assert_eq!(effective_workers(64, &policy), 64);
        assert_eq!(
            effective_workers(0, &policy),
            crate::memory_budget::host_cpu_cores()
        );

        for (layout_name, binaural) in [("5.1", false), ("7.1.4", false), ("7.1", true)] {
            let mut config = default_config();
            config.layout = Layout::parse(layout_name).unwrap();
            config.binaural = binaural;
            config.lfe_source = LfeSource::Synthesize;

            // Serial run (workers = 1)
            let serial = {
                let seen = Mutex::new(std::collections::HashSet::new());
                let (out, _, _) = apply_leased(
                    &track,
                    &config,
                    &policy,
                    1,
                    true,
                    ThreadTrace::recording(&seen),
                )
                .expect("serial run");
                let count = seen.lock().unwrap_or_else(|e| e.into_inner()).len();
                assert_eq!(count, 1, "workers=1 must run on a single thread");
                out
            };

            // Parallel run (workers = 4)
            let parallel = {
                let seen = Mutex::new(std::collections::HashSet::new());
                let (out, _, _) = apply_leased(
                    &track,
                    &config,
                    &policy,
                    4,
                    true,
                    ThreadTrace::recording(&seen),
                )
                .expect("parallel run");
                let count = seen.lock().unwrap_or_else(|e| e.into_inner()).len();
                assert!(
                    count >= 2,
                    "single-source workers=4 must execute across multiple worker threads ({layout_name}, binaural={binaural}, observed {count})"
                );
                out
            };

            assert_eq!(serial.report.processing_workers, 1);
            assert_eq!(parallel.report.processing_workers, 4);
            assert_eq!(
                serial.samples, parallel.samples,
                "single-source parallel output must be bit-identical to serial ({layout_name}, binaural={binaural})"
            );
            assert_eq!(
                serial.report.measured_correlation,
                parallel.report.measured_correlation
            );
            assert_eq!(
                serial.report.measured_surround_correlation,
                parallel.report.measured_surround_correlation
            );
            assert_eq!(serial.report.output_peak_dbfs, parallel.report.output_peak_dbfs);
            assert_eq!(serial.report.channel_mask, parallel.report.channel_mask);
        }
    }

    #[test]
    fn passthrough_preserves_front_channels_and_silences_all_others() {
        let rate = 48_000u32;
        let frames = 9_600usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            let t = index as f64 / f64::from(rate);
            let l = (2.0 * PI * 220.0 * t).sin() * 0.35;
            let r = l + (2.0 * PI * 1_300.0 * t).sin() * 0.20;
            samples.push(l as f32);
            samples.push(r as f32);
        }
        let track = Soundtrack::new(rate, 2, samples);

        for layout_name in ["5.1", "7.1.4"] {
            let mut pt_cfg = default_config();
            pt_cfg.layout = Layout::parse(layout_name).unwrap();
            pt_cfg.mode = Mode::Passthrough;
            pt_cfg.lfe_source = LfeSource::Off;
            pt_cfg.bass_management = false;
            pt_cfg.limiter = false;

            let pt = apply(&track, &pt_cfg).expect("passthrough succeeds");
            let ch = pt.channels;
            assert_eq!(pt.report.mode, "passthrough");
            assert_eq!(pt.report.center_level_dbfs, -120.0);
            assert_eq!(pt.report.lfe_level_dbfs, -120.0);

            for f in 0..frames {
                let base = f * ch;
                assert!(
                    (pt.samples[base] - track.samples[f * 2]).abs() < 1e-6,
                    "{layout_name} FL must pass through untouched at frame {f}"
                );
                assert!(
                    (pt.samples[base + 1] - track.samples[f * 2 + 1]).abs() < 1e-6,
                    "{layout_name} FR must pass through untouched at frame {f}"
                );
                for c in 2..ch {
                    assert_eq!(
                        pt.samples[base + c],
                        0.0,
                        "{layout_name} non-front channel {c} must be silent in passthrough mode"
                    );
                }
            }

            // Even with default LFE/bass management enabled, passthrough must
            // still leave front channels intact and all non-front channels silent.
            let mut pt_default_cfg = default_config();
            pt_default_cfg.layout = Layout::parse(layout_name).unwrap();
            pt_default_cfg.mode = Mode::Passthrough;
            pt_default_cfg.limiter = false;
            let pt_default = apply(&track, &pt_default_cfg).expect("default passthrough succeeds");
            assert_eq!(
                pt_default.samples, pt.samples,
                "{layout_name} passthrough must not extract LFE or highpass fronts"
            );

            // Matrix mode must produce genuinely different audio with active center/surrounds.
            let mut mat_cfg = pt_cfg.clone();
            mat_cfg.mode = Mode::Matrix;
            let mat = apply(&track, &mat_cfg).expect("matrix succeeds");
            assert_ne!(
                pt.samples, mat.samples,
                "{layout_name} passthrough must differ from matrix"
            );
            assert!(
                mat.report.center_level_dbfs > -60.0,
                "{layout_name} matrix extracts center dialogue"
            );

            // Passthrough is bit-exact across serial and parallel worker counts.
            let policy = crate::memory_budget::system_policy_for(ResourceMode::Yolo);
            let pt_w1 = apply_with_policy(&track, &pt_cfg, &policy, 1).unwrap();
            let pt_w4 = apply_with_policy(&track, &pt_cfg, &policy, 4).unwrap();
            assert_eq!(pt_w1.samples, pt_w4.samples);
        }
    }

    #[test]
    fn configurable_dsp_parameters_change_rendered_audio() {
        let rate = 48_000u32;
        let frames = 24_000usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for index in 0..frames {
            let t = index as f64 / f64::from(rate);
            // Burst envelope on correlated dialogue + high air + low bass + stereo side
            let env = if (index / 2_400) % 2 == 0 { 1.0 } else { 0.25 };
            let low = 0.40 * (2.0 * PI * 80.0 * t).sin();
            let mid = 0.35 * env * (2.0 * PI * 440.0 * t).sin();
            let high = 0.25 * (2.0 * PI * 5_000.0 * t).sin();
            let side = 0.25 * (2.0 * PI * 1_100.0 * t).sin();
            samples.push((low + mid + high) as f32);
            samples.push((low + mid + high + side) as f32);
        }
        let track = Soundtrack::new(rate, 2, samples);

        let mut base = default_config();
        base.layout = Layout::parse("7.1.6").unwrap();
        base.lfe_source = LfeSource::Synthesize;
        base.peak_ceiling_db = -6.0;
        base.limiter = true;
        let baseline = apply(&track, &base).expect("baseline 7.1.6 renders");

        let mut cases: Vec<(&str, Box<dyn FnOnce(&mut UpmixConfig)>)> = vec![
            ("center_gain_db", Box::new(|c| c.center_gain_db = -12.0)),
            (
                "correlation_window_ms",
                Box::new(|c| c.correlation_window_ms = 5.0),
            ),
            (
                "correlation_smooth_ms",
                Box::new(|c| c.correlation_smooth_ms = 2.0),
            ),
            (
                "surround_side_gain",
                Box::new(|c| c.surround_side_gain = 1.8),
            ),
            (
                "modulation_depth_ms",
                Box::new(|c| c.modulation_depth_ms = 12.0),
            ),
            ("modulation_hz", Box::new(|c| c.modulation_hz = 4.5)),
            (
                "surround_side_offset_ms",
                Box::new(|c| c.surround_side_offset_ms = 9.0),
            ),
            ("back_delay_ms", Box::new(|c| c.back_delay_ms = 25.0)),
            ("back_share", Box::new(|c| c.back_share = 1.4)),
            ("height_delay_ms", Box::new(|c| c.height_delay_ms = 20.0)),
            ("height_corner_hz", Box::new(|c| c.height_corner_hz = 6_000.0)),
            ("height_front_share", Box::new(|c| c.height_front_share = 0.2)),
            ("height_middle_share", Box::new(|c| c.height_middle_share = 1.5)),
            ("height_rear_share", Box::new(|c| c.height_rear_share = 1.6)),
            (
                "limiter_lookahead_ms",
                Box::new(|c| c.limiter_lookahead_ms = 25.0),
            ),
            (
                "limiter_release_ms",
                Box::new(|c| c.limiter_release_ms = 400.0),
            ),
            (
                "sub_fundamental_min_hz",
                Box::new(|c| c.sub_fundamental_min_hz = 100.0),
            ),
            ("sub_envelope_ms", Box::new(|c| c.sub_envelope_ms = 250.0)),
        ];

        for (label, mutate) in cases.drain(..) {
            let mut cfg = base.clone();
            mutate(&mut cfg);
            let variant = apply(&track, &cfg).expect(label);
            let max_diff = baseline
                .samples
                .iter()
                .zip(variant.samples.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff > 1e-4,
                "DSP parameter {label} must audibly affect rendered samples (max_diff={max_diff})"
            );
        }

        // Verify binaural_notch_depth affects binaural output.
        let mut bin_base = default_config();
        bin_base.binaural = true;
        let b0 = apply(&track, &bin_base).expect("binaural default");
        let mut bin_mod = bin_base.clone();
        bin_mod.binaural_notch_depth = 0.0;
        let b1 = apply(&track, &bin_mod).expect("binaural zero notch");
        let bin_diff = b0
            .samples
            .iter()
            .zip(b1.samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            bin_diff > 1e-4,
            "binaural_notch_depth must affect binaural output (diff={bin_diff})"
        );

        // Verify sub_fundamental_min_hz >= sub_fundamental_max_hz is rejected.
        let invalid = json!({
            "sub_fundamental_min_hz": 180.0,
            "sub_fundamental_max_hz": 120.0,
        });
        let err = config_of(&invalid).expect_err("inverted sub search band must be refused");
        assert!(
            err.contains("sub_fundamental_min_hz") && err.contains("sub_fundamental_max_hz"),
            "{err}"
        );
    }
}
