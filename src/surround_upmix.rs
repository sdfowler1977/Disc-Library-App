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
use crate::memory_budget::{BudgetPolicy, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};

pub type R<T> = Result<T, String>;

const PI: f64 = std::f64::consts::PI;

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
    "surround_level",
    "surround_width",
    "surround_delay_ms",
    "surround_crossfeed",
    "ambience",
    "lfe_source",
    "crossover_hz",
    "lfe_gain_db",
    "sub_amount",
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
    "peak_ceiling_db",
    "limiter",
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
    "surround_level",
    "surround_width",
    "surround_delay_ms",
    "surround_crossfeed",
    "ambience",
    "lfe_source",
    "crossover_hz",
    "lfe_gain_db",
    "sub_amount",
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
    "peak_ceiling_db",
    "limiter",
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
    pub surround_level: f64,
    pub surround_width: f64,
    pub surround_delay_ms: f64,
    pub surround_crossfeed: f64,
    pub ambience: f64,
    pub lfe_source: LfeSource,
    pub crossover_hz: f64,
    pub lfe_gain_db: f64,
    pub sub_amount: f64,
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
    pub peak_ceiling_db: f64,
    pub limiter: bool,
}

impl Default for UpmixConfig {
    fn default() -> Self {
        Self {
            layout: Layout::parse("5.1").expect("the default layout parses"),
            mode: Mode::Dpl,
            center_extract: 0.5,
            center_gain_db: 0.0,
            surround_level: 0.35,
            surround_width: 0.6,
            surround_delay_ms: 12.0,
            surround_crossfeed: 0.25,
            ambience: AMBIENCE_SHARE,
            lfe_source: LfeSource::Extract,
            crossover_hz: 120.0,
            lfe_gain_db: -6.0,
            sub_amount: 0.35,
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
            peak_ceiling_db: -1.0,
            limiter: true,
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
    pub source_channels: usize,
    pub source_frames: usize,
    pub output_frames: usize,
    pub sample_rate: u32,
    pub mode: String,
    pub center_extract: f64,
    pub center_gain_db: f64,
    pub measured_correlation: f64,
    pub center_level_dbfs: f64,
    pub surround_level: f64,
    pub surround_width: f64,
    pub surround_delay_ms: f64,
    pub surround_crossfeed: f64,
    pub ambience: f64,
    pub measured_surround_correlation: f64,
    pub lfe_source: String,
    pub crossover_hz: f64,
    pub lfe_gain_db: f64,
    pub lfe_level_dbfs: f64,
    pub sub_fundamental_hz: Option<f64>,
    pub sub_level_dbfs: f64,
    pub bass_management: bool,
    pub bass_rolloff_hz: f64,
    pub channel_gains_db: Map<String, Value>,
    pub channel_groups: Map<String, Value>,
    pub binaural: bool,
    pub binaural_distance: f64,
    pub binaural_channels: usize,
    pub peak_ceiling_db: f64,
    pub limiter: bool,
    pub input_peak_dbfs: f64,
    pub output_peak_dbfs: f64,
    pub limiter_reduction_db: f64,
    pub resource_mode: String,
    pub workers: usize,
}

impl UpmixReport {
    /// The report as the JSON document the operation writes.
    pub fn to_json(&self) -> Value {
        json!({
            "layout": self.layout,
            "channels": self.channels,
            "channel_order": self.channel_order,
            "source_channels": self.source_channels,
            "source_frames": self.source_frames,
            "output_frames": self.output_frames,
            "sample_rate": self.sample_rate,
            "mode": self.mode,
            "center_extract": self.center_extract,
            "center_gain_db": self.center_gain_db,
            "measured_correlation": self.measured_correlation,
            "center_level_dbfs": self.center_level_dbfs,
            "surround_level": self.surround_level,
            "surround_width": self.surround_width,
            "surround_delay_ms": self.surround_delay_ms,
            "surround_crossfeed": self.surround_crossfeed,
            "ambience": self.ambience,
            "measured_surround_correlation": self.measured_surround_correlation,
            "lfe_source": self.lfe_source,
            "crossover_hz": self.crossover_hz,
            "lfe_gain_db": self.lfe_gain_db,
            "lfe_level_dbfs": self.lfe_level_dbfs,
            "sub_fundamental_hz": self.sub_fundamental_hz,
            "sub_level_dbfs": self.sub_level_dbfs,
            "bass_management": self.bass_management,
            "bass_rolloff_hz": self.bass_rolloff_hz,
            "channel_gains_db": self.channel_gains_db,
            "channel_groups": self.channel_groups,
            "binaural": self.binaural,
            "binaural_distance": self.binaural_distance,
            "binaural_channels": self.binaural_channels,
            "peak_ceiling_db": self.peak_ceiling_db,
            "limiter": self.limiter,
            "input_peak_dbfs": self.input_peak_dbfs,
            "output_peak_dbfs": self.output_peak_dbfs,
            "limiter_reduction_db": self.limiter_reduction_db,
            "resource_mode": self.resource_mode,
            "workers": self.workers,
        })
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

/// A running estimate of the correlation between the two source channels.
///
/// The centre gate follows this estimate: a programme that is the same in
/// both ears carries dialogue, and a programme that differs between the
/// ears carries the wide parts of a mix.
#[derive(Debug, Clone)]
struct Correlation {
    window: usize,
    left: Vec<f64>,
    right: Vec<f64>,
    index: usize,
    filled: usize,
    smoothed: f64,
    smoothing: f64,
}

impl Correlation {
    fn new(rate: u32) -> Self {
        let window = ((CORRELATION_WINDOW_MS / 1000.0) * f64::from(rate)).round() as usize;
        Self {
            window: window.max(8),
            left: vec![0.0; window.max(8)],
            right: vec![0.0; window.max(8)],
            index: 0,
            filled: 0,
            smoothed: 0.0,
            smoothing: (-1.0 / ((CORRELATION_SMOOTH_MS / 1000.0) * f64::from(rate))).exp(),
        }
    }

    /// The correlation between the two channels at this sample.
    fn process(&mut self, left: f64, right: f64) -> f64 {
        self.left[self.index] = left;
        self.right[self.index] = right;
        self.index += 1;
        if self.index >= self.window {
            self.index = 0;
        }
        self.filled = (self.filled + 1).min(self.window);

        let mut sum_lr = 0.0;
        let mut sum_ll = 0.0;
        let mut sum_rr = 0.0;
        for offset in 0..self.filled {
            let position = (self.index + self.window - 1 - offset) % self.window;
            let a = self.left[position];
            let b = self.right[position];
            sum_lr += a * b;
            sum_ll += a * a;
            sum_rr += b * b;
        }
        let raw = if sum_ll > 1e-12 && sum_rr > 1e-12 {
            (sum_lr / (sum_ll.sqrt() * sum_rr.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if self.filled == 1 {
            // The first estimate seeds the gate, so the programme does not
            // open with the centre closed.
            self.smoothed = raw;
            return self.smoothed;
        }
        self.smoothed = raw + self.smoothing * (self.smoothed - raw);
        self.smoothed
    }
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
fn limiter_gain(peaks: &[f64], ceiling: f64, lookahead: usize, release: usize) -> Vec<f64> {
    let count = peaks.len();
    let mut gain = vec![1.0; count];
    if count == 0 || ceiling <= 0.0 {
        return gain;
    }
    let lookahead = lookahead.max(1);

    // The peak of every window that starts at a frame.
    let window_peak = forward_window_max(peaks, lookahead);
    // The gain the ceiling asks for at every frame.
    for (index, slot) in gain.iter_mut().enumerate() {
        let peak = window_peak[index];
        if peak > ceiling {
            *slot = ceiling / peak;
        }
    }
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
    let smoothed = forward_window_min(&gain, lookahead);
    for (index, slot) in gain.iter_mut().enumerate() {
        *slot = smoothed[index];
    }
    gain
}

/// The largest value in every window of `window` samples that starts at a
/// frame.
fn forward_window_max(values: &[f64], window: usize) -> Vec<f64> {
    let count = values.len();
    let mut out = vec![0.0; count];
    if count == 0 {
        return out;
    }
    let window = window.max(1);
    let reversed: Vec<f64> = values.iter().rev().copied().collect();
    let windowed = backward_window_extreme(&reversed, window, true);
    for index in 0..count {
        out[index] = windowed[count - 1 - index];
    }
    out
}

/// The smallest value in every window of `window` samples that starts at a
/// frame.
fn forward_window_min(values: &[f64], window: usize) -> Vec<f64> {
    let count = values.len();
    let mut out = vec![0.0; count];
    if count == 0 {
        return out;
    }
    let window = window.max(1);
    let reversed: Vec<f64> = values.iter().rev().copied().collect();
    let windowed = backward_window_extreme(&reversed, window, false);
    for index in 0..count {
        out[index] = windowed[count - 1 - index];
    }
    out
}

/// The extreme of the window that ends at every frame of a reversed
/// series, which reads the window that starts at every frame of the
/// series itself.
fn backward_window_extreme(values: &[f64], window: usize, largest: bool) -> Vec<f64> {
    let count = values.len();
    let mut out = vec![0.0; count];
    let mut queue: VecDeque<usize> = VecDeque::new();
    for index in 0..count {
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
            if front + window <= index {
                queue.pop_front();
            } else {
                break;
            }
        }
        if let Some(&front) = queue.front() {
            out[index] = values[front];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The sub octave generator
// ---------------------------------------------------------------------------

/// The fundamental of the low band, in hertz.
///
/// The search reads the decimated low band, so the lags it walks are the
/// ones the fundamental lives in, and the peak of the normalised
/// autocorrelation names the period.
fn detect_fundamental(band: &[f64], rate: u32) -> Option<f64> {
    if band.len() < SUB_WINDOW * 2 {
        return None;
    }
    let decimated_rate = f64::from(rate) / SUB_DECIMATION as f64;
    let lowest_lag = (decimated_rate / SUB_FUNDAMENTAL_MAX_HZ).floor() as usize;
    let highest_lag = (decimated_rate / SUB_FUNDAMENTAL_MIN_HZ).ceil() as usize;
    if highest_lag <= lowest_lag || highest_lag >= SUB_WINDOW {
        return None;
    }
    let mut best_lag = lowest_lag;
    let mut best_score = 0.0;
    for start in (0..band.len().saturating_sub(SUB_WINDOW * SUB_DECIMATION)).step_by(SUB_WINDOW) {
        let mut decimated = Vec::with_capacity(SUB_WINDOW);
        let mut index = start;
        while decimated.len() < SUB_WINDOW && index < band.len() {
            let mut sum = 0.0;
            for tap in 0..SUB_DECIMATION {
                if index + tap < band.len() {
                    sum += band[index + tap];
                }
            }
            decimated.push(sum / SUB_DECIMATION as f64);
            index += SUB_DECIMATION;
        }
        if decimated.len() < SUB_WINDOW {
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
            for offset in 0..SUB_WINDOW - lag {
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
fn band_envelope(band: &[f64], rate: u32) -> Vec<f64> {
    let window = ((SUB_ENVELOPE_MS / 1000.0) * f64::from(rate)).round() as usize;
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
// The upmixer
// ---------------------------------------------------------------------------

/// One upmixed programme.
#[derive(Debug, Clone)]
pub struct Upmixed {
    pub samples: Vec<f32>,
    pub channels: usize,
    pub report: UpmixReport,
}

/// Turn a mono or stereo programme into the layout the request names.
///
/// The programme is read into a mid and a side, the correlated part of
/// the mid is extracted into the centre, the side is steered into the
/// surround pair, and the surround pair is delayed against the front so
/// the two fields do not collapse into one image. The low band leaves the
/// other channels for the low frequency channel, and the sum of every
/// channel is held inside the ceiling.
pub fn apply(track: &Soundtrack, config: &UpmixConfig) -> R<Upmixed> {
    let rate = track.sample_rate;
    let frames = track.frames();
    let source_channels = track.channels.max(1);
    if frames == 0 {
        return Err("the programme carries no audio frames".to_string());
    }

    // The source as two channels. A programme that already carries more
    // than two channels is folded to stereo by the channel mapping the
    // product already uses, so the downmix stays one behaviour.
    let (left, right) = source_stereo(track)?;

    let mut correlation = Correlation::new(rate);
    let mut mid = Vec::with_capacity(frames);
    let mut side = Vec::with_capacity(frames);
    let mut gate = Vec::with_capacity(frames);
    for index in 0..frames {
        let l = left[index];
        let r = right[index];
        mid.push((l + r) * 0.5);
        side.push((l - r) * 0.5);
        gate.push(correlation.process(l, r).max(0.0));
    }
    // The report carries how correlated the programme is, measured over the
    // whole programme rather than over the settling of the gate.
    let measured_correlation = correlation_of(&left, &right);

    // The centre takes the correlated mid, and the front gives it up.
    let center_mix = config.center_extract;
    let mut center = Vec::with_capacity(frames);
    let mut front_left = Vec::with_capacity(frames);
    let mut front_right = Vec::with_capacity(frames);
    for index in 0..frames {
        let extracted = center_mix * gate[index] * mid[index];
        center.push(extracted);
        front_left.push(left[index] - extracted * 0.5);
        front_right.push(right[index] - extracted * 0.5);
    }

    // The surround matrix steers the side into the pair and carries a
    // share of the mid as ambience.
    let mut surround_left = Vec::with_capacity(frames);
    let mut surround_right = Vec::with_capacity(frames);
    for index in 0..frames {
        let positive = side[index].max(0.0);
        let negative = (-side[index]).max(0.0);
        let ambience = config.ambience * mid[index];
        surround_left.push(
            config.surround_level
                * (SIDE_GAIN * positive + config.surround_crossfeed * negative + ambience),
        );
        surround_right.push(
            config.surround_level
                * (SIDE_GAIN * negative + config.surround_crossfeed * positive + ambience),
        );
    }

    // The decorrelator delays the surround pair against the front.
    let (mut surround_left, mut surround_right) = match config.mode {
        Mode::Dpl => decorrelate(
            surround_left,
            surround_right,
            rate,
            config.surround_delay_ms,
            config.surround_width,
        ),
        Mode::Matrix | Mode::Passthrough => (surround_left, surround_right),
    };

    // The back channels sit behind the surround channels.
    let back_delay = ((BACK_DELAY_MS / 1000.0) * f64::from(rate)).round() as usize;
    let mut back_left = Vec::with_capacity(frames);
    let mut back_right = Vec::with_capacity(frames);
    {
        let mut delay_left = FractionalDelay::new(back_delay + 4);
        let mut delay_right = FractionalDelay::new(back_delay + 4);
        for index in 0..frames {
            back_left.push(delay_left.process(surround_left[index], back_delay as f64) * BACK_SHARE);
            back_right.push(delay_right.process(surround_right[index], back_delay as f64) * BACK_SHARE);
        }
    }
    let mut back_center = Vec::with_capacity(frames);
    for index in 0..frames {
        back_center.push((back_left[index] + back_right[index]) * 0.5);
    }

    // The height channels carry the high band of the programme.
    let height_delay = ((HEIGHT_DELAY_MS / 1000.0) * f64::from(rate)).round() as usize;
    let mut height_front = Vec::with_capacity(frames);
    let mut height_middle = Vec::with_capacity(frames);
    let mut height_rear = Vec::with_capacity(frames);
    {
        let mut air_filter = OnePole::lowpass(rate, HEIGHT_CORNER_HZ);
        let mut delay = FractionalDelay::new(height_delay + 4);
        let mut middle_delay = FractionalDelay::new(height_delay + 4);
        let mut rear_delay = FractionalDelay::new(height_delay + 4);
        for index in 0..frames {
            let air = high_pass(&mut air_filter, mid[index]);
            height_front.push(delay.process(air, height_delay as f64) * HEIGHT_FRONT_SHARE);
            height_middle.push(middle_delay.process(air, height_delay as f64) * HEIGHT_MIDDLE_SHARE);
            height_rear.push(rear_delay.process(air, height_delay as f64) * HEIGHT_REAR_SHARE);
        }
    }

    // The low frequency channel takes the low band of the programme.
    let low_band = match config.lfe_source {
        LfeSource::Off => vec![0.0; frames],
        LfeSource::Extract | LfeSource::Synthesize => {
            let mut filter = OnePole::lowpass(rate, config.crossover_hz);
            mid.iter().map(|value| filter.process(*value)).collect()
        }
    };
    let mut sub_fundamental = None;
    let mut sub_level = vec![0.0; frames];
    if config.lfe_source == LfeSource::Synthesize {
        let fundamental = detect_fundamental(&low_band, rate);
        sub_fundamental = fundamental.map(|value| value * 0.5);
        if let Some(sub_hz) = sub_fundamental {
            let envelope = band_envelope(&low_band, rate);
            let mut phase: f64 = 0.0;
            let step = 2.0 * PI * sub_hz / f64::from(rate);
            for index in 0..frames {
                let amplitude = envelope[index] * config.sub_amount * 0.5;
                sub_level[index] = amplitude * phase.sin();
                phase += step;
                if phase > 2.0 * PI {
                    phase -= 2.0 * PI;
                }
            }
        }
    }
    let lfe: Vec<f64> = low_band
        .iter()
        .zip(sub_level.iter())
        .map(|(band, sub)| band + sub)
        .collect();

    // Bass management takes the low band out of the channels that are not
    // the low frequency channel, so the sub is heard once.
    if config.bass_management && config.lfe_source != LfeSource::Off {
        let mut front_left_filter = HighPass::new(rate, config.bass_rolloff_hz);
        let mut front_right_filter = HighPass::new(rate, config.bass_rolloff_hz);
        let mut center_filter = HighPass::new(rate, config.bass_rolloff_hz);
        let mut surround_left_filter = HighPass::new(rate, config.bass_rolloff_hz);
        let mut surround_right_filter = HighPass::new(rate, config.bass_rolloff_hz);
        for index in 0..frames {
            front_left[index] = front_left_filter.process(front_left[index]);
            front_right[index] = front_right_filter.process(front_right[index]);
            center[index] = center_filter.process(center[index]);
            surround_left[index] = surround_left_filter.process(surround_left[index]);
            surround_right[index] = surround_right_filter.process(surround_right[index]);
        }
    }

    // The buses of the layout, each with its own gain.
    let mut buses: Vec<(Speaker, Vec<f64>)> = Vec::new();
    for speaker in config.layout.speakers.iter().copied() {
        let signal = match speaker {
            Speaker::FrontLeft => front_left.clone(),
            Speaker::FrontRight => front_right.clone(),
            Speaker::FrontCenter => center.clone(),
            Speaker::LowFrequency => lfe.clone(),
            Speaker::SurroundLeft => surround_left.clone(),
            Speaker::SurroundRight => surround_right.clone(),
            Speaker::BackLeft => back_left.clone(),
            Speaker::BackRight => back_right.clone(),
            Speaker::BackCenter => back_center.clone(),
            Speaker::HeightFrontLeft | Speaker::HeightFrontRight => {
                height_front.clone()
            }
            Speaker::HeightMiddleLeft | Speaker::HeightMiddleRight => {
                height_middle.clone()
            }
            Speaker::HeightRearLeft | Speaker::HeightRearRight => height_rear.clone(),
        };
        let gain = db_to_gain(config.speaker_gain_db(speaker));
        buses.push((speaker, signal.into_iter().map(|value| value * gain).collect()));
    }

    // The channels of the delivery.
    let mut channels: Vec<Vec<f64>> = if config.binaural {
        binaural_render(&buses, rate, config.binaural_distance)
    } else {
        buses
            .iter()
            .map(|(_, signal)| signal.clone())
            .collect()
    };
    let channel_order: Vec<String> = if config.binaural {
        vec!["ear_left".to_owned(), "ear_right".to_owned()]
    } else {
        buses
            .iter()
            .map(|(speaker, _)| speaker.name().to_owned())
            .collect()
    };

    // The peak limiter holds the sum of the channels inside the ceiling.
    let input_peak = peak_of(&channels);
    let mut limiter_reduction = 0.0;
    if config.limiter {
        let lookahead = ((LIMITER_LOOKAHEAD_MS / 1000.0) * f64::from(rate)).round() as usize;
        let release = ((LIMITER_RELEASE_MS / 1000.0) * f64::from(rate)).round() as usize;
        let ceiling = db_to_gain(config.peak_ceiling_db);
        let mut envelope = vec![0.0; frames];
        for index in 0..frames {
            let mut largest: f64 = 0.0;
            for channel in &channels {
                largest = largest.max(channel[index].abs());
            }
            envelope[index] = largest;
        }
        let gain = limiter_gain(&envelope, ceiling, lookahead, release);
        for value in &gain {
            let reduction = 20.0 * value.max(1e-9).log10();
            if reduction < limiter_reduction {
                limiter_reduction = reduction;
            }
        }
        for channel in channels.iter_mut() {
            for index in 0..frames {
                channel[index] *= gain[index];
            }
        }
    }
    let output_peak = peak_of(&channels);

    // The measured surround correlation says how far the two surround
    // channels sit from each other.
    let surround_correlation = correlation_of(&surround_left, &surround_right);

    let channel_count = channels.len();
    let mut samples = Vec::with_capacity(frames * channel_count);
    for index in 0..frames {
        for channel in &channels {
            samples.push(channel[index] as f32);
        }
    }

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
        source_channels,
        source_frames: frames,
        output_frames: frames,
        sample_rate: rate,
        mode: config.mode.name().to_owned(),
        center_extract: config.center_extract,
        center_gain_db: config.center_gain_db,
        measured_correlation: round_to(measured_correlation, 6),
        center_level_dbfs: round_to(rms_dbfs(&center), 4),
        surround_level: config.surround_level,
        surround_width: config.surround_width,
        surround_delay_ms: config.surround_delay_ms,
        surround_crossfeed: config.surround_crossfeed,
        ambience: config.ambience,
        measured_surround_correlation: round_to(surround_correlation, 6),
        lfe_source: config.lfe_source.name().to_owned(),
        crossover_hz: config.crossover_hz,
        lfe_gain_db: config.lfe_gain_db,
        lfe_level_dbfs: round_to(rms_dbfs(&lfe), 4),
        sub_fundamental_hz: sub_fundamental.map(|value| round_to(value, 3)),
        sub_level_dbfs: round_to(rms_dbfs(&sub_level), 4),
        bass_management: config.bass_management,
        bass_rolloff_hz: config.bass_rolloff_hz,
        channel_gains_db: gains,
        channel_groups,
        binaural: config.binaural,
        binaural_distance: config.binaural_distance,
        binaural_channels: if config.binaural { 2 } else { 0 },
        peak_ceiling_db: config.peak_ceiling_db,
        limiter: config.limiter,
        input_peak_dbfs: round_to(peak_dbfs(input_peak), 4),
        output_peak_dbfs: round_to(peak_dbfs(output_peak), 4),
        limiter_reduction_db: round_to(limiter_reduction, 4),
        resource_mode: String::new(),
        workers: 0,
    };

    Ok(Upmixed {
        samples,
        channels: channel_count,
        report,
    })
}

/// The two source channels of a programme.
fn source_stereo(track: &Soundtrack) -> R<(Vec<f64>, Vec<f64>)> {
    let channels = track.channels.max(1);
    let frames = track.frames();
    if channels == 1 {
        let single: Vec<f64> = track.samples.iter().map(|value| f64::from(*value)).collect();
        return Ok((single.clone(), single));
    }
    if channels == 2 {
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        for index in 0..frames {
            left.push(f64::from(track.samples[index * 2]));
            right.push(f64::from(track.samples[index * 2 + 1]));
        }
        return Ok((left, right));
    }
    // A programme that already carries more than two channels is folded
    // by the channel mapping the product already uses, so the downmix
    // stays one behaviour.
    let folded = crate::audio_ducking::remix_interleaved(&track.samples, channels, 2)?;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for index in 0..frames {
        left.push(f64::from(folded[index * 2]));
        right.push(f64::from(folded[index * 2 + 1]));
    }
    Ok((left, right))
}

/// Delay the surround pair against the front, so the two fields carry
/// different phase.
fn decorrelate(
    left: Vec<f64>,
    right: Vec<f64>,
    rate: u32,
    base_delay_ms: f64,
    width: f64,
) -> (Vec<f64>, Vec<f64>) {
    let depth = MODULATION_DEPTH_MS * width.clamp(0.0, 1.0);
    let base = base_delay_ms.max(0.0);
    let length = (((base + depth + 2.0) / 1000.0) * f64::from(rate)).ceil() as usize + 4;
    let mut delay_left = FractionalDelay::new(length);
    let mut delay_right = FractionalDelay::new(length);
    let mut out_left = Vec::with_capacity(left.len());
    let mut out_right = Vec::with_capacity(right.len());
    let step = 2.0 * PI * MODULATION_HZ / f64::from(rate);
    for index in 0..left.len() {
        let phase = step * index as f64;
        let wander = depth * phase.sin();
        let left_delay = (base + wander) / 1000.0 * f64::from(rate);
        let right_delay =
            (base + depth * (phase + PI).sin() + SURROUND_SIDE_OFFSET_MS) / 1000.0 * f64::from(rate);
        out_left.push(delay_left.process(left[index], left_delay));
        out_right.push(delay_right.process(right[index], right_delay));
    }
    (out_left, out_right)
}

/// Fold the layout into two headphone channels.
///
/// Every speaker reaches both ears with its own delay, its own head
/// shadow and its own pinna notch, so a source that sits to the left is
/// heard to the left. The low frequency channel is not rendered, because
/// a headphone cannot carry it.
fn binaural_render(
    buses: &[(Speaker, Vec<f64>)],
    rate: u32,
    distance: f64,
) -> Vec<Vec<f64>> {
    let frames = buses.first().map(|(_, signal)| signal.len()).unwrap_or(0);
    let mut ears = vec![vec![0.0; frames]; 2];
    for (speaker, signal) in buses {
        if *speaker == Speaker::LowFrequency {
            continue;
        }
        let paths = ear_paths(*speaker, distance);
        let notch = notch_delay(
            8_000.0 - 2_500.0 * (speaker.elevation_deg() / 90.0).clamp(0.0, 1.0),
            rate,
        );
        let mut notch_line = FractionalDelay::new(notch + 4);
        let mut filters = [
            OnePole::lowpass(rate, paths[0].lowpass_hz),
            OnePole::lowpass(rate, paths[1].lowpass_hz),
        ];
        let mut delays = [
            FractionalDelay::new(((paths[0].delay_s.abs() * f64::from(rate)).ceil() as usize) + 4),
            FractionalDelay::new(((paths[1].delay_s.abs() * f64::from(rate)).ceil() as usize) + 4),
        ];
        for index in 0..frames {
            let notched = signal[index] - 0.35 * notch_line.process(signal[index], notch as f64);
            for ear in 0..2 {
                let filtered = filters[ear].process(notched);
                let delayed = delays[ear].process(filtered, paths[ear].delay_s.abs() * f64::from(rate));
                ears[ear][index] += delayed * paths[ear].gain;
            }
        }
    }
    ears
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

/// The correlation between two signals.
fn correlation_of(left: &[f64], right: &[f64]) -> f64 {
    let count = left.len().min(right.len());
    if count == 0 {
        return 0.0;
    }
    let mut sum_lr = 0.0;
    let mut sum_ll = 0.0;
    let mut sum_rr = 0.0;
    for index in 0..count {
        sum_lr += left[index] * right[index];
        sum_ll += left[index] * left[index];
        sum_rr += right[index] * right[index];
    }
    if sum_ll <= 1e-12 || sum_rr <= 1e-12 {
        return 0.0;
    }
    (sum_lr / (sum_ll.sqrt() * sum_rr.sqrt())).clamp(-1.0, 1.0)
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
    if let Some(value) = number_of(input, "surround_level")? {
        config.surround_level = number_in_range(value, "surround_level", 0.0, 2.0)?;
    }
    if let Some(value) = number_of(input, "surround_width")? {
        config.surround_width = number_in_range(value, "surround_width", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "surround_delay_ms")? {
        config.surround_delay_ms = number_in_range(value, "surround_delay_ms", 0.0, 120.0)?;
    }
    if let Some(value) = number_of(input, "surround_crossfeed")? {
        config.surround_crossfeed = number_in_range(value, "surround_crossfeed", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "ambience")? {
        config.ambience = number_in_range(value, "ambience", 0.0, 1.0)?;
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
    if let Some(value) = number_of(input, "peak_ceiling_db")? {
        config.peak_ceiling_db = number_in_range(value, "peak_ceiling_db", -24.0, 0.0)?;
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

/// Upmix every source the request names.
///
/// The delivery is written beside the source under a new name, so a source
/// is never replaced by its own upmix.
fn process_source(
    source: &Path,
    output: &Path,
    request: &Request,
    workers: usize,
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
    let program = audio_io::read_media(source)?;
    if program.audio.is_empty() {
        return Err(format!("{} carries no decodable audio track", source.display()));
    }
    let index = request.track.unwrap_or(0);
    let track = program.audio.get(index).ok_or_else(|| {
        format!(
            "{} carries {} audio tracks, so track {index} does not exist",
            source.display(),
            program.audio.len()
        )
    })?;

    let mut upmixed = apply(track, &request.config)?;
    upmixed.report.resource_mode = request
        .resource_mode
        .map(|mode| mode.key().to_owned())
        .unwrap_or_else(|| "auto".to_owned());
    upmixed.report.workers = workers;

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create the output directory: {error}"))?;
        }
    }
    let mut delivery = MediaProgram::audio_only(vec![Soundtrack::new(
        upmixed.report.sample_rate,
        upmixed.channels,
        upmixed.samples,
    )]);
    delivery.audio[0].source_pcm_bits = track.source_pcm_bits;
    if request.strip_metadata {
        delivery.audio[0].name = String::new();
        delivery.audio[0].language = *b"und";
    }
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
fn run_batch(request: &Request, policy: &BudgetPolicy) -> R<(Vec<(Value, UpmixReport)>, usize)> {
    let total = request.sources.len();
    let total_workers = effective_workers(request.workers, policy);
    let batch_workers = total_workers.clamp(1, total);

    if batch_workers <= 1 {
        let mut out = Vec::with_capacity(total);
        for source in &request.sources {
            let output = output_for(source, request)?;
            out.push(process_source(source, &output, request, total_workers)?);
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
                        mine.push((index, process_source(source, &output, request, total_workers)));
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
        let gain = limiter_gain(&peaks, ceiling, 64, 128);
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
}
