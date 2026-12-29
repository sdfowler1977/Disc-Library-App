//! Legacy tape restoration for interlaced analog captures.
//!
//! Every stage runs inside this crate on the CPU: field-accurate deinterlacing,
//! luma and chroma denoise, tracking and jitter stabilization, and multichannel
//! audio cleanup. No stage starts another program, links an outside engine or
//! needs a configured AI. An optional advisor may propose parameter changes
//! before a pass; the measured engine stays the authority and every proposal is
//! clamped to a documented range before it is used.
//!
//! Pictures are 8-bit 4:2:0 planar. The capture container read by
//! [`read_container`] and written by [`write_container`] is documented at the
//! end of this file.

type R<T> = Result<T, String>;
use crate::media_pipeline::cleanup::{
    compensate_with_gate, measure_motion_with_cap, MOTION_BLOCK, MOTION_RANGE,
};
use serde_json::{json, Value};
use std::{path::Path, thread};

pub const CONTAINER_MAGIC: [u8; 9] = *b"DISCTAPE1";
pub const CONTAINER_VERSION: u32 = 1;

/// Field layout reported for a capture.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FieldOrder {
    /// The layout was not recorded and could not be confirmed.
    #[default]
    Unknown,
    /// Every picture is one progressive frame.
    Progressive,
    /// The first field of each picture carries the even lines.
    TopFieldFirst,
    /// The first field of each picture carries the odd lines.
    BottomFieldFirst,
}

impl FieldOrder {
    pub fn id(self) -> u32 {
        match self {
            Self::Unknown => 0,
            Self::Progressive => 1,
            Self::TopFieldFirst => 2,
            Self::BottomFieldFirst => 3,
        }
    }
    pub fn from_id(id: u32) -> R<Self> {
        Ok(match id {
            0 => Self::Unknown,
            1 => Self::Progressive,
            2 => Self::TopFieldFirst,
            3 => Self::BottomFieldFirst,
            other => return Err(format!("Unknown field order {other}")),
        })
    }
    pub fn parse(text: &str) -> R<Self> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err("field_order must not be empty".into());
        }
        Ok(match trimmed.to_ascii_lowercase().as_str() {
            "unknown" | "auto" => Self::Unknown,
            "progressive" | "psf" | "frames" => Self::Progressive,
            "top" | "tff" | "top-first" | "top_field_first" | "top field first" => {
                Self::TopFieldFirst
            }
            "bottom" | "bff" | "bottom-first" | "bottom_field_first" | "bottom field first" => {
                Self::BottomFieldFirst
            }
            other => {
                return Err(format!(
                    "Use auto, frames, top_field_first or bottom_field_first for the field order, got {other}"
                ))
            }
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Progressive => "progressive",
            Self::TopFieldFirst => "top field first",
            Self::BottomFieldFirst => "bottom field first",
        }
    }
    pub fn interlaced(self) -> bool {
        matches!(self, Self::TopFieldFirst | Self::BottomFieldFirst)
    }
}

/// One decoded picture in 8-bit 4:2:0 planar layout.
#[derive(Clone, Debug)]
pub struct Clip {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
    pub field_order: FieldOrder,
}

impl Clip {
    /// A neutral grey picture. Geometry must be even and at least 2 by 2.
    pub fn new(width: usize, height: usize, field_order: FieldOrder) -> Self {
        assert!(
            width >= 2 && height >= 2 && width % 2 == 0 && height % 2 == 0,
            "Tape pictures use even 4:2:0 geometry"
        );
        let cw = (width + 1) / 2;
        let chh = (height + 1) / 2;
        Self {
            width,
            height,
            luma: vec![16; width * height],
            cb: vec![128; cw * chh],
            cr: vec![128; cw * chh],
            field_order,
        }
    }
    pub fn chroma_width(&self) -> usize {
        (self.width + 1) / 2
    }
    pub fn chroma_height(&self) -> usize {
        (self.height + 1) / 2
    }
    pub fn luma_index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }
    pub fn chroma_index(&self, x: usize, y: usize) -> usize {
        y * self.chroma_width() + x
    }
    /// Mean absolute deviation of a plane from its own mean, in code values.
    pub fn plane_noise(plane: &[u8]) -> f64 {
        if plane.is_empty() {
            return 0.0;
        }
        let mean = plane.iter().map(|&v| v as f64).sum::<f64>() / plane.len() as f64;
        plane.iter().map(|&v| (v as f64 - mean).abs()).sum::<f64>() / plane.len() as f64
    }
}

/// Deinterlacing strategy for one pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DeinterlaceMode {
    /// Keep one field and rebuild the missing lines by vertical interpolation.
    Bob,
    /// Average both fields of a picture. Best when the pictures do not move.
    Blend,
    /// Merge the fields where they agree and rebuild the lines where they do
    /// not. Uses the previous picture as the motion reference.
    #[default]
    Adaptive,
    /// Leave the pictures as recorded.
    None,
}

impl DeinterlaceMode {
    pub fn parse(text: &str) -> R<Self> {
        Ok(match text.trim().to_ascii_lowercase().as_str() {
            "bob" | "field" => Self::Bob,
            "blend" | "weave" | "merge" => Self::Blend,
            "adaptive" | "auto" => Self::Adaptive,
            "none" | "off" => Self::None,
            other => {
                return Err(format!(
                    "Use none, bob, blend or adaptive for the deinterlace mode, got {other}"
                ))
            }
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Bob => "bob",
            Self::Blend => "blend",
            Self::Adaptive => "adaptive",
            Self::None => "none",
        }
    }
}

/// How the head switching band is treated.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum HeadSwitch {
    /// Measure the noisy rows of every picture and replace only those.
    #[default]
    Auto,
    /// Leave the band alone.
    Off,
    /// Replace exactly this many rows measured from each field edge.
    Lines(usize),
}

impl HeadSwitch {
    pub fn parse(text: &str) -> R<Self> {
        let text = text.trim();
        if text.is_empty() {
            return Err("head_switch must not be empty".into());
        }
        Ok(match text.to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "off" | "none" | "0" => Self::Off,
            other => {
                if other.starts_with('-') {
                    return Err(format!(
                        "head_switch row count must not be negative, got {text}"
                    ));
                }
                let digits = other.strip_prefix('+').unwrap_or(other);
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(format!(
                        "Use auto, off or a row count for the head switch band, got {text}"
                    ));
                }
                let n = digits.parse::<usize>().map_err(|_| {
                    format!(
                        "head_switch row count must sit between 1 and {MAX_HEAD_SWITCH_LINES}, got {text}"
                    )
                })?;
                if !(1..=MAX_HEAD_SWITCH_LINES).contains(&n) {
                    return Err(format!(
                        "head_switch row count must sit between 1 and {MAX_HEAD_SWITCH_LINES}, got {text}"
                    ));
                }
                Self::Lines(n)
            }
        })
    }
}

/// Picture settings for one restoration pass.
#[derive(Clone, Debug)]
pub struct PictureSettings {
    pub deinterlace: DeinterlaceMode,
    /// Field difference, in code values, treated as still picture.
    pub motion_threshold: f64,
    /// 0 leaves the luma alone, 1 applies the strongest edge aware smoothing.
    pub luma_denoise: f64,
    /// 0 leaves the chroma alone, 1 applies the strongest speckle removal.
    pub chroma_denoise: f64,
    /// 0 ignores earlier pictures, 1 leans hardest on the running estimate.
    pub temporal_denoise: f64,
    /// 0 leaves tracking alone, 1 applies the full measured correction.
    pub tracking: f64,
    /// Largest horizontal correction, in pixels, the stabilizer may apply.
    pub jitter_limit: usize,
    pub head_switch: HeadSwitch,
    /// Replace the chroma planes with the luma aligned half line sample.
    pub chroma_alignment: bool,
    /// Run the full tape timing correction engine over the raw capture before
    /// the per picture stages: capture wide head switch repair, dropout
    /// concealment with a temporal reference, subpixel time base correction
    /// with sub-line refinement, dot crawl comb separation, and measured
    /// chroma delay alignment. Off leaves the per picture stabilizer in
    /// charge alone. The engine corrects the capture; the per picture stages
    /// still run on top of it, so the report keeps measuring the residual.
    pub tbc: bool,
}

impl Default for PictureSettings {
    fn default() -> Self {
        Self {
            deinterlace: DeinterlaceMode::default(),
            motion_threshold: 6.0,
            luma_denoise: 0.5,
            chroma_denoise: 0.6,
            temporal_denoise: 0.25,
            tracking: 0.75,
            jitter_limit: 8,
            head_switch: HeadSwitch::default(),
            chroma_alignment: true,
            tbc: false,
        }
    }
}

/// Sound settings for one restoration pass.
#[derive(Clone, Debug)]
pub struct SoundSettings {
    /// Remove the mains hum and its harmonics from every channel.
    pub hum: bool,
    /// Mains frequency in hertz. Zero measures it from the sound.
    pub hum_frequency: f64,
    /// Harmonics of the mains frequency to remove, up to four.
    pub hum_harmonics: usize,
    /// 0 leaves the hiss alone, 1 applies the strongest spectral subtraction.
    pub hiss: f64,
    /// Replace single sample impulses and short crackles.
    pub clicks: bool,
    /// Multiple of the median absolute deviation that marks an impulse.
    pub click_threshold: f64,
    /// Remove the standing offset of every channel.
    pub dc_removal: bool,
    /// Strength of the wow and flutter correction, 0 to 1. Zero leaves the
    /// transport speed alone; one resamples every pitch window onto a steady
    /// rate at the full correction.
    pub wow_flutter: f64,
}

impl Default for SoundSettings {
    fn default() -> Self {
        Self {
            hum: true,
            hum_frequency: 0.0,
            hum_harmonics: 3,
            hiss: 0.5,
            clicks: true,
            click_threshold: 4.0,
            dc_removal: true,
            wow_flutter: DEFAULT_WOW_FLUTTER,
        }
    }
}

/// Settings for a whole restoration pass.
#[derive(Clone, Debug)]
pub struct Settings {
    pub picture: PictureSettings,
    pub sound: SoundSettings,
    /// Worker bands for the picture stages. Zero picks the usable core count.
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            picture: PictureSettings::default(),
            sound: SoundSettings::default(),
            workers: 0,
        }
    }
}

/// Bounds every proposed value is clamped to before the engine uses it.
pub const MIN_MOTION_THRESHOLD: f64 = 1.0;
pub const MAX_MOTION_THRESHOLD: f64 = 40.0;
pub const MIN_JITTER_LIMIT: usize = 1;
pub const MAX_JITTER_LIMIT: usize = 32;
pub const MAX_HEAD_SWITCH_LINES: usize = 256;
pub const MAX_HUM_FREQUENCY: f64 = 400.0;
pub const MAX_HUM_HARMONICS: usize = 4;
pub const MIN_CLICK_THRESHOLD: f64 = 1.5;
pub const MAX_CLICK_THRESHOLD: f64 = 12.0;
pub const MAX_WORKERS: usize = 256;
/// Strength of the wow and flutter correction a fresh pass carries.
pub const DEFAULT_WOW_FLUTTER: f64 = 0.6;

/// The pitch analysis frame of the transport speed correction, milliseconds.
const TAPE_PITCH_FRAME_MS: f64 = 40.0;
/// The lag search of the transport speed correction, milliseconds.
const TAPE_PITCH_LAG_MS: f64 = 1.5;
/// The confidence a pitch measurement of the transport must carry.
const TAPE_PITCH_CONFIDENCE: f64 = 0.2;
/// The slow trend the transport speed drift is measured against, seconds.
const TAPE_PITCH_TREND_S: f64 = 2.0;
/// The width of one mains hum notch, hertz.
const TAPE_HUM_BANDWIDTH_HZ: f64 = 4.0;

pub const PICTURE_BOUNDS: [(&str, f64, f64); 6] = [
    (
        "motion_threshold",
        MIN_MOTION_THRESHOLD,
        MAX_MOTION_THRESHOLD,
    ),
    ("luma_denoise", 0.0, 1.0),
    ("chroma_denoise", 0.0, 1.0),
    ("temporal_denoise", 0.0, 1.0),
    ("tracking", 0.0, 1.0),
    (
        "jitter_limit",
        MIN_JITTER_LIMIT as f64,
        MAX_JITTER_LIMIT as f64,
    ),
];
pub const SOUND_BOUNDS: [(&str, f64, f64); 5] = [
    ("hum_frequency", 0.0, MAX_HUM_FREQUENCY),
    ("hum_harmonics", 0.0, MAX_HUM_HARMONICS as f64),
    ("hiss", 0.0, 1.0),
    ("click_threshold", MIN_CLICK_THRESHOLD, MAX_CLICK_THRESHOLD),
    ("wow_flutter", 0.0, 1.0),
];

impl SoundSettings {
    pub fn any_enabled(&self) -> bool {
        self.dc_removal || self.clicks || self.hum || self.hiss > 0.0 || self.wow_flutter > 0.0
    }

    pub fn validate(&self) -> R<()> {
        if !self.hiss.is_finite() || !(0.0..=1.0).contains(&self.hiss) {
            return Err("hiss must sit between 0 and 1".into());
        }
        if !self.wow_flutter.is_finite() || !(0.0..=1.0).contains(&self.wow_flutter) {
            return Err("wow_flutter must sit between 0 and 1".into());
        }
        if !self.hum_frequency.is_finite()
            || !(0.0..=MAX_HUM_FREQUENCY).contains(&self.hum_frequency)
        {
            return Err(format!(
                "hum frequency must sit between 0 and {MAX_HUM_FREQUENCY} Hz"
            ));
        }
        if self.hum_harmonics > MAX_HUM_HARMONICS {
            return Err(format!(
                "hum_harmonics must sit between 0 and {MAX_HUM_HARMONICS}"
            ));
        }
        if !self.click_threshold.is_finite()
            || !(MIN_CLICK_THRESHOLD..=MAX_CLICK_THRESHOLD).contains(&self.click_threshold)
        {
            return Err(format!(
                "click_threshold must sit between {MIN_CLICK_THRESHOLD} and {MAX_CLICK_THRESHOLD}"
            ));
        }
        Ok(())
    }
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        if !self.picture.motion_threshold.is_finite()
            || !(MIN_MOTION_THRESHOLD..=MAX_MOTION_THRESHOLD)
                .contains(&self.picture.motion_threshold)
        {
            return Err(format!(
                "motion must sit between {MIN_MOTION_THRESHOLD} and {MAX_MOTION_THRESHOLD}"
            ));
        }
        for (name, val) in [
            ("luma", self.picture.luma_denoise),
            ("chroma", self.picture.chroma_denoise),
            ("temporal", self.picture.temporal_denoise),
            ("tracking", self.picture.tracking),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(format!("{name} must sit between 0 and 1"));
            }
        }
        if !(MIN_JITTER_LIMIT..=MAX_JITTER_LIMIT).contains(&self.picture.jitter_limit) {
            return Err(format!(
                "jitter_limit must sit between {MIN_JITTER_LIMIT} and {MAX_JITTER_LIMIT}"
            ));
        }
        if let HeadSwitch::Lines(n) = self.picture.head_switch {
            if !(1..=MAX_HEAD_SWITCH_LINES).contains(&n) {
                return Err(format!(
                    "head_switch row count must sit between 1 and {MAX_HEAD_SWITCH_LINES}, got {n}"
                ));
            }
        }
        self.sound.validate()?;
        if self.workers > MAX_WORKERS {
            return Err(format!(
                "workers must be 0 (auto) or sit between 1 and {MAX_WORKERS}"
            ));
        }
        Ok(())
    }
}

/// Measured condition of one picture or one sound block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Field separation normalized by the picture's own vertical detail.
    pub combing: f64,
    /// Luma deviation from the local mean, in code values.
    pub luma_noise: f64,
    /// Chroma deviation from the local mean, in code values.
    pub chroma_noise: f64,
    /// Spread of the measured horizontal corrections, in pixels.
    pub jitter: f64,
    /// Mean absolute horizontal correction, in pixels.
    pub tracking_error: f64,
    /// Rows replaced at the field edges.
    pub head_switch_lines: usize,
    /// Mains hum level relative to the whole channel, in decibels.
    pub hum_level: f64,
    /// Hiss level above the noise floor, in decibels.
    pub hiss_level: f64,
    /// Impulses found in the sound.
    pub clicks: usize,
    /// Highest sample absolute value, in decibels relative to full scale.
    pub peak: f64,
}

/// A parameter proposal from an advisor. Every field is optional.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tuning {
    pub deinterlace: Option<DeinterlaceMode>,
    pub motion_threshold: Option<f64>,
    pub luma_denoise: Option<f64>,
    pub chroma_denoise: Option<f64>,
    pub temporal_denoise: Option<f64>,
    pub tracking: Option<f64>,
    pub jitter_limit: Option<f64>,
    pub hum_frequency: Option<f64>,
    pub hum_harmonics: Option<f64>,
    pub hiss: Option<f64>,
    pub click_threshold: Option<f64>,
    pub wow_flutter: Option<f64>,
}

/// Read a proposal from JSON. Only names and bounded numbers are accepted, so
/// any provider that answers with this shape can be used without a name in the
/// product code.
pub fn parse_tuning(text: &str) -> R<Tuning> {
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let object = value
        .as_object()
        .ok_or("The proposal is not a JSON object")?;
    let number = |key: &str| -> R<Option<f64>> {
        match object.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => n
                .as_f64()
                .map(Some)
                .ok_or_else(|| format!("The {key} proposal is not a number")),
            Some(_) => Err(format!("The {key} proposal is not a number")),
        }
    };
    let mode = |key: &str| -> R<Option<DeinterlaceMode>> {
        match object.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(DeinterlaceMode::parse(s)?)),
            Some(_) => Err(format!("The {key} proposal is not a mode name")),
        }
    };
    let bounded = |key: &str, bounds: &[(&str, f64, f64)]| -> R<Option<f64>> {
        let Some(raw) = number(key)? else {
            return Ok(None);
        };
        let (_, lo, hi) = *bounds
            .iter()
            .find(|(n, _, _)| *n == key)
            .ok_or_else(|| format!("The {key} proposal has no documented range"))?;
        if !raw.is_finite() {
            return Err(format!("The {key} proposal is not a finite number"));
        }
        Ok(Some(raw.clamp(lo, hi)))
    };
    Ok(Tuning {
        deinterlace: mode("deinterlace")?,
        motion_threshold: bounded("motion_threshold", &PICTURE_BOUNDS)?,
        luma_denoise: bounded("luma_denoise", &PICTURE_BOUNDS)?,
        chroma_denoise: bounded("chroma_denoise", &PICTURE_BOUNDS)?,
        temporal_denoise: bounded("temporal_denoise", &PICTURE_BOUNDS)?,
        tracking: bounded("tracking", &PICTURE_BOUNDS)?,
        jitter_limit: bounded("jitter_limit", &PICTURE_BOUNDS)?,
        hum_frequency: bounded("hum_frequency", &SOUND_BOUNDS)?,
        hum_harmonics: bounded("hum_harmonics", &SOUND_BOUNDS)?,
        hiss: bounded("hiss", &SOUND_BOUNDS)?,
        click_threshold: bounded("click_threshold", &SOUND_BOUNDS)?,
        wow_flutter: bounded("wow_flutter", &SOUND_BOUNDS)?,
    })
}

/// An advisor proposes parameter changes from measured values. It never
/// executes anything and it never decides alone: [`apply_tuning`] clamps every
/// proposal before the engine uses it.
pub trait TuningAdvisor {
    fn advise(&self, metrics: &Metrics) -> Option<Tuning>;
}

/// Apply a clamped proposal to the settings used by the pass. The returned
/// list names every value that was used, at the value the engine took.
pub fn apply_tuning(settings: &mut Settings, tuning: &Tuning) -> Vec<(String, f64)> {
    let mut applied: Vec<(String, f64)> = Vec::new();
    if let Some(mode) = tuning.deinterlace {
        settings.picture.deinterlace = mode;
        applied.push(("deinterlace".to_string(), mode.label().len() as f64));
    }
    macro_rules! bounded {
        ($name:literal, $value:expr, $lo:expr, $hi:expr, $target:expr) => {{
            let taken = ($value).clamp($lo, $hi);
            *($target) = taken;
            applied.push(($name.to_string(), taken));
        }};
    }
    if let Some(v) = tuning.motion_threshold {
        bounded!(
            "motion_threshold",
            v,
            1.0,
            40.0,
            &mut settings.picture.motion_threshold
        );
    }
    if let Some(v) = tuning.luma_denoise {
        bounded!(
            "luma_denoise",
            v,
            0.0,
            1.0,
            &mut settings.picture.luma_denoise
        );
    }
    if let Some(v) = tuning.chroma_denoise {
        bounded!(
            "chroma_denoise",
            v,
            0.0,
            1.0,
            &mut settings.picture.chroma_denoise
        );
    }
    if let Some(v) = tuning.temporal_denoise {
        bounded!(
            "temporal_denoise",
            v,
            0.0,
            1.0,
            &mut settings.picture.temporal_denoise
        );
    }
    if let Some(v) = tuning.tracking {
        bounded!("tracking", v, 0.0, 1.0, &mut settings.picture.tracking);
    }
    if let Some(v) = tuning.jitter_limit {
        let taken = (v.round() as usize).clamp(1, 32) as f64;
        settings.picture.jitter_limit = taken as usize;
        applied.push(("jitter_limit".to_string(), taken));
    }
    if let Some(v) = tuning.hum_frequency {
        bounded!(
            "hum_frequency",
            v,
            0.0,
            400.0,
            &mut settings.sound.hum_frequency
        );
    }
    if let Some(v) = tuning.hum_harmonics {
        let taken = (v.round() as usize).clamp(0, 4) as f64;
        settings.sound.hum_harmonics = taken as usize;
        applied.push(("hum_harmonics".to_string(), taken));
    }
    if let Some(v) = tuning.hiss {
        bounded!("hiss", v, 0.0, 1.0, &mut settings.sound.hiss);
    }
    if let Some(v) = tuning.click_threshold {
        bounded!(
            "click_threshold",
            v,
            1.5,
            12.0,
            &mut settings.sound.click_threshold
        );
    }
    if let Some(v) = tuning.wow_flutter {
        bounded!("wow_flutter", v, 0.0, 1.0, &mut settings.sound.wow_flutter);
    }
    applied
}

/// Outcome of one restoration pass.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub frames: usize,
    pub workers: usize,
    pub field_order: FieldOrder,
    pub before: Metrics,
    pub after: Metrics,
    /// True when an advisor contributed to the settings of this pass.
    pub advised: bool,
    /// Names and clamped values of the applied proposal.
    pub applied: Vec<(String, f64)>,
    /// The time-base correction engine's own report, when the engine ran.
    pub tbc: Option<crate::vhs_tbc::Report>,
}

// ---------------------------------------------------------------- parallelism

/// Run `work` over disjoint bands of rows. Every band reads the shared input
/// with `halo` rows of context around it, so a banded run writes the same bytes
/// as a single threaded one.
fn parallel_rows(
    rows: usize,
    stride: usize,
    bands: usize,
    halo: usize,
    out: &mut [u8],
    work: &(impl Fn(usize, usize, &mut [u8], usize) + Sync),
) {
    let bands = bands.clamp(1, rows.max(1)).max(1);
    if bands <= 1 || rows <= 2 * halo {
        work(0, rows, out, 0);
        return;
    }
    thread::scope(|scope| {
        let mut rest = out;
        let mut first = 0usize;
        for index in 0..bands {
            let last = if index + 1 == bands {
                rows
            } else {
                rows * (index + 1) / bands
            };
            let count = last - first;
            let (head, tail) = rest.split_at_mut(count * stride);
            scope.spawn(move || work(first, last, head, first));
            rest = tail;
            first = last;
        }
    });
}

/// How many worker bands a pass may use. Zero asks the machine.
fn worker_bands(requested: usize, rows: usize) -> usize {
    let max_rows = rows.max(1);
    if requested != 0 {
        return requested.min(max_rows);
    }
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    cores.max(1).min(max_rows)
}

// ---------------------------------------------------------------- field layout

/// Picture line of field `field` (0 or 1), line `k`, under a recorded order.
fn field_line(order: FieldOrder, field: usize, k: usize) -> usize {
    let offset = match order {
        FieldOrder::TopFieldFirst => field,
        FieldOrder::BottomFieldFirst => 1 - field,
        FieldOrder::Unknown | FieldOrder::Progressive => field,
    };
    2 * k + offset
}

/// Mean absolute difference between two rows of the same width.
fn row_difference(a: &[u8], b: &[u8]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs())
        .sum::<f64>()
        / a.len().max(1) as f64
}

/// Mean absolute difference of a plane at a fixed row step.
fn step_difference(plane: &[u8], width: usize, height: usize, step: usize) -> f64 {
    if width == 0 || height <= step {
        return 0.0;
    }
    let mut total = 0f64;
    let mut count = 0f64;
    for y in 0..height - step {
        let a = &plane[y * width..(y + 1) * width];
        let b = &plane[(y + step) * width..(y + step + 1) * width];
        total += row_difference(a, b);
        count += 1.0;
    }
    total / count.max(1.0)
}

/// Excess vertical alternation. Zero when neighbouring rows differ by the
/// amount a progressive picture of the same detail shows, positive when the two
/// fields disagree by more than the picture's own vertical detail explains.
pub fn combing_measure(luma: &[u8], width: usize, height: usize) -> f64 {
    let adjacent = step_difference(luma, width, height, 1);
    let spaced = step_difference(luma, width, height, 2);
    let ratio = adjacent / (spaced + 1e-6);
    ((ratio - 0.5) / 0.5).max(0.0)
}

/// Mean absolute difference between two pictures of one geometry.
fn picture_difference(a: &Clip, b: &Clip) -> f64 {
    let mut total = 0f64;
    for (x, y) in a.luma.iter().zip(&b.luma) {
        total += (*x as f64 - *y as f64).abs();
    }
    total / a.luma.len().max(1) as f64
}

/// Confirm the recorded field order from the head switching band. The band
/// damages the rows nearest each field join: the first field starts at the top
/// edge and the second field ends at the bottom edge, so the two edges carry
/// opposite parities and name the order. Edges that agree leave the recorded
/// order alone.
pub fn detect_field_order(frames: &[Clip]) -> FieldOrder {
    const EDGE: usize = 6;
    let Some(first) = frames.first() else {
        return FieldOrder::Unknown;
    };
    let (w, h) = (first.width, first.height);
    if w < 4 || h < 2 * EDGE + 4 {
        return first.field_order;
    }
    let mut energy = vec![0f64; h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = first.luma_index(x, y);
            energy[y] +=
                (2.0 * first.luma[i] as f64 - first.luma[i - 1] as f64 - first.luma[i + 1] as f64)
                    .abs();
        }
    }
    let mut middle = energy[h / 4..3 * h / 4].to_vec();
    let quiet = median(&mut middle);
    if quiet <= 0.0 {
        return first.field_order;
    }
    let mut top = [0f64; 2];
    let mut bottom = [0f64; 2];
    for y in 0..EDGE {
        if energy[y] > quiet * 2.5 {
            top[y % 2] = energy[y];
        }
    }
    for y in h - EDGE..h {
        if energy[y] > quiet * 2.5 {
            bottom[y % 2] = energy[y];
        }
    }
    let damaged = |parity: [f64; 2]| -> Option<usize> {
        if parity[0] == 0.0 && parity[1] == 0.0 {
            None
        } else if parity[0] > parity[1] {
            Some(0)
        } else {
            Some(1)
        }
    };
    match (damaged(top), damaged(bottom)) {
        (Some(0), Some(1)) => FieldOrder::TopFieldFirst,
        (Some(1), Some(0)) => FieldOrder::BottomFieldFirst,
        _ if first.field_order != FieldOrder::Unknown => first.field_order,
        _ => detect_temporal_field_order(frames),
    }
}

fn detect_temporal_field_order(frames: &[Clip]) -> FieldOrder {
    let Some(first) = frames.first() else {
        return FieldOrder::Unknown;
    };
    let (w, h) = (first.width, first.height);
    if w < 4 || h < 6 {
        return FieldOrder::Unknown;
    }
    let sample_count = frames.len().min(8);
    let avg_combing = frames[..sample_count]
        .iter()
        .map(|f| combing_measure(&f.luma, w, h))
        .sum::<f64>()
        / sample_count as f64;
    if avg_combing <= 0.15 {
        return FieldOrder::Unknown;
    }
    if frames.len() >= 2 {
        let mut tff_err = 0f64;
        let mut bff_err = 0f64;
        for pair in frames[..sample_count].windows(2) {
            let (a, b) = (&pair[0].luma, &pair[1].luma);
            let mut k = 1usize;
            while 2 * k + 2 < h {
                let odd = 2 * k + 1;
                let even = 2 * k;
                for x in 0..w {
                    let b_top_interp =
                        0.5 * (b[even * w + x] as f64 + b[(even + 2) * w + x] as f64);
                    tff_err += (a[odd * w + x] as f64 - b_top_interp).abs();
                    let b_bot_interp = 0.5 * (b[(even - 1) * w + x] as f64 + b[odd * w + x] as f64);
                    bff_err += (a[even * w + x] as f64 - b_bot_interp).abs();
                }
                k += 1;
            }
        }
        if tff_err + 1e-6 < bff_err * 0.97 {
            return FieldOrder::TopFieldFirst;
        }
        if bff_err + 1e-6 < tff_err * 0.97 {
            return FieldOrder::BottomFieldFirst;
        }
    }
    if avg_combing > 0.25 {
        FieldOrder::TopFieldFirst
    } else {
        FieldOrder::Unknown
    }
}

// ---------------------------------------------------------------- deinterlace

/// The edge-directed spatial estimate for one pixel of a rebuilt line, to
/// BWDIF grade.
///
/// `up` and `down` are the byte offsets of the two first-field lines that
/// bracket the line in the output. They are weighted by the local edge
/// direction: the line that is smoother across the pixel column lies along
/// the edge and carries more of the estimate, so a moving edge keeps its
/// shape instead of being blurred across the field boundary.
fn edge_directed_spatial(src: &[u8], up: usize, down: usize, x: usize, width: usize) -> i32 {
    let u = src[up + x] as i32;
    let d = src[down + x] as i32;
    let left = x.saturating_sub(1);
    let right = (x + 1).min(width - 1);
    let gu = (src[up + left] as i32 - src[up + right] as i32)
        .abs()
        .min(7);
    let gd = (src[down + left] as i32 - src[down + right] as i32)
        .abs()
        .min(7);
    let wu = (8 - gu).max(1);
    let wd = (8 - gd).max(1);
    let sum = wu + wd;
    (wu * u + wd * d + sum / 2) / sum
}

/// Rebuild one plane from its two fields. The plane may be a luma plane or a
/// chroma plane; both carry their fields with the same line parity.
///
/// The output puts the first field back on the even lines and the second
/// field on the odd lines, whatever order was recorded. Where the two
/// readings of a line agree, within the motion threshold, the scene is static
/// and the recorded lines are kept exactly, so the second field is never
/// thrown away. Where they disagree the picture moved and the motion branch
/// has the right polarity: the line of the second field is rebuilt from the
/// readings around it, weighted by the edge direction, and steadied by the
/// recorded line, while the first field is kept as it was recorded. Bob keeps
/// the first field and rebuilds every line of the second by edge-directed
/// vertical interpolation, without waiting for agreement; blend averages the
/// two readings everywhere.
fn deinterlace_plane(
    src: &[u8],
    width: usize,
    height: usize,
    order: FieldOrder,
    mode: DeinterlaceMode,
    threshold: f64,
    bands: usize,
    out: &mut [u8],
) {
    let order = if order.interlaced() {
        order
    } else {
        FieldOrder::TopFieldFirst
    };
    let lines = height / 2;
    if lines == 0 {
        out.copy_from_slice(src);
        return;
    }
    parallel_rows(height, width, bands, 3, out, &|first, last, band, base| {
        for y in first..last {
            let row = (y - base) * width;
            if y >= 2 * lines {
                band[row..row + width].copy_from_slice(&src[y * width..(y + 1) * width]);
                continue;
            }
            let k = y / 2;
            let top = field_line(order, 0, k) * width;
            let bottom = field_line(order, 1, k) * width;
            // The first-field line one output line below, which brackets the
            // line of the second field from beneath.
            let next = field_line(order, 0, (k + 1).min(lines - 1)) * width;
            for x in 0..width {
                let a = src[top + x] as f64;
                let b = src[bottom + x] as f64;
                let value = match mode {
                    DeinterlaceMode::Blend => (a + b) * 0.5,
                    DeinterlaceMode::Bob if y % 2 == 0 => a,
                    DeinterlaceMode::Bob | DeinterlaceMode::Adaptive if y % 2 == 1 => {
                        if mode == DeinterlaceMode::Adaptive && (a - b).abs() <= threshold {
                            // The two readings agree: the scene is static and
                            // the recorded line stands.
                            b
                        } else if mode == DeinterlaceMode::Bob {
                            // Bob rebuilds every line of the second field by
                            // edge-directed vertical interpolation between the
                            // two first-field lines around it.
                            edge_directed_spatial(src, top, next, x, width).clamp(0, 255) as f64
                        } else {
                            // The picture moved: take the edge-directed
                            // spatial estimate and steady it with the recorded
                            // line, so the second field is read into the
                            // result instead of being discarded.
                            let spatial = edge_directed_spatial(src, top, next, x, width);
                            (((3 * spatial + src[bottom + x] as i32 + 2) / 4).clamp(0, 255)) as f64
                        }
                    }
                    _ => {
                        if y % 2 == 0 {
                            a
                        } else {
                            b
                        }
                    }
                };
                band[row + x] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    });
}

/// Deinterlace one picture and its chroma planes.
fn deinterlace(clip: &mut Clip, settings: &PictureSettings, bands: usize) {
    if settings.deinterlace == DeinterlaceMode::None || !clip.field_order.interlaced() {
        return;
    }
    let order = clip.field_order;
    let mode = settings.deinterlace;
    let threshold = settings.motion_threshold;
    let (w, h) = (clip.width, clip.height);
    let (cw, ch) = (clip.chroma_width(), clip.chroma_height());
    let mut luma = vec![0u8; w * h];
    deinterlace_plane(&clip.luma, w, h, order, mode, threshold, bands, &mut luma);
    clip.luma = luma;
    let mut cb = vec![0u8; cw * ch];
    deinterlace_plane(&clip.cb, cw, ch, order, mode, threshold, bands, &mut cb);
    clip.cb = cb;
    let mut cr = vec![0u8; cw * ch];
    deinterlace_plane(&clip.cr, cw, ch, order, mode, threshold, bands, &mut cr);
    clip.cr = cr;
}

// ---------------------------------------------------------------- stabilize

/// Mean absolute high frequency energy of one picture line.
fn line_energy(luma: &[u8], width: usize, y: usize) -> f64 {
    let mut total = 0f64;
    for x in 1..width - 1 {
        let i = y * width + x;
        total += (2.0 * luma[i] as f64 - luma[i - 1] as f64 - luma[i + 1] as f64).abs();
    }
    total / (width - 2).max(1) as f64
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Rows damaged by the head switching band, one flag per picture line. The
/// band is not always contiguous: it damages the lines of the field that ends
/// at an edge, so only every other line can be noisy.
fn head_switch_rows(luma: &[u8], width: usize, height: usize, setting: &HeadSwitch) -> Vec<bool> {
    let mut damaged = vec![false; height];
    match setting {
        HeadSwitch::Off => {}
        HeadSwitch::Lines(n) => {
            let n = (*n).min(height / 2);
            for y in 0..n {
                damaged[y] = true;
                damaged[height - 1 - y] = true;
            }
        }
        HeadSwitch::Auto => {
            let energy: Vec<f64> = (0..height).map(|y| line_energy(luma, width, y)).collect();
            let mut quiet = energy[height / 4..3 * height / 4].to_vec();
            let floor = median(&mut quiet);
            if floor > 0.0 {
                let limit = (height / 8).max(4).min(height / 2);
                for y in 0..limit {
                    damaged[y] = energy[y] > floor * 2.5;
                }
                for y in (height - limit)..height {
                    damaged[y] = energy[y] > floor * 2.5;
                }
            }
        }
    }
    damaged
}

/// Replace the damaged rows by an interpolation across the clean rows beside
/// them. The band holds switching noise rather than picture, so it is rebuilt
/// from the picture around it. The band sits at the very edge of the picture,
/// so an edge row can lack a clean neighbour on one side; such a row is
/// rebuilt by extending the nearest clean row of the side that exists.
fn replace_head_switch(luma: &[u8], width: usize, height: usize, damaged: &[bool], out: &mut [u8]) {
    out.copy_from_slice(luma);
    for y in 0..height {
        if !damaged[y] {
            continue;
        }
        let mut above = y;
        while above > 0 && damaged[above] {
            above -= 1;
        }
        let have_above = !damaged[above];
        let mut below = y + 1;
        while below < height && damaged[below] {
            below += 1;
        }
        let have_below = below < height;
        for x in 0..width {
            let i = y * width + x;
            let value = match (have_above, have_below) {
                (true, true) => {
                    let span = (below - above).max(1) as f64;
                    let t = ((y - above) as f64 / span).clamp(0.0, 1.0);
                    let a = luma[above * width + x] as f64;
                    let b = luma[below * width + x] as f64;
                    a + (b - a) * t
                }
                (true, false) => luma[above * width + x] as f64,
                (false, true) => luma[below * width + x] as f64,
                (false, false) => luma[i] as f64,
            };
            out[i] = value.round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Horizontal correction of every picture line, in pixels, relative to the
/// mean of the picture. A line is matched against the line above it over the
/// valid column overlap, the differences are integrated, and the result is
/// recentred and smoothed with a positive-definite center-weighted kernel so
/// high-frequency line-to-line TBC jitter is suppressed rather than inverted.
fn measure_horizontal(
    luma: &[u8],
    width: usize,
    height: usize,
    limit: usize,
    bands: usize,
) -> Vec<f32> {
    if width < 2 || height < 2 {
        return vec![0f32; height];
    }
    let limit = limit.clamp(1, width.saturating_sub(2).max(1));
    let span = 2 * limit + 1;
    // Every row is matched against its own mean first. A picture that
    // brightens towards one edge would otherwise read as a picture that
    // shifts towards it, and the running integration would turn that reading
    // into a ramp across the whole frame.
    let mut centred = vec![0i32; width * height];
    for (y, row) in centred.chunks_mut(width).enumerate() {
        let source = &luma[y * width..(y + 1) * width];
        let mean = source.iter().map(|&v| v as i32).sum::<i32>() / width as i32;
        for (slot, &value) in row.iter_mut().zip(source) {
            *slot = value as i32 - mean;
        }
    }
    let match_row = |y: usize| -> f32 {
        let mut cost = vec![f32::INFINITY; span];
        for (index, shift) in (-(limit as i64)..=(limit as i64)).enumerate() {
            let x_start = (-shift).max(0) as usize;
            let x_end = (width as i64 - shift).min(width as i64).max(x_start as i64) as usize;
            let overlap = x_end.saturating_sub(x_start);
            if overlap == 0 {
                continue;
            }
            let mut total = 0u64;
            let cur_row = &centred[y * width..(y + 1) * width];
            let prev_row = &centred[(y - 1) * width..y * width];
            for x in x_start..x_end {
                let source = (x as i64 + shift) as usize;
                total += (cur_row[x] - prev_row[source]).unsigned_abs() as u64;
            }
            cost[index] = total as f32 / overlap as f32;
        }
        let best = cost
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(limit);
        let (left, middle, right) = (
            cost[best.saturating_sub(1)],
            cost[best],
            cost[(best + 1).min(span - 1)],
        );
        let denominator = left - 2.0f32 * middle + right;
        let delta = if denominator.abs() > 1e-6 {
            (0.5f32 * (left - right) / denominator).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        (best as i64 - limit as i64) as f32 + delta
    };
    let mut steps = vec![0f32; height];
    let row_count = height - 1;
    let active_bands = bands.clamp(1, row_count.max(1));
    if active_bands <= 1 || row_count <= 4 {
        for y in 1..height {
            steps[y] = match_row(y);
        }
    } else {
        let chunk = row_count.div_ceil(active_bands);
        thread::scope(|scope| {
            let mut rest = &mut steps[1..height];
            let mut y_base = 1usize;
            while !rest.is_empty() {
                let take = chunk.min(rest.len());
                let (head, tail) = rest.split_at_mut(take);
                let start_y = y_base;
                scope.spawn(move || {
                    for (offset, slot) in head.iter_mut().enumerate() {
                        *slot = match_row(start_y + offset);
                    }
                });
                rest = tail;
                y_base += take;
            }
        });
    }
    let mut shifts = vec![0f32; height];
    let mut running = 0f32;
    for y in 1..height {
        running -= steps[y];
        shifts[y] = running;
    }
    let mean = shifts.iter().sum::<f32>() / height as f32;
    for v in shifts.iter_mut() {
        *v -= mean;
    }
    // Center-heavy [1, 6, 1] / 8 kernel preserves constant plateaus and keeps a
    // strictly positive frequency response up to the Nyquist line rate.
    let mut smoothed = vec![0f32; height];
    for y in 0..height {
        let prev = shifts[y.saturating_sub(1)];
        let curr = shifts[y];
        let next = shifts[(y + 1).min(height - 1)];
        smoothed[y] = (prev + 6.0 * curr + next) * 0.125;
    }
    smoothed
}

/// Shift one line by a fractional pixel count. The output takes the input at
/// `x + shift`, so a positive shift moves the picture to the left.
fn shift_line(source: &[u8], width: usize, shift: f32, out: &mut [u8]) {
    let whole = shift.floor();
    let fraction = shift - whole;
    let base = whole as i64;
    for x in 0..width {
        let left = (x as i64 + base).clamp(0, width as i64 - 1) as usize;
        let right = (left + 1).min(width - 1);
        let value = source[left] as f32 + (source[right] as f32 - source[left] as f32) * fraction;
        out[x] = value.round().clamp(0.0, 255.0) as u8;
    }
}

/// Vertical drift of every picture line away from the midpoint of its two
/// neighbours, and the rows that drifted furthest.
fn measure_vertical(luma: &[u8], width: usize, height: usize) -> (Vec<f64>, f64) {
    let mut deviation = vec![0f64; height];
    for y in 1..height - 1 {
        let mut total = 0f64;
        for x in 0..width {
            let i = y * width + x;
            let mid = (luma[i - width] as f64 + luma[i + width] as f64) * 0.5;
            total += (luma[i] as f64 - mid).abs();
        }
        deviation[y] = total / width as f64;
    }
    let mut quiet = deviation[1..height - 1].to_vec();
    let floor = median(&mut quiet);
    (deviation, floor)
}

/// Tracking and jitter stabilization of one picture.
fn stabilize(
    clip: &mut Clip,
    settings: &PictureSettings,
    bands: usize,
    report: &mut Stabilization,
) {
    let (w, h) = (clip.width, clip.height);
    let strength = settings.tracking.clamp(0.0, 1.0);
    let mut working = clip.luma.clone();
    let damaged = head_switch_rows(&working, w, h, &settings.head_switch);
    let count = damaged.iter().filter(|&&flag| flag).count();
    if count > 0 {
        let mut repaired = working.clone();
        replace_head_switch(&working, w, h, &damaged, &mut repaired);
        working = repaired;
        report.head_switch_lines = count;
    }
    if strength <= 0.0 || settings.jitter_limit == 0 {
        clip.luma = working;
        return;
    }
    let limit = settings.jitter_limit.min(w.saturating_sub(1).max(1));
    let shifts = measure_horizontal(&working, w, h, limit, bands);
    let mut shifted = vec![0u8; w * h];
    let mut jitter = 0f64;
    for y in 0..h {
        let correction = (shifts[y] as f64 * strength).clamp(-(limit as f64), limit as f64);
        jitter += correction * correction;
    }
    parallel_rows(h, w, bands, 0, &mut shifted, &|first, last, band, base| {
        for y in first..last {
            let row = (y - base) * w;
            let correction = (shifts[y] as f64 * strength).clamp(-(limit as f64), limit as f64);
            shift_line(
                &working[y * w..(y + 1) * w],
                w,
                correction as f32,
                &mut band[row..row + w],
            );
        }
    });
    report.shifts = shifts.iter().map(|v| *v as f64).collect();
    report.jitter = (jitter / h as f64).sqrt();
    let (deviation, floor) = measure_vertical(&shifted, w, h);
    let mut vertical = shifted.clone();
    let mut rows = 0usize;
    if floor > 0.0 {
        for y in 1..h - 1 {
            let excess = (deviation[y] / floor - 1.0) / 2.0;
            let alpha = (strength * excess).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                continue;
            }
            rows += 1;
            for x in 0..w {
                let i = y * w + x;
                let mid = (shifted[i - w] as f64 + shifted[i + w] as f64) * 0.5;
                let value = shifted[i] as f64 + alpha * (mid - shifted[i] as f64);
                vertical[i] = value.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    report.jitter_rows = rows;
    clip.luma = vertical;
}

/// Corrections measured for one picture.
#[derive(Clone, Debug, Default)]
pub struct Stabilization {
    /// Horizontal correction per picture line, in pixels.
    pub shifts: Vec<f64>,
    /// Spread of those corrections, in pixels.
    pub jitter: f64,
    /// Rows replaced at the field edges.
    pub head_switch_lines: usize,
    /// Rows rebuilt vertically because they drifted off the line grid.
    pub jitter_rows: usize,
}

// ---------------------------------------------------------------- denoise

/// Range weights for the edge aware luma filter, indexed by the absolute
/// difference from the centre pixel.
fn range_table(sigma: f64) -> Vec<u16> {
    (0..=127)
        .map(|d| {
            let value = (-(d as f64 * d as f64) / (2.0 * sigma * sigma)).exp();
            (value * 1000.0).round() as u16
        })
        .collect()
}

/// Edge aware luma denoise. A centre weighted neighbourhood is averaged with a
/// range weight that keeps pixels far from the centre value out of the result,
/// so an edge survives while flat noise is smoothed away.
fn denoise_luma(
    src: &[u8],
    width: usize,
    height: usize,
    strength: f64,
    bands: usize,
    out: &mut [u8],
) {
    let table = range_table(3.0 + 40.0 * strength.clamp(0.0, 1.0));
    const KERNEL: [i64; 5] = [1, 4, 6, 4, 1];
    parallel_rows(height, width, bands, 2, out, &|first, last, band, base| {
        for y in first..last {
            let row = (y - base) * width;
            for x in 0..width {
                let centre = src[y * width + x] as i32;
                let mut sum = 0u64;
                let mut weight = 0u64;
                for dy in -2i32..=2 {
                    let yy = (y as i32 + dy).clamp(0, height as i32 - 1) as usize;
                    let ky = KERNEL[(dy + 2) as usize];
                    for dx in -2i32..=2 {
                        let xx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                        let value = src[yy * width + xx] as i32;
                        let range = table[(value - centre).unsigned_abs().min(127) as usize] as u64;
                        let spatial = (ky * KERNEL[(dx + 2) as usize]) as u64;
                        let combined = spatial * range;
                        sum += combined * value as u64;
                        weight += combined;
                    }
                }
                band[row + x] = ((sum + weight / 2) / weight.max(1)).min(255) as u8;
            }
        }
    });
}

/// Chroma speckle removal. A nine sample median replaces isolated colour
/// speckle without pulling the surrounding colour across the result.
fn denoise_chroma(
    src: &[u8],
    width: usize,
    height: usize,
    strength: f64,
    bands: usize,
    out: &mut [u8],
) {
    let blend = strength.clamp(0.0, 1.0);
    parallel_rows(height, width, bands, 1, out, &|first, last, band, base| {
        let mut window = [0u8; 9];
        for y in first..last {
            let row = (y - base) * width;
            for x in 0..width {
                let mut count = 0;
                for dy in -1i32..=1 {
                    let yy = (y as i32 + dy).clamp(0, height as i32 - 1) as usize;
                    for dx in -1i32..=1 {
                        let xx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                        window[count] = src[yy * width + xx];
                        count += 1;
                    }
                }
                window.sort_unstable();
                let median = window[4];
                let centre = src[y * width + x];
                band[row + x] =
                    (centre as f64 + blend * (median as f64 - centre as f64)).round() as u8;
            }
        }
    });
}

/// Running picture used by the temporal stage. The stage measures how every
/// block of the current picture moved from the picture before it and averages
/// each block with the place it moved from, so the grain that changes from
/// picture to picture falls away while detail that stays put is kept. A block
/// that did not match is left out of the average, and inside a block a part
/// that moved is left out on its own, so a moving edge is never smeared.
struct TemporalDenoise {
    width: usize,
    height: usize,
    previous: Vec<u8>,
    primed: bool,
}

impl TemporalDenoise {
    fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            previous: vec![0u8; width * height],
            primed: false,
        }
    }

    /// Fold one picture into the picture before it. The strength decides how
    /// much of the match is kept. The first picture is kept as recorded, so a
    /// capture never opens on a half averaged frame.
    fn apply(&mut self, src: &[u8], strength: f64, bands: usize, out: &mut [u8]) {
        if !self.primed {
            self.previous.copy_from_slice(src);
            self.primed = true;
            out.copy_from_slice(src);
            return;
        }
        let strength = strength.clamp(0.0, 1.0);
        let weight = strength / (1.0 + strength);
        let field = measure_motion_with_cap(
            src,
            &self.previous,
            self.width,
            self.height,
            MOTION_BLOCK,
            MOTION_RANGE,
            bands,
            24.0,
        );
        compensate_with_gate(
            src,
            &self.previous,
            &field,
            self.width,
            self.height,
            weight,
            bands,
            14.0,
            26.0,
            out,
        );
        self.previous.copy_from_slice(out);
    }
}

// ---------------------------------------------------------------- dropouts

/// How long a run of off picture samples may be and still be a dropout. A
/// dropout is a brief loss of signal from the tape; a dark or bright region of
/// the picture is longer than this.
const DROPOUT_RUN: usize = 24;

/// How far a sample must sit from the lines around it, in code values, for the
/// sample to count as having left the picture.
const DROPOUT_STEP: f64 = 64.0;

/// How far the two ends of a run may disagree for the run to be an interruption
/// of a continuous picture rather than a change of scene.
const DROPOUT_JOIN: f64 = 32.0;

/// One run of samples on one line that left the picture.
#[derive(Clone, Copy, Debug)]
struct Dropout {
    /// The line the run sits on.
    line: usize,
    /// The first sample of the run.
    start: usize,
    /// How many samples the run holds.
    length: usize,
}

/// Whether one sample sits away from the picture on the lines around it. A
/// sample is off the picture when it disagrees with the line above it and the
/// line below it at the same column, because the picture carries through both
/// of them. On the top and bottom lines only one neighbour exists, so the
/// sample is judged against that one.
fn off_picture(plane: &[u8], width: usize, height: usize, x: usize, y: usize) -> bool {
    let above = y.saturating_sub(1);
    let below = (y + 1).min(height - 1);
    let value = plane[y * width + x] as f64;
    let top = plane[above * width + x] as f64;
    let bottom = plane[below * width + x] as f64;
    if above == y {
        (value - bottom).abs() > DROPOUT_STEP
    } else if below == y {
        (value - top).abs() > DROPOUT_STEP
    } else {
        (value - top).abs() > DROPOUT_STEP && (value - bottom).abs() > DROPOUT_STEP
    }
}

/// Whether the picture is continuous across a run, so the run interrupts it
/// rather than being a change of scene. The samples on either side of the run
/// are compared; when they agree, the run is a gap in one picture.
fn interrupts_picture(plane: &[u8], width: usize, dropout: &Dropout) -> bool {
    let before = dropout
        .start
        .checked_sub(1)
        .map(|index| plane[dropout.line * width + index] as f64);
    let after = (dropout.start + dropout.length < width)
        .then(|| plane[dropout.line * width + dropout.start + dropout.length] as f64);
    match (before, after) {
        (Some(left), Some(right)) => (left - right).abs() <= DROPOUT_JOIN,
        // At the edge of the picture there is only one side to compare, and a
        // run that reaches the edge is still a dropout.
        _ => true,
    }
}

/// Find every dropout on one plane.
///
/// A dropout is a short run of samples that each sit away from the lines above
/// and below them, and whose two ends agree, so the run is a gap in one
/// continuous picture. Scene content is either longer than a dropout or
/// continuous with a neighbouring line, so it is left alone.
fn find_dropouts(plane: &[u8], width: usize, height: usize) -> Vec<Dropout> {
    let mut found = Vec::new();
    for y in 0..height {
        let mut x = 0;
        while x < width {
            if !off_picture(plane, width, height, x, y) {
                x += 1;
                continue;
            }
            let start = x;
            while x < width && off_picture(plane, width, height, x, y) {
                x += 1;
            }
            let dropout = Dropout {
                line: y,
                start,
                length: x - start,
            };
            if dropout.length <= DROPOUT_RUN && interrupts_picture(plane, width, &dropout) {
                found.push(dropout);
            }
        }
    }
    found
}

/// Fill every dropout from the picture around it. Each lost sample is replaced
/// by the picture before this one at the same place when that picture did not
/// lose signal there too, together with the samples at the same column on the
/// lines above and below, which carry the picture the dropout interrupted.
fn conceal_dropouts(
    plane: &mut [u8],
    width: usize,
    height: usize,
    dropouts: &[Dropout],
    previous: Option<&[u8]>,
) {
    for dropout in dropouts {
        let above = dropout.line.saturating_sub(1);
        let below = (dropout.line + 1).min(height - 1);
        for offset in 0..dropout.length {
            let x = dropout.start + offset;
            if x >= width {
                break;
            }
            let mut sum = 0f64;
            let mut count = 0f64;
            // The picture before this one holds the true sample at this place,
            // so it is used when it did not lose signal here too.
            if let Some(previous) = previous {
                if !off_picture(previous, width, height, x, dropout.line) {
                    sum += previous[dropout.line * width + x] as f64;
                    count += 1.0;
                }
            }
            if above != dropout.line {
                sum += plane[above * width + x] as f64;
                count += 1.0;
            }
            if below != dropout.line {
                sum += plane[below * width + x] as f64;
                count += 1.0;
            }
            plane[dropout.line * width + x] =
                (sum / count.max(1.0)).round().clamp(0.0, 255.0) as u8;
        }
    }
}

// ---------------------------------------------------------------- container

/// A whole capture: pictures and interleaved sound.
#[derive(Clone, Debug)]
pub struct Container {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub frames: Vec<Clip>,
    pub samples: Vec<f32>,
}

impl Container {
    pub fn new(width: usize, height: usize, field_order: FieldOrder) -> Self {
        Self {
            width,
            height,
            channels: 0,
            sample_rate: 0,
            frames: vec![Clip::new(width, height, field_order)],
            samples: Vec::new(),
        }
    }
    pub fn sound_frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels
        }
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Write the capture container described at the end of this file.
pub fn write_container(path: &Path, tape: &Container) -> R<()> {
    if tape.frames.is_empty() {
        return Err("The capture holds no pictures".into());
    }
    let (w, h) = (tape.frames[0].width, tape.frames[0].height);
    if w % 2 != 0 || h % 2 != 0 || w < 2 || h < 2 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    for frame in &tape.frames {
        if frame.width != w || frame.height != h {
            return Err("Every picture of a capture shares one geometry".into());
        }
    }
    if tape.channels > 0 && tape.sample_rate == 0 {
        return Err("Sound needs a sample rate".into());
    }
    if tape.channels > 0 && tape.samples.len() % tape.channels != 0 {
        return Err("The sound does not end on a whole frame".into());
    }
    let total_bytes = 48usize
        .checked_add(
            tape.frames
                .len()
                .checked_mul(w * h * 3 / 2)
                .ok_or("Capture video size overflows")?,
        )
        .and_then(|n| n.checked_add(tape.samples.len().checked_mul(4)?))
        .ok_or("Capture output size overflows")?;
    crate::tape_media::check_tape_allocation_budget(total_bytes as u64, "DISCTAPE1 output buffer")?;
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&CONTAINER_MAGIC);
    put_u32(&mut out, CONTAINER_VERSION);
    put_u32(&mut out, w as u32);
    put_u32(&mut out, h as u32);
    put_u32(&mut out, tape.frames[0].field_order.id());
    put_u64(&mut out, tape.frames.len() as u64);
    put_u32(&mut out, tape.channels as u32);
    put_u32(&mut out, tape.sample_rate);
    put_u64(&mut out, tape.sound_frames() as u64);
    for frame in &tape.frames {
        out.extend_from_slice(&frame.luma);
        out.extend_from_slice(&frame.cb);
        out.extend_from_slice(&frame.cr);
    }
    for sample in &tape.samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    crate::tape_media::write_bytes_exclusive(path, &out)?;
    Ok(())
}

fn take_u32(bytes: &[u8], at: &mut usize) -> R<u32> {
    let end = *at + 4;
    if end > bytes.len() {
        return Err("The capture header is cut short".into());
    }
    let v = u32::from_le_bytes(bytes[*at..end].try_into().unwrap());
    *at = end;
    Ok(v)
}
fn take_u64(bytes: &[u8], at: &mut usize) -> R<u64> {
    let end = *at + 8;
    if end > bytes.len() {
        return Err("The capture header is cut short".into());
    }
    let v = u64::from_le_bytes(bytes[*at..end].try_into().unwrap());
    *at = end;
    Ok(v)
}

/// Read the capture container described at the end of this file.
pub fn read_container(path: &Path) -> R<Container> {
    crate::tape_media::validate_regular_source_path(path)?;
    let file_len = std::fs::symlink_metadata(path)
        .map_err(|e| e.to_string())?
        .len();
    crate::tape_media::check_tape_allocation_budget(file_len, "DISCTAPE1 capture read")?;
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() < CONTAINER_MAGIC.len() || bytes[..CONTAINER_MAGIC.len()] != CONTAINER_MAGIC {
        return Err(format!(
            "{} is not a tape capture. Raw pictures need --size WIDTHxHEIGHT.",
            path.display()
        ));
    }
    let mut at = CONTAINER_MAGIC.len();
    let version = take_u32(&bytes, &mut at)?;
    if version != CONTAINER_VERSION {
        return Err(format!("Capture version {version} is not supported"));
    }
    let w = take_u32(&bytes, &mut at)? as usize;
    let h = take_u32(&bytes, &mut at)? as usize;
    let order = FieldOrder::from_id(take_u32(&bytes, &mut at)?)?;
    let count = take_u64(&bytes, &mut at)? as usize;
    let channels = take_u32(&bytes, &mut at)? as usize;
    let rate = take_u32(&bytes, &mut at)?;
    let sound_frames = take_u64(&bytes, &mut at)? as usize;
    if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    if count == 0 || count > 1_000_000 {
        return Err(format!("Capture holds {count} pictures"));
    }
    if channels > 64 {
        return Err(format!("Capture holds {channels} sound channels"));
    }
    let plane = w.checked_mul(h).ok_or("Capture geometry overflows")?;
    let cplane = (w / 2)
        .checked_mul(h / 2)
        .ok_or("Capture geometry overflows")?;
    let frame_bytes = cplane
        .checked_mul(2)
        .and_then(|c| plane.checked_add(c))
        .ok_or("Capture frame size overflows")?;
    let frames_bytes = count
        .checked_mul(frame_bytes)
        .ok_or("Capture video size overflows")?;
    let sound_bytes = sound_frames
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Capture sound size overflows")?;
    let required = at
        .checked_add(frames_bytes)
        .and_then(|n| n.checked_add(sound_bytes))
        .ok_or("The capture is cut short")?;
    if required > bytes.len() {
        return Err("The capture is cut short".into());
    }
    let mut frames = Vec::with_capacity(count);
    for _ in 0..count {
        let luma = bytes[at..at + plane].to_vec();
        at += plane;
        let cb = bytes[at..at + cplane].to_vec();
        at += cplane;
        let cr = bytes[at..at + cplane].to_vec();
        at += cplane;
        frames.push(Clip {
            width: w,
            height: h,
            luma,
            cb,
            cr,
            field_order: order,
        });
    }
    let samples = bytes[at..at + sound_bytes]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(Container {
        width: w,
        height: h,
        channels,
        sample_rate: rate,
        frames,
        samples,
    })
}

// ---------------------------------------------------------------- transforms

/// In place discrete Fourier transform of one power of two length. `sign` is
/// -1 for the forward transform and +1 for the inverse.
fn transform(re: &mut [f64], im: &mut [f64], sign: f64) {
    let n = re.len();
    assert!(
        n.is_power_of_two() && n >= 2,
        "Transform length must be a power of two"
    );
    let mut j = 0usize;
    for i in 0..n {
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
        let mut m = n >> 1;
        while m != 0 && j & m != 0 {
            j ^= m;
            m >>= 1;
        }
        j |= m;
    }
    let twiddle: Vec<(f64, f64)> = (0..n / 2)
        .map(|k| {
            let angle = sign * 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            (angle.cos(), angle.sin())
        })
        .collect();
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        let mut base = 0usize;
        while base < n {
            let mut index = 0usize;
            for k in 0..half {
                let (wr, wi) = twiddle[index];
                let a = base + k;
                let b = a + half;
                let tr = wr * re[b] - wi * im[b];
                let ti = wr * im[b] + wi * re[b];
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                index += step;
            }
            base += len;
        }
        len <<= 1;
    }
}

/// Power of every bin below Nyquist of one Hann windowed segment.
#[cfg(test)]
fn spectrum(segment: &[f32]) -> Vec<f64> {
    let n = segment.len().next_power_of_two().max(2);
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    let m = segment.len().max(1) as f64;
    for (i, value) in segment.iter().enumerate() {
        let window = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / m).cos());
        re[i] = *value as f64 * window;
    }
    transform(&mut re, &mut im, -1.0);
    re[0..n / 2]
        .iter()
        .zip(&im[0..n / 2])
        .map(|(r, i)| r * r + i * i)
        .collect()
}

// ---------------------------------------------------------------- sound

/// Remove the standing offset of one channel.
fn remove_dc(channel: &mut [f32]) {
    if channel.is_empty() {
        return;
    }
    let mean = channel.iter().sum::<f32>() / channel.len() as f32;
    for value in channel.iter_mut() {
        *value -= mean;
    }
}

/// Hann-windowed zero-padded power spectrum of a DC-removed segment, returning
/// `(positive_bin_powers, window_energy_sum)` with `fft_n` points.
fn padded_dc_free_spectrum(segment: &[f32], fft_n: usize) -> (Vec<f64>, f64) {
    let n = fft_n
        .next_power_of_two()
        .max(segment.len().next_power_of_two())
        .max(2);
    let m = segment.len();
    if m == 0 {
        return (vec![0.0; n / 2], 1.0);
    }
    let mean = segment.iter().map(|&v| v as f64).sum::<f64>() / m as f64;
    let mut re = vec![0.0; n];
    let mut im = vec![0.0; n];
    let denom = m.max(1) as f64;
    let mut w2 = 0.0f64;
    for (i, &value) in segment.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / denom).cos());
        w2 += w * w;
        re[i] = (value as f64 - mean) * w;
    }
    transform(&mut re, &mut im, -1.0);
    let power = re[0..n / 2]
        .iter()
        .zip(&im[0..n / 2])
        .map(|(r, i)| r * r + i * i)
        .collect();
    (power, w2.max(1e-12))
}

/// Mains frequency of one channel: the strongest narrowband peak in the 40 to
/// 70 hertz band, resolved with `<= 0.5 Hz` DFT bin spacing across all sample
/// rates (8 kHz through 96+ kHz), or zero when the channel holds no hum above
/// its local low-frequency noise floor.
fn measure_hum(channel: &[f32], rate: u32) -> f64 {
    let min_samples = ((rate as usize) / 20).max(256);
    if channel.len() < min_samples || rate == 0 {
        return 0.0;
    }
    let take = channel
        .len()
        .min(((rate as usize) * 2).clamp(4096, 131_072));
    let segment = &channel[..take];
    let fft_n = ((rate as usize) * 2)
        .next_power_of_two()
        .max(take.next_power_of_two())
        .clamp(16_384, 262_144);
    let (power, w2) = padded_dc_free_spectrum(segment, fft_n);
    let bin = rate as f64 / fft_n as f64;
    let low = (40.0 / bin).ceil() as usize;
    let high = (70.0 / bin).floor() as usize;
    if low > high || high >= power.len() {
        return 0.0;
    }
    let mut best = low;
    for k in (low + 1)..=high {
        if power[k] > power[best] {
            best = k;
        }
    }
    let peak = power[best];
    // Parseval mean-square power of the peak bin; reject digital silence.
    let peak_ms = 2.0 * peak / (fft_n as f64 * w2);
    if peak_ms < 1e-9 {
        return 0.0;
    }
    let best_freq = best as f64 * bin;
    // Exclude the Hann main lobe around the fundamental and its 2nd harmonic
    // when estimating the local background floor across 15..=130 Hz.
    let lobe_hz = (2.5 * rate as f64 / take as f64).max(3.5);
    let floor_lo = ((15.0 / bin).ceil() as usize).max(1);
    let floor_hi = ((130.0 / bin).floor() as usize).min(power.len().saturating_sub(1));
    let mut quiet = Vec::new();
    if floor_lo <= floor_hi {
        for k in floor_lo..=floor_hi {
            let f = k as f64 * bin;
            if (f - best_freq).abs() <= lobe_hz || (f - 2.0 * best_freq).abs() <= lobe_hz {
                continue;
            }
            quiet.push(power[k]);
        }
    }
    if quiet.len() < 4 {
        return 0.0;
    }
    quiet.sort_by(f64::total_cmp);
    let floor = quiet[quiet.len() / 2];
    if peak <= floor * 10.0 {
        return 0.0;
    }
    let delta = if best > 0 && best + 1 < power.len() {
        let p_m1 = power[best - 1].max(1e-30).ln();
        let p_0 = power[best].max(1e-30).ln();
        let p_p1 = power[best + 1].max(1e-30).ln();
        let denom = p_m1 - 2.0 * p_0 + p_p1;
        if denom < -1e-12 {
            (0.5 * (p_m1 - p_p1) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    ((best as f64 + delta) * bin).clamp(40.0, 70.0)
}

/// Replace single sample impulses and short crackles by an interpolation
/// across the damaged samples. Uses 4th-order high-frequency innovation with
/// local block MAD and RMS scaling so smooth tones, silence transitions, and
/// codec quantization ripple never trigger false click counts.
fn remove_clicks(channel: &mut [f32], threshold: f64) -> usize {
    let n = channel.len();
    if n < 7 {
        return 0;
    }
    let mut deviation = vec![0f32; n];
    deviation[1] = (2.0 * channel[1] - channel[0] - channel[2]).abs() * 0.5;
    deviation[n - 2] = (2.0 * channel[n - 2] - channel[n - 3] - channel[n - 1]).abs() * 0.5;
    for i in 2..n - 2 {
        // Normalized by 6.0 so a single-sample impulse of height A yields A,
        // while smooth low/mid-frequency sinusoids are attenuated by w^4 / 6.
        deviation[i] = (channel[i - 2] - 4.0 * channel[i - 1] + 6.0 * channel[i]
            - 4.0 * channel[i + 1]
            + channel[i + 2])
            .abs()
            / 6.0;
    }

    const BLOCK: usize = 1024;
    let scale_factor = (threshold as f32 / 4.0).max(0.25);
    let mut limits = vec![f32::INFINITY; n];
    let mut block_buf = Vec::with_capacity(BLOCK);
    let mut b_start = 1usize;
    while b_start < n - 1 {
        let mut b_end = (b_start + BLOCK).min(n - 1);
        if (n - 1) - b_end < BLOCK / 4 {
            b_end = n - 1;
        }
        let slice = &channel[b_start..b_end];
        let len_f = slice.len().max(1) as f32;
        let mean = slice.iter().copied().sum::<f32>() / len_f;
        let rms = (slice
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / len_f)
            .sqrt();
        block_buf.clear();
        block_buf.extend_from_slice(&deviation[b_start..b_end]);
        block_buf.sort_by(f32::total_cmp);
        let spread = block_buf[block_buf.len() / 2] * 1.4826;
        let block_limit = (spread * threshold as f32)
            .max(rms * 0.24 * scale_factor)
            .max(0.035 * scale_factor);
        for slot in &mut limits[b_start..b_end] {
            *slot = block_limit;
        }
        b_start = b_end;
    }

    let mut repaired = 0usize;
    let mut i = 2usize;
    while i + 2 < n {
        if deviation[i] <= limits[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i + 2 < n
            && (deviation[i] > limits[i]
                || (i + 1 < n - 2 && i - start < 8 && deviation[i + 1] > limits[i + 1])
                || (i + 2 < n - 2 && i - start < 8 && deviation[i + 2] > limits[i + 2]))
        {
            i += 1;
        }
        let end = i;
        // A long run is a programme transient, not a click, and is left alone.
        if end - start > 12 {
            continue;
        }
        let left_idx = start - 1;
        let right_idx = end.min(n - 1);
        let left = channel[left_idx];
        let right = channel[right_idx];
        let span = (right_idx - left_idx) as f32;
        for j in start..right_idx {
            let t = (j - left_idx) as f32 / span;
            channel[j] = left + (right - left) * t;
        }
        repaired += 1;
        i = (right_idx + 8).min(n - 2);
    }
    repaired
}

/// Reduce broadband hiss. A tracked noise floor is subtracted from every bin
/// that sits at the floor and the phase of the measured sound is kept, so the
/// result stays in step with the original. Bins standing far above the frame's
/// own broadband floor carry programme rather than hiss - mains hum, a steady
/// tone - and are left alone, so the subtraction cannot take them with it.
fn reduce_hiss(channel: &mut [f32], amount: f64) {
    const LENGTH: usize = 1024;
    const HOP: usize = 256;
    let n = channel.len();
    let amount = amount.clamp(0.0, 1.0);
    if n < LENGTH || amount <= 0.0 {
        return;
    }
    let window: Vec<f64> = (0..LENGTH)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / LENGTH as f64).cos()))
        .collect();
    let over = 1.0 + 2.0 * amount;
    let floor = 0.05;
    // Pad both ends by half a frame, reflecting the signal, so the first and
    // last samples of the channel sit near the peak of an analysis window. The
    // Hann window is zero at its own edges, so without this the overlap-add
    // weight at the channel ends is near zero and the subtraction residue,
    // which does not respect the window, divides by it and spikes.
    let pad = LENGTH / 2;
    let total = n + 2 * pad;
    let mut sig = vec![0f64; total];
    for (i, slot) in sig[pad..pad + n].iter_mut().enumerate() {
        *slot = channel[i] as f64;
    }
    for i in 0..pad {
        sig[pad - 1 - i] = sig[pad + i];
        sig[pad + n + i] = sig[pad + n - 1 - i];
    }
    let frames = (total - LENGTH) / HOP + usize::from((total - LENGTH) % HOP != 0) + 1;
    let mut mixed = vec![0f64; total];
    let mut weight = vec![0f64; total];
    let mut noise = vec![f64::INFINITY; LENGTH / 2];
    let mut magnitudes = vec![0f64; LENGTH / 2];
    let mut re = vec![0f64; LENGTH];
    let mut im = vec![0f64; LENGTH];
    for frame in 0..frames {
        let start = (frame * HOP).min(total - LENGTH);
        for i in 0..LENGTH {
            re[i] = sig[start + i] * window[i];
            im[i] = 0.0;
        }
        transform(&mut re, &mut im, -1.0);
        for k in 0..LENGTH / 2 {
            magnitudes[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
        }
        // A low quantile of this frame's spectrum: the level of the broadband
        // floor. Programme components stand far above it.
        let mut sorted = magnitudes.clone();
        sorted.sort_by(f64::total_cmp);
        let quiet = sorted[sorted.len() / 4];
        for k in 0..LENGTH / 2 {
            let magnitude = magnitudes[k];
            // Minimum statistics: the floor falls fast and rises slowly, so a
            // loud passage cannot lift the estimate of the quiet ones.
            noise[k] = if magnitude < noise[k] {
                magnitude
            } else {
                noise[k] + 0.02 * (magnitude - noise[k])
            };
            let clean = if magnitude > quiet * 4.0 {
                magnitude
            } else {
                (magnitude - over * noise[k]).max(floor * magnitude)
            };
            let phase = im[k].atan2(re[k]);
            re[k] = clean * phase.cos();
            im[k] = clean * phase.sin();
            if k > 0 {
                re[LENGTH - k] = re[k];
                im[LENGTH - k] = -im[k];
            }
        }
        transform(&mut re, &mut im, 1.0);
        let scale = 1.0 / LENGTH as f64;
        for i in 0..LENGTH {
            mixed[start + i] += re[i] * scale * window[i];
            weight[start + i] += window[i] * window[i];
        }
    }
    for i in 0..n {
        channel[i] = (mixed[pad + i] / weight[pad + i].max(1e-9)) as f32;
    }
}

/// Measure the condition of one channel using DC-free Parseval-normalized
/// Hann-windowed spectra averaged across up to four windows spanning the clip,
/// with `<= 1.0 Hz` frequency bin spacing across all sample rates.
fn measure_channel(channel: &[f32], rate: u32) -> Metrics {
    let mut metrics = Metrics {
        hum_level: -96.0,
        hiss_level: -96.0,
        peak: -96.0,
        ..Default::default()
    };
    if channel.is_empty() {
        return metrics;
    }
    let peak = channel.iter().fold(0f32, |m, v| m.max(v.abs()));
    metrics.peak = if peak > 0.0 {
        (20.0 * (peak as f64).log10()).max(-96.0)
    } else {
        -96.0
    };
    let eff_rate = rate.max(1) as usize;
    let win_len = channel.len().min(eff_rate.clamp(4096, 32_768));
    if win_len < 16 {
        return metrics;
    }
    let fft_n = eff_rate
        .next_power_of_two()
        .max(win_len.next_power_of_two())
        .clamp(4096, 65_536);
    let bin = eff_rate as f64 / fft_n as f64;
    let windows = if channel.len() <= win_len {
        1usize
    } else {
        ((channel.len() - win_len) / (win_len / 2).max(1) + 1).clamp(1, 4)
    };
    let mut hum_ms_sum = 0.0f64;
    let mut hiss_ms_sum = 0.0f64;
    for w_idx in 0..windows {
        let start = if windows == 1 {
            0
        } else {
            (channel.len() - win_len) * w_idx / (windows - 1)
        };
        let seg = &channel[start..start + win_len];
        let (power, w2) = padded_dc_free_spectrum(seg, fft_n);
        let scale = 2.0 / (fft_n as f64 * w2);
        let band_ms = |low: f64, high: f64| -> f64 {
            let lo = ((low / bin).ceil() as usize).max(1);
            let hi = ((high / bin).floor() as usize).min(power.len().saturating_sub(1));
            if lo > hi {
                0.0
            } else {
                power[lo..=hi].iter().sum::<f64>() * scale
            }
        };
        hum_ms_sum += band_ms(40.0, 70.0);
        hiss_ms_sum += band_ms(4000.0, eff_rate as f64 * 0.499);
    }
    let hum_ms = hum_ms_sum / windows as f64;
    let hiss_ms = hiss_ms_sum / windows as f64;
    metrics.hum_level = if hum_ms > 0.0 {
        (10.0 * hum_ms.log10()).max(-96.0)
    } else {
        -96.0
    };
    metrics.hiss_level = if hiss_ms > 0.0 {
        (10.0 * hiss_ms.log10()).max(-96.0)
    } else {
        -96.0
    };
    metrics
}

/// Measure interleaved multi-channel PCM sound without modifying it.
pub fn measure_sound_block(samples: &[f32], rate: u32, channels: usize) -> Metrics {
    if channels == 0 || samples.len() < channels {
        return Metrics::default();
    }
    let frames = samples.len() / channels;
    let mut planes: Vec<Vec<f32>> = (0..channels).map(|_| vec![0f32; frames]).collect();
    for (index, &value) in samples[..frames * channels].iter().enumerate() {
        planes[index % channels][index / channels] = value;
    }
    let mut out = Metrics {
        peak: -96.0,
        ..Default::default()
    };
    for plane in &planes {
        let m = measure_channel(plane, rate);
        out.hum_level += m.hum_level;
        out.hiss_level += m.hiss_level;
        out.peak = out.peak.max(m.peak);
    }
    let count = channels as f64;
    out.hum_level /= count;
    out.hiss_level /= count;
    out
}

/// Clean one channel in place and report what changed.
fn clean_channel(channel: &mut [f32], rate: u32, settings: &SoundSettings) -> (Metrics, usize) {
    if settings.dc_removal {
        remove_dc(channel);
    }
    let mut clicks = 0;
    if settings.clicks {
        clicks = remove_clicks(channel, settings.click_threshold);
    }
    transport_correct(channel, rate, settings);
    if settings.hiss > 0.0 {
        reduce_hiss(channel, settings.hiss);
    }
    let mut after = measure_channel(channel, rate);
    after.clicks = clicks;
    (after, clicks)
}

/// Correct the tape transport's own damage in one channel. The wow and
/// flutter of a worn transport speed are removed first, by resampling every
/// pitch window onto a steady rate, and the mains hum the transport picks up
/// is notched next, at the frequency the sound itself measures. The channel's
/// click and hiss stages carry those defects, so the transport stage leaves
/// them to them.
fn transport_correct(channel: &mut [f32], rate: u32, settings: &SoundSettings) {
    if settings.wow_flutter <= 0.0 && !settings.hum {
        return;
    }
    let rate_u32 = rate.max(1);
    let rate = rate_u32 as f64;
    let mut samples: Vec<f64> = channel.iter().map(|&value| value as f64).collect();
    if settings.wow_flutter > 0.0 {
        let frame = (TAPE_PITCH_FRAME_MS * rate / 1000.0).round().max(1.0) as usize;
        let hop = (frame / 2).max(1);
        let trend = (TAPE_PITCH_TREND_S * rate / hop as f64).round().max(1.0) as usize;
        let (corrected, _, _) = crate::tape_audio::stabilize_pitch(
            &samples,
            rate,
            TAPE_PITCH_FRAME_MS,
            TAPE_PITCH_LAG_MS,
            TAPE_PITCH_CONFIDENCE,
            trend,
            settings.wow_flutter.clamp(0.0, 1.0),
        );
        samples = corrected;
    }
    if settings.hum {
        // A named frequency is used as given. A measured one is gated by the
        // spectrum measure, so a sound with no hum standing out is not
        // notched, and the tape transport's own mains measure picks the
        // frequency the notch sits on.
        let frequency = if settings.hum_frequency > 0.0 {
            settings.hum_frequency
        } else if measure_hum(channel, rate_u32) > 0.0 {
            crate::tape_audio::measure_mains(&samples, rate)
        } else {
            0.0
        };
        if frequency > 0.0 {
            crate::tape_audio::notch_hum(
                &mut samples,
                rate,
                frequency,
                TAPE_HUM_BANDWIDTH_HZ,
                settings.hum_harmonics,
            );
        }
    }
    for (slot, &value) in channel.iter_mut().zip(samples.iter()) {
        *slot = value as f32;
    }
}

/// An advisor backed by a stored proposal. Any provider that answers with the
/// documented JSON shape can be used, so the product names no provider.
pub struct StoredAdvisor {
    tuning: Tuning,
}

impl StoredAdvisor {
    pub fn load(path: &Path) -> R<Self> {
        crate::tape_media::validate_regular_source_path(path)?;
        Ok(Self {
            tuning: parse_tuning(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)?,
        })
    }
}

impl TuningAdvisor for StoredAdvisor {
    fn advise(&self, _metrics: &Metrics) -> Option<Tuning> {
        Some(self.tuning.clone())
    }
}

/// Clean one interleaved sound block. Every channel is measured and cleaned on
/// its own, so a channel carrying hum alone is not corrected by another one.
/// Returns the condition before and after the pass.
pub fn clean_sound(
    samples: &mut [f32],
    rate: u32,
    channels: usize,
    settings: &SoundSettings,
    workers: usize,
) -> R<(Metrics, Metrics)> {
    settings.validate()?;
    if workers > MAX_WORKERS {
        return Err(format!(
            "workers must be 0 (auto) or sit between 1 and {MAX_WORKERS}"
        ));
    }
    if channels == 0 {
        return Ok((Metrics::default(), Metrics::default()));
    }
    if samples.len() % channels != 0 {
        return Err("The sound does not end on a whole frame".into());
    }
    let frames = samples.len() / channels;
    let mut planes: Vec<Vec<f32>> = (0..channels).map(|_| vec![0f32; frames]).collect();
    for (index, value) in samples.iter().enumerate() {
        planes[index % channels][index / channels] = *value;
    }
    let mut before = Metrics::default();
    for plane in &planes {
        let measured = measure_channel(plane, rate);
        before.hum_level += measured.hum_level;
        before.hiss_level += measured.hiss_level;
        before.peak = before.peak.max(measured.peak);
    }
    let count = channels as f64;
    before.hum_level /= count;
    before.hiss_level /= count;
    let mut cleaned: Vec<(Metrics, usize)> = vec![(Metrics::default(), 0); channels];
    let bands = worker_bands(workers, channels).min(channels).max(1);
    if bands <= 1 {
        for (index, plane) in planes.iter_mut().enumerate() {
            cleaned[index] = clean_channel(plane, rate, settings);
        }
    } else {
        let width = channels.div_ceil(bands);
        thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut rest: &mut [Vec<f32>] = &mut planes;
            while !rest.is_empty() {
                let take = rest.len().min(width);
                let (head, tail) = rest.split_at_mut(take);
                handles.push(scope.spawn(move || {
                    head.iter_mut()
                        .map(|plane| clean_channel(plane, rate, settings))
                        .collect::<Vec<_>>()
                }));
                rest = tail;
            }
            let mut index = 0;
            for handle in handles {
                for result in handle.join().unwrap_or_default() {
                    cleaned[index] = result;
                    index += 1;
                }
            }
        });
    }
    let mut after = Metrics::default();
    for (measured, clicks) in &cleaned {
        after.hum_level += measured.hum_level;
        after.hiss_level += measured.hiss_level;
        after.peak = after.peak.max(measured.peak);
        after.clicks += *clicks;
    }
    after.hum_level /= count;
    after.hiss_level /= count;
    for (index, plane) in planes.iter().enumerate() {
        for (frame, slot) in plane.iter().enumerate() {
            samples[frame * channels + index] = *slot;
        }
    }
    Ok((before, after))
}

// ---------------------------------------------------------------- pass

/// Running totals used to average the measured condition of a whole capture.
#[derive(Default)]
struct Totals {
    frames: usize,
    combing: f64,
    luma: f64,
    chroma: f64,
    jitter: f64,
    tracking: f64,
    head: usize,
    hum: f64,
    hiss: f64,
    clicks: usize,
    peak: f64,
}

impl Totals {
    fn add(&mut self, measured: &Metrics) {
        self.frames += 1;
        self.combing += measured.combing;
        self.luma += measured.luma_noise;
        self.chroma += measured.chroma_noise;
        self.jitter += measured.jitter;
        self.tracking += measured.tracking_error;
        self.head += measured.head_switch_lines;
        self.hum += measured.hum_level;
        self.hiss += measured.hiss_level;
        self.clicks += measured.clicks;
        self.peak = self.peak.max(measured.peak);
    }
    fn finish(self) -> Metrics {
        let n = self.frames.max(1) as f64;
        Metrics {
            combing: self.combing / n,
            luma_noise: self.luma / n,
            chroma_noise: self.chroma / n,
            jitter: self.jitter / n,
            tracking_error: self.tracking / n,
            head_switch_lines: self.head / self.frames.max(1),
            hum_level: self.hum / n,
            hiss_level: self.hiss / n,
            clicks: self.clicks,
            peak: self.peak,
        }
    }
}

/// Measured condition of one picture.
fn picture_metrics(clip: &Clip) -> Metrics {
    Metrics {
        combing: combing_measure(&clip.luma, clip.width, clip.height),
        luma_noise: Clip::plane_noise(&clip.luma),
        chroma_noise: (Clip::plane_noise(&clip.cb) + Clip::plane_noise(&clip.cr)) * 0.5,
        ..Default::default()
    }
}

/// Shift the chroma planes half a line so colour sits under the luma detail it
/// belongs to. Tape records colour a half line away from luminance.
fn align_chroma_clip(clip: &Clip, bands: usize, cb_out: &mut [u8], cr_out: &mut [u8]) {
    let cw = clip.chroma_width();
    let ch = clip.chroma_height();
    parallel_rows(ch, cw, bands, 1, cb_out, &|first, last, band, base| {
        for y in first..last {
            let row = (y - base) * cw;
            let next = (y + 1).min(ch - 1);
            for x in 0..cw {
                let at = clip.chroma_index(x, y);
                let below = clip.chroma_index(x, next);
                band[row + x] = ((clip.cb[at] as f64 + clip.cb[below] as f64) * 0.5)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    });
    parallel_rows(ch, cw, bands, 1, cr_out, &|first, last, band, base| {
        for y in first..last {
            let row = (y - base) * cw;
            let next = (y + 1).min(ch - 1);
            for x in 0..cw {
                let at = clip.chroma_index(x, y);
                let below = clip.chroma_index(x, next);
                band[row + x] = ((clip.cr[at] as f64 + clip.cr[below] as f64) * 0.5)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    });
}

fn restore_pictures_with_effective_settings(
    frames: &mut [Clip],
    settings: &Settings,
    advisor: Option<&dyn TuningAdvisor>,
) -> R<(Report, Settings)> {
    settings.validate()?;
    let Some(first) = frames.first() else {
        return Err("The capture holds no pictures".into());
    };
    let (w, h, cw, ch, order) = (
        first.width,
        first.height,
        first.chroma_width(),
        first.chroma_height(),
        first.field_order,
    );
    if w < 16 || h < 16 {
        return Err("Tape pictures must be at least 16 by 16".into());
    }
    if let HeadSwitch::Lines(n) = settings.picture.head_switch {
        if n * 2 >= h {
            return Err(format!(
                "head_switch row count {n} must be less than half the picture height ({h})"
            ));
        }
    }
    for frame in frames.iter().skip(1) {
        if frame.width != w || frame.height != h {
            return Err("Every picture of a capture shares one geometry".into());
        }
    }
    let mut report = Report {
        frames: frames.len(),
        workers: worker_bands(settings.workers, h),
        ..Default::default()
    };
    let mut settings = settings.clone();
    if order == FieldOrder::Unknown {
        let detected = detect_field_order(frames);
        if detected.interlaced() {
            for frame in frames.iter_mut() {
                frame.field_order = detected;
            }
            report.field_order = detected;
        }
    } else {
        report.field_order = order;
    }
    if let Some(advisor) = advisor {
        if let Some(tuning) = advisor.advise(&picture_metrics(&frames[0])) {
            report.advised = true;
            report.applied = apply_tuning(&mut settings, &tuning);
        }
    }
    let bands = report.workers;
    // The untouched capture is measured before any stage touches it, so the
    // report carries the condition the restoration started from.
    let mut before = Totals::default();
    for frame in frames.iter() {
        before.add(&picture_metrics(frame));
    }
    if settings.picture.tbc {
        let mut engine = crate::vhs_tbc::Settings::default();
        engine.workers = settings.workers;
        engine.jitter_limit = settings.picture.jitter_limit.max(1) as f64;
        engine.jitter_strength = settings.picture.tracking;
        engine.head_switch = !matches!(settings.picture.head_switch, HeadSwitch::Off);
        if let HeadSwitch::Lines(n) = settings.picture.head_switch {
            engine.head_switch_max_lines = n;
        }
        engine.dropouts = settings.picture.temporal_denoise > 0.0;
        engine.temporal_reference = settings.picture.temporal_denoise > 0.0;
        engine.chroma_align = settings.picture.chroma_alignment;
        engine.subline_refine = true;
        engine.dot_crawl = true;
        let engine_report = crate::vhs_tbc::correct(frames, &engine)
            .map_err(|error| format!("the time-base correction stage failed: {error}"))?;
        report.tbc = Some(engine_report);
    }
    let mut after = Totals::default();
    let mut temporal = TemporalDenoise::new(w, h);
    let mut previous_clip: Option<Clip> = None;
    for frame in frames.iter_mut() {
        deinterlace(frame, &settings.picture, bands);
        let mut stabilization = Stabilization::default();
        stabilize(frame, &settings.picture, bands, &mut stabilization);
        // The dropouts the tape left are concealed before anything averages
        // them, so no stage can smear a lost line into the pictures around it.
        // Do not borrow pixels across a hard scene cut.
        let dropouts = find_dropouts(&frame.luma, w, h);
        if !dropouts.is_empty() {
            let same_scene_prev = previous_clip
                .as_ref()
                .filter(|prev| picture_difference(prev, frame) <= 64.0)
                .map(|prev| prev.luma.as_slice());
            conceal_dropouts(&mut frame.luma, w, h, &dropouts, same_scene_prev);
        }
        previous_clip = Some(frame.clone());
        if settings.picture.luma_denoise > 0.0 {
            let mut plane = vec![0u8; w * h];
            denoise_luma(
                &frame.luma,
                w,
                h,
                settings.picture.luma_denoise,
                bands,
                &mut plane,
            );
            frame.luma = plane;
        }
        if settings.picture.chroma_denoise > 0.0 {
            let mut cb = vec![0u8; cw * ch];
            denoise_chroma(
                &frame.cb,
                cw,
                ch,
                settings.picture.chroma_denoise,
                bands,
                &mut cb,
            );
            frame.cb = cb;
            let mut cr = vec![0u8; cw * ch];
            denoise_chroma(
                &frame.cr,
                cw,
                ch,
                settings.picture.chroma_denoise,
                bands,
                &mut cr,
            );
            frame.cr = cr;
        }
        if settings.picture.temporal_denoise > 0.0 {
            let mut plane = vec![0u8; w * h];
            temporal.apply(
                &frame.luma,
                settings.picture.temporal_denoise,
                bands,
                &mut plane,
            );
            frame.luma = plane;
        }
        if settings.picture.chroma_alignment {
            let mut cb = vec![0u8; cw * ch];
            let mut cr = vec![0u8; cw * ch];
            align_chroma_clip(frame, bands, &mut cb, &mut cr);
            frame.cb = cb;
            frame.cr = cr;
        }
        let mut measured = picture_metrics(frame);
        measured.jitter = stabilization.jitter;
        let lines = stabilization.shifts.len().max(1) as f64;
        measured.tracking_error = stabilization.shifts.iter().map(|v| v.abs()).sum::<f64>() / lines;
        measured.head_switch_lines = stabilization.head_switch_lines;
        after.add(&measured);
    }
    report.before = before.finish();
    report.after = after.finish();
    Ok((report, settings))
}

/// Restore a sequence of pictures in place. An optional advisor is consulted
/// once, before the first picture, and every value it proposes is clamped to a
/// documented range before the engine uses it.
pub fn restore(
    frames: &mut [Clip],
    settings: &Settings,
    advisor: Option<&dyn TuningAdvisor>,
) -> R<Report> {
    restore_pictures_with_effective_settings(frames, settings, advisor).map(|(r, _)| r)
}

/// Restore the pictures and the sound of one capture in place.
pub fn restore_tape(
    tape: &mut Container,
    settings: &Settings,
    advisor: Option<&dyn TuningAdvisor>,
) -> R<Report> {
    let (mut report, effective_settings) =
        restore_pictures_with_effective_settings(&mut tape.frames, settings, advisor)?;
    if tape.channels > 0 && !tape.samples.is_empty() {
        let (before, after) = clean_sound(
            &mut tape.samples,
            tape.sample_rate,
            tape.channels,
            &effective_settings.sound,
            effective_settings.workers,
        )?;
        report.before.hum_level = before.hum_level;
        report.before.hiss_level = before.hiss_level;
        report.before.clicks = before.clicks;
        report.before.peak = before.peak;
        report.after.hum_level = after.hum_level;
        report.after.hiss_level = after.hiss_level;
        report.after.clicks = after.clicks;
        report.after.peak = after.peak;
    }
    Ok(report)
}

// ---------------------------------------------------------------- command line

fn option(args: &[String], index: &mut usize, name: &str) -> R<String> {
    *index += 1;
    let val = args
        .get(*index)
        .cloned()
        .ok_or_else(|| format!("{name} needs a value"))?;
    if val.trim().is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    Ok(val)
}

fn parse_finite_f64(raw: &str, name: &str) -> R<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    let v: f64 = trimmed
        .parse()
        .map_err(|_| format!("{name} needs a finite number"))?;
    if !v.is_finite() {
        return Err(format!("{name} must be a finite number"));
    }
    if v < 0.0 {
        return Err(format!("{name} must not be negative"));
    }
    Ok(v)
}

fn parse_bounded_f64_str(raw: &str, name: &str, lo: f64, hi: f64) -> R<f64> {
    let v = parse_finite_f64(raw, name)?;
    if !(lo..=hi).contains(&v) {
        return Err(format!("{name} must sit between {lo} and {hi}, got {v}"));
    }
    Ok(v)
}

fn parse_unit_f64(raw: &str, name: &str) -> R<f64> {
    let v = parse_finite_f64(raw, name)?;
    if v > 1.0 {
        return Err(format!("{name} must sit between 0 and 1"));
    }
    Ok(v)
}

fn parse_nonneg_usize_str(raw: &str, name: &str) -> R<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{name} must not be empty"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("{name} must not be negative"));
    }
    if let Ok(v) = trimmed.parse::<usize>() {
        return Ok(v);
    }
    let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("{name} exceeds the supported range"));
    }
    Err(format!("{name} needs a whole number"))
}

fn parse_bounded_usize_str(raw: &str, name: &str, lo: usize, hi: usize) -> R<usize> {
    let v = parse_nonneg_usize_str(raw, name)?;
    if !(lo..=hi).contains(&v) {
        return Err(format!("{name} must sit between {lo} and {hi}, got {v}"));
    }
    Ok(v)
}

fn unit_number(args: &[String], index: &mut usize, name: &str) -> R<f64> {
    let raw = option(args, index, name)?;
    parse_unit_f64(&raw, name)
}

fn bounded_number(args: &[String], index: &mut usize, name: &str, lo: f64, hi: f64) -> R<f64> {
    let raw = option(args, index, name)?;
    parse_bounded_f64_str(&raw, name, lo, hi)
}

pub fn map_media_order(order: crate::tape_media::MediaFieldOrder) -> FieldOrder {
    match order {
        crate::tape_media::MediaFieldOrder::Unknown => FieldOrder::Unknown,
        crate::tape_media::MediaFieldOrder::Progressive => FieldOrder::Progressive,
        crate::tape_media::MediaFieldOrder::TopFieldFirst => FieldOrder::TopFieldFirst,
        crate::tape_media::MediaFieldOrder::BottomFieldFirst => FieldOrder::BottomFieldFirst,
    }
}

fn to_media_order(order: FieldOrder) -> crate::tape_media::MediaFieldOrder {
    match order {
        FieldOrder::Unknown => crate::tape_media::MediaFieldOrder::Unknown,
        FieldOrder::Progressive => crate::tape_media::MediaFieldOrder::Progressive,
        FieldOrder::TopFieldFirst => crate::tape_media::MediaFieldOrder::TopFieldFirst,
        FieldOrder::BottomFieldFirst => crate::tape_media::MediaFieldOrder::BottomFieldFirst,
    }
}

/// Load a tape capture or any supported legacy media file (`disctape`, `vob`,
/// `ifo`, `m2ts`, `mts`, `ts`, `dv`, `mp4`, `avi`, `m2v`, or raw 4:2:0) for
/// restoration, preserving every audio track alongside the picture sequence.
fn load_media_for_restore(
    path: &str,
    size: Option<(usize, usize)>,
    order: FieldOrder,
) -> R<(Container, crate::tape_media::LoadedMedia)> {
    let media = crate::tape_media::load_media(path, size, to_media_order(order))?;
    let frames: Vec<Clip> = media
        .frames
        .iter()
        .map(|f| Clip {
            width: f.width,
            height: f.height,
            luma: f.luma.clone(),
            cb: f.cb.clone(),
            cr: f.cr.clone(),
            field_order: if order != FieldOrder::Unknown {
                order
            } else {
                map_media_order(f.field_order)
            },
        })
        .collect();
    if frames.is_empty() {
        return Err(format!("{path} holds no pictures"));
    }
    let (channels, sample_rate, samples) =
        match crate::tape_media::extract_tape_pcm(&media.audio_tracks)? {
            Some(decoded) => (decoded.channels, decoded.sample_rate, decoded.samples),
            None => (0, 0, Vec::new()),
        };
    let container = Container {
        width: media.width,
        height: media.height,
        channels,
        sample_rate,
        frames,
        samples,
    };
    Ok((container, media))
}

/// Load any supported tape capture or legacy container into a `Container` plus
/// its `LoadedMedia` audio tracks for the interactive Restore panel.
pub fn load_capture_and_media_for_panel(
    path: &str,
    size: Option<(usize, usize)>,
) -> R<(Container, crate::tape_media::LoadedMedia)> {
    load_media_for_restore(path, size, FieldOrder::Unknown)
}

/// Validate a restoration output path against the supported native containers.
pub fn validate_restore_output_path(output: &str) -> R<crate::tape_media::OutputContainer> {
    crate::tape_media::resolve_output_container(
        Path::new(output),
        crate::tape_media::OutputContainer::Tape,
    )
}

/// Clean every audio track in `tracks` independently at its own track index
/// (never copying Track 0 onto Track 1), re-encoding cleaned tracks to AAC-LC
/// for MP4/MOV delivery and measuring `before`/`after` on the actual output
/// audio streams.
pub fn clean_preserved_audio_tracks_for_mp4(
    tracks: &mut [crate::tape_media::PreservedAudio],
    sound: &SoundSettings,
    workers: usize,
) -> R<Option<(Metrics, Metrics)>> {
    sound.validate()?;
    let active = sound.any_enabled();
    let mut count = 0usize;
    let mut before_hum = 0.0f64;
    let mut before_hiss = 0.0f64;
    let mut before_peak = -96.0f64;
    let mut after_hum = 0.0f64;
    let mut after_hiss = 0.0f64;
    let mut after_peak = -96.0f64;
    let mut total_clicks = 0usize;

    for track in tracks.iter_mut() {
        let Some(mut decoded) = crate::tape_media::decode_preserved_track_to_pcm(track)? else {
            continue;
        };
        if active {
            let (t_before, t_cleaned) = clean_sound(
                &mut decoded.samples,
                decoded.sample_rate,
                decoded.channels,
                sound,
                workers,
            )?;
            let reencoded = crate::tape_media::encode_pcm_to_preserved_aac(
                &decoded.samples,
                decoded.sample_rate,
                u16::try_from(decoded.channels).unwrap_or(2),
                decoded.language,
                decoded.name,
            )?;
            let t_after = match crate::tape_media::decode_preserved_track_to_pcm(&reencoded)? {
                Some(written) => {
                    let mut m = measure_sound_block(
                        &written.samples,
                        written.sample_rate,
                        written.channels,
                    );
                    m.clicks = t_cleaned.clicks;
                    m
                }
                None => t_cleaned,
            };
            *track = reencoded;
            before_hum += t_before.hum_level;
            before_hiss += t_before.hiss_level;
            before_peak = before_peak.max(t_before.peak);
            after_hum += t_after.hum_level;
            after_hiss += t_after.hiss_level;
            after_peak = after_peak.max(t_after.peak);
            total_clicks += t_after.clicks;
            count += 1;
        } else {
            let t_before =
                measure_sound_block(&decoded.samples, decoded.sample_rate, decoded.channels);
            let t_after = if let crate::tape_media::PreservedAudio::Pcm {
                samples,
                sample_rate,
                channels,
                language,
                name,
            } = track
            {
                let reencoded = crate::tape_media::encode_pcm_to_preserved_aac(
                    samples,
                    *sample_rate,
                    *channels,
                    *language,
                    name.clone(),
                )?;
                let m = crate::tape_media::decode_preserved_track_to_pcm(&reencoded)?
                    .map(|w| measure_sound_block(&w.samples, w.sample_rate, w.channels))
                    .unwrap_or(t_before);
                *track = reencoded;
                m
            } else {
                t_before
            };
            before_hum += t_before.hum_level;
            before_hiss += t_before.hiss_level;
            before_peak = before_peak.max(t_before.peak);
            after_hum += t_after.hum_level;
            after_hiss += t_after.hiss_level;
            after_peak = after_peak.max(t_after.peak);
            count += 1;
        }
    }

    if count == 0 {
        return Ok(None);
    }
    let denom = count as f64;
    Ok(Some((
        Metrics {
            hum_level: before_hum / denom,
            hiss_level: before_hiss / denom,
            peak: before_peak,
            clicks: 0,
            ..Default::default()
        },
        Metrics {
            hum_level: after_hum / denom,
            hiss_level: after_hiss / denom,
            peak: after_peak,
            clicks: total_clicks,
            ..Default::default()
        },
    )))
}

/// Write already-restored frames and audio from the interactive Restore panel
/// to `.mp4`, `.m4v`, `.mov`, `.disctape`, `.tape`, `.vhs`, or `.raw`/`.yuv`/`.i420`.
pub fn write_panel_restored_output(
    output: &str,
    frames: &[Clip],
    channels: usize,
    sample_rate: u32,
    samples: &[f32],
    media: Option<&crate::tape_media::LoadedMedia>,
) -> R<Vec<Value>> {
    let container_kind = validate_restore_output_path(output)?;
    let out_path = Path::new(output);
    crate::tape_media::validate_new_output_path(out_path, None)?;
    let first = frames.first().ok_or("No restored pictures to write")?;
    let refs: Vec<(&[u8], &[u8], &[u8])> = frames
        .iter()
        .map(|f| (f.luma.as_slice(), f.cb.as_slice(), f.cr.as_slice()))
        .collect();
    match container_kind {
        crate::tape_media::OutputContainer::Mp4
        | crate::tape_media::OutputContainer::QuickTimeMov => {
            let fps = media.map_or((30000, 1001), |m| m.fps);
            let mut tracks: Vec<crate::tape_media::PreservedAudio> =
                media.map(|m| m.audio_tracks.clone()).unwrap_or_default();
            if tracks.is_empty() && channels > 0 && !samples.is_empty() {
                tracks.push(crate::tape_media::PreservedAudio::Pcm {
                    samples: samples.to_vec(),
                    sample_rate: sample_rate.max(1),
                    channels: u16::try_from(channels).unwrap_or(2),
                    language: *b"und",
                    name: "Tape Audio".to_owned(),
                });
            } else if tracks.len() == 1 && channels > 0 && !samples.is_empty() {
                let (lang, name) = match &tracks[0] {
                    crate::tape_media::PreservedAudio::Ac3 { language, name, .. }
                    | crate::tape_media::PreservedAudio::Aac { language, name, .. }
                    | crate::tape_media::PreservedAudio::Pcm { language, name, .. } => {
                        (*language, name.clone())
                    }
                };
                tracks[0] = crate::tape_media::encode_pcm_to_preserved_aac(
                    samples,
                    sample_rate.max(1),
                    u16::try_from(channels).unwrap_or(2),
                    lang,
                    name,
                )?;
            }
            let written = crate::tape_media::write_mp4_output(
                out_path,
                first.width,
                first.height,
                fps,
                &refs,
                &tracks,
            )?;
            Ok(written.iter().map(|t| t.to_json()).collect())
        }
        crate::tape_media::OutputContainer::Tape => {
            let tape = Container {
                width: first.width,
                height: first.height,
                channels,
                sample_rate,
                frames: frames.to_vec(),
                samples: samples.to_vec(),
            };
            write_container(out_path, &tape)?;
            if tape.channels > 0 && !tape.samples.is_empty() {
                Ok(vec![serde_json::json!({
                    "index": 0,
                    "codec": "pcm",
                    "sample_rate": tape.sample_rate.max(1),
                    "channels": tape.channels,
                    "language": "und",
                    "name": "Tape Audio",
                    "frames": tape.sound_frames(),
                })])
            } else {
                Ok(Vec::new())
            }
        }
        crate::tape_media::OutputContainer::Raw420 => {
            crate::tape_media::write_raw_420_output(out_path, &refs)?;
            Ok(Vec::new())
        }
    }
}

fn restore_media_and_write(
    tape: &mut Container,
    media: &mut crate::tape_media::LoadedMedia,
    output: &str,
    container_kind: crate::tape_media::OutputContainer,
    settings: &Settings,
    advisor: Option<&dyn TuningAdvisor>,
) -> R<(Report, Vec<Value>)> {
    let out_path = Path::new(output);
    crate::tape_media::validate_new_output_path(out_path, None)?;
    if container_kind == crate::tape_media::OutputContainer::Tape {
        let report = restore_tape(tape, settings, advisor)?;
        write_container(out_path, tape)?;
        let audio_reports = if tape.channels > 0 && !tape.samples.is_empty() {
            vec![serde_json::json!({
                "index": 0,
                "codec": "pcm",
                "sample_rate": tape.sample_rate.max(1),
                "channels": tape.channels,
                "language": "und",
                "name": "Tape Audio",
                "frames": tape.sound_frames(),
            })]
        } else {
            Vec::new()
        };
        return Ok((report, audio_reports));
    }
    let (mut report, effective_settings) =
        restore_pictures_with_effective_settings(&mut tape.frames, settings, advisor)?;
    let refs: Vec<(&[u8], &[u8], &[u8])> = tape
        .frames
        .iter()
        .map(|f| (f.luma.as_slice(), f.cb.as_slice(), f.cr.as_slice()))
        .collect();
    let audio_reports = match container_kind {
        crate::tape_media::OutputContainer::Mp4
        | crate::tape_media::OutputContainer::QuickTimeMov => {
            if let Some((before_snd, after_snd)) = clean_preserved_audio_tracks_for_mp4(
                &mut media.audio_tracks,
                &effective_settings.sound,
                effective_settings.workers,
            )? {
                report.before.hum_level = before_snd.hum_level;
                report.before.hiss_level = before_snd.hiss_level;
                report.before.clicks = before_snd.clicks;
                report.before.peak = before_snd.peak;
                report.after.hum_level = after_snd.hum_level;
                report.after.hiss_level = after_snd.hiss_level;
                report.after.clicks = after_snd.clicks;
                report.after.peak = after_snd.peak;
            }
            let written = crate::tape_media::write_mp4_output(
                out_path,
                tape.width,
                tape.height,
                media.fps,
                &refs,
                &media.audio_tracks,
            )?;
            written.iter().map(|t| t.to_json()).collect()
        }
        crate::tape_media::OutputContainer::Tape => unreachable!(),
        crate::tape_media::OutputContainer::Raw420 => {
            crate::tape_media::write_raw_420_output(out_path, &refs)?;
            Vec::new()
        }
    };
    Ok((report, audio_reports))
}

/// Command line entry for one restoration pass.
///
/// ```text
/// --vhs-restore INPUT OUTPUT [--deinterlace none|bob|blend|adaptive]
///     [--motion VALUE] [--luma VALUE] [--chroma VALUE] [--temporal VALUE]
///     [--tracking VALUE] [--jitter-limit N] [--head-switch auto|off|N]
///     [--no-chroma-align] [--tbc on|off] [--hum auto|off|FREQ]
///     [--hum-harmonics N] [--hiss VALUE] [--wow-flutter VALUE]
///     [--clicks on|off] [--click-threshold VALUE] [--dc on|off]
///     [--workers N] [--size WIDTHxHEIGHT] [--tune FILE]
/// ```
pub fn run(args: &[String]) -> R<String> {
    let mut settings = Settings::default();
    let mut size: Option<(usize, usize)> = None;
    let mut order = FieldOrder::Unknown;
    let mut tuned: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut index = 1usize;
    while index < args.len() {
        let arg = args[index].clone();
        if matches!(
            arg.as_str(),
            "--deinterlace"
                | "--motion"
                | "--luma"
                | "--chroma"
                | "--temporal"
                | "--tracking"
                | "--jitter-limit"
                | "--head-switch"
                | "--no-chroma-align"
                | "--tbc"
                | "--hum"
                | "--hum-harmonics"
                | "--hiss"
                | "--wow-flutter"
                | "--clicks"
                | "--click-threshold"
                | "--dc"
                | "--workers"
                | "--size"
                | "--field-order"
                | "--tune"
        ) && !seen.insert(arg.clone())
        {
            return Err(format!("Duplicate option {arg}"));
        }
        match arg.as_str() {
            "--deinterlace" => {
                settings.picture.deinterlace =
                    DeinterlaceMode::parse(&option(args, &mut index, "--deinterlace")?)?
            }
            "--motion" => {
                settings.picture.motion_threshold = bounded_number(
                    args,
                    &mut index,
                    "--motion",
                    MIN_MOTION_THRESHOLD,
                    MAX_MOTION_THRESHOLD,
                )?
            }
            "--luma" => settings.picture.luma_denoise = unit_number(args, &mut index, "--luma")?,
            "--chroma" => {
                settings.picture.chroma_denoise = unit_number(args, &mut index, "--chroma")?
            }
            "--temporal" => {
                settings.picture.temporal_denoise = unit_number(args, &mut index, "--temporal")?
            }
            "--tracking" => {
                settings.picture.tracking = unit_number(args, &mut index, "--tracking")?
            }
            "--jitter-limit" => {
                let raw = option(args, &mut index, "--jitter-limit")?;
                settings.picture.jitter_limit = parse_bounded_usize_str(
                    &raw,
                    "--jitter-limit",
                    MIN_JITTER_LIMIT,
                    MAX_JITTER_LIMIT,
                )?;
            }
            "--head-switch" => {
                settings.picture.head_switch =
                    HeadSwitch::parse(&option(args, &mut index, "--head-switch")?)?
            }
            "--no-chroma-align" => settings.picture.chroma_alignment = false,
            "--tbc" => {
                let value = option(args, &mut index, "--tbc")?;
                settings.picture.tbc = match value.to_ascii_lowercase().as_str() {
                    "on" | "true" => true,
                    "off" | "false" => false,
                    other => return Err(format!("--tbc needs on or off, got {other}")),
                };
            }
            "--hum" => {
                let value = option(args, &mut index, "--hum")?;
                match value.to_ascii_lowercase().as_str() {
                    "off" | "none" => settings.sound.hum = false,
                    "auto" => {
                        settings.sound.hum = true;
                        settings.sound.hum_frequency = 0.0;
                    }
                    other => {
                        settings.sound.hum = true;
                        let freq: f64 = other.parse().map_err(|_| {
                            format!("--hum needs auto, off or a frequency, got {other}")
                        })?;
                        if !freq.is_finite() || !(0.0..=MAX_HUM_FREQUENCY).contains(&freq) {
                            return Err(format!(
                                "--hum needs auto, off or a frequency in 0..={MAX_HUM_FREQUENCY}, got {other}"
                            ));
                        }
                        settings.sound.hum_frequency = freq;
                    }
                }
            }
            "--hum-harmonics" => {
                let raw = option(args, &mut index, "--hum-harmonics")?;
                settings.sound.hum_harmonics =
                    parse_bounded_usize_str(&raw, "--hum-harmonics", 0, MAX_HUM_HARMONICS)?;
            }
            "--hiss" => settings.sound.hiss = unit_number(args, &mut index, "--hiss")?,
            "--wow-flutter" => {
                settings.sound.wow_flutter = unit_number(args, &mut index, "--wow-flutter")?
            }
            "--clicks" => {
                let value = option(args, &mut index, "--clicks")?;
                settings.sound.clicks = match value.to_ascii_lowercase().as_str() {
                    "on" | "true" => true,
                    "off" | "false" => false,
                    other => return Err(format!("--clicks needs on or off, got {other}")),
                };
            }
            "--click-threshold" => {
                settings.sound.click_threshold = bounded_number(
                    args,
                    &mut index,
                    "--click-threshold",
                    MIN_CLICK_THRESHOLD,
                    MAX_CLICK_THRESHOLD,
                )?
            }
            "--dc" => {
                let value = option(args, &mut index, "--dc")?;
                settings.sound.dc_removal = match value.to_ascii_lowercase().as_str() {
                    "on" | "true" => true,
                    "off" | "false" => false,
                    other => return Err(format!("--dc needs on or off, got {other}")),
                };
            }
            "--workers" => {
                let raw = option(args, &mut index, "--workers")?;
                settings.workers = parse_bounded_usize_str(&raw, "--workers", 0, MAX_WORKERS)?;
            }
            "--size" => {
                let value = option(args, &mut index, "--size")?;
                let (w, h) = value
                    .split_once('x')
                    .ok_or_else(|| format!("--size needs WIDTHxHEIGHT, got {value}"))?;
                let w: usize = w
                    .trim()
                    .parse()
                    .map_err(|_| format!("--size needs WIDTHxHEIGHT, got {value}"))?;
                let h: usize = h
                    .trim()
                    .parse()
                    .map_err(|_| format!("--size needs WIDTHxHEIGHT, got {value}"))?;
                if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
                    return Err("Tape pictures use even 4:2:0 geometry".into());
                }
                size = Some((w, h));
            }
            "--field-order" => {
                order = FieldOrder::parse(&option(args, &mut index, "--field-order")?)?
            }
            "--tune" => tuned = Some(option(args, &mut index, "--tune")?),
            other => {
                if other.starts_with("--") {
                    return Err(format!("Unknown option {other}"));
                }
                positional.push(other.to_string());
            }
        }
        index += 1;
    }
    let (Some(input), Some(output)) = (positional.first(), positional.get(1)) else {
        return Err(
            "Use --vhs-restore INPUT OUTPUT [options]. INPUT is a tape capture, legacy media \
             file (VOB, IFO, M2TS/MTS, DV, MP4, AVI) or raw 4:2:0 pictures with --size."
                .into(),
        );
    };
    if positional.len() > 2 {
        return Err("Use --vhs-restore INPUT OUTPUT [options]".into());
    }
    if input.trim().is_empty() || output.trim().is_empty() {
        return Err("The restoration source and output paths must not be empty".into());
    }
    settings.validate()?;
    let container_kind = validate_restore_output_path(output)?;
    crate::tape_media::validate_new_output_path(Path::new(output), Some(Path::new(input)))?;
    let advisor = match tuned {
        Some(path) => Some(StoredAdvisor::load(Path::new(&path))?),
        None => None,
    };
    let (mut tape, mut media) = load_media_for_restore(input, size, order)?;
    let (report, audio_reports) = restore_media_and_write(
        &mut tape,
        &mut media,
        output,
        container_kind,
        &settings,
        advisor.as_ref().map(|a| a as &dyn TuningAdvisor),
    )?;
    let audio_note = if audio_reports.is_empty() {
        String::new()
    } else {
        format!("   ·   {} audio tracks preserved", audio_reports.len())
    };
    Ok(format!(
        "{} × {}   ·   {} pictures   ·   {}   ·   deinterlace {}   ·   {} worker bands{}{audio_note}",
        tape.width,
        tape.height,
        report.frames,
        report.field_order.label(),
        settings.picture.deinterlace.label(),
        report.workers,
        if report.advised {
            format!("   ·   advisor applied to {}", report.applied.len())
        } else {
            String::new()
        }
    ))
}

// ------------------------------------------------------------- operation

fn parse_json_f64(value: &Value, name: &str) -> R<f64> {
    match value {
        Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("{name} must be a finite number"))?;
            if !f.is_finite() {
                return Err(format!("{name} must be a finite number"));
            }
            if f < 0.0 {
                return Err(format!("{name} must not be negative"));
            }
            Ok(f)
        }
        Value::String(s) => parse_finite_f64(s, name),
        _ => Err(format!("{name} must be a finite number")),
    }
}

fn parse_json_unit_f64(value: &Value, name: &str) -> R<f64> {
    let v = parse_json_f64(value, name)?;
    if v > 1.0 {
        return Err(format!("{name} must sit between 0 and 1"));
    }
    Ok(v)
}

fn parse_json_bounded_f64(value: &Value, name: &str, lo: f64, hi: f64) -> R<f64> {
    let v = parse_json_f64(value, name)?;
    if !(lo..=hi).contains(&v) {
        return Err(format!("{name} must sit between {lo} and {hi}, got {v}"));
    }
    Ok(v)
}

fn parse_json_usize(value: &Value, name: &str) -> R<usize> {
    match value {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                return usize::try_from(u)
                    .map_err(|_| format!("{name} exceeds the supported range"));
            }
            if let Some(i) = n.as_i64() {
                if i < 0 {
                    return Err(format!("{name} must not be negative"));
                }
            }
            let text = n.to_string();
            if text.starts_with('-') {
                return Err(format!("{name} must not be negative"));
            }
            if text.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("{name} exceeds the supported range"));
            }
            Err(format!("{name} must be a whole number"))
        }
        Value::String(s) => parse_nonneg_usize_str(s, name),
        _ => Err(format!("{name} must be a whole number")),
    }
}

fn parse_json_bounded_usize(value: &Value, name: &str, lo: usize, hi: usize) -> R<usize> {
    let v = parse_json_usize(value, name)?;
    if !(lo..=hi).contains(&v) {
        return Err(format!("{name} must sit between {lo} and {hi}, got {v}"));
    }
    Ok(v)
}

struct ParsedRestoreOptions {
    source: Option<String>,
    output: Option<String>,
    settings: Settings,
    size: Option<(usize, usize)>,
    order: FieldOrder,
    tuned: Option<String>,
}

fn parse_operation_options(x: &Value, require_paths: bool) -> R<ParsedRestoreOptions> {
    let obj = x.as_object().ok_or("vhs_restore expects a JSON object")?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "source"
                | "output"
                | "size"
                | "field_order"
                | "deinterlace"
                | "motion"
                | "luma"
                | "chroma"
                | "temporal"
                | "tracking"
                | "jitter_limit"
                | "head_switch"
                | "chroma_alignment"
                | "tbc"
                | "hum"
                | "hum_harmonics"
                | "hiss"
                | "wow_flutter"
                | "clicks"
                | "click_threshold"
                | "dc"
                | "workers"
                | "tune"
        ) {
            return Err(format!("Unknown vhs_restore field {key:?}"));
        }
    }
    let read_opt_path = |name: &str| -> R<Option<String>> {
        match obj.get(name) {
            None => Ok(None),
            Some(Value::Null) => Err(format!("{name} must not be null")),
            Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.clone())),
            Some(Value::String(_)) => Err(format!("{name} must not be empty")),
            Some(_) => Err(format!("The restoration {name} must be a path string")),
        }
    };
    let source = read_opt_path("source")?;
    let output = read_opt_path("output")?;
    if require_paths {
        if source.is_none() {
            return Err("The restoration needs a source".into());
        }
        if output.is_none() {
            return Err("The restoration needs a output".into());
        }
    }
    if let Some(ref out_str) = output {
        validate_restore_output_path(out_str)?;
    }
    let mut settings = Settings::default();
    let mut size: Option<(usize, usize)> = None;
    let mut order = FieldOrder::Unknown;
    let mut tuned: Option<String> = None;

    if let Some(value) = obj.get("size") {
        if value.is_null() {
            return Err("size must not be null".into());
        }
        let text = value.as_str().ok_or("size needs WIDTHxHEIGHT")?;
        if text.trim().is_empty() {
            return Err("size must not be empty".into());
        }
        let (w, h) = text
            .split_once('x')
            .ok_or_else(|| format!("size needs WIDTHxHEIGHT, got {text}"))?;
        let w: usize = w
            .trim()
            .parse()
            .map_err(|_| format!("size needs WIDTHxHEIGHT, got {text}"))?;
        let h: usize = h
            .trim()
            .parse()
            .map_err(|_| format!("size needs WIDTHxHEIGHT, got {text}"))?;
        if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
            return Err("Tape pictures use even 4:2:0 geometry".into());
        }
        size = Some((w, h));
    }
    if let Some(value) = obj.get("field_order") {
        if value.is_null() {
            return Err("field_order must not be null".into());
        }
        let text = value
            .as_str()
            .ok_or("field_order must be auto, frames, top_field_first or bottom_field_first")?;
        if text.trim().is_empty() {
            return Err("field_order must not be empty".into());
        }
        order = FieldOrder::parse(text)?;
    }
    if let Some(value) = obj.get("deinterlace") {
        if value.is_null() {
            return Err("deinterlace must not be null".into());
        }
        let text = value
            .as_str()
            .ok_or("deinterlace must be none, bob, blend or adaptive")?;
        if text.trim().is_empty() {
            return Err("deinterlace must not be empty".into());
        }
        settings.picture.deinterlace = DeinterlaceMode::parse(text)?;
    }
    if let Some(value) = obj.get("motion") {
        if value.is_null() {
            return Err("motion must not be null".into());
        }
        settings.picture.motion_threshold =
            parse_json_bounded_f64(value, "motion", MIN_MOTION_THRESHOLD, MAX_MOTION_THRESHOLD)?;
    }
    if let Some(value) = obj.get("luma") {
        if value.is_null() {
            return Err("luma must not be null".into());
        }
        settings.picture.luma_denoise = parse_json_unit_f64(value, "luma")?;
    }
    if let Some(value) = obj.get("chroma") {
        if value.is_null() {
            return Err("chroma must not be null".into());
        }
        settings.picture.chroma_denoise = parse_json_unit_f64(value, "chroma")?;
    }
    if let Some(value) = obj.get("temporal") {
        if value.is_null() {
            return Err("temporal must not be null".into());
        }
        settings.picture.temporal_denoise = parse_json_unit_f64(value, "temporal")?;
    }
    if let Some(value) = obj.get("tracking") {
        if value.is_null() {
            return Err("tracking must not be null".into());
        }
        settings.picture.tracking = parse_json_unit_f64(value, "tracking")?;
    }
    if let Some(value) = obj.get("jitter_limit") {
        if value.is_null() {
            return Err("jitter_limit must not be null".into());
        }
        settings.picture.jitter_limit =
            parse_json_bounded_usize(value, "jitter_limit", MIN_JITTER_LIMIT, MAX_JITTER_LIMIT)?;
    }
    if let Some(value) = obj.get("head_switch") {
        if value.is_null() {
            return Err("head_switch must not be null".into());
        }
        match value {
            Value::String(text) => {
                if text.trim().is_empty() {
                    return Err("head_switch must not be empty".into());
                }
                settings.picture.head_switch = HeadSwitch::parse(text)?;
            }
            Value::Number(n) => {
                settings.picture.head_switch = HeadSwitch::parse(&n.to_string())?;
            }
            _ => return Err("Use auto, off or a row count for the head switch band".into()),
        }
    }
    if let Some(value) = obj.get("chroma_alignment") {
        if value.is_null() {
            return Err("chroma_alignment must not be null".into());
        }
        settings.picture.chroma_alignment = value
            .as_bool()
            .ok_or("chroma_alignment must be true or false")?;
    }
    if let Some(value) = obj.get("tbc") {
        if value.is_null() {
            return Err("tbc must not be null".into());
        }
        settings.picture.tbc = value.as_bool().ok_or("tbc must be true or false")?;
    }
    if let Some(value) = obj.get("hum") {
        if value.is_null() {
            return Err("hum must not be null".into());
        }
        let text = match value {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            _ => return Err("hum needs auto, off or a frequency".into()),
        };
        if text.trim().is_empty() {
            return Err("hum must not be empty".into());
        }
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => settings.sound.hum = false,
            "auto" => {
                settings.sound.hum = true;
                settings.sound.hum_frequency = 0.0;
            }
            other => {
                settings.sound.hum = true;
                let freq: f64 = other
                    .parse()
                    .map_err(|_| format!("hum needs auto, off or a frequency, got {other}"))?;
                if !freq.is_finite() || !(0.0..=MAX_HUM_FREQUENCY).contains(&freq) {
                    return Err(format!(
                        "hum needs auto, off or a frequency in 0..={MAX_HUM_FREQUENCY}, got {other}"
                    ));
                }
                settings.sound.hum_frequency = freq;
            }
        }
    }
    if let Some(value) = obj.get("hum_harmonics") {
        if value.is_null() {
            return Err("hum_harmonics must not be null".into());
        }
        settings.sound.hum_harmonics =
            parse_json_bounded_usize(value, "hum_harmonics", 0, MAX_HUM_HARMONICS)?;
    }
    if let Some(value) = obj.get("hiss") {
        if value.is_null() {
            return Err("hiss must not be null".into());
        }
        settings.sound.hiss = parse_json_unit_f64(value, "hiss")?;
    }
    if let Some(value) = obj.get("wow_flutter") {
        if value.is_null() {
            return Err("wow_flutter must not be null".into());
        }
        settings.sound.wow_flutter = parse_json_unit_f64(value, "wow_flutter")?;
    }
    if let Some(value) = obj.get("clicks") {
        if value.is_null() {
            return Err("clicks must not be null".into());
        }
        settings.sound.clicks = value.as_bool().ok_or("clicks must be true or false")?;
    }
    if let Some(value) = obj.get("click_threshold") {
        if value.is_null() {
            return Err("click_threshold must not be null".into());
        }
        settings.sound.click_threshold = parse_json_bounded_f64(
            value,
            "click_threshold",
            MIN_CLICK_THRESHOLD,
            MAX_CLICK_THRESHOLD,
        )?;
    }
    if let Some(value) = obj.get("dc") {
        if value.is_null() {
            return Err("dc must not be null".into());
        }
        settings.sound.dc_removal = value.as_bool().ok_or("dc must be true or false")?;
    }
    if let Some(value) = obj.get("workers") {
        if value.is_null() {
            return Err("workers must not be null".into());
        }
        settings.workers = parse_json_bounded_usize(value, "workers", 0, MAX_WORKERS)?;
    }
    if let Some(value) = obj.get("tune") {
        if value.is_null() {
            return Err("tune must not be null".into());
        }
        let text = value.as_str().ok_or("tune must be a file path")?;
        if text.trim().is_empty() {
            return Err("tune must not be empty".into());
        }
        tuned = Some(text.to_owned());
    }
    settings.validate()?;
    Ok(ParsedRestoreOptions {
        source,
        output,
        settings,
        size,
        order,
        tuned,
    })
}

/// Validate saved default settings for `vhs_restore`.
pub fn validate_defaults(x: &Value) -> R<()> {
    parse_operation_options(x, false).map(|_| ())
}

/// The operation entry the command line, the bridge and the operations panel
/// run: it restores one tape or legacy media capture and answers with the
/// measurement and preserved audio tracks.
pub fn operation(x: &Value) -> R<Value> {
    let parsed = parse_operation_options(x, true)?;
    let source = parsed.source.unwrap();
    let output = parsed.output.unwrap();
    let container_kind = validate_restore_output_path(&output)?;
    crate::tape_media::validate_new_output_path(Path::new(&output), Some(Path::new(&source)))?;
    let advisor = match parsed.tuned {
        Some(path) => Some(StoredAdvisor::load(Path::new(&path))?),
        None => None,
    };
    let (mut tape, mut media) = load_media_for_restore(&source, parsed.size, parsed.order)?;
    let (report, audio_tracks) = restore_media_and_write(
        &mut tape,
        &mut media,
        &output,
        container_kind,
        &parsed.settings,
        advisor.as_ref().map(|a| a as &dyn TuningAdvisor),
    )?;
    let metrics = |m: &Metrics| {
        json!({
            "combing": m.combing,
            "luma_noise": m.luma_noise,
            "chroma_noise": m.chroma_noise,
            "jitter": m.jitter,
            "tracking_error": m.tracking_error,
            "head_switch_lines": m.head_switch_lines,
            "hum_level": m.hum_level,
            "hiss_level": m.hiss_level,
            "clicks": m.clicks,
            "peak": m.peak,
        })
    };
    let engine_metrics = |m: &crate::vhs_tbc::Metrics| {
        json!({
            "jitter": m.jitter,
            "jitter_peak": m.jitter_peak,
            "chroma_delay": m.chroma_delay,
            "head_switch_frames": m.head_switch_frames,
            "head_switch_lines": m.head_switch_lines,
            "dropouts": m.dropouts,
            "dropout_samples": m.dropout_samples,
            "luma_noise": m.luma_noise,
            "chroma_noise": m.chroma_noise,
            "subline_jitter": m.subline_jitter,
            "subline_peak": m.subline_peak,
            "chroma_misalignment": m.chroma_misalignment,
            "subline_confidence": m.subline_confidence,
            "refinement_strips": m.refinement_strips,
            "dot_crawl": m.dot_crawl,
            "combed_pixels": m.combed_pixels,
            "comb_backed_off": m.comb_backed_off,
            "crosstalk_removed": m.crosstalk_removed,
        })
    };
    Ok(json!({
        "source": source,
        "output": output,
        "format": media.format,
        "width": tape.width,
        "height": tape.height,
        "frames": report.frames,
        "field_order": report.field_order.label(),
        "deinterlace": parsed.settings.picture.deinterlace.label(),
        "tbc": parsed.settings.picture.tbc,
        "workers": report.workers,
        "audio_track_count": audio_tracks.len(),
        "audio_tracks": audio_tracks,
        "advisor": {
            "applied": report.applied.iter()
                .map(|(name, value)| json!({"name": name, "value": value}))
                .collect::<Vec<_>>(),
            "advised": report.advised,
        },
        "tbc_report": report.tbc.as_ref().map(|engine| json!({
            "frames": engine.frames,
            "workers": engine.workers,
            "before": engine_metrics(&engine.before),
            "after": engine_metrics(&engine.after),
        })),
        "before": metrics(&report.before),
        "after": metrics(&report.after),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn unique(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "vhs-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    /// Deterministic values in 0..1. Tests use this instead of a library so
    /// every case is reproducible.
    fn noise(index: u64) -> f64 {
        let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// One synthetic picture: a gradient, high contrast vertical bars, smooth
    /// vertical texture and a sharp horizontal edge. Every value is a pure
    /// function of its index, and `frame` walks the bars so two moments of the
    /// same scene differ where the picture moves.
    fn picture(width: usize, height: usize, frame: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let u = x as f64 / width as f64;
                let v = y as f64 / height as f64;
                let mut value = 60.0 + 60.0 * u + 40.0 * v;
                // Vertical bars give the tracker something to lock onto. They
                // depend on x alone, so they never disturb a vertical measure.
                let bar = (x + frame * (width / 8)) % width;
                if bar < width / 4 {
                    value += 90.0;
                }
                // A single hard horizontal edge, and smooth texture around it.
                if y == height / 2 {
                    value -= 40.0;
                }
                value += 12.0 * (u * 11.0).sin() * (v * 5.0).cos();
                out.push(value.clamp(0.0, 255.0) as u8);
            }
        }
        out
    }

    /// One picture of a still scene with its own grain, so a sequence of them
    /// has nothing to move but noise.
    fn still(width: usize, height: usize, grain: u64) -> Vec<u8> {
        let base = picture(width, height, 0);
        base.iter()
            .enumerate()
            .map(|(index, value)| {
                let n = (noise(grain + index as u64) - 0.5) * 24.0;
                (*value as f64 + n).round().clamp(0.0, 255.0) as u8
            })
            .collect()
    }

    /// Peak signal to noise ratio of one plane against a reference.
    fn psnr(reference: &[u8], measured: &[u8]) -> f64 {
        let mut total = 0f64;
        for (a, b) in reference.iter().zip(measured) {
            let d = *a as f64 - *b as f64;
            total += d * d;
        }
        let mse = total / reference.len().max(1) as f64;
        if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    /// Mean absolute deviation of a plane from the mean of its own 3x3
    /// neighbourhood. The picture's own structure cancels, so what remains is
    /// the grain.
    fn local_grain(plane: &[u8], width: usize, height: usize) -> f64 {
        let mut total = 0f64;
        let mut count = 0f64;
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let i = y * width + x;
                let mut sum = 0f64;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let row = (y as i32 + dy) as usize;
                        let column = (x as i32 + dx) as usize;
                        sum += plane[row * width + column] as f64;
                    }
                }
                total += (plane[i] as f64 - sum / 9.0).abs();
                count += 1.0;
            }
        }
        total / count.max(1.0)
    }

    /// An interlaced picture whose two fields come from two moments. The
    /// second field is moved sideways, which is what makes the fields
    /// disagree along every edge.
    fn interlace(first: &[u8], second: &[u8], width: usize, shift: usize) -> Vec<u8> {
        let height = first.len() / width;
        let mut out = vec![0u8; first.len()];
        for y in 0..height {
            let (source, offset) = if y % 2 == 0 {
                (first, 0)
            } else {
                (second, shift)
            };
            for x in 0..width {
                out[y * width + x] = source[y * width + (x + offset).min(width - 1)];
            }
        }
        out
    }

    /// One degraded interlaced clip: two moments interlaced, luma and chroma
    /// grain of `grain` code values peak to peak, a head switching band and a
    /// per line horizontal jitter. A grain of zero leaves the fields clean.
    fn capture(
        width: usize,
        height: usize,
        frame: usize,
        order: FieldOrder,
        band: usize,
        seed: u64,
        grain: f64,
    ) -> Clip {
        let first = picture(width, height, frame);
        let second = picture(width, height, frame + 1);
        let mut luma = interlace(&first, &second, width, 2);
        for y in 0..height {
            if (y + frame) % 3 != 0 {
                continue;
            }
            let row = luma[y * width..(y + 1) * width].to_vec();
            for x in 0..width {
                luma[y * width + x] = row[(x + 1).min(width - 1)];
            }
        }
        if grain > 0.0 {
            for (index, value) in luma.iter_mut().enumerate() {
                let n = (noise(seed + index as u64) - 0.5) * grain;
                *value = (*value as f64 + n).round().clamp(0.0, 255.0) as u8;
            }
        }
        // The band damages the lines of the field that ends at an edge, so
        // only every other line is noisy.
        let (top_parity, bottom_parity) = match order {
            FieldOrder::BottomFieldFirst => (1, 0),
            _ => (0, 1),
        };
        let damage = |index: usize| (noise(seed + 7919 * index as u64) - 0.5) * 90.0;
        for y in 0..band {
            if y % 2 != top_parity {
                continue;
            }
            for x in 0..width {
                let i = y * width + x;
                luma[i] = (luma[i] as f64 + damage(i)).round().clamp(0.0, 255.0) as u8;
            }
        }
        for y in height - band..height {
            if y % 2 != bottom_parity {
                continue;
            }
            for x in 0..width {
                let i = y * width + x;
                luma[i] = (luma[i] as f64 + damage(i)).round().clamp(0.0, 255.0) as u8;
            }
        }
        let cw = (width + 1) / 2;
        let ch = (height + 1) / 2;
        let cb = (0..cw * ch)
            .map(|i| (128.0 + (noise(seed + 31 * i as u64) - 0.5) * 60.0).round() as u8)
            .collect();
        let cr = (0..cw * ch)
            .map(|i| (128.0 + (noise(seed + 977 * i as u64) - 0.5) * 60.0).round() as u8)
            .collect();
        Clip {
            width,
            height,
            luma,
            cb,
            cr,
            field_order: order,
        }
    }

    /// One deterministic sound channel: a tone, mains hum, hiss and impulses.
    fn sound(frames: usize, rate: u32, hum: f64, seed: u64) -> Vec<f32> {
        (0..frames)
            .map(|i| {
                let t = i as f64 / rate as f64;
                let tone = (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.4;
                let humm = (2.0 * std::f64::consts::PI * hum * t).sin() * 0.25;
                let hiss = (noise(seed + i as u64) - 0.5) * 0.12;
                (tone + humm + hiss) as f32
            })
            .collect()
    }

    fn single_worker() -> Settings {
        Settings {
            workers: 1,
            ..Default::default()
        }
    }

    #[test]
    fn transform_round_trips_and_finds_a_single_frequency() {
        let n = 256;
        // A tone that lands exactly on bin 13, so the forward transform has a
        // single answer to find.
        let original: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 13.0 * i as f64 / n as f64).sin())
            .collect();
        let mut re = original.clone();
        let mut im = vec![0f64; n];
        transform(&mut re, &mut im, -1.0);
        let peak = re[1..n / 2]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i + 1)
            .unwrap();
        assert_eq!(peak, 13, "A tone on bin 13 must stay on bin 13");
        transform(&mut re, &mut im, 1.0);
        for (index, (value, back)) in re.iter().zip(&original).enumerate() {
            assert!(
                (value / n as f64 - back).abs() < 1e-9,
                "Inverse transform lost {value} at {index} against {back}"
            );
        }
        assert!(im.iter().all(|v| v.abs() < 1e-9));
    }

    fn flat_clip(width: usize, height: usize, luma: Vec<u8>, order: FieldOrder) -> Clip {
        Clip {
            width,
            height,
            luma,
            cb: vec![128; (width / 2) * (height / 2)],
            cr: vec![128; (width / 2) * (height / 2)],
            field_order: order,
        }
    }

    #[test]
    fn combing_measure_separates_moving_fields_from_a_progressive_picture() {
        let (w, h) = (64, 48);
        let progressive = flat_clip(w, h, picture(w, h, 0), FieldOrder::Progressive);
        let interlaced = flat_clip(
            w,
            h,
            interlace(&picture(w, h, 0), &picture(w, h, 1), w, 0),
            FieldOrder::TopFieldFirst,
        );
        let quiet = combing_measure(&progressive.luma, w, h);
        let combed = combing_measure(&interlaced.luma, w, h);
        assert!(
            quiet < 0.5,
            "A progressive picture must read as uncombed, got {quiet}"
        );
        assert!(
            combed > quiet + 1.0,
            "Moving fields must comb harder: {combed} against {quiet}"
        );
        // Grain lifts both readings together, so the separation has to survive it.
        let noisy = capture(w, h, 0, FieldOrder::TopFieldFirst, 0, 11, 8.0);
        let plain = flat_clip(w, h, picture(w, h, 0), FieldOrder::Progressive);
        let mut clean = plain.luma.clone();
        for (index, value) in clean.iter_mut().enumerate() {
            *value = (*value as f64 + (noise(index as u64) - 0.5) * 8.0).round() as u8;
        }
        let noisy_combing = combing_measure(&noisy.luma, w, h);
        let plain_combing = combing_measure(&clean, w, h);
        assert!(
            noisy_combing > plain_combing,
            "Grain alone must not read as combing: {noisy_combing} against {plain_combing}"
        );
    }

    #[test]
    fn field_order_is_confirmed_from_the_head_switching_band() {
        let top = capture(64, 48, 0, FieldOrder::TopFieldFirst, 6, 5, 8.0);
        let bottom = capture(64, 48, 0, FieldOrder::BottomFieldFirst, 6, 5, 8.0);
        assert_eq!(detect_field_order(&[top]), FieldOrder::TopFieldFirst);
        assert_eq!(detect_field_order(&[bottom]), FieldOrder::BottomFieldFirst);
        // A picture with no band leaves the recorded order alone.
        let quiet = capture(64, 48, 0, FieldOrder::BottomFieldFirst, 0, 5, 8.0);
        assert_eq!(detect_field_order(&[quiet]), FieldOrder::BottomFieldFirst);
    }

    #[test]
    fn adaptive_deinterlace_keeps_a_static_picture_and_rebuilds_moving_edges() {
        let (w, h) = (64, 48);
        let still = picture(w, h, 0);
        let mut clip = flat_clip(w, h, still.clone(), FieldOrder::TopFieldFirst);
        let settings = PictureSettings {
            deinterlace: DeinterlaceMode::Adaptive,
            // Above the scene's own line to line variation, which peaks at the
            // hard horizontal edge, so every field pair of a still picture
            // agrees and the picture is kept line for line.
            motion_threshold: 60.0,
            ..Default::default()
        };
        deinterlace(&mut clip, &settings, 1);
        assert_eq!(clip.luma, still, "A still picture must survive unchanged");

        let mut moving = capture(w, h, 0, FieldOrder::TopFieldFirst, 0, 11, 0.0);
        let before = combing_measure(&moving.luma, w, h);
        deinterlace(&mut moving, &settings, 1);
        let after = combing_measure(&moving.luma, w, h);
        assert!(
            after < before,
            "Rebuilding the moving lines must reduce combing, {before} to {after}"
        );
    }

    #[test]
    fn adaptive_deinterlace_rebuilds_a_moving_edge_along_its_direction() {
        // A picture whose second field was moved sideways, so every line of
        // the second field disagrees with the first and must be rebuilt. The
        // upper first-field line carries a hard step at column two while the
        // lower one is smooth, so a correct branch weights the smooth side
        // and an inverted or non-edge-directed one does not.
        let (w, h) = (4, 4);
        let rows = [
            [0u8, 0, 200, 200],   // first field, line above: a step at column two
            [50, 50, 50, 50],     // second field, recorded: moved, disagrees
            [100, 100, 100, 100], // first field, line below: smooth
            [50, 50, 50, 50],     // second field, recorded
        ];
        let mut luma = vec![0u8; w * h];
        for (line, values) in rows.iter().enumerate() {
            for column in 0..w {
                luma[line * w + column] = values[column];
            }
        }
        let mut clip = flat_clip(w, h, luma, FieldOrder::TopFieldFirst);
        let settings = PictureSettings {
            deinterlace: DeinterlaceMode::Adaptive,
            motion_threshold: 30.0,
            ..Default::default()
        };
        deinterlace(&mut clip, &settings, 1);
        // The first field is kept on the even lines, exactly as recorded.
        for column in 0..w {
            assert_eq!(clip.luma[column], rows[0][column]);
            assert_eq!(clip.luma[2 * w + column], rows[2][column]);
        }
        // The odd lines were rebuilt. At column two the upper line carries
        // the step (weight one) and the lower line is smooth (weight eight),
        // so the estimate follows the edge to the smooth side: (1*200 +
        // 8*100 + 4) / 9 = 111, steadied by the recorded line to (3*111 + 50
        // + 2) / 4 = 96. The naive vertical average would be 150 and the
        // recorded side 50; neither is what the fixed branch returns.
        assert_eq!(clip.luma[1 * w + 2], 96);
    }

    #[test]
    fn bob_and_blend_deinterlace_remove_combing() {
        let (w, h) = (64, 48);
        for mode in [DeinterlaceMode::Bob, DeinterlaceMode::Blend] {
            let mut clip = capture(w, h, 0, FieldOrder::TopFieldFirst, 0, 11, 0.0);
            let before = combing_measure(&clip.luma, w, h);
            let settings = PictureSettings {
                deinterlace: mode,
                ..Default::default()
            };
            deinterlace(&mut clip, &settings, 1);
            let after = combing_measure(&clip.luma, w, h);
            assert!(
                after < before,
                "{mode:?} must reduce combing, {before} to {after}"
            );
            assert!(
                after < 1.5,
                "{mode:?} must leave a picture that reads as progressive, got {after}"
            );
        }
    }

    #[test]
    fn deinterlace_is_field_accurate_for_both_recorded_orders() {
        let (w, h) = (64, 48);
        let first = picture(w, h, 3);
        let second = picture(w, h, 4);
        let combed = interlace(&first, &second, w, 0);
        let settings = PictureSettings {
            deinterlace: DeinterlaceMode::Adaptive,
            // A threshold no field pair can reach, so every line is simply put
            // back in the order its field claims and nothing is rebuilt.
            motion_threshold: 300.0,
            ..Default::default()
        };
        let mut top = flat_clip(w, h, combed.clone(), FieldOrder::TopFieldFirst);
        let mut bottom = flat_clip(w, h, combed, FieldOrder::BottomFieldFirst);
        deinterlace(&mut top, &settings, 1);
        deinterlace(&mut bottom, &settings, 1);
        // The two recorded orders differ by exactly one line: what one rebuilds
        // is the other one shifted by a line.
        for y in 1..h - 1 {
            for x in 0..w {
                assert_eq!(
                    top.luma[y * w + x],
                    bottom.luma[(y ^ 1) * w + x],
                    "The field orders must swap one line at {x},{y}"
                );
            }
        }
        // And the order that was recorded first must put the first moment back
        // on the lines it was recorded on.
        for y in (0..h).step_by(2) {
            assert_eq!(
                &top.luma[y * w..(y + 1) * w],
                &first[y * w..(y + 1) * w],
                "The top field must stay on the even lines"
            );
        }
    }

    #[test]
    fn luma_denoise_smooths_flat_noise_and_keeps_an_edge() {
        let (w, h) = (64, 48);
        let mut flat = vec![128u8; w * h];
        for (index, value) in flat.iter_mut().enumerate() {
            *value = (128.0 + (noise(index as u64) - 0.5) * 40.0).round() as u8;
        }
        let mut smoothed = vec![0u8; w * h];
        denoise_luma(&flat, w, h, 1.0, 1, &mut smoothed);
        assert!(
            Clip::plane_noise(&smoothed) < Clip::plane_noise(&flat) * 0.5,
            "Flat noise must fall by half"
        );

        let mut edge = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                edge[y * w + x] = if x < w / 2 { 60 } else { 200 };
            }
        }
        let mut kept = vec![0u8; w * h];
        denoise_luma(&edge, w, h, 1.0, 1, &mut kept);
        let step = kept[h / 2 * w + w / 2] as i32 - kept[h / 2 * w + w / 2 - 1] as i32;
        assert!(
            step.abs() > 100,
            "The edge must survive the strongest denoise, got {step}"
        );
    }

    #[test]
    fn chroma_denoise_removes_speckle() {
        let (w, h) = (32, 24);
        let cw = w / 2;
        let ch = h / 2;
        let mut plane = vec![128u8; cw * ch];
        for (index, value) in plane.iter_mut().enumerate() {
            *value = if index % 7 == 0 { 40 } else { 130 };
        }
        let mut cleaned = vec![0u8; cw * ch];
        denoise_chroma(&plane, cw, ch, 1.0, 1, &mut cleaned);
        let before = plane.iter().filter(|v| **v < 80).count();
        let after = cleaned.iter().filter(|v| **v < 80).count();
        assert!(
            after * 3 < before,
            "Speckle must be replaced, {before} down to {after}"
        );
        assert_eq!(cleaned[1], 130, "A quiet sample must be kept");
        let invented = plane
            .iter()
            .zip(&cleaned)
            .filter(|(a, b)| **a >= 80 && **b < 80)
            .count();
        assert_eq!(invented, 0, "The filter must not invent speckle");
    }

    #[test]
    fn temporal_denoise_retains_a_cut_after_accumulating_grain() {
        let (w, h) = (48, 32);
        let mut filter = TemporalDenoise::new(w, h);
        let mut out = vec![0; w * h];
        let mut unfiltered = TemporalDenoise::new(w, h);
        let mut bypass = out.clone();
        for seed in [101, 907, 1901, 3001, 4339] {
            let frame = still(w, h, seed);
            filter.apply(&frame, 1.0, 2, &mut out);
            unfiltered.apply(&frame, 0.0, 2, &mut bypass);
            assert_eq!(bypass, frame);
        }
        assert!(local_grain(&out, w, h) < local_grain(&bypass, w, h) * 0.9);
        let cut = vec![12; w * h];
        filter.apply(&cut, 1.0, 2, &mut out);
        assert_eq!(out, cut);
    }

    #[test]
    fn temporal_denoise_settles_on_a_still_sequence() {
        let (w, h) = (48, 32);
        let mut temporal = TemporalDenoise::new(w, h);
        // Eight pictures of one scene, each with its own grain. Nothing moves
        // but the noise, which is exactly what the stage is for.
        let frames: Vec<Vec<u8>> = (0..8).map(|i| still(w, h, 100 + i as u64 * 977)).collect();
        let mut quiet = vec![0u8; w * h];
        temporal.apply(&frames[0], 1.0, 1, &mut quiet);
        assert_eq!(quiet, frames[0], "The first picture is kept as recorded");
        for frame in &frames[1..] {
            temporal.apply(frame, 1.0, 1, &mut quiet);
        }
        // Deviation from the global mean is dominated by the scene itself, so
        // the grain is measured against each pixel's own neighbourhood.
        let settled = local_grain(&quiet, w, h);
        let recorded = local_grain(&frames[frames.len() - 1], w, h);
        assert!(
            settled < recorded * 0.9,
            "A still sequence must settle below the recorded grain, {recorded} to {settled}"
        );
        // And what falls is grain, not picture: the settled sequence sits
        // closer to the scene beneath the grain than the recorded one does.
        let scene = picture(w, h, 0);
        assert!(
            psnr(&scene, &quiet) > psnr(&scene, &frames[frames.len() - 1]),
            "The stage must move the picture towards the scene, not away"
        );
    }

    #[test]
    fn line_dropouts_are_found_and_concealed() {
        let (w, h) = (64, 32);
        // A flat picture at a mid level with a short black run and a short
        // white run on two different lines. These are the two faces of a tape
        // dropout: the signal was lost and the line came up black or white.
        let mut plane = vec![128u8; w * h];
        for x in 20..36 {
            plane[10 * w + x] = 8;
        }
        for x in 40..52 {
            plane[20 * w + x] = 247;
        }
        let dropouts = find_dropouts(&plane, w, h);
        assert_eq!(dropouts.len(), 2, "both runs must be found: {dropouts:?}");
        assert!(dropouts
            .iter()
            .any(|d| d.line == 10 && d.start == 20 && d.length == 16));
        assert!(dropouts
            .iter()
            .any(|d| d.line == 20 && d.start == 40 && d.length == 12));

        conceal_dropouts(&mut plane, w, h, &dropouts, None);
        for x in 20..36 {
            let value = plane[10 * w + x];
            assert!(
                value > 100,
                "the black dropout at {x} must be concealed, got {value}"
            );
        }
        for x in 40..52 {
            let value = plane[20 * w + x];
            assert!(
                value < 200,
                "the white dropout at {x} must be concealed, got {value}"
            );
        }
        // And the picture away from the dropouts is untouched.
        assert_eq!(plane[10 * w], 128);
        assert_eq!(plane[20 * w], 128);
        assert_eq!(plane[5 * w + 5], 128);
    }

    #[test]
    fn a_dark_region_longer_than_a_dropout_is_left_alone() {
        let (w, h) = (64, 32);
        let mut plane = vec![128u8; w * h];
        // A dark region wider than a dropout. It is part of the picture, not a
        // loss of signal, so it must be left alone.
        for x in 10..50 {
            plane[10 * w + x] = 20;
        }
        let dropouts = find_dropouts(&plane, w, h);
        assert!(
            dropouts.iter().all(|d| d.line != 10),
            "a long dark region must not be called a dropout: {dropouts:?}"
        );
        conceal_dropouts(&mut plane, w, h, &dropouts, None);
        for x in 10..50 {
            assert_eq!(
                plane[10 * w + x],
                20,
                "the dark region at {x} must be kept as recorded"
            );
        }
    }

    #[test]
    fn a_lost_sample_is_taken_from_the_picture_before_it() {
        let (w, h) = (64, 32);
        let mut plane = vec![128u8; w * h];
        for x in 20..36 {
            plane[10 * w + x] = 8;
        }
        let dropouts = find_dropouts(&plane, w, h);
        assert_eq!(dropouts.len(), 1, "one run must be found: {dropouts:?}");
        // The picture before this one carries a level of its own at those
        // places, so it is the only source that can lift the lost samples off
        // the level the current picture's own lines would pull them to.
        let previous = vec![250u8; w * h];
        conceal_dropouts(&mut plane, w, h, &dropouts, Some(&previous));
        for x in 20..36 {
            let value = plane[10 * w + x];
            assert!(
                value > 140,
                "the lost sample at {x} must lean on the picture before it, got {value}"
            );
        }
    }

    #[test]
    fn temporal_denoise_follows_a_moving_block() {
        let (w, h) = (64, 32);
        // A texture that repeats every eight samples, so a shift of one block
        // is a perfect match, and a bright block that moves one block to the
        // right between the two moments.
        let texture = |x: usize, y: usize| (((x % 8) * 37 + y * 91) % 61) as u8 + 60;
        let mut first = vec![0u8; w * h];
        let mut second = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                first[y * w + x] = texture(x, y);
                second[y * w + x] = texture(x, y);
            }
            for x in 24..32 {
                first[y * w + x] = 230;
            }
            for x in 32..40 {
                second[y * w + x] = 230;
            }
        }
        let mut temporal = TemporalDenoise::new(w, h);
        let mut quiet = vec![0u8; w * h];
        temporal.apply(&first, 1.0, 1, &mut quiet);
        temporal.apply(&second, 1.0, 1, &mut quiet);
        // The block must stay where the second picture put it.
        let mut kept = 0;
        for y in 0..h {
            for x in 32..40 {
                if quiet[y * w + x] > 200 {
                    kept += 1;
                }
            }
        }
        assert!(
            kept > 8 * h / 2,
            "the moved block must stay bright, only {kept} samples kept"
        );
        // And it must not be smeared back to where the first picture held it.
        let mut ghost = 0;
        for y in 0..h {
            for x in 24..32 {
                if quiet[y * w + x] > 150 {
                    ghost += 1;
                }
            }
        }
        assert!(
            ghost < 8 * h / 4,
            "the old position must not carry a ghost, {ghost} samples"
        );
    }

    #[test]
    fn stabilizer_recovers_a_known_horizontal_shift() {
        let (w, h) = (64, 48);
        let base = picture(w, h, 0);
        // Four runs of a constant sideways offset. The tracker reports a
        // stable answer inside each run, and the smoothing only bites at the
        // joins, which the check skips.
        let truth: Vec<f32> = (0..h)
            .map(|y| match y / (h / 4) {
                0 => 0.0,
                1 => 3.0,
                2 => -2.0,
                _ => 1.0,
            })
            .collect();
        let mean = truth.iter().sum::<f32>() / h as f32;
        let mut shifted = base.clone();
        for (y, row) in shifted.chunks_mut(w).enumerate() {
            let step = truth[y] as i64;
            let source = base[y * w..(y + 1) * w].to_vec();
            for x in 0..w {
                row[x] = source[(x as i64 + step).clamp(0, w as i64 - 1) as usize];
            }
        }
        let measured = measure_horizontal(&shifted, w, h, 8, 1);
        // A line is only checkable where its four smoothing neighbours all
        // carry the same offset, and away from the two ends the running
        // integration has not settled on.
        let settled = |y: usize| {
            if y < 3 || y + 3 >= h {
                return false;
            }
            truth[y - 2] == truth[y - 1]
                && truth[y - 1] == truth[y + 1]
                && truth[y + 1] == truth[y + 2]
        };
        let error = (0..h)
            .filter(|y| settled(*y))
            .map(|y| (measured[y] as f64 + (truth[y] - mean) as f64).abs())
            .fold(0f64, f64::max);
        assert!(
            error < 0.75,
            "The measured shift must follow the known one, worst {error}"
        );
    }

    #[test]
    fn head_switching_band_is_found_and_replaced() {
        let (w, h) = (64, 48);
        let clip = capture(w, h, 0, FieldOrder::TopFieldFirst, 6, 5, 8.0);
        let damaged = head_switch_rows(&clip.luma, w, h, &HeadSwitch::Auto);
        let count = damaged.iter().filter(|&&flag| flag).count();
        assert!(count >= 4, "The band must be found, got {count}");
        assert!(count <= 16, "The band must not swallow the picture");
        let mut repaired = vec![0u8; w * h];
        replace_head_switch(&clip.luma, w, h, &damaged, &mut repaired);
        for y in 0..h {
            if damaged[y] {
                assert_ne!(
                    repaired[y * w..(y + 1) * w],
                    clip.luma[y * w..(y + 1) * w],
                    "A damaged line must be rebuilt"
                );
            } else {
                assert_eq!(
                    repaired[y * w..(y + 1) * w],
                    clip.luma[y * w..(y + 1) * w],
                    "A clean line must be kept"
                );
            }
        }
        let lines = HeadSwitch::Lines(4);
        assert_eq!(
            head_switch_rows(&clip.luma, w, h, &lines)
                .iter()
                .filter(|&&f| f)
                .count(),
            8
        );
        assert!(head_switch_rows(&clip.luma, w, h, &HeadSwitch::Off)
            .iter()
            .all(|&f| !f));
    }

    #[test]
    fn restore_improves_the_measured_picture_quality() {
        let (w, h) = (96, 64);
        let truth = picture(w, h, 0);
        let mut clip = capture(w, h, 0, FieldOrder::TopFieldFirst, 6, 17, 10.0);
        let before = psnr(&truth, &clip.luma);
        let report = restore(std::slice::from_mut(&mut clip), &single_worker(), None).unwrap();
        let after = psnr(&truth, &clip.luma);
        assert!(
            after > before,
            "Restoration must raise the picture quality, {before} to {after}"
        );
        assert_eq!(report.frames, 1);
        assert_eq!(report.field_order, FieldOrder::TopFieldFirst);
        assert!(!report.advised, "No advisor was offered");
        assert!(
            report.after.combing < report.before.combing,
            "The pass must reduce the measured combing"
        );
        assert!(
            report.after.luma_noise < report.before.luma_noise,
            "The pass must reduce the measured grain"
        );
    }

    #[test]
    fn restore_is_deterministic_and_matches_across_worker_counts() {
        let (w, h) = (96, 64);
        let build = || {
            let mut frames = Vec::new();
            for frame in 0..3 {
                frames.push(capture(
                    w,
                    h,
                    frame,
                    FieldOrder::BottomFieldFirst,
                    5,
                    23,
                    10.0,
                ));
            }
            frames
        };
        let settings = single_worker();
        let mut one = build();
        let mut two = build();
        let mut many = build();
        restore(&mut one, &settings, None).unwrap();
        restore(&mut two, &settings, None).unwrap();
        let wide = Settings {
            workers: 4,
            ..Default::default()
        };
        restore(&mut many, &wide, None).unwrap();
        for (a, b) in one.iter().zip(&two) {
            assert_eq!(a.luma, b.luma, "Two runs must agree line for line");
            assert_eq!(a.cb, b.cb);
            assert_eq!(a.cr, b.cr);
        }
        for (a, b) in one.iter().zip(&many) {
            assert_eq!(a.luma, b.luma, "Worker bands must not change the result");
            assert_eq!(a.cb, b.cb);
        }
    }

    #[test]
    fn advisor_tuning_is_clamped_and_applied() {
        let mut settings = Settings::default();
        let tuning = Tuning {
            luma_denoise: Some(9.0),
            tracking: Some(-2.0),
            jitter_limit: Some(99.0),
            hiss: Some(0.5),
            deinterlace: Some(DeinterlaceMode::Bob),
            ..Default::default()
        };
        let applied = apply_tuning(&mut settings, &tuning);
        assert_eq!(settings.picture.luma_denoise, 1.0);
        assert_eq!(settings.picture.tracking, 0.0);
        assert_eq!(settings.picture.jitter_limit, 32);
        assert_eq!(settings.sound.hiss, 0.5);
        assert_eq!(settings.picture.deinterlace, DeinterlaceMode::Bob);
        assert_eq!(applied.len(), 5);
        assert!(applied
            .iter()
            .any(|(name, value)| name == "jitter_limit" && *value == 32.0));
    }

    #[test]
    fn advisor_is_optional_and_never_blocks_a_pass() {
        struct Silent;
        impl TuningAdvisor for Silent {
            fn advise(&self, _: &Metrics) -> Option<Tuning> {
                None
            }
        }
        let mut clip = capture(64, 48, 0, FieldOrder::TopFieldFirst, 4, 3, 10.0);
        let report = restore(
            std::slice::from_mut(&mut clip),
            &single_worker(),
            Some(&Silent),
        )
        .expect("A pass must run with an advisor that proposes nothing");
        assert!(!report.advised);
        assert!(report.applied.is_empty());
    }

    #[test]
    fn proposals_are_read_from_any_provider_shape() {
        let tuning = parse_tuning(
            r#"{"deinterlace":"bob","luma_denoise":0.25,"hiss":3,"click_threshold":"x"}"#,
        )
        .expect_err("A string where a number belongs must be refused");
        assert!(tuning.contains("click_threshold"));
        let tuning = parse_tuning(r#"{"luma_denoise":0.25,"hiss":3}"#).unwrap();
        assert_eq!(tuning.luma_denoise, Some(0.25));
        assert_eq!(tuning.hiss, Some(1.0), "A value above the range is clamped");
        assert_eq!(tuning.tracking, None);
        assert!(parse_tuning("[]").is_err());
        assert!(parse_tuning(r#"{"deinterlace":"liquid"}"#).is_err());
    }

    #[test]
    fn hum_is_measured_and_removed() {
        let rate = 8000;
        let channel = sound(8192, rate, 50.0, 7);
        let measured = measure_hum(&channel, rate);
        assert!(
            (measured - 50.0).abs() < 4.0,
            "The mains frequency must be found, got {measured}"
        );
        let settings = SoundSettings::default();
        let (before, after) = clean_sound(&mut channel.clone(), rate, 1, &settings, 1).unwrap();
        assert!(
            after.hum_level < before.hum_level - 6.0,
            "Hum must fall by at least 6 dB, {} to {}",
            before.hum_level,
            after.hum_level
        );
        // An explicit frequency skips the measurement.
        let pinned = SoundSettings {
            hum_frequency: 50.0,
            ..Default::default()
        };
        let (_, pinned_after) = clean_sound(&mut channel.clone(), rate, 1, &pinned, 1).unwrap();
        assert!(pinned_after.hum_level < after.hum_level + 0.01);
    }

    #[test]
    fn hiss_removal_lowers_the_measured_hiss_and_keeps_the_tone() {
        // The hiss measure looks above 4 kHz, so the rate has to leave room
        // for that band to exist.
        let rate = 48000;
        let samples = sound(16384, rate, 50.0, 19);
        let mut settings = SoundSettings {
            hum: false,
            clicks: false,
            dc_removal: false,
            hiss: 0.0,
            ..Default::default()
        };
        let (_, untouched) = clean_sound(&mut samples.clone(), rate, 1, &settings, 1).unwrap();
        settings.hiss = 1.0;
        let mut cleaned = samples.clone();
        let (_, cleaned_metrics) = clean_sound(&mut cleaned, rate, 1, &settings, 1).unwrap();
        assert!(
            cleaned_metrics.hiss_level < untouched.hiss_level,
            "Hiss must fall, {} to {}",
            untouched.hiss_level,
            cleaned_metrics.hiss_level
        );
        // Share of the segment power held by the 440 hertz tone. Subtraction
        // may not take the programme with it.
        let tone_share = |block: &[f32]| {
            let power = spectrum(&block[1024..2048]);
            let bin = rate as f64 / 1024.0;
            let target = (440.0 / bin).round() as usize;
            let band = power[target - 3..target + 4]
                .iter()
                .cloned()
                .fold(0f64, f64::max);
            let total = power.iter().cloned().fold(0f64, f64::max);
            band / total
        };
        let before = tone_share(&samples);
        let after = tone_share(&cleaned);
        assert!(
            after > before * 0.5,
            "The tone must survive the subtraction, {before} to {after}"
        );
    }

    #[test]
    fn impulses_are_repaired_and_the_offset_is_removed() {
        let rate = 8000;
        let mut channel = sound(4096, rate, 50.0, 29);
        let clean = channel.clone();
        for index in [100usize, 900, 2000] {
            channel[index] = 0.9;
        }
        let repaired = remove_clicks(&mut channel, 4.0);
        assert_eq!(repaired, 3, "Every impulse must be found");
        for index in [100usize, 900, 2000] {
            assert!(
                (channel[index] - clean[index]).abs() < 0.2,
                "Sample {index} must be rebuilt, got {} against {}",
                channel[index],
                clean[index]
            );
        }
        let mut offset = sound(1024, rate, 50.0, 31);
        for value in offset.iter_mut() {
            *value += 0.3;
        }
        remove_dc(&mut offset);
        let mean = offset.iter().sum::<f32>() / offset.len() as f32;
        assert!(
            mean.abs() < 1e-4,
            "The standing offset must be gone, got {mean}"
        );
    }

    #[test]
    fn every_channel_of_a_multichannel_block_is_cleaned() {
        let rate = 8000;
        let channels = 6;
        let frames = 4096;
        // Alternate channels carry 50 hertz and 60 hertz hum so a correction
        // cannot be borrowed from a neighbour.
        let plane = |channel: usize| {
            sound(
                frames,
                rate,
                50.0 + 10.0 * (channel % 2) as f64,
                41 + channel as u64,
            )
        };
        let planes: Vec<Vec<f32>> = (0..channels).map(plane).collect();
        let mut block = vec![0f32; frames * channels];
        for (channel, source) in planes.iter().enumerate() {
            for frame in 0..frames {
                block[frame * channels + channel] = source[frame];
            }
        }
        let settings = SoundSettings::default();
        let (before, after) = clean_sound(&mut block, rate, channels, &settings, 1).unwrap();
        assert!(after.hum_level < before.hum_level - 6.0);
        assert!(
            after.peak <= before.peak + 0.01,
            "Cleaning must not raise the peak"
        );
        // Every channel must be quieter than the one that was recorded.
        let power = |values: &[f32]| values.iter().map(|v| v * v).sum::<f32>();
        let mut cleaned_planes = vec![vec![0f32; frames]; channels];
        for frame in 0..frames {
            for channel in 0..channels {
                cleaned_planes[channel][frame] = block[frame * channels + channel];
            }
        }
        for (channel, source) in planes.iter().enumerate() {
            assert!(
                power(&cleaned_planes[channel]) < power(source) * 0.9,
                "Channel {channel} must lose energy"
            );
        }
    }

    #[test]
    fn sound_cleaning_is_deterministic_and_matches_across_worker_counts() {
        let rate = 8000;
        let channels = 4;
        let frames = 4096;
        let build = || {
            let mut block = vec![0f32; frames * channels];
            for channel in 0..channels {
                let plane = sound(frames, rate, 50.0, 53 + channel as u64);
                for frame in 0..frames {
                    block[frame * channels + channel] = plane[frame];
                }
            }
            block
        };
        let settings = SoundSettings::default();
        let mut one = build();
        let mut two = build();
        let mut many = build();
        clean_sound(&mut one, rate, channels, &settings, 1).unwrap();
        clean_sound(&mut two, rate, channels, &settings, 1).unwrap();
        clean_sound(&mut many, rate, channels, &settings, 4).unwrap();
        assert_eq!(one, two, "Two runs must agree sample for sample");
        assert_eq!(one, many, "Worker bands must not change the sound");
    }

    #[test]
    fn capture_container_round_trips() {
        let path = unique("container");
        let mut tape = Container::new(64, 48, FieldOrder::TopFieldFirst);
        tape.frames[0].luma = picture(64, 48, 0);
        tape.frames[0].cb = vec![120; 32 * 24];
        tape.frames[0].cr = vec![136; 32 * 24];
        tape.channels = 2;
        tape.sample_rate = 8000;
        tape.samples = vec![0.25, -0.5, 0.75, -1.0];
        write_container(&path, &tape).unwrap();
        let read = read_container(&path).unwrap();
        assert_eq!(read.width, 64);
        assert_eq!(read.height, 48);
        assert_eq!(read.frames.len(), 1);
        assert_eq!(read.frames[0].luma, tape.frames[0].luma);
        assert_eq!(read.frames[0].cb, tape.frames[0].cb);
        assert_eq!(read.samples, tape.samples);
        assert_eq!(read.channels, 2);
        assert_eq!(read.sample_rate, 8000);
        assert_eq!(read.sound_frames(), 2);
        std::fs::remove_file(&path).ok();
        let missing = unique("missing");
        assert!(read_container(&missing).is_err());
    }

    #[test]
    fn command_line_restores_a_capture_and_writes_it_back() {
        let input = unique("input");
        let output = unique("output");
        let mut tape = Container::new(64, 48, FieldOrder::TopFieldFirst);
        tape.frames.clear();
        for frame in 0..2 {
            tape.frames.push(capture(
                64,
                48,
                frame,
                FieldOrder::TopFieldFirst,
                5,
                61,
                10.0,
            ));
        }
        tape.channels = 2;
        tape.sample_rate = 8000;
        tape.samples = sound(512, 8000, 50.0, 67);
        write_container(&input, &tape).unwrap();
        let args: Vec<String> = [
            "--vhs-restore",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--workers",
            "2",
        ]
        .iter()
        .map(|v| v.to_string())
        .collect();
        let summary = run(&args).expect("The command line must restore the capture");
        assert!(summary.contains("64 × 48"), "Unexpected summary {summary}");
        let restored = read_container(&output).unwrap();
        assert_eq!(restored.frames.len(), 2);
        assert_ne!(
            restored.frames[0].luma, tape.frames[0].luma,
            "The pictures must have been restored"
        );
        assert_eq!(restored.samples.len(), tape.samples.len());
        std::fs::remove_file(&input).ok();
        std::fs::remove_file(&output).ok();

        let bad: Vec<String> = ["--vhs-restore", input.to_str().unwrap()]
            .iter()
            .map(|v| v.to_string())
            .collect();
        assert!(run(&bad).is_err(), "A missing output must be refused");
        let unknown: Vec<String> = [
            "--vhs-restore",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--nonsense",
        ]
        .iter()
        .map(|v| v.to_string())
        .collect();
        assert!(run(&unknown).is_err());
    }

    #[test]
    fn operation_restores_a_capture_and_reports_the_measurement() {
        let input = unique("op-input");
        let output = unique("op-output");
        let mut tape = Container::new(64, 48, FieldOrder::TopFieldFirst);
        tape.frames.clear();
        for frame in 0..2 {
            tape.frames.push(capture(
                64,
                48,
                frame,
                FieldOrder::TopFieldFirst,
                5,
                61,
                10.0,
            ));
        }
        tape.channels = 2;
        tape.sample_rate = 8000;
        tape.samples = sound(512, 8000, 50.0, 67);
        write_container(&input, &tape).unwrap();
        let report = operation(&serde_json::json!({
            "source": input.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "workers": 2,
        }))
        .expect("The operation must restore the capture");
        assert_eq!(report["source"], input.to_str().unwrap());
        assert_eq!(report["output"], output.to_str().unwrap());
        assert_eq!(report["width"], 64);
        assert_eq!(report["height"], 48);
        assert_eq!(report["frames"], 2);
        assert_eq!(report["field_order"], "top field first");
        assert_eq!(report["workers"], 2);
        assert_eq!(report["advisor"]["advised"], false);
        assert!(report["before"]["luma_noise"].as_f64().unwrap() > 0.0);
        assert!(report["before"]["combing"].as_f64().unwrap() > 0.0);
        assert!(
            report["after"]["combing"].as_f64().unwrap()
                < report["before"]["combing"].as_f64().unwrap()
        );
        assert!(
            report["after"]["luma_noise"].as_f64().unwrap()
                < report["before"]["luma_noise"].as_f64().unwrap()
        );
        assert!(report["before"]["hum_level"].as_f64().unwrap() < 0.0);
        let restored = read_container(&output).unwrap();
        assert_eq!(restored.frames.len(), 2);
        assert_ne!(restored.frames[0].luma, tape.frames[0].luma);
        std::fs::remove_file(&input).ok();
        std::fs::remove_file(&output).ok();
    }

    #[test]
    fn operation_options_reach_the_settings_and_bad_payloads_are_refused() {
        let input = unique("op-opt-input");
        let output = unique("op-opt-output");
        let mut tape = Container::new(64, 48, FieldOrder::Unknown);
        tape.frames.clear();
        tape.frames
            .push(capture(64, 48, 0, FieldOrder::Unknown, 4, 71, 8.0));
        tape.channels = 2;
        tape.sample_rate = 8000;
        tape.samples = sound(256, 8000, 50.0, 71);
        write_container(&input, &tape).unwrap();
        let report = operation(&serde_json::json!({
            "source": input.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "field_order": "top",
            "deinterlace": "bob",
            "head_switch": "off",
            "chroma_alignment": false,
            "hum": "off",
            "clicks": false,
            "dc": false,
            "tracking": "0.25",
        }))
        .expect("The operation must restore the capture");
        assert_eq!(report["field_order"], "top field first");
        assert_eq!(report["deinterlace"], "bob");
        assert!(
            report["after"]["hum_level"].as_f64().unwrap()
                >= report["before"]["hum_level"].as_f64().unwrap() - 0.5
        );
        std::fs::remove_file(&input).ok();
        std::fs::remove_file(&output).ok();

        let err = operation(&serde_json::json!({"output": "/tmp/none"})).unwrap_err();
        assert!(err.contains("source"));
        let err = operation(&serde_json::json!({
            "source": input.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "field_order": "sideways",
        }))
        .unwrap_err();
        assert!(err.contains("field order"));
        let err = operation(&serde_json::json!({
            "source": input.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "head_switch": "many",
        }))
        .unwrap_err();
        assert!(err.contains("head switch"));
        assert!(validate_defaults(&serde_json::json!({"jitter_limit": -1})).is_err());
        assert!(validate_defaults(&serde_json::json!({"jitter_limit": 0})).is_err());
        assert!(validate_defaults(&serde_json::json!({"jitter_limit": 33})).is_err());
        assert!(validate_defaults(&serde_json::json!({"jitter_limit": 99_999_999})).is_err());
        assert!(
            validate_defaults(&serde_json::json!({"jitter_limit": "18446744073709551616"}))
                .is_err()
        );
        assert!(validate_defaults(&serde_json::json!({"jitter_limit": 12.0})).is_err());
        assert!(validate_defaults(&serde_json::json!({"jitter_limit": 1})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"jitter_limit": 32})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"hum_harmonics": -1})).is_err());
        assert!(validate_defaults(&serde_json::json!({"hum_harmonics": 5})).is_err());
        assert!(validate_defaults(&serde_json::json!({"hum_harmonics": 99})).is_err());
        assert!(validate_defaults(&serde_json::json!({"hum_harmonics": 0})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"hum_harmonics": 4})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": 0.0})).is_err());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": 1.49})).is_err());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": 12.01})).is_err());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": 1e6})).is_err());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": "NaN"})).is_err());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": "inf"})).is_err());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": 1.5})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"click_threshold": 12.0})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"workers": "abc"})).is_err());
        assert!(validate_defaults(&serde_json::json!({"workers": 257})).is_err());
        assert!(validate_defaults(&serde_json::json!({"workers": 100_000})).is_err());
        assert!(validate_defaults(&serde_json::json!({"workers": 0})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"workers": 256})).is_ok());
        assert!(validate_defaults(&serde_json::json!({"luma": 1.5})).is_err());
        assert!(validate_defaults(&serde_json::json!({"hiss": 2.0})).is_err());
        // All four operations.dzv3 field_order choices must parse cleanly.
        assert_eq!(FieldOrder::parse("auto").unwrap(), FieldOrder::Unknown);
        assert_eq!(
            FieldOrder::parse("frames").unwrap(),
            FieldOrder::Progressive
        );
        assert_eq!(
            FieldOrder::parse("top_field_first").unwrap(),
            FieldOrder::TopFieldFirst
        );
        assert_eq!(
            FieldOrder::parse("bottom_field_first").unwrap(),
            FieldOrder::BottomFieldFirst
        );
        // HeadSwitch must have no artificial 64-row cap.
        assert_eq!(HeadSwitch::parse("80").unwrap(), HeadSwitch::Lines(80));
        // Overflowing DISCTAPE1 sound_frames must error cleanly without panicking.
        let bad_tape = unique("overflow-tape");
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&CONTAINER_MAGIC);
        hdr.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
        hdr.extend_from_slice(&16u32.to_le_bytes());
        hdr.extend_from_slice(&16u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes());
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&48000u32.to_le_bytes());
        hdr.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&bad_tape, &hdr).unwrap();
        assert!(read_container(&bad_tape).is_err());
        std::fs::remove_file(&bad_tape).ok();
        // Short audio channel (1024..4095 samples) with hum:auto must not panic in measure_hum.
        let mut short_tape = Container::new(64, 18, FieldOrder::TopFieldFirst);
        short_tape.frames.clear();
        short_tape
            .frames
            .push(capture(64, 18, 0, FieldOrder::TopFieldFirst, 2, 71, 4.0));
        short_tape.channels = 2;
        short_tape.sample_rate = 48_000;
        // 1600 samples/channel (3200 interleaved) sits inside 1024..4095 and exercises
        // both measure_hum and 4k+2 interlaced chroma height (ch = 9, odd) deinterlacing!
        short_tape.samples = sound(1600, 48_000, 60.0, 17);
        let short_report = restore_tape(&mut short_tape, &Settings::default(), None)
            .expect("4k+2 interlaced height and 1600-sample audio must restore without panicking");
        assert_eq!(short_report.frames, 1);
    }

    #[test]
    fn raw_picture_input_takes_its_field_order_from_the_command_line() {
        let input = unique("raw");
        let output = unique("raw-out");
        let (w, h) = (64, 48);
        let plane = w * h * 3 / 2;
        let clip = capture(w, h, 0, FieldOrder::TopFieldFirst, 5, 71, 10.0);
        let mut bytes = Vec::with_capacity(plane);
        bytes.extend_from_slice(&clip.luma);
        bytes.extend_from_slice(&clip.cb);
        bytes.extend_from_slice(&clip.cr);
        std::fs::write(&input, &bytes).unwrap();
        let args: Vec<String> = [
            "--vhs-restore",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--size",
            "64x48",
            "--field-order",
            "bottom",
            "--workers",
            "1",
        ]
        .iter()
        .map(|v| v.to_string())
        .collect();
        let summary = run(&args).expect("Raw pictures must be restorable");
        assert!(
            summary.contains("bottom field first"),
            "The recorded field order must be reported, got {summary}"
        );
        std::fs::remove_file(&input).ok();
        std::fs::remove_file(&output).ok();
        let no_size: Vec<String> = [
            "--vhs-restore",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
        ]
        .iter()
        .map(|v| v.to_string())
        .collect();
        assert!(run(&no_size).is_err(), "Raw pictures need a size");
    }

    #[test]
    fn picture_difference_separates_two_moments() {
        let (w, h) = (32, 24);
        let same = flat_clip(w, h, picture(w, h, 2), FieldOrder::Progressive);
        let other = flat_clip(w, h, picture(w, h, 3), FieldOrder::Progressive);
        let identical = flat_clip(w, h, picture(w, h, 2), FieldOrder::Progressive);
        assert_eq!(picture_difference(&same, &identical), 0.0);
        assert!(
            picture_difference(&same, &other) > 1.0,
            "Two moments of a moving scene must differ"
        );
    }

    #[test]
    fn plane_indexes_name_their_own_samples() {
        let mut clip = flat_clip(8, 6, vec![7; 48], FieldOrder::Progressive);
        let luma_at = clip.luma_index(3, 2);
        let chroma_at = clip.chroma_index(3, 2);
        assert_eq!(luma_at, 19);
        assert_eq!(chroma_at, 11);
        clip.luma[luma_at] = 200;
        clip.cb[chroma_at] = 90;
        assert_eq!(
            clip.luma[19], 200,
            "The luma index must name its own sample"
        );
        assert_eq!(clip.cb[11], 90, "The chroma index must name its own sample");
        assert_eq!(clip.luma[clip.luma_index(0, 0)], 7);
        assert_eq!(clip.cb[clip.chroma_index(0, 0)], 128);
    }
}
