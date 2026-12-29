//! Automatic reframe: change the shape of a picture and keep the subject in
//! frame.
//!
//! The reframe reads the pictures of a source, finds the subject in each of
//! them, follows the subject over the recording, and cuts the picture down to
//! the shape the delivery needs. The picture is never stretched, and the
//! delivery never carries a black bar: the picture is cut, and the subject is
//! kept inside the cut.
//!
//! Three cues find the subject. The motion cue measures how much of each part
//! of the picture moved since the picture before it. The saliency cue measures
//! how much of each part of the picture stands out from the parts around it.
//! The person cue measures how much of each part of the picture carries skin
//! tones. The three are added together, and the parts that carry the weight
//! are the subject.
//!
//! The tracker follows the subject with two controls. The tracking speed says
//! how quickly the cut follows the subject, and the smoothing says how steady
//! the measured subject position is. A cut in the recording resets both, so
//! the subject of the new shot is found at once instead of being dragged
//! across from the shot before it.
//!
//! A manual override replaces the automation for the whole recording. A
//! keyframe names the centre of the cut and how much of the picture it takes,
//! and the cuts between two keyframes move from one to the other. The written
//! shape is always the one that was asked for: a manual cut is trimmed to that
//! shape around the centre the keyframe named.

use crate::disc::R;
use crate::media_pipeline::ReframePlan;
use crate::scene_chapters;
use serde_json::{json, Value};
use std::path::PathBuf;

/// The shape the pictures are written at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aspect {
    /// The width of the shape.
    pub width: u32,
    /// The height of the shape.
    pub height: u32,
}

impl Aspect {
    /// The shapes the one-click choices offer.
    pub const PRESETS: [(&'static str, u32, u32); 8] = [
        ("Vertical", 9, 16),
        ("Square", 1, 1),
        ("Portrait", 4, 5),
        ("Landscape", 16, 9),
        ("Photo", 3, 4),
        ("Classic", 4, 3),
        ("Cinema", 21, 9),
        ("Poster", 2, 3),
    ];

    /// The shape a ratio or a preset name names.
    ///
    /// A ratio is written `9:16` or `9x16`. The preset names are the ones the
    /// one-click choices carry.
    pub fn parse(raw: &str) -> R<Self> {
        let text = raw.trim().to_lowercase();
        if text.is_empty() {
            return Err("Name the shape the pictures are written at".into());
        }
        for (name, width, height) in Self::PRESETS {
            if text == name.to_lowercase() {
                return Ok(Self { width, height });
            }
        }
        let (left, right) = text
            .split_once(':')
            .or_else(|| text.split_once('x'))
            .ok_or_else(|| "Name the shape as a ratio, such as 9:16".to_string())?;
        let width: u32 = left
            .trim()
            .parse()
            .map_err(|_| "The shape needs a whole width".to_string())?;
        let height: u32 = right
            .trim()
            .parse()
            .map_err(|_| "The shape needs a whole height".to_string())?;
        if width == 0 || height == 0 {
            return Err("The shape needs both sides above zero".into());
        }
        Ok(Self { width, height })
    }

    /// The shape as a ratio of one side to the other.
    pub fn ratio(&self) -> f64 {
        f64::from(self.width) / f64::from(self.height)
    }

    /// The shape as it is written down.
    pub fn label(&self) -> String {
        format!("{}:{}", self.width, self.height)
    }

    /// The name of the shape, when it is one of the shapes the product
    /// offers.
    pub fn name(&self) -> String {
        for (name, width, height) in Self::PRESETS {
            if self.width == width && self.height == height {
                return name.to_owned();
            }
        }
        self.label()
    }
}

/// How the picture fills the new shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Cut the picture down to the new shape and keep the subject in frame.
    Crop,
    /// Keep the whole picture and fill the rest of the shape with a blurred
    /// copy of the picture.
    Blurred,
}

impl Fill {
    /// The fill a name asks for.
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_lowercase().as_str() {
            "crop" | "cut" | "subject" => Ok(Self::Crop),
            "blur" | "blurred" | "background" | "fill" => Ok(Self::Blurred),
            _ => Err("Name how the picture fills the new shape: crop or blur".into()),
        }
    }

    /// The fill as it is written down.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Crop => "crop",
            Self::Blurred => "blur",
        }
    }
}

/// Requested output container for the reframed file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputContainer {
    /// Infer container from the output file extension.
    Auto,
    /// Write ISO BMFF MP4.
    Mp4,
    /// Write Matroska (EBML `.mkv`).
    Mkv,
}

impl OutputContainer {
    /// Parse a container preference name.
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "mp4" | "m4v" => Ok(Self::Mp4),
            "mkv" | "matroska" => Ok(Self::Mkv),
            _ => Err("Name the output container: auto, mp4, or mkv".into()),
        }
    }

    /// Canonical label for settings and JSON serialization.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
        }
    }
}

/// Concrete container format that will actually be written to disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedContainer {
    Mp4,
    Mkv,
}

impl ResolvedContainer {
    fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mkv => "mkv",
        }
    }
}

fn resolve_container(requested: OutputContainer, output: &std::path::Path) -> R<ResolvedContainer> {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    match (requested, ext.as_deref()) {
        (OutputContainer::Auto | OutputContainer::Mp4, Some("mp4" | "m4v")) => {
            Ok(ResolvedContainer::Mp4)
        }
        (OutputContainer::Auto | OutputContainer::Mkv, Some("mkv")) => Ok(ResolvedContainer::Mkv),
        (OutputContainer::Mp4, None) => Ok(ResolvedContainer::Mp4),
        (OutputContainer::Mkv, None) => Ok(ResolvedContainer::Mkv),
        (OutputContainer::Mp4, Some("mkv")) => Err(
            "Output path ends in '.mkv' which contradicts requested container 'mp4'".into(),
        ),
        (OutputContainer::Mkv, Some("mp4" | "m4v")) => Err(format!(
            "Output path ends in '.{}' which contradicts requested container 'mkv'",
            ext.as_deref().unwrap_or_default()
        )),
        (_, Some(other)) => Err(format!(
            "Unsupported output container '.{other}': auto_reframe writes .mp4, .m4v, or .mkv"
        )),
        (OutputContainer::Auto, None) => Err(
            "Output path needs a supported extension (.mp4, .m4v, or .mkv) or an explicit container"
                .into(),
        ),
    }
}

/// A manual crop override at one point in the recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyframe {
    /// Where the override sits, in milliseconds from the start.
    pub time_ms: u64,
    /// The centre of the cut, as a share of the picture width.
    pub center_x: f64,
    /// The centre of the cut, as a share of the picture height.
    pub center_y: f64,
    /// How much of the picture width the cut takes.
    pub width: f64,
    /// How much of the picture height the cut takes.
    pub height: f64,
}

impl Keyframe {
    /// A keyframe from the plain form the surfaces carry.
    pub fn from_json(value: &Value) -> R<Self> {
        let map = value.as_object().ok_or("A manual crop must be an object")?;
        for key in map.keys() {
            if !["time_ms", "center_x", "center_y", "width", "height"].contains(&key.as_str()) {
                return Err(format!("A manual crop carries unknown field {key:?}").into());
            }
        }
        let time_ms = value
            .get("time_ms")
            .and_then(Value::as_u64)
            .ok_or("A manual crop needs the time it sits at")?;
        let share = |name: &str| -> R<f64> {
            value
                .get(name)
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("A manual crop needs a {name}"))
        };
        let keyframe = Self {
            time_ms,
            center_x: share("center_x")?,
            center_y: share("center_y")?,
            width: share("width")?,
            height: share("height")?,
        };
        if !(0.0..=1.0).contains(&keyframe.center_x)
            || !(0.0..=1.0).contains(&keyframe.center_y)
            || !(0.01..=1.0).contains(&keyframe.width)
            || !(0.01..=1.0).contains(&keyframe.height)
        {
            return Err("A manual crop stays inside the picture".into());
        }
        Ok(keyframe)
    }

    /// The keyframe as the plain form the surfaces carry.
    pub fn to_json(&self) -> Value {
        json!({
            "time_ms": self.time_ms,
            "center_x": self.center_x,
            "center_y": self.center_y,
            "width": self.width,
            "height": self.height,
        })
    }
}

/// Every bound the reframe runs on.
///
/// Each bound is a whole number or a plain share the product owns. The
/// defaults are the ones the one-click choice uses. Every detector and
/// framing parameter is runtime-configurable with no hard dimension caps.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The shape the pictures are written at.
    pub aspect: Aspect,
    /// How the picture fills the new shape.
    pub fill: Fill,
    /// Requested output container (`auto`, `mp4`, or `mkv`).
    pub container: OutputContainer,
    /// How quickly the cut follows the subject. Zero holds still, one follows
    /// the subject exactly.
    pub tracking_speed: f64,
    /// How steady the measured subject position is. Zero measures the raw
    /// position, one steadies it heavily.
    pub smoothing: f64,
    /// The room kept around the subject, as a share of the cut.
    pub safe_margin: f64,
    /// The manual crop overrides, in time order.
    pub keyframes: Vec<Keyframe>,
    /// The target/bounding width of the written pictures, or zero to derive from the shape.
    pub output_width: u32,
    /// The target/bounding height of the written pictures, or zero to derive from the shape.
    pub output_height: u32,
    /// Target video bitrate in kbps, or zero for automatic bitrate selection.
    pub bitrate_kbps: u32,
    /// Blur radius in luma pixels for blurred fill mode, or zero for automatic sizing.
    pub blur_radius: u32,
    /// Minimum share of the widest aspect crop that zoom-in is allowed to reach.
    pub tightest_share: f64,
    /// Cumulative saliency weight share defining the subject bounding box.
    pub subject_share: f64,
    /// Target horizontal cell divisions across the analysis grid.
    pub grid_columns: u32,
    /// Minimum analysis grid cell size in pixels.
    pub grid_cell_min: u32,
    /// Maximum analysis grid cell size in pixels, or zero for uncapped.
    pub grid_cell_max: u32,
    /// Minimum Cb value for skin-tone detection.
    pub skin_cb_min: u8,
    /// Maximum Cb value for skin-tone detection.
    pub skin_cb_max: u8,
    /// Minimum Cr value for skin-tone detection.
    pub skin_cr_min: u8,
    /// Maximum Cr value for skin-tone detection.
    pub skin_cr_max: u8,
    /// Number of luma histogram bins used for scene-cut detection.
    pub histogram_bins: u32,
    /// Maximum pixels sampled per frame for the luma histogram, or zero to sample all pixels.
    pub histogram_sample_limit: u32,
    /// Weight of the inter-frame motion cue.
    pub motion_weight: f64,
    /// Weight of the local contrast saliency cue.
    pub saliency_weight: f64,
    /// Weight of the skin-tone person cue.
    pub person_weight: f64,
    /// Strength of the center composition prior (`0.0` = flat, `1.0` = full Gaussian falloff).
    pub center_prior: f64,
    /// Histogram distance percent threshold for scene-cut tracker reset.
    pub cut_distance_percent: u32,
    /// Changed-cell percent threshold for scene-cut tracker reset.
    pub cut_change_percent: u32,
    /// Per-cell mean luma delta at which a grid cell counts as changed.
    pub cut_block_level: u32,
}

impl Default for Settings {
    fn default() -> Self {
        let chapters = scene_chapters::ChapterSettings::default();
        Self {
            aspect: Aspect {
                width: 9,
                height: 16,
            },
            fill: Fill::Crop,
            container: OutputContainer::Auto,
            tracking_speed: 0.35,
            smoothing: 0.45,
            safe_margin: 0.08,
            keyframes: Vec::new(),
            output_width: 0,
            output_height: 0,
            bitrate_kbps: 0,
            blur_radius: 0,
            tightest_share: DEFAULT_TIGHTEST_SHARE,
            subject_share: DEFAULT_SUBJECT_SHARE,
            grid_columns: DEFAULT_GRID_COLUMNS,
            grid_cell_min: DEFAULT_GRID_CELL_MIN,
            grid_cell_max: DEFAULT_GRID_CELL_MAX,
            skin_cb_min: DEFAULT_SKIN_CB_MIN,
            skin_cb_max: DEFAULT_SKIN_CB_MAX,
            skin_cr_min: DEFAULT_SKIN_CR_MIN,
            skin_cr_max: DEFAULT_SKIN_CR_MAX,
            histogram_bins: DEFAULT_HISTOGRAM_BINS,
            histogram_sample_limit: DEFAULT_HISTOGRAM_SAMPLE_LIMIT,
            motion_weight: DEFAULT_MOTION_WEIGHT,
            saliency_weight: DEFAULT_SALIENCY_WEIGHT,
            person_weight: DEFAULT_PERSON_WEIGHT,
            center_prior: DEFAULT_CENTER_PRIOR,
            cut_distance_percent: chapters.cut_distance_percent,
            cut_change_percent: chapters.cut_change_percent,
            cut_block_level: u32::from(chapters.block_change_level),
        }
    }
}

impl Settings {
    /// The settings the plain form carries.
    pub fn from_json(value: &Value) -> R<Self> {
        let mut settings = Settings::default();
        if let Some(raw) = word(value, "aspect")? {
            settings.aspect = Aspect::parse(raw)?;
        }
        if let Some(raw) = word(value, "fill")? {
            settings.fill = Fill::parse(raw)?;
        }
        if let Some(raw) = word(value, "container")? {
            settings.container = OutputContainer::parse(raw)?;
        }
        if let Some(raw) = number(value, "tracking_speed", 0.0, 1.0)? {
            settings.tracking_speed = raw;
        }
        if let Some(raw) = number(value, "smoothing", 0.0, 1.0)? {
            settings.smoothing = raw;
        }
        if let Some(raw) = number(value, "safe_margin", 0.0, 0.45)? {
            settings.safe_margin = raw;
        }
        if let Some(raw) = whole_u32(value, "output_width", 0)? {
            if raw > 0 && raw < 16 {
                return Err("The output_width must be 0 or at least 16".into());
            }
            settings.output_width = raw;
        }
        if let Some(raw) = whole_u32(value, "output_height", 0)? {
            if raw > 0 && raw < 16 {
                return Err("The output_height must be 0 or at least 16".into());
            }
            settings.output_height = raw;
        }
        if let Some(raw) = whole_u32(value, "bitrate_kbps", 0)? {
            settings.bitrate_kbps = raw;
        }
        if let Some(raw) = whole_u32(value, "blur_radius", 0)? {
            settings.blur_radius = raw;
        }
        if let Some(raw) = number(value, "tightest_share", 0.05, 1.0)? {
            settings.tightest_share = raw;
        }
        if let Some(raw) = number(value, "subject_share", 0.05, 1.0)? {
            settings.subject_share = raw;
        }
        if let Some(raw) = whole_u32(value, "grid_columns", 2)? {
            settings.grid_columns = raw;
        }
        if let Some(raw) = whole_u32(value, "grid_cell_min", 2)? {
            settings.grid_cell_min = raw;
        }
        if let Some(raw) = whole_u32(value, "grid_cell_max", 0)? {
            settings.grid_cell_max = raw;
        }
        if settings.grid_cell_max != 0 && settings.grid_cell_max < settings.grid_cell_min {
            return Err("The grid_cell_max must be 0 (uncapped) or at least grid_cell_min".into());
        }
        if let Some(raw) = whole_bounded(value, "skin_cb_min", 0, 255)? {
            settings.skin_cb_min = raw as u8;
        }
        if let Some(raw) = whole_bounded(value, "skin_cb_max", 0, 255)? {
            settings.skin_cb_max = raw as u8;
        }
        if settings.skin_cb_min > settings.skin_cb_max {
            return Err("The skin_cb_min must not exceed skin_cb_max".into());
        }
        if let Some(raw) = whole_bounded(value, "skin_cr_min", 0, 255)? {
            settings.skin_cr_min = raw as u8;
        }
        if let Some(raw) = whole_bounded(value, "skin_cr_max", 0, 255)? {
            settings.skin_cr_max = raw as u8;
        }
        if settings.skin_cr_min > settings.skin_cr_max {
            return Err("The skin_cr_min must not exceed skin_cr_max".into());
        }
        if let Some(raw) = whole_bounded(value, "histogram_bins", 2, 256)? {
            settings.histogram_bins = raw as u32;
        }
        if let Some(raw) = whole_u32(value, "histogram_sample_limit", 0)? {
            settings.histogram_sample_limit = raw;
        }
        if let Some(raw) = cue_weight(value, "motion_weight")? {
            settings.motion_weight = raw;
        }
        if let Some(raw) = cue_weight(value, "saliency_weight")? {
            settings.saliency_weight = raw;
        }
        if let Some(raw) = cue_weight(value, "person_weight")? {
            settings.person_weight = raw;
        }
        if let Some(raw) = number(value, "center_prior", 0.0, 1.0)? {
            settings.center_prior = raw;
        }
        if let Some(raw) = whole_bounded(value, "cut_distance_percent", 0, 100)? {
            settings.cut_distance_percent = raw as u32;
        }
        if let Some(raw) = whole_bounded(value, "cut_change_percent", 0, 100)? {
            settings.cut_change_percent = raw as u32;
        }
        if let Some(raw) = whole_bounded(value, "cut_block_level", 0, 255)? {
            settings.cut_block_level = raw as u32;
        }
        match value.get("keyframes") {
            None | Some(Value::Null) => {}
            Some(raw) => {
                let list = raw.as_array().ok_or("The keyframes must be a list")?;
                let mut keyframes = Vec::new();
                for item in list {
                    keyframes.push(Keyframe::from_json(item)?);
                }
                keyframes.sort_by_key(|key| key.time_ms);
                settings.keyframes = keyframes;
            }
        }
        Ok(settings)
    }

    /// The settings as the plain form carries them.
    pub fn to_json(&self) -> Value {
        json!({
            "aspect": self.aspect.label(),
            "fill": self.fill.label(),
            "container": self.container.label(),
            "tracking_speed": self.tracking_speed,
            "smoothing": self.smoothing,
            "safe_margin": self.safe_margin,
            "keyframes": self.keyframes.iter().map(Keyframe::to_json).collect::<Vec<_>>(),
            "output_width": self.output_width,
            "output_height": self.output_height,
            "bitrate_kbps": self.bitrate_kbps,
            "blur_radius": self.blur_radius,
            "tightest_share": self.tightest_share,
            "subject_share": self.subject_share,
            "grid_columns": self.grid_columns,
            "grid_cell_min": self.grid_cell_min,
            "grid_cell_max": self.grid_cell_max,
            "skin_cb_min": self.skin_cb_min,
            "skin_cb_max": self.skin_cb_max,
            "skin_cr_min": self.skin_cr_min,
            "skin_cr_max": self.skin_cr_max,
            "histogram_bins": self.histogram_bins,
            "histogram_sample_limit": self.histogram_sample_limit,
            "motion_weight": self.motion_weight,
            "saliency_weight": self.saliency_weight,
            "person_weight": self.person_weight,
            "center_prior": self.center_prior,
            "cut_distance_percent": self.cut_distance_percent,
            "cut_change_percent": self.cut_change_percent,
            "cut_block_level": self.cut_block_level,
        })
    }

    /// The cue weights as shares that cannot overflow.
    ///
    /// The three cue weights are read as the user wrote them, and they are
    /// turned into shares before they are used, so that a weight of any size
    /// keeps the same meaning and the same safety.
    pub fn cue_weights(&self) -> R<CueWeights> {
        CueWeights::new(self.motion_weight, self.saliency_weight, self.person_weight)
    }
}

/// The three cue weights, held as shares of the largest of them.
///
/// The cues are added together, so a weight written as `1e308` would carry
/// the sum past the largest number a double can hold: the total would stop
/// being a number, and the cut would be planned from a place that is not a
/// place. The weights are therefore read as shares of the largest of the
/// three. The share each cue carries is exactly the share the user asked
/// for, and the scoring stays inside the range of a double however large the
/// weights are. Ordinary weights are unchanged in what they mean: the
/// subject, the box around it and the cut that follows are the same before
/// and after the weights are read as shares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CueWeights {
    /// The share of the motion cue.
    pub motion: f64,
    /// The share of the saliency cue.
    pub saliency: f64,
    /// The share of the person cue.
    pub person: f64,
    /// The largest of the three weights the shares were taken from.
    pub peak: f64,
}

impl CueWeights {
    /// The shares of three cue weights.
    ///
    /// A weight that is not a finite number, or that is below zero, is
    /// refused by name. The refusal stops that one reframe and leaves every
    /// other operation alone.
    pub fn new(motion: f64, saliency: f64, person: f64) -> R<Self> {
        for (name, weight) in [
            ("motion_weight", motion),
            ("saliency_weight", saliency),
            ("person_weight", person),
        ] {
            if !weight.is_finite() {
                return Err(format!("The {name} must be a finite number").into());
            }
            if weight < 0.0 {
                return Err(format!("The {name} must be a non-negative number").into());
            }
        }
        let peak = motion.max(saliency).max(person);
        if peak == 0.0 {
            // Every cue is switched off, so every share is zero.
            return Ok(Self {
                motion: 0.0,
                saliency: 0.0,
                person: 0.0,
                peak: 0.0,
            });
        }
        Ok(Self {
            motion: motion / peak,
            saliency: saliency / peak,
            person: person / peak,
            peak,
        })
    }

    /// The shares as the plain form carries them.
    pub fn to_json(&self) -> Value {
        json!({
            "motion": self.motion,
            "saliency": self.saliency,
            "person": self.person,
            "peak": self.peak,
        })
    }
}

/// The part of a picture that is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crop {
    /// Where the kept part starts, in pixels from the left.
    pub x: usize,
    /// Where the kept part starts, in pixels from the top.
    pub y: usize,
    /// The width of the kept part, in pixels.
    pub width: usize,
    /// The height of the kept part, in pixels.
    pub height: usize,
}

/// Default minimum share of the widest cut allowed when tightening on a subject.
const DEFAULT_TIGHTEST_SHARE: f64 = 0.55;
/// Default share of total cell weight defining the subject bounding box.
const DEFAULT_SUBJECT_SHARE: f64 = 0.55;
/// Default target grid columns across the picture width.
const DEFAULT_GRID_COLUMNS: u32 = 32;
/// Default minimum grid cell size in pixels.
const DEFAULT_GRID_CELL_MIN: u32 = 8;
/// Default maximum grid cell size in pixels (0 = uncapped).
const DEFAULT_GRID_CELL_MAX: u32 = 96;
/// Default Cb lower bound for skin-tone detection.
const DEFAULT_SKIN_CB_MIN: u8 = 77;
/// Default Cb upper bound for skin-tone detection.
const DEFAULT_SKIN_CB_MAX: u8 = 127;
/// Default Cr lower bound for skin-tone detection.
const DEFAULT_SKIN_CR_MIN: u8 = 133;
/// Default Cr upper bound for skin-tone detection.
const DEFAULT_SKIN_CR_MAX: u8 = 173;
/// Default luma histogram bin count.
const DEFAULT_HISTOGRAM_BINS: u32 = 32;
/// Default luma histogram sample limit (0 = full-frame sampling).
const DEFAULT_HISTOGRAM_SAMPLE_LIMIT: u32 = 65_536;
/// Default motion cue weight.
const DEFAULT_MOTION_WEIGHT: f64 = 1.0;
/// Default local contrast saliency cue weight.
const DEFAULT_SALIENCY_WEIGHT: f64 = 0.70;
/// Default skin-tone person cue weight.
const DEFAULT_PERSON_WEIGHT: f64 = 1.80;
/// Default Gaussian center prior strength.
const DEFAULT_CENTER_PRIOR: f64 = 0.30;

/// The small picture the detectors look at.
#[derive(Clone, Debug)]
struct Grid {
    /// The number of cells across.
    width: usize,
    /// The number of cells down.
    height: usize,
    /// The mean luma of every cell.
    luma: Vec<u32>,
    /// The share of every cell that carries a skin tone.
    skin: Vec<f64>,
    /// The luma histogram of the picture.
    histogram: Vec<u32>,
}

impl Grid {
    /// The number of cells in the grid.
    fn cells(&self) -> usize {
        self.width * self.height
    }

    /// The cell at a place in the grid.
    fn cell(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }
}

/// The small picture the detectors look at.
///
/// The cells are the parts of the picture the cues are measured over. Grid
/// granularity, skin-tone thresholds, and histogram sampling are all controlled
/// by `settings`.
fn build_grid(
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    settings: &Settings,
) -> R<Grid> {
    if width < 2 || height < 2 {
        return Err("A picture needs a width and a height".into());
    }
    if luma.len() < width * height {
        return Err("The picture is shorter than it says".into());
    }
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    if cb.len() < chroma_width * chroma_height || cr.len() < chroma_width * chroma_height {
        return Err("The colour planes are shorter than they say".into());
    }
    let grid_columns = (settings.grid_columns as usize).max(2);
    let cell_min = (settings.grid_cell_min as usize).max(2);
    let mut cell = (width / grid_columns).max(cell_min);
    if settings.grid_cell_max > 0 {
        cell = cell.min((settings.grid_cell_max as usize).max(cell_min));
    }
    let columns = (width + cell - 1) / cell;
    let rows = (height + cell - 1) / cell;
    let cb_min = i32::from(settings.skin_cb_min);
    let cb_max = i32::from(settings.skin_cb_max);
    let cr_min = i32::from(settings.skin_cr_min);
    let cr_max = i32::from(settings.skin_cr_max);
    let mut means = vec![0u32; columns * rows];
    let mut skin = vec![0.0f64; columns * rows];
    for row in 0..rows {
        let top = row * cell;
        let bottom = (top + cell).min(height);
        for column in 0..columns {
            let left = column * cell;
            let right = (left + cell).min(width);
            let mut total = 0u64;
            let mut count = 0u64;
            for y in top..bottom {
                let line = &luma[y * width..y * width + width];
                for &value in &line[left..right] {
                    total += u64::from(value);
                    count += 1;
                }
            }
            means[row * columns + column] = if count == 0 {
                0
            } else {
                ((total * 2 + count) / (count * 2)) as u32
            };
            let chroma_left = left / 2;
            let chroma_right = (right / 2).min(chroma_width);
            let chroma_top = top / 2;
            let chroma_bottom = (bottom / 2).min(chroma_height);
            let mut skin_hits = 0u64;
            let mut skin_count = 0u64;
            for y in chroma_top..chroma_bottom {
                for x in chroma_left..chroma_right {
                    let index = y * chroma_width + x;
                    let blue = i32::from(cb[index]);
                    let red = i32::from(cr[index]);
                    skin_count += 1;
                    if (cb_min..=cb_max).contains(&blue) && (cr_min..=cr_max).contains(&red) {
                        skin_hits += 1;
                    }
                }
            }
            skin[row * columns + column] = if skin_count == 0 {
                0.0
            } else {
                skin_hits as f64 / skin_count as f64
            };
        }
    }
    let histogram = luma_histogram(
        luma,
        settings.histogram_bins as usize,
        settings.histogram_sample_limit as usize,
    );
    Ok(Grid {
        width: columns,
        height: rows,
        luma: means,
        skin,
        histogram,
    })
}

/// The luma histogram of a picture over a number of equal bands.
///
/// When `sample_limit` is zero, every pixel in the luma plane is sampled;
/// otherwise sampling strides evenly to keep sample count bounded near `sample_limit`.
fn luma_histogram(luma: &[u8], bins: usize, sample_limit: usize) -> Vec<u32> {
    let bins = bins.clamp(2, 256);
    let step = if sample_limit == 0 {
        1
    } else {
        (luma.len() / sample_limit).max(1)
    };
    let mut counts = vec![0u32; bins];
    let mut sampled = 0u64;
    for &value in luma.iter().step_by(step) {
        let band = (value as usize) * bins / 256;
        counts[band.min(bins - 1)] += 1;
        sampled += 1;
    }
    if sampled == 0 {
        return counts;
    }
    counts
}

/// The subject the cues found in one picture.
#[derive(Clone, Copy, Debug)]
struct Subject {
    /// The centre of the subject, as a share of the picture.
    center: (f64, f64),
    /// The size of the subject, as a share of the picture.
    size: (f64, f64),
}

/// The weight of every cell of the grid.
///
/// The motion cue, the saliency cue and the person cue are added together
/// using the runtime-configured cue weights and center composition prior.
/// The cue weights are read as shares of the largest of them, so the score
/// of a cell is always a number however large the weights are.
fn cell_weights(grid: &Grid, previous: Option<&Grid>, settings: &Settings) -> R<Vec<f64>> {
    let cues = settings.cue_weights()?;
    let mut weights = vec![0.0f64; grid.cells()];
    let columns = grid.width as f64;
    let rows = grid.height as f64;
    let prior_strength = settings.center_prior.clamp(0.0, 1.0);
    let prior_base = 1.0 - prior_strength;
    for row in 0..grid.height {
        for column in 0..grid.width {
            let index = grid.cell(column, row);
            let here = grid.luma[index] as f64;
            let motion = match previous {
                Some(previous) if previous.luma.len() == grid.luma.len() => {
                    (here - previous.luma[index] as f64).abs() / 255.0
                }
                _ => 0.0,
            };
            let mut neighbour_total = 0.0;
            let mut neighbour_count = 0.0;
            for offset in [
                (-1i32, 0i32),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            ] {
                let x = column as i32 + offset.0;
                let y = row as i32 + offset.1;
                if x < 0 || y < 0 || x >= grid.width as i32 || y >= grid.height as i32 {
                    continue;
                }
                neighbour_total += grid.luma[grid.cell(x as usize, y as usize)] as f64;
                neighbour_count += 1.0;
            }
            let neighbourhood = if neighbour_count == 0.0 {
                here
            } else {
                neighbour_total / neighbour_count
            };
            let saliency = (here - neighbourhood).abs() / 255.0;
            let person = grid.skin[index];
            let dx = (column as f64 + 0.5) / columns - 0.5;
            let dy = (row as f64 + 0.5) / rows - 0.5;
            let prior = prior_base + prior_strength * (-(dx * dx + dy * dy) * 4.0).exp();
            weights[index] =
                (motion * cues.motion + saliency * cues.saliency + person * cues.person) * prior;
        }
    }
    Ok(weights)
}

/// The subject the weights point at.
///
/// The parts of the picture that carry `subject_share` of the total weight are
/// the subject. The centre of the subject is the weighted middle of every
/// part of the picture, which moves gently, and its size is the box the
/// chosen parts fill.
fn subject_of(weights: &[f64], grid: &Grid, subject_share: f64) -> Subject {
    let total: f64 = weights.iter().sum();
    if total <= f64::EPSILON {
        return Subject {
            center: (0.5, 0.5),
            size: (0.5, 0.5),
        };
    }
    let mut weighted_x = 0.0;
    let mut weighted_y = 0.0;
    for row in 0..grid.height {
        for column in 0..grid.width {
            let index = grid.cell(column, row);
            let weight = weights[index];
            weighted_x += weight * (column as f64 + 0.5) / grid.width as f64;
            weighted_y += weight * (row as f64 + 0.5) / grid.height as f64;
        }
    }
    let mut order: Vec<usize> = (0..grid.cells()).collect();
    order.sort_by(|left, right| {
        weights[*right]
            .partial_cmp(&weights[*left])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut taken = 0.0;
    let mut min_column = grid.width;
    let mut max_column = 0usize;
    let mut min_row = grid.height;
    let mut max_row = 0usize;
    let share = subject_share.clamp(0.05, 1.0);
    for index in order {
        taken += weights[index];
        let column = index % grid.width;
        let row = index / grid.width;
        min_column = min_column.min(column);
        max_column = max_column.max(column);
        min_row = min_row.min(row);
        max_row = max_row.max(row);
        if taken >= total * share {
            break;
        }
    }
    let cell_width = 1.0 / grid.width as f64;
    let cell_height = 1.0 / grid.height as f64;
    Subject {
        center: (weighted_x / total, weighted_y / total),
        size: (
            ((max_column - min_column + 1) as f64 * cell_width).max(cell_width),
            ((max_row - min_row + 1) as f64 * cell_height).max(cell_height),
        ),
    }
}

/// The subject the tracker is following.
#[derive(Clone, Copy, Debug, Default)]
struct Tracker {
    /// The measured position of the subject.
    measured: Option<(f64, f64)>,
    /// The position the cut is following.
    followed: Option<(f64, f64)>,
}

impl Tracker {
    /// Follow the subject, and start again when the recording cuts.
    fn update(
        &mut self,
        detected: (f64, f64),
        smoothing: f64,
        speed: f64,
        cut: bool,
    ) -> (f64, f64) {
        if cut || self.measured.is_none() {
            self.measured = Some(detected);
            self.followed = Some(detected);
            return detected;
        }
        let steady = (1.0 - smoothing.clamp(0.0, 1.0) * 0.95).max(0.02);
        let measured = self.measured.unwrap_or(detected);
        let measured = (
            measured.0 + (detected.0 - measured.0) * steady,
            measured.1 + (detected.1 - measured.1) * steady,
        );
        self.measured = Some(measured);
        let followed = self.followed.unwrap_or(measured);
        let step = speed.clamp(0.0, 1.0);
        let followed = (
            followed.0 + (measured.0 - followed.0) * step,
            followed.1 + (measured.1 - followed.1) * step,
        );
        self.followed = Some(followed);
        followed
    }
}

/// The largest rectangle of a shape that fits inside a box.
///
/// The shape is the ratio of the two sides. The result never leaves the box.
fn fit_box(shape: (f64, f64), box_width: f64, box_height: f64) -> (f64, f64) {
    if shape.0 <= 0.0 || shape.1 <= 0.0 || box_width <= 0.0 || box_height <= 0.0 {
        return (0.0, 0.0);
    }
    let mut width = box_width.min(box_height * shape.0 / shape.1);
    let mut height = width / shape.0 * shape.1;
    if height > box_height {
        height = box_height;
        width = height * shape.0 / shape.1;
    }
    (width, height)
}

/// The cut that keeps a subject inside a shape.
///
/// The cut is the widest one the shape allows. It closes in on the subject
/// only as far as the subject needs, and never past `tightest_share` of the
/// widest cut the shape allows. The cut is placed so the subject sits in the
/// middle of it, and it never leaves the picture.
fn plan_crop(
    shape: (u32, u32),
    source_width: usize,
    source_height: usize,
    center: (f64, f64),
    subject: (f64, f64),
    margin: f64,
    tightest_share: f64,
) -> Crop {
    let picture_width = source_width as f64;
    let picture_height = source_height as f64;
    let (widest, tallest) = fit_box(
        (f64::from(shape.0), f64::from(shape.1)),
        picture_width,
        picture_height,
    );
    let needed_width = subject.0 * picture_width * (1.0 + 2.0 * margin);
    let needed_height = subject.1 * picture_height * (1.0 + 2.0 * margin);
    let min_share = tightest_share.clamp(0.05, 1.0);
    let share = if widest > 0.0 && tallest > 0.0 {
        (needed_width / widest)
            .max(needed_height / tallest)
            .clamp(min_share, 1.0)
    } else {
        1.0
    };
    let width = ((widest * share).round() as usize).max(2) & !1;
    let height = ((tallest * share).round() as usize).max(2) & !1;
    let width = width.min(source_width.max(2));
    let height = height.min(source_height.max(2));
    let x = even_origin(center.0, picture_width, width);
    let y = even_origin(center.1, picture_height, height);
    Crop {
        x,
        y,
        width,
        height,
    }
}

/// The place a cut of a given size starts.
///
/// The chroma plane is half a pixel wide, so a cut can only start on an even
/// pixel. The place is pulled down to the even pixel below it, which keeps
/// the cut inside the picture.
fn even_origin(center: f64, extent: f64, size: usize) -> usize {
    let start = (center * extent - size as f64 / 2.0)
        .round()
        .clamp(0.0, (extent - size as f64).max(0.0));
    (start as usize) & !1
}

/// The cut a manual override asks for at a point in the recording.
fn manual_crop(
    settings: &Settings,
    time_ms: u64,
    shape: (u32, u32),
    source_width: usize,
    source_height: usize,
) -> Option<Crop> {
    let keys = &settings.keyframes;
    if keys.is_empty() {
        return None;
    }
    let last = keys.len() - 1;
    let (first, second) = if keys.len() == 1 || time_ms <= keys[0].time_ms {
        (&keys[0], &keys[0])
    } else if time_ms >= keys[last].time_ms {
        (&keys[last], &keys[last])
    } else {
        let next = keys
            .iter()
            .position(|key| key.time_ms >= time_ms)
            .unwrap_or(last);
        (&keys[next - 1], &keys[next])
    };
    let span = second.time_ms.saturating_sub(first.time_ms);
    let raw = if span == 0 {
        0.0
    } else {
        (time_ms.saturating_sub(first.time_ms)) as f64 / span as f64
    };
    let eased = raw * raw * (3.0 - 2.0 * raw);
    let blend = |from: f64, to: f64| from + (to - from) * eased;
    let center_x = blend(first.center_x, second.center_x);
    let center_y = blend(first.center_y, second.center_y);
    let width = blend(first.width, second.width);
    let height = blend(first.height, second.height);
    let (crop_width, crop_height) = fit_box(
        (f64::from(shape.0), f64::from(shape.1)),
        width * source_width as f64,
        height * source_height as f64,
    );
    let crop_width = ((crop_width).round() as usize).max(2) & !1;
    let crop_height = ((crop_height).round() as usize).max(2) & !1;
    let crop_width = crop_width.min(source_width.max(2));
    let crop_height = crop_height.min(source_height.max(2));
    let x = even_origin(center_x, source_width as f64, crop_width);
    let y = even_origin(center_y, source_height as f64, crop_height);
    Some(Crop {
        x,
        y,
        width: crop_width,
        height: crop_height,
    })
}

/// What the reframe did over a recording.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The pictures the reframe looked at.
    pub frames: u64,
    /// The cuts in the recording the reframe found.
    pub cuts: u64,
    /// The share of the widest cut the reframe made, averaged over the
    /// pictures.
    pub average_tightness: f64,
    /// The shape the pictures were written at.
    pub shape: (u32, u32),
}

/// The engine that decides what part of each picture is kept.
///
/// The engine is fed one picture at a time and answers with the part of that
/// picture the delivery keeps. It carries the subject, the tracker and the
/// cut of the recording between the pictures.
pub struct Engine {
    settings: Settings,
    frame_rate: (u32, u32),
    grid: Option<Grid>,
    tracker: Tracker,
    frame_index: u64,
    report: Report,
}

impl Engine {
    /// An engine that writes the pictures in the shape the settings name.
    pub fn new(settings: Settings, frame_rate: (u32, u32)) -> Self {
        let shape = (settings.aspect.width, settings.aspect.height);
        Self {
            settings,
            frame_rate: if frame_rate.0 == 0 {
                (25, 1)
            } else {
                frame_rate
            },
            grid: None,
            tracker: Tracker::default(),
            frame_index: 0,
            report: Report {
                shape,
                ..Report::default()
            },
        }
    }

    /// The shape the engine writes the pictures at.
    pub fn shape(&self) -> (u32, u32) {
        self.report.shape
    }

    /// What the engine did over the pictures it has seen.
    pub fn report(&self) -> &Report {
        &self.report
    }

    /// The time the picture that was last seen sits at, in milliseconds.
    fn time_ms(&self) -> u64 {
        let (num, den) = self.frame_rate;
        let den = den.max(1);
        (self.frame_index.saturating_sub(1) * u64::from(den) * 1000) / u64::from(num.max(1))
    }

    /// The part of a picture the delivery keeps.
    pub fn decide(
        &mut self,
        luma: &[u8],
        cb: &[u8],
        cr: &[u8],
        width: usize,
        height: usize,
    ) -> R<ReframePlan> {
        self.frame_index += 1;
        self.report.frames += 1;
        if self.settings.fill == Fill::Blurred {
            // The whole picture is kept, so there is nothing to follow.
            if self.settings.blur_radius > 0 {
                return Ok(ReframePlan::FilledWithRadius {
                    radius: self.settings.blur_radius as usize,
                });
            }
            return Ok(ReframePlan::Filled);
        }
        let grid = build_grid(luma, cb, cr, width, height, &self.settings)?;
        let cut = match &self.grid {
            Some(previous) => {
                let distance =
                    scene_chapters::histogram_distance(&previous.histogram, &grid.histogram);
                let changed = scene_chapters::changed_block_percent(
                    &previous.luma,
                    &grid.luma,
                    self.settings.cut_block_level,
                );
                distance >= self.settings.cut_distance_percent
                    || changed >= self.settings.cut_change_percent
            }
            None => false,
        };
        if cut {
            self.report.cuts += 1;
        }
        let weights = cell_weights(&grid, self.grid.as_ref(), &self.settings)?;
        let subject = subject_of(&weights, &grid, self.settings.subject_share);
        let center = self.tracker.update(
            subject.center,
            self.settings.smoothing,
            self.settings.tracking_speed,
            cut,
        );
        self.grid = Some(grid);
        let shape = self.report.shape;
        let crop = match manual_crop(&self.settings, self.time_ms(), shape, width, height) {
            Some(crop) => crop,
            None => plan_crop(
                shape,
                width,
                height,
                center,
                subject.size,
                self.settings.safe_margin,
                self.settings.tightest_share,
            ),
        };
        let widest = fit_box(
            (f64::from(shape.0), f64::from(shape.1)),
            width as f64,
            height as f64,
        );
        if widest.0 > 0.0 {
            let tightness = crop.width as f64 / widest.0;
            let seen = self.report.frames as f64;
            self.report.average_tightness =
                (self.report.average_tightness * (seen - 1.0) + tightness) / seen;
        }
        Ok(ReframePlan::Crop {
            x: crop.x,
            y: crop.y,
            width: crop.width,
            height: crop.height,
        })
    }
}

/// The widest picture of a shape that fits inside a source picture.
///
/// The sides are whole even pixels, the same way the cut is measured, so the
/// cut and the written picture are the same size and the picture is never
/// scaled for nothing.
fn shape_box(shape: (u32, u32), source_width: u32, source_height: u32) -> (usize, usize) {
    let (width, height) = fit_box(
        (f64::from(shape.0), f64::from(shape.1)),
        f64::from(source_width),
        f64::from(source_height),
    );
    (
        (width.round() as usize).max(2) & !1,
        (height.round() as usize).max(2) & !1,
    )
}

/// Check whether concrete even pixel dimensions realize `aspect` within
/// even-pixel quantization (at most 2 pixels on either side and within 5% ratio).
pub fn dimensions_match_aspect(width: u32, height: u32, aspect: Aspect) -> bool {
    if width < 2 || height < 2 || aspect.width == 0 || aspect.height == 0 {
        return false;
    }
    let ratio = aspect.ratio();
    let actual = f64::from(width) / f64::from(height);
    let expected_w = f64::from(height) * ratio;
    let expected_h = f64::from(width) / ratio;
    let pixel_ok = (f64::from(width) - expected_w).abs() <= 2.0
        || (f64::from(height) - expected_h).abs() <= 2.0;
    let rel_err = (actual - ratio).abs() / ratio;
    pixel_ok && rel_err <= 0.05
}

/// The size the pictures are written at.
///
/// The shape always governs the aspect ratio of the written picture. When both
/// `output_width` and `output_height` are given, the requested shape is fitted
/// inside that bounding box so the written picture never stretches or breaks
/// the requested aspect ratio.
pub fn output_size(settings: &Settings, source: (u32, u32)) -> R<(u32, u32)> {
    let (source_width, source_height) = (source.0 & !1, source.1 & !1);
    if source_width < 16 || source_height < 16 {
        return Err("Unsupported picture size".into());
    }
    let aspect = settings.aspect;
    if aspect.width == 0 || aspect.height == 0 {
        return Err("The shape needs both sides".into());
    }
    let ratio = aspect.ratio();
    let (out_width, out_height) = match (settings.output_width, settings.output_height) {
        (0, 0) => {
            let (width, height) =
                shape_box((aspect.width, aspect.height), source_width, source_height);
            (width as u32, height as u32)
        }
        (width, 0) => {
            let w = width & !1;
            let h_raw = (f64::from(w) / ratio).round();
            if !h_raw.is_finite() || h_raw < 16.0 || h_raw > f64::from(u32::MAX) {
                return Err(format!(
                    "Requested output_width {width} cannot represent aspect {}",
                    aspect.label()
                ));
            }
            (w, (h_raw as u32) & !1)
        }
        (0, height) => {
            let h = height & !1;
            let w_raw = (f64::from(h) * ratio).round();
            if !w_raw.is_finite() || w_raw < 16.0 || w_raw > f64::from(u32::MAX) {
                return Err(format!(
                    "Requested output_height {height} cannot represent aspect {}",
                    aspect.label()
                ));
            }
            ((w_raw as u32) & !1, h)
        }
        (width, height) => {
            let (fit_w, fit_h) = shape_box((aspect.width, aspect.height), width & !1, height & !1);
            (fit_w as u32, fit_h as u32)
        }
    };
    if out_width < 16 || out_height < 16 {
        return Err(format!(
            "Resolved output size {out_width}x{out_height} for aspect {} is below the 16px minimum",
            aspect.label()
        ));
    }
    if !dimensions_match_aspect(out_width, out_height, aspect) {
        return Err(format!(
            "Resolved output size {out_width}x{out_height} cannot faithfully represent aspect {}",
            aspect.label()
        ));
    }
    Ok((out_width, out_height))
}

/// The shapes the surfaces offer.
///
/// The names are the ones the one-click choices carry, so the panel, the
/// command line and the served tool speak the same words.
pub const ASPECT_CHOICES: [&str; 8] = ["9:16", "1:1", "4:5", "16:9", "3:4", "4:3", "21:9", "2:3"];

/// The ways a picture can fill a shape.
pub const FILL_CHOICES: [&str; 2] = ["crop", "blur"];

/// Supported output container choices.
pub const CONTAINER_CHOICES: [&str; 3] = ["auto", "mp4", "mkv"];

/// The fields a reframe request carries.
///
/// A request that names another field is refused by name, so a mistake in the
/// spelling is heard instead of being ignored.
pub const FIELDS: [&str; 31] = [
    "source",
    "output",
    "aspect",
    "fill",
    "container",
    "tracking_speed",
    "smoothing",
    "safe_margin",
    "output_width",
    "output_height",
    "bitrate_kbps",
    "blur_radius",
    "tightest_share",
    "subject_share",
    "grid_columns",
    "grid_cell_min",
    "grid_cell_max",
    "skin_cb_min",
    "skin_cb_max",
    "skin_cr_min",
    "skin_cr_max",
    "histogram_bins",
    "histogram_sample_limit",
    "motion_weight",
    "saliency_weight",
    "person_weight",
    "center_prior",
    "cut_distance_percent",
    "cut_change_percent",
    "cut_block_level",
    "keyframes",
];

/// The fields a saved default may hold.
///
/// A saved default holds the choices the user made and never a file.
pub const DEFAULT_FIELDS: [&str; 29] = [
    "aspect",
    "fill",
    "container",
    "tracking_speed",
    "smoothing",
    "safe_margin",
    "output_width",
    "output_height",
    "bitrate_kbps",
    "blur_radius",
    "tightest_share",
    "subject_share",
    "grid_columns",
    "grid_cell_min",
    "grid_cell_max",
    "skin_cb_min",
    "skin_cb_max",
    "skin_cr_min",
    "skin_cr_max",
    "histogram_bins",
    "histogram_sample_limit",
    "motion_weight",
    "saliency_weight",
    "person_weight",
    "center_prior",
    "cut_distance_percent",
    "cut_change_percent",
    "cut_block_level",
    "keyframes",
];

/// Refuse a request that names a field the operation does not read.
fn reject_unknown_fields(value: &Value, allowed: &[&str]) -> R<()> {
    let map = value.as_object().ok_or("The reframe takes a JSON object")?;
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("auto_reframe: unknown field {key:?}").into());
        }
    }
    Ok(())
}

/// Read a number the operation holds.
///
/// A field that is there but is not a number is refused by name, and a
/// number outside its bound is refused rather than pulled to the edge.
fn number(value: &Value, name: &str, low: f64, high: f64) -> R<Option<f64>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let number = raw
                .as_f64()
                .ok_or_else(|| format!("The {name} must be a number"))?;
            if !number.is_finite() || !(low..=high).contains(&number) {
                return Err(format!("The {name} must sit between {low} and {high}").into());
            }
            Ok(Some(number))
        }
    }
}

/// Read a cue weight the operation holds.
///
/// A weight may be any finite number of zero or more. There is no ceiling on
/// how strongly a cue may be weighted: the weight is read as the share of the
/// cue it carries, and the shares are taken from the largest of the three, so
/// no weight can carry the scoring past the largest number a double holds.
fn cue_weight(value: &Value, name: &str) -> R<Option<f64>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let number = raw
                .as_f64()
                .ok_or_else(|| format!("The {name} must be a number"))?;
            if !number.is_finite() {
                return Err(format!("The {name} must be a finite number").into());
            }
            if number < 0.0 {
                return Err(format!("The {name} must be a non-negative number").into());
            }
            Ok(Some(number))
        }
    }
}

/// Read a whole number in `[low, u32::MAX]` with no artificial dimension cap.
fn whole_u32(value: &Value, name: &str, low: u32) -> R<Option<u32>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let number = raw
                .as_u64()
                .ok_or_else(|| format!("The {name} must be a whole number"))?;
            if number < u64::from(low) || number > u64::from(u32::MAX) {
                return Err(format!(
                    "The {name} must be a whole number of at least {low}"
                ));
            }
            Ok(Some(number as u32))
        }
    }
}

/// Read a whole number bounded by a physical/byte/percentage domain `[low, high]`.
fn whole_bounded(value: &Value, name: &str, low: u64, high: u64) -> R<Option<u64>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let number = raw
                .as_u64()
                .ok_or_else(|| format!("The {name} must be a whole number"))?;
            if !(low..=high).contains(&number) {
                return Err(format!("The {name} must sit between {low} and {high}").into());
            }
            Ok(Some(number))
        }
    }
}

/// Read a word the operation holds.
fn word<'a>(value: &'a Value, name: &str) -> R<Option<&'a str>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => raw
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("The {name} must be a word")),
    }
}

/// What one reframe request asks for.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// The file to read.
    pub source: PathBuf,
    /// The file to write.
    pub output: PathBuf,
    /// How the pictures are re-framed.
    pub settings: Settings,
}

/// Read the choices a reframe request carries.
///
/// The source and the output are needed for a conversion, and are left out
/// when the saved defaults are checked: a saved default never names a file.
pub fn parse_options(x: &Value, require_paths: bool) -> R<Options> {
    reject_unknown_fields(x, &FIELDS)?;
    let file = |name: &str| -> R<Option<PathBuf>> {
        match x.get(name) {
            Some(Value::String(raw)) if !raw.trim().is_empty() => {
                Ok(Some(PathBuf::from(raw.trim())))
            }
            Some(Value::Null) | None => Ok(None),
            Some(_) => Err(format!("The {name} must be a file path").into()),
        }
    };
    let source = file("source")?;
    let output = file("output")?;
    if require_paths {
        if source.is_none() {
            return Err("The reframe needs a source file".into());
        }
        if output.is_none() {
            return Err("The reframe needs an output file".into());
        }
    }
    let settings = Settings::from_json(x)?;
    Ok(Options {
        source: source.unwrap_or_default(),
        output: output.unwrap_or_default(),
        settings,
    })
}

/// Check the saved defaults of the operation.
///
/// A saved default holds the choices the user made and never a file. The
/// choices are held to the same bounds a request is held to, so a broken
/// default is refused before it is stored rather than at the next run.
pub fn validate_defaults(x: &Value) -> R<()> {
    reject_unknown_fields(x, &DEFAULT_FIELDS)?;
    Settings::from_json(x)?;
    Ok(())
}

/// The reframe operation.
///
/// The operation reads one file, reframes it and writes the result. The frame
/// rate, the sound and the chapters of the source are carried into the
/// result unchanged, and the result never carries a bar.
pub fn operation(x: &Value) -> R<Value> {
    let options = parse_options(x, true)?;
    reframe(&options)
}

/// Removes a temporary staging file when dropped.
struct StageGuard(PathBuf);

impl Drop for StageGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn staging_mp4_path(output: &std::path::Path) -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("reframe");
    let name = format!(".{stem}.reframe-stage-{}-{stamp}.mp4", std::process::id());
    match output.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

struct VerifiedOutput {
    width: u32,
    height: u32,
    frames: u64,
    audio_tracks: usize,
    chapters: usize,
    bytes: u64,
}

fn verify_written_output(
    output: &std::path::Path,
    container: ResolvedContainer,
    expected_size: (u32, u32),
    aspect: Aspect,
) -> R<VerifiedOutput> {
    use std::io::Read;
    let mut header = [0u8; 12];
    let mut file = std::fs::File::open(output)
        .map_err(|e| format!("Cannot read back reframed output {}: {e}", output.display()))?;
    let bytes = file
        .metadata()
        .map_err(|e| format!("Cannot stat reframed output {}: {e}", output.display()))?
        .len();
    file.read_exact(&mut header)
        .map_err(|e| format!("Reframed output {} is truncated: {e}", output.display()))?;

    let (actual_width, actual_height, actual_frames, audio_tracks, chapters) = match container {
        ResolvedContainer::Mp4 => {
            if &header[4..8] != b"ftyp" {
                return Err(format!(
                    "Output {} did not produce a valid MP4 container (missing ftyp box)",
                    output.display()
                ));
            }
            let tracks = crate::media_pipeline::mp4::read_tracks(output)?;
            let video = tracks
                .iter()
                .find(|track| track.is_video())
                .ok_or("Written MP4 output has no video track")?;
            let audio_tracks = tracks.iter().filter(|track| track.is_audio()).count();
            let chapters = crate::media_pipeline::mp4::read_chapters(output)
                .map(|markers| markers.len())
                .unwrap_or(0);
            (
                video.width,
                video.height,
                video.sizes.len() as u64,
                audio_tracks,
                chapters,
            )
        }
        ResolvedContainer::Mkv => {
            if header[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
                return Err(format!(
                    "Output {} did not produce a valid Matroska container (missing EBML header)",
                    output.display()
                ));
            }
            let demuxed = crate::media_pipeline::mkv::read_mkv_media(output)?;
            let video = demuxed
                .tracks
                .iter()
                .find(|track| track.track_type == 1)
                .ok_or("Written Matroska output has no video track")?;
            let video_frames = demuxed
                .blocks
                .iter()
                .filter(|blk| blk.track_number == video.track_number)
                .count() as u64;
            let audio_tracks = demuxed
                .tracks
                .iter()
                .filter(|track| track.track_type == 2)
                .count();
            let chapters = demuxed.chapters.len();
            (
                video.width,
                video.height,
                video_frames,
                audio_tracks,
                chapters,
            )
        }
    };

    let probed = crate::media_pipeline::probe(output)?;
    if probed.size != (actual_width, actual_height) {
        return Err(format!(
            "Reframed output probe size {}x{} disagreed with container track size {}x{}",
            probed.size.0, probed.size.1, actual_width, actual_height
        ));
    }
    if (actual_width, actual_height) != expected_size {
        return Err(format!(
            "Reframed output size {}x{} did not match planned {}x{}",
            actual_width, actual_height, expected_size.0, expected_size.1
        ));
    }
    if !dimensions_match_aspect(actual_width, actual_height, aspect) {
        return Err(format!(
            "Reframed output size {}x{} does not match requested aspect {}",
            actual_width,
            actual_height,
            aspect.label()
        ));
    }
    Ok(VerifiedOutput {
        width: actual_width,
        height: actual_height,
        frames: actual_frames,
        audio_tracks,
        chapters,
        bytes,
    })
}

/// Reframe one file and write the result.
fn reframe(options: &Options) -> R<Value> {
    let source = &options.source;
    let output = &options.output;
    let container = resolve_container(options.settings.container, output)?;
    if !source.exists() {
        return Err(format!("The source {} is not there", source.display()).into());
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            return Err(format!("The folder {} is not there", parent.display()).into());
        }
    }
    let probe = crate::media_pipeline::probe(source)?;
    let source_size = probe.size;
    if source_size.0 < 16 || source_size.1 < 16 {
        return Err("The source carries no picture".into());
    }
    let settings = options.settings.clone();
    // The cue weights are read as shares before any picture is touched, so a
    // weight that cannot be used stops the reframe before it writes a file.
    let cues = settings.cue_weights()?;
    let (out_width, out_height) = output_size(&settings, source_size)?;
    let frame_rate = if probe.fps.0 == 0 { (25, 1) } else { probe.fps };
    let engine = std::rc::Rc::new(std::cell::RefCell::new(Engine::new(
        settings.clone(),
        frame_rate,
    )));
    let shape = engine.borrow().shape();
    let driven = std::rc::Rc::clone(&engine);
    let hook: crate::media_pipeline::ReframeHook = Box::new(move |luma, cb, cr, width, height| {
        driven.borrow_mut().decide(luma, cb, cr, width, height)
    });
    let mut progress = |_fraction: f32| Ok(());

    let stage_guard = match container {
        ResolvedContainer::Mp4 => None,
        ResolvedContainer::Mkv => Some(StageGuard(staging_mp4_path(output))),
    };
    let encode_target = stage_guard
        .as_ref()
        .map(|g| g.0.as_path())
        .unwrap_or_else(|| output.as_path());

    let mut request = crate::media_pipeline::EncodeRequest {
        source,
        output: encode_target,
        height: out_height,
        bitrate_kbps: settings.bitrate_kbps,
        tags: crate::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup: crate::media_pipeline::cleanup::Cleanup::default(),
        deinterlace: None,
        resampler: crate::media_pipeline::scale::Resampler::Bicubic,
        frame_rate: None,
        target: Some((out_width, out_height)),
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        reframe: Some(hook),
        progress: &mut progress,
    };
    crate::media_pipeline::transcode(&mut request)?;

    if container == ResolvedContainer::Mkv {
        let staged = stage_guard.as_ref().expect("MKV staging guard").0.as_path();
        crate::media_pipeline::mkv::remux_mp4_to_mkv(
            staged,
            output,
            "",
            &crate::media_pipeline::profile::Colour::default(),
            |_| Ok(()),
        )?;
    }
    drop(stage_guard);

    let report = engine.borrow().report().clone();
    let verified =
        verify_written_output(output, container, (out_width, out_height), settings.aspect)?;
    let frames = if verified.frames > 0 {
        verified.frames
    } else {
        report.frames
    };
    let summary = format!(
        "Reframed to {} ({})  ·  {}x{}  ·  {} pictures",
        settings.aspect.name(),
        container.label().to_uppercase(),
        verified.width,
        verified.height,
        frames
    );
    Ok(json!({
        "operation": "auto_reframe",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "container": container.label(),
        "output_bytes": verified.bytes,
        "shape": settings.aspect.name(),
        "aspect": format!("{}:{}", shape.0, shape.1),
        "actual_aspect_ratio": f64::from(verified.width) / f64::from(verified.height),
        "fill": settings.fill.label(),
        "width": verified.width,
        "height": verified.height,
        "source_width": source_size.0,
        "source_height": source_size.1,
        "frames": frames,
        "cuts": report.cuts,
        "average_tightness": report.average_tightness,
        "audio_tracks": verified.audio_tracks,
        "chapters": verified.chapters,
        "frame_rate": format!("{}:{}", frame_rate.0, frame_rate.1),
        "settings": settings.to_json(),
        "cue_weights": cues.to_json(),
        "summary": summary,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(width: usize, height: usize, value: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            vec![value; width * height],
            vec![128; width * height / 4],
            vec![128; width * height / 4],
        )
    }

    #[test]
    fn aspect_parses_a_ratio_and_a_preset_name() {
        assert_eq!(
            Aspect::parse("9:16").unwrap(),
            Aspect {
                width: 9,
                height: 16
            }
        );
        assert_eq!(
            Aspect::parse("9x16").unwrap(),
            Aspect {
                width: 9,
                height: 16
            }
        );
        assert_eq!(
            Aspect::parse("Vertical").unwrap(),
            Aspect {
                width: 9,
                height: 16
            }
        );
        assert_eq!(
            Aspect::parse("Square").unwrap(),
            Aspect {
                width: 1,
                height: 1
            }
        );
        assert!(Aspect::parse("").is_err());
        assert!(Aspect::parse("wide").is_err());
        assert!(Aspect::parse("0:16").is_err());
        assert!(Aspect::parse("9:16:3").is_err());
    }

    #[test]
    fn fill_parses_its_names() {
        assert_eq!(Fill::parse("crop").unwrap(), Fill::Crop);
        assert_eq!(Fill::parse("blur").unwrap(), Fill::Blurred);
        assert!(Fill::parse("stretch").is_err());
    }

    #[test]
    fn a_picture_of_one_shape_is_cut_to_another() {
        let crop = plan_crop(
            (9, 16),
            1920,
            1080,
            (0.5, 0.5),
            (1.0, 1.0),
            0.08,
            DEFAULT_TIGHTEST_SHARE,
        );
        assert_eq!(crop.width, 608);
        assert_eq!(crop.height, 1080);
        assert_eq!(crop.x, 656);
        assert_eq!(crop.y, 0);
    }

    #[test]
    fn a_wider_shape_cuts_the_top_and_the_bottom() {
        let crop = plan_crop(
            (16, 9),
            1024,
            768,
            (0.5, 0.5),
            (1.0, 1.0),
            0.08,
            DEFAULT_TIGHTEST_SHARE,
        );
        assert_eq!(crop.width, 1024);
        assert_eq!(crop.height, 576);
        assert_eq!(crop.x, 0);
        assert_eq!(crop.y, 96);
    }

    #[test]
    fn the_cut_holds_the_subject_with_its_margin() {
        // A small subject is held with the margin around it, so the cut is
        // narrower than the widest one the shape allows and the subject
        // still sits inside it.
        let crop = plan_crop(
            (9, 16),
            1920,
            1080,
            (0.5, 0.5),
            (0.2, 0.4),
            0.08,
            DEFAULT_TIGHTEST_SHARE,
        );
        let subject = 0.2 * 1920.0 * (1.0 + 2.0 * 0.08);
        // The sides are whole even pixels, so the cut can sit a pixel under
        // the width the margin asks for.
        assert!(
            crop.width as f64 + 2.0 >= subject,
            "the subject must sit inside: {} < {}",
            crop.width,
            subject
        );
        assert!(crop.width < 608, "the cut closes in on the subject");
        // The cut keeps the shape, so the written picture is never squashed.
        let ratio = crop.width as f64 / crop.height as f64;
        assert!((ratio - 9.0 / 16.0).abs() < 0.01);
    }

    #[test]
    fn the_cut_never_leaves_the_picture() {
        let crop = plan_crop(
            (9, 16),
            1920,
            1080,
            (0.0, 0.0),
            (0.2, 0.4),
            0.08,
            DEFAULT_TIGHTEST_SHARE,
        );
        assert_eq!(crop.x, 0);
        assert_eq!(crop.y, 0);
        let crop = plan_crop(
            (9, 16),
            1920,
            1080,
            (1.0, 1.0),
            (0.2, 0.4),
            0.08,
            DEFAULT_TIGHTEST_SHARE,
        );
        assert_eq!(crop.x + crop.width, 1920);
        assert_eq!(crop.y + crop.height, 1080);
    }

    #[test]
    fn a_cut_always_starts_on_an_even_pixel() {
        // A small picture whose centred cut would land on an odd pixel.
        let crop = plan_crop(
            (9, 16),
            64,
            32,
            (0.5, 0.5),
            (1.0, 1.0),
            0.08,
            DEFAULT_TIGHTEST_SHARE,
        );
        assert_eq!(crop.x % 2, 0, "the cut starts on an even pixel");
        assert_eq!(crop.y % 2, 0, "the cut starts on an even pixel");
        assert!(
            crop.x + crop.width <= 64,
            "the cut stays inside the picture"
        );
        assert!(
            crop.y + crop.height <= 32,
            "the cut stays inside the picture"
        );
    }

    #[test]
    fn the_cut_closes_in_on_the_subject_but_never_too_far() {
        let wide = plan_crop(
            (9, 16),
            1920,
            1080,
            (0.5, 0.5),
            (1.0, 1.0),
            0.0,
            DEFAULT_TIGHTEST_SHARE,
        );
        assert_eq!(wide.width, 608);
        let narrow = plan_crop(
            (9, 16),
            1920,
            1080,
            (0.5, 0.5),
            (0.05, 0.05),
            0.0,
            DEFAULT_TIGHTEST_SHARE,
        );
        assert!(narrow.width < wide.width);
        assert!(narrow.width as f64 >= 608.0 * DEFAULT_TIGHTEST_SHARE - 1.0);
        // Tightest share is runtime-configurable: a tighter bound closes in further.
        let tighter = plan_crop((9, 16), 1920, 1080, (0.5, 0.5), (0.05, 0.05), 0.0, 0.25);
        assert!(tighter.width < narrow.width);
    }

    #[test]
    fn fit_box_never_leaves_the_box() {
        let (w, h) = fit_box((9.0, 16.0), 1920.0, 1080.0);
        assert!(w <= 1920.0 && h <= 1080.0);
        assert!((w / h - 9.0 / 16.0).abs() < 1e-9);
        let (w, h) = fit_box((16.0, 9.0), 1024.0, 768.0);
        assert!(w <= 1024.0 && h <= 768.0);
        assert!((w / h - 16.0 / 9.0).abs() < 1e-9);
    }

    #[test]
    fn the_engine_follows_a_moving_subject() {
        let settings = Settings {
            tracking_speed: 1.0,
            smoothing: 0.0,
            ..Settings::default()
        };
        let mut engine = Engine::new(settings, (25, 1));
        // A bright block that stands out on the left, then on the right.
        let (mut y, u, v) = grey(320, 240, 20);
        for row in 0..120 {
            for column in 0..60 {
                y[row * 320 + column] = 230;
            }
        }
        let first = engine.decide(&y, &u, &v, 320, 240).unwrap();
        let ReframePlan::Crop { x, .. } = first else {
            panic!("the engine must cut the picture");
        };
        assert!(x < 160, "the subject on the left must sit on the left: {x}");
        for row in 0..120 {
            for column in 260..320 {
                y[row * 320 + column] = 230;
            }
        }
        let second = engine.decide(&y, &u, &v, 320, 240).unwrap();
        let ReframePlan::Crop { x, .. } = second else {
            panic!("the engine must cut the picture");
        };
        assert!(
            x > 160,
            "the subject on the right must sit on the right: {x}"
        );
    }

    #[test]
    fn a_cut_in_the_recording_starts_the_subject_again() {
        let settings = Settings {
            tracking_speed: 0.1,
            smoothing: 0.9,
            ..Settings::default()
        };
        let mut engine = Engine::new(settings, (25, 1));
        let (mut y, u, v) = grey(320, 240, 20);
        for row in 0..240 {
            for column in 0..320 {
                y[row * 320 + column] = 230;
            }
        }
        engine.decide(&y, &u, &v, 320, 240).unwrap();
        let dark = grey(320, 240, 16);
        let after = engine.decide(&dark.0, &dark.1, &dark.2, 320, 240).unwrap();
        assert!(matches!(after, ReframePlan::Crop { .. }));
        assert_eq!(engine.report().cuts, 1);
    }

    #[test]
    fn the_blurred_fill_keeps_the_whole_picture() {
        let settings = Settings {
            fill: Fill::Blurred,
            ..Settings::default()
        };
        let mut engine = Engine::new(settings, (25, 1));
        let (y, u, v) = grey(320, 240, 90);
        assert_eq!(
            engine.decide(&y, &u, &v, 320, 240).unwrap(),
            ReframePlan::Filled
        );
    }

    #[test]
    fn a_manual_override_replaces_the_automation() {
        let mut settings = Settings::default();
        settings.keyframes.push(Keyframe {
            time_ms: 0,
            center_x: 0.25,
            center_y: 0.5,
            width: 0.5,
            height: 0.5,
        });
        settings.keyframes.push(Keyframe {
            time_ms: 1000,
            center_x: 0.75,
            center_y: 0.5,
            width: 0.5,
            height: 0.5,
        });
        let mut engine = Engine::new(settings, (25, 1));
        let (y, u, v) = grey(320, 240, 90);
        let first = engine.decide(&y, &u, &v, 320, 240).unwrap();
        let ReframePlan::Crop { x, width, .. } = first else {
            panic!("the engine must cut the picture");
        };
        assert_eq!(width, 68);
        assert!(x < 120, "the first keyframe sits on the left: {x}");
    }

    #[test]
    fn the_output_size_follows_the_shape() {
        let settings = Settings {
            aspect: Aspect {
                width: 9,
                height: 16,
            },
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (1920, 1080)).unwrap(), (608, 1080));
        let settings = Settings {
            aspect: Aspect {
                width: 1,
                height: 1,
            },
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (1920, 1080)).unwrap(), (1080, 1080));
        let settings = Settings {
            aspect: Aspect {
                width: 16,
                height: 9,
            },
            output_width: 1920,
            output_height: 1080,
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (1920, 1080)).unwrap(), (1920, 1080));
        // Mismatched bounding box (9:16 inside 240x240) preserves the requested 9:16 shape.
        let settings = Settings {
            aspect: Aspect {
                width: 9,
                height: 16,
            },
            output_width: 240,
            output_height: 240,
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (320, 240)).unwrap(), (134, 240));
        // Dimensions above 8K have no artificial hard cap.
        let settings = Settings {
            aspect: Aspect {
                width: 16,
                height: 9,
            },
            output_width: 15360,
            output_height: 8640,
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (1920, 1080)).unwrap(), (15360, 8640));
    }

    #[test]
    fn the_settings_round_trip_through_their_plain_form() {
        let mut settings = Settings::default();
        settings.aspect = Aspect {
            width: 4,
            height: 5,
        };
        settings.fill = Fill::Blurred;
        settings.tracking_speed = 0.8;
        settings.smoothing = 0.2;
        settings.safe_margin = 0.1;
        settings.keyframes.push(Keyframe {
            time_ms: 500,
            center_x: 0.4,
            center_y: 0.6,
            width: 0.5,
            height: 0.7,
        });
        let plain = settings.to_json();
        let read = Settings::from_json(&plain).unwrap();
        assert_eq!(read, settings);
    }

    #[test]
    fn a_request_names_a_source_an_output_and_the_choices() {
        let request = json!({
            "source": "/tmp/in.mkv",
            "output": "/tmp/out.mp4",
            "aspect": "4:5",
            "fill": "blur",
            "tracking_speed": 0.7,
            "smoothing": 0.2,
            "safe_margin": 0.1,
            "output_width": 1080,
            "output_height": 1350,
        });
        let options = parse_options(&request, true).unwrap();
        assert_eq!(options.source, PathBuf::from("/tmp/in.mkv"));
        assert_eq!(options.output, PathBuf::from("/tmp/out.mp4"));
        assert_eq!(
            options.settings.aspect,
            Aspect {
                width: 4,
                height: 5
            }
        );
        assert_eq!(options.settings.fill, Fill::Blurred);
        assert_eq!(options.settings.tracking_speed, 0.7);
        assert_eq!(options.settings.output_width, 1080);
        assert_eq!(options.settings.output_height, 1350);
    }

    #[test]
    fn a_request_without_a_file_is_refused() {
        assert!(parse_options(&json!({ "output": "/tmp/out.mp4" }), true).is_err());
        assert!(parse_options(&json!({ "source": "/tmp/in.mkv" }), true).is_err());
        assert!(parse_options(&json!({ "source": 7 }), true).is_err());
        // The saved defaults name no file, so they are read without one.
        let defaults = parse_options(&json!({ "aspect": "1:1" }), false).unwrap();
        assert_eq!(
            defaults.settings.aspect,
            Aspect {
                width: 1,
                height: 1
            }
        );
    }

    #[test]
    fn the_saved_defaults_are_held_to_their_bounds() {
        assert!(validate_defaults(&json!({})).is_ok());
        assert!(validate_defaults(&json!({ "aspect": "9:16" })).is_ok());
        assert!(validate_defaults(&json!({ "aspect": "wide" })).is_err());
        assert!(validate_defaults(&json!({ "fill": "stretch" })).is_err());
        assert!(validate_defaults(&json!({ "container": "mkv" })).is_ok());
        assert!(validate_defaults(&json!({ "container": "avi" })).is_err());
        assert!(validate_defaults(&json!({ "tracking_speed": 1.4 })).is_err());
        assert!(validate_defaults(&json!({ "smoothing": -0.1 })).is_err());
        assert!(validate_defaults(&json!({ "safe_margin": 0.6 })).is_err());
        // No hard 8K dimension cap: 9000 and 15360 are valid whole dimensions.
        assert!(
            validate_defaults(&json!({ "output_width": 9000, "output_height": 16000 })).is_ok()
        );
        // Sub-minimum positive dimensions are refused.
        assert!(validate_defaults(&json!({ "output_width": 8 })).is_err());
        // Detector parameters are configurable and validated.
        assert!(validate_defaults(&json!({
            "tightest_share": 0.35,
            "subject_share": 0.40,
            "grid_columns": 48,
            "grid_cell_min": 4,
            "grid_cell_max": 0,
            "skin_cb_min": 70,
            "skin_cb_max": 130,
            "skin_cr_min": 130,
            "skin_cr_max": 180,
            "histogram_bins": 64,
            "histogram_sample_limit": 0,
            "motion_weight": 2.5,
            "saliency_weight": 1.2,
            "person_weight": 0.5,
            "center_prior": 0.15,
            "cut_distance_percent": 40,
            "cut_change_percent": 25,
            "cut_block_level": 18,
            "blur_radius": 24,
            "bitrate_kbps": 12000,
        }))
        .is_ok());
        assert!(validate_defaults(&json!({ "skin_cb_min": 150, "skin_cb_max": 100 })).is_err());
        assert!(validate_defaults(&json!({ "grid_cell_min": 32, "grid_cell_max": 16 })).is_err());
        assert!(validate_defaults(&json!({ "motion_weight": -1.0 })).is_err());
        assert!(validate_defaults(&json!({
            "keyframes": [{ "time_ms": 0, "center_x": 0.5, "center_y": 0.5, "width": 0.5, "height": 0.5 }],
        }))
        .is_ok());
        assert!(validate_defaults(&json!({
            "keyframes": [{ "time_ms": 0, "center_x": 0.5, "center_y": 0.5, "width": 0.5 }],
        }))
        .is_err());
    }

    #[test]
    fn a_request_that_names_another_field_is_refused_by_name() {
        let request = json!({
            "source": "/tmp/in.mp4",
            "output": "/tmp/out.mp4",
            "smoothingg": 0.5,
        });
        let error = parse_options(&request, true).expect_err("an unknown field is refused");
        assert!(error.contains("unknown field"), "{error}");
        assert!(error.contains("smoothingg"), "{error}");
    }

    #[test]
    fn a_field_of_the_wrong_kind_is_refused() {
        let request = json!({
            "source": "/tmp/in.mp4",
            "output": "/tmp/out.mp4",
            "smoothing": "quick",
        });
        let error = parse_options(&request, true).expect_err("a wrong kind is refused");
        assert!(error.contains("smoothing"), "{error}");
        let request = json!({
            "source": "/tmp/in.mp4",
            "output": "/tmp/out.mp4",
            "safe_margin": 0.9,
        });
        let error = parse_options(&request, true).expect_err("a number out of bounds is refused");
        assert!(error.contains("safe_margin"), "{error}");
        let request = json!({
            "source": "/tmp/in.mp4",
            "output": "/tmp/out.mp4",
            "output_width": 10,
        });
        let error = parse_options(&request, true).expect_err("a width below 16 is refused");
        assert!(error.contains("output_width"), "{error}");
    }

    #[test]
    fn detector_cue_weights_and_skin_thresholds_steer_the_subject() {
        // Left side has skin-tone chroma; right side has high luma contrast.
        let width = 320usize;
        let height = 240usize;
        let (mut y, mut cb, mut cr) = grey(width, height, 60);
        for row in 60..180 {
            for col in 240..300 {
                y[row * width + col] = 240;
            }
        }
        for row in 30..90 {
            for col in 10..40 {
                let idx = row * (width / 2) + col;
                cb[idx] = 100;
                cr[idx] = 150;
            }
        }
        let skin_focused = Settings {
            tracking_speed: 1.0,
            smoothing: 0.0,
            saliency_weight: 0.0,
            motion_weight: 0.0,
            person_weight: 4.0,
            center_prior: 0.0,
            ..Settings::default()
        };
        let mut engine_skin = Engine::new(skin_focused, (25, 1));
        let ReframePlan::Crop { x: skin_x, .. } =
            engine_skin.decide(&y, &cb, &cr, width, height).unwrap()
        else {
            panic!("expected crop");
        };
        let saliency_focused = Settings {
            tracking_speed: 1.0,
            smoothing: 0.0,
            saliency_weight: 4.0,
            motion_weight: 0.0,
            person_weight: 0.0,
            center_prior: 0.0,
            ..Settings::default()
        };
        let mut engine_saliency = Engine::new(saliency_focused, (25, 1));
        let ReframePlan::Crop { x: sal_x, .. } =
            engine_saliency.decide(&y, &cb, &cr, width, height).unwrap()
        else {
            panic!("expected crop");
        };
        assert!(
            skin_x + 40 < sal_x,
            "tuning cue weights must move the chosen crop: skin_x={skin_x}, sal_x={sal_x}"
        );
    }

    #[test]
    fn container_resolution_accepts_mp4_mkv_and_refuses_mismatches() {
        assert_eq!(
            resolve_container(OutputContainer::Auto, std::path::Path::new("out.mp4")).unwrap(),
            ResolvedContainer::Mp4
        );
        assert_eq!(
            resolve_container(OutputContainer::Auto, std::path::Path::new("out.mkv")).unwrap(),
            ResolvedContainer::Mkv
        );
        assert!(resolve_container(OutputContainer::Mp4, std::path::Path::new("out.mkv")).is_err());
        assert!(resolve_container(OutputContainer::Mkv, std::path::Path::new("out.mp4")).is_err());
        assert!(resolve_container(OutputContainer::Auto, std::path::Path::new("out.avi")).is_err());
    }

    #[test]
    fn a_saved_default_that_names_another_field_is_refused() {
        let error =
            validate_defaults(&json!({ "bogus": 1 })).expect_err("an unknown field is refused");
        assert!(error.contains("unknown field"), "{error}");
        let error = validate_defaults(&json!({ "smoothing": "quick" }))
            .expect_err("a wrong kind is refused");
        assert!(error.contains("smoothing"), "{error}");
    }

    /// A picture with a bright block and a skin-toned patch, so the saliency
    /// cue and the person cue both carry weight.
    fn bright_picture() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let width = 320usize;
        let height = 240usize;
        let (mut y, mut cb, mut cr) = grey(width, height, 60);
        for row in 60..180 {
            for column in 240..300 {
                y[row * width + column] = 240;
            }
        }
        // The skin patch, on the chroma planes.
        for row in 20..100 {
            for column in 10..50 {
                let index = row * (width / 2) + column;
                cb[index] = 98;
                cr[index] = 154;
            }
        }
        (y, cb, cr)
    }

    #[test]
    fn the_cue_weights_are_read_as_shares_that_cannot_overflow() {
        let cues = CueWeights::new(1e308, 0.7, 1.8).unwrap();
        assert!(cues.motion.is_finite());
        assert!(cues.saliency.is_finite());
        assert!(cues.person.is_finite());
        assert_eq!(cues.peak, 1e308);
        assert_eq!(cues.motion, 1.0);
        // The share each cue carries is the relation the user wrote.
        assert!((cues.saliency / cues.person - 0.7 / 1.8).abs() < 1e-12);
        // Every cue switched off leaves every share at zero.
        let off = CueWeights::new(0.0, 0.0, 0.0).unwrap();
        assert_eq!((off.motion, off.saliency, off.person), (0.0, 0.0, 0.0));
        // A weight that cannot be used is refused by name.
        assert!(CueWeights::new(f64::NAN, 1.0, 1.0).is_err());
        assert!(CueWeights::new(f64::INFINITY, 1.0, 1.0).is_err());
        assert!(CueWeights::new(-1.0, 1.0, 1.0).is_err());
    }

    #[test]
    fn an_ordinary_weight_set_leaves_the_subject_and_the_cut_where_they_were() {
        // The weights are read as shares of the largest of them, and the
        // shares keep the relation between the cues. The subject and the cut
        // are therefore the same as they were when the weights were added at
        // the size the user wrote them.
        let width = 320usize;
        let height = 240usize;
        let (y, cb, cr) = bright_picture();
        let settings = Settings {
            motion_weight: 1.0,
            saliency_weight: 0.7,
            person_weight: 1.8,
            ..Settings::default()
        };
        let grid = build_grid(&y, &cb, &cr, width, height, &settings).unwrap();
        let shares = cell_weights(&grid, None, &settings).unwrap();
        let peak = settings.cue_weights().unwrap().peak;
        let written: Vec<f64> = shares.iter().map(|weight| weight * peak).collect();
        let after = subject_of(&shares, &grid, settings.subject_share);
        let before = subject_of(&written, &grid, settings.subject_share);
        assert!(
            (after.center.0 - before.center.0).abs() < 1e-12
                && (after.center.1 - before.center.1).abs() < 1e-12,
            "the subject must not move: {:?} against {:?}",
            after.center,
            before.center
        );
        let shape = (9u32, 16u32);
        let after_crop = plan_crop(
            shape,
            width,
            height,
            after.center,
            after.size,
            settings.safe_margin,
            settings.tightest_share,
        );
        let before_crop = plan_crop(
            shape,
            width,
            height,
            before.center,
            before.size,
            settings.safe_margin,
            settings.tightest_share,
        );
        assert_eq!(after_crop, before_crop, "the cut must not move");
    }

    #[test]
    fn a_huge_weight_cannot_overflow_the_scoring() {
        let width = 320usize;
        let height = 240usize;
        let (y, cb, cr) = bright_picture();
        let settings = Settings {
            motion_weight: 1e308,
            saliency_weight: 1e308,
            person_weight: 1e308,
            ..Settings::default()
        };
        let grid = build_grid(&y, &cb, &cr, width, height, &settings).unwrap();
        let shares = cell_weights(&grid, None, &settings).unwrap();
        assert!(shares.iter().all(|weight| weight.is_finite()));
        let total: f64 = shares.iter().sum();
        assert!(
            total.is_finite() && total > 0.0,
            "the score must be a number"
        );
        // The weights written at their own size would have carried the sum
        // past the largest number a double holds.
        let written: Vec<f64> = shares.iter().map(|weight| weight * 1e308).collect();
        assert!(
            written.iter().sum::<f64>().is_infinite(),
            "the weights at their written size must have overflowed"
        );
        let subject = subject_of(&shares, &grid, settings.subject_share);
        assert!(subject.center.0.is_finite() && subject.center.1.is_finite());
        // The engine still answers with a cut.
        let mut engine = Engine::new(settings.clone(), (25, 1));
        let ReframePlan::Crop { width: cut, .. } =
            engine.decide(&y, &cb, &cr, width, height).unwrap()
        else {
            panic!("the engine must cut the picture");
        };
        assert!(cut > 0, "the cut must have a width");
    }

    #[test]
    fn an_unusable_cue_weight_is_refused_by_name() {
        let error = validate_defaults(&json!({ "motion_weight": -1.0 }))
            .expect_err("a negative weight is refused");
        assert!(error.contains("motion_weight"), "{error}");
        let error = validate_defaults(&json!({ "saliency_weight": "heavy" }))
            .expect_err("a weight that is not a number is refused");
        assert!(error.contains("saliency_weight"), "{error}");
        // A weight of any size is accepted, and it is kept as it was written.
        assert!(validate_defaults(&json!({ "person_weight": 1e308 })).is_ok());
        let settings = Settings::from_json(&json!({ "person_weight": 1e308 })).unwrap();
        assert_eq!(settings.person_weight, 1e308);
    }

    #[test]
    fn the_engine_refuses_a_weight_it_cannot_use() {
        let settings = Settings {
            motion_weight: f64::NAN,
            ..Settings::default()
        };
        let mut engine = Engine::new(settings, (25, 1));
        let (y, cb, cr) = grey(320, 240, 90);
        let error = engine
            .decide(&y, &cb, &cr, 320, 240)
            .expect_err("a weight that is not a number stops the reframe");
        assert!(error.contains("motion_weight"), "{error}");
    }
}
