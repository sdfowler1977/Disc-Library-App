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

use crate::disc::{Io, R};
use crate::media_pipeline::cleanup::{compensate, measure_motion, MOTION_BLOCK, MOTION_RANGE};
use crate::overrides;
use crate::vhs_tbc;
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
        Ok(match text.trim().to_ascii_lowercase().as_str() {
            "unknown" | "" => Self::Unknown,
            "progressive" | "psf" => Self::Progressive,
            "top" | "tff" | "top-first" => Self::TopFieldFirst,
            "bottom" | "bff" | "bottom-first" => Self::BottomFieldFirst,
            other => {
                return Err(format!(
                    "Use unknown, progressive, top or bottom for the field order, got {other}"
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
        plane
            .iter()
            .map(|&v| (v as f64 - mean).abs())
            .sum::<f64>()
            / plane.len() as f64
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
        Ok(match text.to_ascii_lowercase().as_str() {
            "auto" | "" => Self::Auto,
            "off" | "none" => Self::Off,
            other => match other.parse::<usize>() {
                Ok(n) if n <= 64 => Self::Lines(n),
                Ok(n) => return Err(format!("Head switch band of {n} rows is above the 64 row ceiling")),
                Err(_) => {
                    return Err(format!(
                        "Use auto, off or a row count for the head switch band, got {text}"
                    ))
                }
            },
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
    /// Time-base correction applied after the picture stages.
    pub tbc: vhs_tbc::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            picture: PictureSettings::default(),
            sound: SoundSettings::default(),
            workers: 0,
            tbc: vhs_tbc::Settings::default(),
        }
    }
}

/// Bounds every proposed value is clamped to before the engine uses it.
pub const PICTURE_BOUNDS: [(&str, f64, f64); 6] = [
    ("motion_threshold", 1.0, 40.0),
    ("luma_denoise", 0.0, 1.0),
    ("chroma_denoise", 0.0, 1.0),
    ("temporal_denoise", 0.0, 1.0),
    ("tracking", 0.0, 1.0),
    ("jitter_limit", 1.0, 32.0),
];
pub const SOUND_BOUNDS: [(&str, f64, f64); 4] = [
    ("hum_frequency", 0.0, 400.0),
    ("hum_harmonics", 0.0, 4.0),
    ("hiss", 0.0, 1.0),
    ("click_threshold", 1.5, 12.0),
];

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
        bounded!("motion_threshold", v, 1.0, 40.0, &mut settings.picture.motion_threshold);
    }
    if let Some(v) = tuning.luma_denoise {
        bounded!("luma_denoise", v, 0.0, 1.0, &mut settings.picture.luma_denoise);
    }
    if let Some(v) = tuning.chroma_denoise {
        bounded!("chroma_denoise", v, 0.0, 1.0, &mut settings.picture.chroma_denoise);
    }
    if let Some(v) = tuning.temporal_denoise {
        bounded!("temporal_denoise", v, 0.0, 1.0, &mut settings.picture.temporal_denoise);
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
        bounded!("hum_frequency", v, 0.0, 400.0, &mut settings.sound.hum_frequency);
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
        bounded!("click_threshold", v, 1.5, 12.0, &mut settings.sound.click_threshold);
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
    /// Time-base correction outcome of this pass.
    pub tbc: vhs_tbc::Report,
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

/// How many worker bands a pass may use. Zero asks the machine. Neither the
/// requested count nor the core count carries an artificial ceiling; parallel
/// loops bound active bands to the actual row/channel count of the work item.
fn worker_bands(requested: usize, rows: usize) -> usize {
    if requested != 0 {
        return requested.max(1);
    }
    let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    cores.max(1).min(rows.max(1))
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
            let i = y * w + x;
            energy[y] += (2.0 * first.luma[i] as f64
                - first.luma[i - 1] as f64
                - first.luma[i + 1] as f64)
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
        _ => first.field_order,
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
    let gu = (src[up + left] as i32 - src[up + right] as i32).abs().min(7);
    let gd = (src[down + left] as i32 - src[down + right] as i32).abs().min(7);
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
            let k = y / 2;
            let top = field_line(order, 0, k) * width;
            let bottom = field_line(order, 1, k) * width;
            // The first-field line one output line below, which brackets the
            // line of the second field from beneath.
            let next = field_line(order, 0, (k + 1).min(lines - 1)) * width;
            let row = (y - base) * width;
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
                            (((3 * spatial + src[bottom + x] as i32 + 2) / 4).clamp(0, 255))
                                as f64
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
    clip.field_order = FieldOrder::Progressive;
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
fn head_switch_rows(
    luma: &[u8],
    width: usize,
    height: usize,
    setting: &HeadSwitch,
) -> Vec<bool> {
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
            let v_energy: Vec<f64> = (0..height)
                .map(|y| {
                    let other = if y + 1 < height { y + 1 } else { y.saturating_sub(1) };
                    if other == y {
                        return 0.0;
                    }
                    let mut total = 0f64;
                    for x in 0..width {
                        total += (luma[y * width + x] as f64 - luma[other * width + x] as f64).abs();
                    }
                    total / width.max(1) as f64
                })
                .collect();
            let mut quiet = energy[height / 4..3 * height / 4].to_vec();
            let floor = median(&mut quiet);
            let mut v_quiet = v_energy[height / 4..3 * height / 4].to_vec();
            let v_floor = median(&mut v_quiet);
            let v_threshold = (v_floor * 1.25).max(8.0);
            if floor > 0.0 {
                let limit = (height / 8).max(4).min(height / 2);
                for y in 0..limit {
                    damaged[y] = energy[y] > floor * 2.5 && v_energy[y] > v_threshold;
                }
                for y in (height - limit)..height {
                    damaged[y] = energy[y] > floor * 2.5 && v_energy[y] > v_threshold;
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
fn replace_head_switch(
    luma: &[u8],
    width: usize,
    height: usize,
    damaged: &[bool],
    out: &mut [u8],
) {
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
/// mean of the picture. A line is matched against the line above it, the
/// differences are integrated and the result is recentred and smoothed.
fn measure_horizontal(luma: &[u8], width: usize, height: usize, limit: usize) -> Vec<f32> {
    let limit = limit.clamp(1, 32);
    let span = 2 * limit + 1;
    let mut steps = vec![0f32; height];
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
    for y in 1..height - 1 {
        let mut line_mad = 0u64;
        let mut ref_mad = 0u64;
        for x in 0..width {
            line_mad += centred[y * width + x].unsigned_abs() as u64;
            ref_mad += centred[(y - 1) * width + x].unsigned_abs() as u64;
        }
        let scale = 0.5 * (line_mad as f32 + ref_mad as f32) / width as f32;
        if scale < 1.0 {
            continue;
        }
        let mut cost = vec![f32::INFINITY; span];
        for (index, shift) in (-(limit as i64)..=(limit as i64)).enumerate() {
            let mut total = 0u64;
            for x in 0..width {
                let source = (x as i64 + shift).clamp(0, width as i64 - 1) as usize;
                total += (centred[y * width + x] - centred[(y - 1) * width + source]).unsigned_abs() as u64;
            }
            cost[index] = total as f32 / width as f32;
        }
        let best = cost
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(limit);
        let best_cost = cost[best];
        // Ignore scene/object transition rows where even the best shift leaves
        // high residual error relative to row signal energy.
        if best_cost > 0.45 * scale {
            continue;
        }
        let zero_cost = cost[limit];
        let best = if zero_cost <= best_cost + 0.02 * scale && best != limit {
            limit
        } else {
            best
        };
        // Parabolic refinement of the integer match.
        let (left, middle, right) = (
            cost[best.saturating_sub(1)],
            cost[best],
            cost[(best + 1).min(span - 1)],
        );
        let denominator = left - 2.0f32 * middle + right;
        let delta = if best == limit && (left - right).abs() <= 0.05 * scale {
            0.0
        } else if denominator.abs() > 1e-6 {
            (0.5f32 * (left - right) / denominator).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let step = (best as i64 - limit as i64) as f32 + delta;
        steps[y] = if best == limit && step.abs() < 0.15 { 0.0 } else { step };
    }
    let mut shifts = vec![0f32; height];
    let mut running = 0f32;
    for y in 1..height - 1 {
        running -= steps[y];
        shifts[y] = running;
    }
    let mean = shifts.iter().sum::<f32>() / height as f32;
    for v in shifts.iter_mut() {
        *v -= mean;
    }
    // A five line moving average keeps a single noisy line from warping the
    // whole picture.
    let mut smoothed = vec![0f32; height];
    for y in 0..height {
        let mut total = 0f32;
        let mut count = 0f32;
        for offset in [-2i64, -1, 1, 2] {
            let index = (y as i64 + offset).clamp(0, height as i64 - 1) as usize;
            total += shifts[index];
            count += 1.0;
        }
        smoothed[y] = total / count.max(1.0);
    }
    let rms = (smoothed.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
        / height.max(1) as f64)
        .sqrt();
    if rms < 0.2 {
        smoothed.fill(0.0);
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
fn stabilize(clip: &mut Clip, settings: &PictureSettings, report: &mut Stabilization) {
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
    if strength <= 0.0 {
        clip.luma = working;
        return;
    }
    let limit = settings.jitter_limit.clamp(1, 32);
    let shifts = measure_horizontal(&working, w, h, limit);
    let mut shifted = vec![0u8; w * h];
    let mut jitter = 0f64;
    for y in 0..h {
        let correction = (shifts[y] as f64 * strength).clamp(-(limit as f64), limit as f64);
        jitter += correction * correction;
        shift_line(
            &working[y * w..(y + 1) * w],
            w,
            correction as f32,
            &mut shifted[y * w..(y + 1) * w],
        );
    }
    report.shifts = shifts.iter().map(|v| *v as f64).collect();
    report.jitter = (jitter / h as f64).sqrt();
    let (deviation, floor) = measure_vertical(&shifted, w, h);
    let mut vertical = shifted.clone();
    let mut rows = 0usize;
    let glitch_floor = (floor * 3.0).max(16.0);
    for y in 1..h - 1 {
        if deviation[y] <= glitch_floor {
            continue;
        }
        // Only treat a row as vertically drifted when the rows above and
        // below it agree with each other (a true isolated glitch row, not a
        // horizontal picture edge between two distinct regions).
        let mut neighbour_diff = 0.0f64;
        for x in 0..w {
            let i = y * w + x;
            neighbour_diff += (shifted[i - w] as f64 - shifted[i + w] as f64).abs();
        }
        neighbour_diff /= w as f64;
        if neighbour_diff >= deviation[y] * 0.5 {
            continue;
        }
        let excess = (deviation[y] / glitch_floor - 1.0) / 2.0;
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
fn denoise_chroma(src: &[u8], width: usize, height: usize, strength: f64, out: &mut [u8]) {
    let blend = strength.clamp(0.0, 1.0);
    let mut window = [0u8; 9];
    for y in 0..height {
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
            out[y * width + x] =
                (centre as f64 + blend * (median as f64 - centre as f64)).round() as u8;
        }
    }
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
    fn apply(&mut self, src: &[u8], strength: f64, out: &mut [u8]) {
        if !self.primed {
            self.previous.copy_from_slice(src);
            self.primed = true;
            out.copy_from_slice(src);
            return;
        }
        let strength = strength.clamp(0.0, 1.0);
        let weight = strength / (1.0 + strength);
        let field = measure_motion(
            src,
            &self.previous,
            self.width,
            self.height,
            MOTION_BLOCK,
            MOTION_RANGE,
        );
        compensate(
            src,
            &self.previous,
            &field,
            self.width,
            self.height,
            weight,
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
    let isolated = if above == y {
        (value - bottom).abs() > DROPOUT_STEP
    } else if below == y {
        (value - top).abs() > DROPOUT_STEP
    } else {
        (value - top).abs() > DROPOUT_STEP
            && (value - bottom).abs() > DROPOUT_STEP
            && (top - bottom).abs() <= DROPOUT_JOIN
    };
    if !isolated {
        return false;
    }
    // Reject periodic 1-px vertical textures (checkerboards, fine horizontal
    // stripes, test charts) where the same value repeats two rows away.
    if height >= 5 && y >= 2 && y + 2 < height {
        let up2 = plane[(y - 2) * width + x] as f64;
        let dn2 = plane[(y + 2) * width + x] as f64;
        if (value - up2).abs() <= DROPOUT_STEP * 0.5 || (value - dn2).abs() <= DROPOUT_STEP * 0.5 {
            return false;
        }
    }
    true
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

/// Additional audio track carried alongside the primary soundtrack.
#[derive(Clone, Debug)]
pub struct AudioTrack {
    pub name: String,
    pub language: [u8; 3],
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
}

/// A whole capture: pictures and interleaved sound.
#[derive(Clone, Debug)]
pub struct Container {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub frames: Vec<Clip>,
    pub samples: Vec<f32>,
    /// Exact rational picture rate `(numerator, denominator)` from the source container, if known.
    pub fps: Option<(u32, u32)>,
    /// Label of the primary audio track.
    pub primary_audio_name: String,
    /// ISO 639-2 language code of the primary audio track.
    pub primary_audio_language: [u8; 3],
    /// Additional audio tracks preserved alongside the primary soundtrack.
    pub extra_audio: Vec<AudioTrack>,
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
            fps: None,
            primary_audio_name: String::new(),
            primary_audio_language: *b"und",
            extra_audio: Vec::new(),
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
    let mut out = Vec::with_capacity(
        48 + tape.frames.len() * w * h * 3 / 2 + tape.samples.len() * 4,
    );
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
    std::fs::write(path, out).msg()?;
    Ok(())
}

/// The picture rate a restored capture is written at when the capture itself
/// records none. A tape carries no picture rate of its own, so a video
/// container is written at this rate.
pub const TAPE_PICTURE_RATE: u32 = 25;

/// Write one restored capture to `path`, in the container its name asks for.
///
/// The bytes always match the extension. Every supported video container
/// (`mp4`, `m4v`, `mov`, `mkv`, `webm`, `ts`, `m2ts`, `avi`, `vob`, `mpg`,
/// `mpeg`) writes genuine container bytes with real picture rate, field order,
/// and all preserved sound tracks. Only explicit tape capture destinations
/// (`.bin`, `.rcv`, `.tape`, `.disctape`, or an extensionless capture path)
/// write `DISCTAPE1`. Any unsupported extension is refused before creating a
/// file so format spoofing never occurs.
pub fn write_restore_output(path: &Path, tape: &Container, fps: u32) -> R<()> {
    let requested = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if let Some(format) = crate::media_pipeline::container_mux::OutputFormat::from_extension(&requested) {
        return write_video_container(path, tape, fps, format);
    }
    if matches!(
        requested.as_str(),
        "" | "bin" | "rcv" | "tape" | "disctape"
    ) {
        return write_container(path, tape);
    }
    Err(format!(
        "Unsupported restore output container .{requested}: use mp4, m4v, mov, mkv, webm, ts, m2ts, avi, vob, mpg, or a tape capture (.bin/.rcv)"
    ))
}

/// Encode a restored capture into a real video container.
fn write_video_container(
    path: &Path,
    tape: &Container,
    fps: u32,
    format: crate::media_pipeline::container_mux::OutputFormat,
) -> R<()> {
    use crate::media_pipeline::container_mux::{
        write_container_format, MuxAudio, MuxFieldOrder, MuxFrame,
    };
    if tape.frames.is_empty() {
        return Err("The capture holds no pictures".into());
    }
    let width = tape.frames[0].width;
    let height = tape.frames[0].height;
    let (fps_num, fps_den) = tape.fps.unwrap_or((fps.max(1), 1));
    let field_order = match tape.frames[0].field_order {
        FieldOrder::Unknown => MuxFieldOrder::Unknown,
        FieldOrder::Progressive => MuxFieldOrder::Progressive,
        FieldOrder::TopFieldFirst => MuxFieldOrder::TopFieldFirst,
        FieldOrder::BottomFieldFirst => MuxFieldOrder::BottomFieldFirst,
    };
    let mux_frames: Vec<MuxFrame<'_>> = tape
        .frames
        .iter()
        .map(|f| MuxFrame {
            y: &f.luma,
            cb: &f.cb,
            cr: &f.cr,
        })
        .collect();
    let mut mux_audio: Vec<MuxAudio<'_>> = Vec::new();
    if tape.channels > 0 && !tape.samples.is_empty() {
        mux_audio.push(MuxAudio {
            name: if tape.primary_audio_name.is_empty() {
                "Sound"
            } else {
                &tape.primary_audio_name
            },
            language: tape.primary_audio_language,
            sample_rate: if tape.sample_rate == 0 { 48_000 } else { tape.sample_rate },
            channels: tape.channels,
            samples: &tape.samples,
        });
    }
    for extra in &tape.extra_audio {
        if extra.channels > 0 && !extra.samples.is_empty() {
            mux_audio.push(MuxAudio {
                name: if extra.name.is_empty() { "Sound" } else { &extra.name },
                language: extra.language,
                sample_rate: if extra.sample_rate == 0 { 48_000 } else { extra.sample_rate },
                channels: extra.channels,
                samples: &extra.samples,
            });
        }
    }
    write_container_format(
        path,
        format,
        width,
        height,
        fps_num,
        fps_den,
        field_order,
        &mux_frames,
        &mux_audio,
    )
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
    let bytes = std::fs::read(path).msg()?;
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
    let plane = w * h;
    let cplane = (w / 2) * (h / 2);
    let frame_bytes = plane + 2 * cplane;
    let sound_bytes = sound_frames * channels * 4;
    if at + count * frame_bytes + sound_bytes > bytes.len() {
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
        fps: None,
        primary_audio_name: String::new(),
        primary_audio_language: *b"und",
        extra_audio: Vec::new(),
    })
}

// ---------------------------------------------------------------- transforms

/// In place discrete Fourier transform of one power of two length. `sign` is
/// -1 for the forward transform and +1 for the inverse.
fn transform(re: &mut [f64], im: &mut [f64], sign: f64) {
    let n = re.len();
    assert!(n.is_power_of_two() && n >= 2, "Transform length must be a power of two");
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

/// A second order notch at one frequency.
struct Notch {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

fn notch(freq: f64, quality: f64, rate: f64) -> Notch {
    let w0 = 2.0 * std::f64::consts::PI * freq / rate;
    let alpha = w0.sin() / (2.0 * quality);
    let a0 = 1.0 + alpha;
    Notch {
        b0: 1.0 / a0,
        b1: -2.0 * w0.cos() / a0,
        b2: 1.0 / a0,
        a1: -2.0 * w0.cos() / a0,
        a2: (1.0 - alpha) / a0,
    }
}

impl Notch {
    fn process(&self, channel: &mut [f32]) {
        let (mut x1, mut x2, mut y1, mut y2) = (0f64, 0f64, 0f64, 0f64);
        for value in channel.iter_mut() {
            let x0 = *value as f64;
            let y0 = self.b0 * x0 + self.b1 * x1 + self.b2 * x2 - self.a1 * y1 - self.a2 * y2;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            *value = y0 as f32;
        }
    }
}

/// Mains frequency of one channel: the strongest peak in the 40 to 70 hertz
/// band, or zero when the channel holds no hum above its own noise.
fn measure_hum(channel: &[f32], rate: u32) -> f64 {
    if channel.len() < 1024 || rate == 0 {
        return 0.0;
    }
    let segment = &channel[..4096];
    let power = spectrum(segment);
    let n = segment.len().next_power_of_two().max(2);
    let bin = rate as f64 / n as f64;
    let low = (40.0 / bin).ceil() as usize;
    let high = (70.0 / bin).floor() as usize;
    if low > high || high >= power.len() {
        return 0.0;
    }
    let mut peak = 0f64;
    let mut quiet = power[low..=high].to_vec();
    let floor = {
        quiet.sort_by(|a, b| a.total_cmp(b));
        quiet[quiet.len() / 2]
    };
    for &value in &power[low..=high] {
        peak = peak.max(value);
    }
    if peak <= floor * 4.0 {
        return 0.0;
    }
    let mut best = low;
    for k in low..=high {
        if power[k] > power[best] {
            best = k;
        }
    }
    best as f64 * bin
}

/// Replace single sample impulses and short crackles by an interpolation
/// across the damaged samples. Returns the number of impulses repaired.
fn remove_clicks(channel: &mut [f32], threshold: f64) -> usize {
    let n = channel.len();
    if n < 5 {
        return 0;
    }
    let mut deviation = vec![0f32; n];
    for i in 1..n - 1 {
        deviation[i] = (2.0 * channel[i] - channel[i - 1] - channel[i + 1]).abs();
    }
    let mut interior = deviation[1..n - 1].to_vec();
    interior.sort_by(|a, b| a.total_cmp(b));
    let spread = interior[interior.len() / 2] * 1.4826;
    let limit = (spread * threshold as f32).max(1e-4);
    let mut repaired = 0usize;
    let mut i = 1usize;
    while i + 1 < n {
        if deviation[i] <= limit {
            i += 1;
            continue;
        }
        let start = i;
        while i + 1 < n && deviation[i] > limit {
            i += 1;
        }
        let end = i;
        // A long run is a transient, not a click, and is left alone.
        if end - start > 8 {
            continue;
        }
        let left = channel[start - 1];
        let right = channel[end];
        let span = (end - start + 1) as f32;
        for j in start..end {
            let t = (j - start + 1) as f32 / span;
            channel[j] = left + (right - left) * t;
        }
        repaired += 1;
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

/// Measure the condition of one channel.
fn measure_channel(channel: &[f32], rate: u32) -> Metrics {
    let mut metrics = Metrics::default();
    if channel.is_empty() {
        return metrics;
    }
    let peak = channel.iter().fold(0f32, |m, v| m.max(v.abs()));
    metrics.peak = if peak > 0.0 {
        20.0 * (peak as f64).log10()
    } else {
        -96.0
    };
    let segment = &channel[..channel.len().min(4096)];
    let power = spectrum(segment);
    let total: f64 = power.iter().sum();
    if total <= 0.0 {
        return metrics;
    }
    let n = segment.len().next_power_of_two().max(2);
    let bin = if rate == 0 { 1.0 } else { rate as f64 / n as f64 };
    let band = |low: f64, high: f64| -> f64 {
        let lo = (low / bin).ceil() as usize;
        let hi = (high / bin).floor() as usize;
        if lo > hi || hi >= power.len() {
            0.0
        } else {
            power[lo..=hi].iter().sum::<f64>() / total
        }
    };
    let hum = band(40.0, 70.0);
    let hiss = band(4000.0, bin * (n / 2) as f64 * 0.999);
    metrics.hum_level = if hum > 0.0 {
        10.0 * hum.log10()
    } else {
        -96.0
    };
    metrics.hiss_level = if hiss > 0.0 {
        10.0 * hiss.log10()
    } else {
        -96.0
    };
    metrics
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
    if settings.hum {
        let frequency = if settings.hum_frequency > 0.0 {
            settings.hum_frequency
        } else {
            measure_hum(channel, rate)
        };
        if frequency > 0.0 {
            let harmonics = settings.hum_harmonics.min(4);
            for harmonic in 1..=harmonics {
                let freq = frequency * harmonic as f64;
                if freq < rate as f64 * 0.45 {
                    notch(freq, 20.0, rate as f64).process(channel);
                }
            }
        }
    }
    if settings.hiss > 0.0 {
        reduce_hiss(channel, settings.hiss);
    }
    let mut after = measure_channel(channel, rate);
    after.clicks = clicks;
    (after, clicks)
}

/// An advisor backed by a stored proposal. Any provider that answers with the
/// documented JSON shape can be used, so the product names no provider.
pub struct StoredAdvisor {
    tuning: Tuning,
}

impl StoredAdvisor {
    pub fn load(path: &Path) -> R<Self> {
        Ok(Self {
            tuning: parse_tuning(&std::fs::read_to_string(path).msg()?)?,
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
fn align_chroma(plane: &[u8], width: usize, height: usize, out: &mut [u8]) {
    for y in 0..height {
        let next = (y + 1).min(height - 1);
        for x in 0..width {
            let a = plane[y * width + x] as f64;
            let b = plane[next * width + x] as f64;
            out[y * width + x] = ((a + b) * 0.5).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Restore a sequence of pictures in place. An optional advisor is consulted
/// once, before the first picture, and every value it proposes is clamped to a
/// documented range before the engine uses it.
pub fn restore(
    frames: &mut [Clip],
    settings: &Settings,
    advisor: Option<&dyn TuningAdvisor>,
) -> R<Report> {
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
    let mut before = Totals::default();
    let mut temporal = TemporalDenoise::new(w, h);
    let mut previous_luma: Option<Vec<u8>> = None;
    for frame in frames.iter_mut() {
        before.add(&picture_metrics(frame));
        deinterlace(frame, &settings.picture, bands);
        let mut stabilization = Stabilization::default();
        stabilize(frame, &settings.picture, &mut stabilization);
        // The dropouts the tape left are concealed before anything averages
        // them, so no stage can smear a lost line into the pictures around it.
        if settings.tbc.dropouts {
            let dropouts = find_dropouts(&frame.luma, w, h);
            if !dropouts.is_empty() {
                conceal_dropouts(
                    &mut frame.luma,
                    w,
                    h,
                    &dropouts,
                    previous_luma.as_deref(),
                );
            }
        }
        previous_luma = Some(frame.luma.clone());
        if settings.picture.luma_denoise > 0.0 {
            let mut plane = vec![0u8; w * h];
            denoise_luma(&frame.luma, w, h, settings.picture.luma_denoise, bands, &mut plane);
            frame.luma = plane;
        }
        if settings.picture.chroma_denoise > 0.0 {
            let mut cb = vec![0u8; cw * ch];
            denoise_chroma(&frame.cb, cw, ch, settings.picture.chroma_denoise, &mut cb);
            frame.cb = cb;
            let mut cr = vec![0u8; cw * ch];
            denoise_chroma(&frame.cr, cw, ch, settings.picture.chroma_denoise, &mut cr);
            frame.cr = cr;
        }
        if settings.picture.temporal_denoise > 0.0 {
            let mut plane = vec![0u8; w * h];
            temporal.apply(&frame.luma, settings.picture.temporal_denoise, &mut plane);
            frame.luma = plane;
        }
        if settings.picture.chroma_alignment && report.field_order != FieldOrder::Progressive {
            let mut cb = vec![0u8; cw * ch];
            align_chroma(&frame.cb, cw, ch, &mut cb);
            frame.cb = cb;
            let mut cr = vec![0u8; cw * ch];
            align_chroma(&frame.cr, cw, ch, &mut cr);
            frame.cr = cr;
        }
    }
    report.before = before.finish();
    // The time-base correction reads neighbouring pictures, so it cannot run
    // inside the per-frame loop: it runs over the whole capture after the
    // per-frame stages. Its own report carries the before and after condition
    // of the capture it measured.
    report.tbc = vhs_tbc::correct(frames, &settings.tbc)?;
    // The after fields are re-measured on the final pictures, so the report
    // describes the capture as it leaves the engine.
    let mut after = Totals::default();
    for frame in frames.iter() {
        let mut measured = picture_metrics(frame);
        let shifts = measure_horizontal(&frame.luma, w, h, settings.picture.jitter_limit);
        let lines = shifts.len().max(1) as f64;
        measured.jitter = (shifts.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / lines).sqrt();
        measured.tracking_error = shifts.iter().map(|v| (*v as f64).abs()).sum::<f64>() / lines;
        measured.head_switch_lines = head_switch_rows(&frame.luma, w, h, &settings.picture.head_switch)
            .iter()
            .filter(|&&flag| flag)
            .count();
        after.add(&measured);
    }
    report.after = after.finish();
    Ok(report)
}

/// Restore the pictures and the sound of one capture in place.
pub fn restore_tape(
    tape: &mut Container,
    settings: &Settings,
    advisor: Option<&dyn TuningAdvisor>,
) -> R<Report> {
    let mut report = restore(&mut tape.frames, settings, advisor)?;
    if tape.channels > 0 && !tape.samples.is_empty() {
        let (before, after) =
            clean_sound(&mut tape.samples, tape.sample_rate, tape.channels, &settings.sound, settings.workers)?;
        report.before.hum_level = before.hum_level;
        report.before.hiss_level = before.hiss_level;
        report.before.clicks = before.clicks;
        report.before.peak = before.peak;
        report.after.hum_level = after.hum_level;
        report.after.hiss_level = after.hiss_level;
        report.after.clicks = after.clicks;
        report.after.peak = after.peak;
    }
    for extra in &mut tape.extra_audio {
        if extra.channels > 0 && !extra.samples.is_empty() {
            let _ = clean_sound(
                &mut extra.samples,
                extra.sample_rate,
                extra.channels,
                &settings.sound,
                settings.workers,
            )?;
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------- time-base configuration

fn validate_tbc_settings(settings: &vhs_tbc::Settings) -> R<()> {
    if !settings.jitter_limit.is_finite() || settings.jitter_limit < 0.0 {
        return Err(format!(
            "jitter_limit must be a non-negative finite number, got {}",
            settings.jitter_limit
        ));
    }
    if !settings.jitter_strength.is_finite()
        || settings.jitter_strength < 0.0
        || settings.jitter_strength > 1.0
    {
        return Err(format!(
            "jitter_strength must be between 0 and 1, got {}",
            settings.jitter_strength
        ));
    }
    if !settings.jitter_confidence.is_finite() || settings.jitter_confidence < 0.0 {
        return Err(format!(
            "jitter_confidence must be a non-negative finite number, got {}",
            settings.jitter_confidence
        ));
    }
    if !settings.dropout_threshold.is_finite() || settings.dropout_threshold < 0.0 {
        return Err(format!(
            "dropout_threshold must be a non-negative finite number, got {}",
            settings.dropout_threshold
        ));
    }
    if !settings.temporal_motion_limit.is_finite() || settings.temporal_motion_limit < 0.0 {
        return Err(format!(
            "temporal_motion_limit must be a non-negative finite number, got {}",
            settings.temporal_motion_limit
        ));
    }
    Ok(())
}

/// The time-base correction settings of one pass, resolved through the
/// runtime configuration chain: command line, environment, configuration file
/// and the built-in default, in that order. Every knob is a runtime setting
/// and no knob carries a ceiling the program invented.
pub fn tbc_settings(extra: &overrides::ExtraSettings) -> R<vhs_tbc::Settings> {
    // Fail explicitly when studio.json is unreadable, malformed, or carries
    // invalid TBC entries instead of silently falling back to defaults.
    let _ = overrides::load_studio_overrides()?;
    fn number(text: &str, knob: &str) -> R<f64> {
        let v: f64 = text
            .trim()
            .parse()
            .map_err(|_| format!("{knob} needs a number, got {text:?}"))?;
        if !v.is_finite() {
            return Err(format!("{knob} needs a finite number, got {text:?}"));
        }
        Ok(v)
    }
    fn count(text: &str, knob: &str) -> R<usize> {
        text.trim()
            .parse()
            .map_err(|_| format!("{knob} needs a whole number, got {text:?}"))
    }
    let resolved = vhs_tbc::Settings {
        workers: count(&overrides::resolve_tbc_workers(extra).value, "--tbc-workers")?,
        jitter_limit: number(
            &overrides::resolve_tbc_jitter_limit(extra).value,
            "--tbc-jitter-limit",
        )?,
        jitter_strength: number(
            &overrides::resolve_tbc_jitter_strength(extra).value,
            "--tbc-jitter-strength",
        )?,
        jitter_confidence: number(
            &overrides::resolve_tbc_jitter_confidence(extra).value,
            "--tbc-jitter-confidence",
        )?,
        chroma_align: overrides::resolve_tbc_chroma_align(extra).value,
        chroma_delay_limit: count(
            &overrides::resolve_tbc_chroma_delay_limit(extra).value,
            "--tbc-chroma-delay-limit",
        )?,
        head_switch: overrides::resolve_tbc_head_switch(extra).value,
        head_switch_inpaint: overrides::resolve_tbc_head_switch_inpaint(extra).value,
        head_switch_max_lines: count(
            &overrides::resolve_tbc_head_switch_max_lines(extra).value,
            "--tbc-head-switch-max-lines",
        )?,
        dropouts: overrides::resolve_tbc_dropouts(extra).value,
        dropout_threshold: number(
            &overrides::resolve_tbc_dropout_threshold(extra).value,
            "--tbc-dropout-threshold",
        )?,
        dropout_max_run: count(
            &overrides::resolve_tbc_dropout_max_run(extra).value,
            "--tbc-dropout-max-run",
        )?,
        temporal_reference: overrides::resolve_tbc_temporal_reference(extra).value,
        temporal_motion_limit: number(
            &overrides::resolve_tbc_temporal_motion_limit(extra).value,
            "--tbc-temporal-motion-limit",
        )?,
        crosstalk: overrides::resolve_tbc_crosstalk(extra).value,
    };
    validate_tbc_settings(&resolved)?;
    Ok(resolved)
}

const KNOWN_RPC_KEYS: &[&str] = &[
    "source",
    "output",
    "field_order",
    "deinterlace",
    "workers",
    "jitter_limit",
    "jitter_strength",
    "jitter_confidence",
    "chroma_align",
    "chroma_delay_limit",
    "head_switch",
    "head_switch_inpaint",
    "head_switch_max_lines",
    "dropouts",
    "dropout_threshold",
    "dropout_max_run",
    "temporal_reference",
    "temporal_motion_limit",
    "crosstalk",
];

fn reject_unknown_rpc_keys(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or("The vhs_tbc operation input must be a JSON object")?;
    for key in map.keys() {
        if !KNOWN_RPC_KEYS.contains(&key.as_str()) {
            return Err(format!("Unknown vhs_tbc parameter {key:?}"));
        }
    }
    Ok(())
}

/// The time-base correction settings one operation request carries. Every
/// knob the request names replaces the resolved default; the knobs it omits
/// keep the value the configuration chain resolved.
pub fn tbc_settings_from_json(input: &Value) -> R<vhs_tbc::Settings> {
    reject_unknown_rpc_keys(input)?;
    fn switch(input: &Value, field: &str, current: bool) -> R<bool> {
        match input.get(field) {
            None | Some(Value::Null) => Ok(current),
            Some(Value::Bool(value)) => Ok(*value),
            Some(other) => Err(format!(
                "the {field} time-base setting must be a switch, got {}",
                other
            )),
        }
    }
    fn number(input: &Value, field: &str, current: f64) -> R<f64> {
        match input.get(field) {
            None | Some(Value::Null) => Ok(current),
            Some(Value::Number(value)) => value
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("the {field} time-base setting must be a finite number")),
            Some(other) => Err(format!(
                "the {field} time-base setting must be a number, got {other}"
            )),
        }
    }
    fn count(input: &Value, field: &str, current: usize) -> R<usize> {
        match input.get(field) {
            None | Some(Value::Null) => Ok(current),
            Some(Value::Number(value)) if value.as_i64().is_some_and(|v| v >= 0) => {
                Ok(value.as_i64().unwrap() as usize)
            }
            Some(Value::Number(value)) => Err(format!(
                "the {field} time-base setting must be a whole number, got {value}"
            )),
            Some(other) => Err(format!(
                "the {field} time-base setting must be a whole number, got {other}"
            )),
        }
    }
    let extra = overrides::load_extra_settings();
    let base = tbc_settings(&extra)?;
    let resolved = vhs_tbc::Settings {
        workers: count(input, "workers", base.workers)?,
        jitter_limit: number(input, "jitter_limit", base.jitter_limit)?,
        jitter_strength: number(input, "jitter_strength", base.jitter_strength)?,
        jitter_confidence: number(input, "jitter_confidence", base.jitter_confidence)?,
        chroma_align: switch(input, "chroma_align", base.chroma_align)?,
        chroma_delay_limit: count(input, "chroma_delay_limit", base.chroma_delay_limit)?,
        head_switch: switch(input, "head_switch", base.head_switch)?,
        head_switch_inpaint: switch(input, "head_switch_inpaint", base.head_switch_inpaint)?,
        head_switch_max_lines: count(input, "head_switch_max_lines", base.head_switch_max_lines)?,
        dropouts: switch(input, "dropouts", base.dropouts)?,
        dropout_threshold: number(input, "dropout_threshold", base.dropout_threshold)?,
        dropout_max_run: count(input, "dropout_max_run", base.dropout_max_run)?,
        temporal_reference: switch(input, "temporal_reference", base.temporal_reference)?,
        temporal_motion_limit: number(input, "temporal_motion_limit", base.temporal_motion_limit)?,
        crosstalk: switch(input, "crosstalk", base.crosstalk)?,
    };
    validate_tbc_settings(&resolved)?;
    Ok(resolved)
}

/// Run one restoration pass as a served or command line operation. The input
/// names the capture to restore, the container to write and, optionally, the
/// time-base correction knobs; the knobs the request omits resolve through
/// the runtime configuration chain. The returned value is the JSON report of
/// the whole pass, time-base correction included.
pub fn operation(input: &Value) -> R<Value> {
    reject_unknown_rpc_keys(input)?;
    let source = input
        .get("source")
        .and_then(Value::as_str)
        .ok_or("The vhs_tbc operation needs a source capture")?;
    let destination = input
        .get("output")
        .and_then(Value::as_str)
        .ok_or("The vhs_tbc operation needs an output capture")?;
    let order = match input.get("field_order") {
        None | Some(Value::Null) => FieldOrder::Unknown,
        Some(value) => FieldOrder::parse(value.as_str().ok_or("field_order must be text")?)?,
    };
    let mut settings = Settings::default();
    if let Some(deint) = input.get("deinterlace").filter(|v| !v.is_null()) {
        settings.picture.deinterlace = DeinterlaceMode::parse(
            deint.as_str().ok_or("deinterlace must be text")?,
        )?;
    }
    settings.tbc = tbc_settings_from_json(input)?;
    let mut tape = load(source, None, order)?;
    let report = restore_tape(&mut tape, &settings, None)?;
    write_restore_output(Path::new(destination), &tape, TAPE_PICTURE_RATE)?;
    Ok(report_json(&report))
}

/// The JSON form of one restoration report. The widget export and the
/// command line report are the same document.
pub fn report_json(report: &Report) -> Value {
    json!({
        "frames": report.frames,
        "workers": report.workers,
        "field_order": report.field_order.label(),
        "before": metrics_json(&report.before),
        "after": metrics_json(&report.after),
        "advised": report.advised,
        "applied": report
            .applied
            .iter()
            .map(|(name, value)| json!({"name": name, "value": value}))
            .collect::<Vec<_>>(),
        "tbc": {
            "frames": report.tbc.frames,
            "workers": report.tbc.workers,
            "before": tbc_metrics_json(&report.tbc.before),
            "after": tbc_metrics_json(&report.tbc.after),
        },
    })
}

fn metrics_json(metrics: &Metrics) -> Value {
    json!({
        "combing": metrics.combing,
        "luma_noise": metrics.luma_noise,
        "chroma_noise": metrics.chroma_noise,
        "jitter": metrics.jitter,
        "tracking_error": metrics.tracking_error,
        "head_switch_lines": metrics.head_switch_lines,
        "hum_level": metrics.hum_level,
        "hiss_level": metrics.hiss_level,
        "clicks": metrics.clicks,
        "peak": metrics.peak,
    })
}

fn tbc_metrics_json(metrics: &vhs_tbc::Metrics) -> Value {
    json!({
        "jitter": metrics.jitter,
        "jitter_peak": metrics.jitter_peak,
        "chroma_delay": metrics.chroma_delay,
        "head_switch_frames": metrics.head_switch_frames,
        "head_switch_lines": metrics.head_switch_lines,
        "dropouts": metrics.dropouts,
        "dropout_samples": metrics.dropout_samples,
        "luma_noise": metrics.luma_noise,
        "chroma_noise": metrics.chroma_noise,
        "crosstalk_removed": metrics.crosstalk_removed,
        "combed_pixels": metrics.combed_pixels,
        "comb_backed_off": metrics.comb_backed_off,
        "dot_crawl_before": metrics.dot_crawl_before,
        "dot_crawl_after": metrics.dot_crawl_after,
        "refine_confidence": metrics.refine_confidence,
        "refine_strips": metrics.refine_strips,
        "refine_jitter_before": metrics.refine_jitter_before,
        "refine_jitter_after": metrics.refine_jitter_after,
        "refine_jitter_peak_before": metrics.refine_jitter_peak_before,
        "refine_jitter_peak_after": metrics.refine_jitter_peak_after,
        "refine_chroma_misalignment_before": metrics.refine_chroma_misalignment_before,
        "refine_chroma_misalignment_after": metrics.refine_chroma_misalignment_after,
    })
}

// ---------------------------------------------------------------- command line

fn option(args: &[String], index: &mut usize, name: &str) -> R<String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| format!("{name} needs a value"))
}

fn number(args: &[String], index: &mut usize, name: &str) -> R<f64> {
    let v: f64 = option(args, index, name)?
        .parse()
        .map_err(|_| format!("{name} needs a number"))?;
    if !v.is_finite() {
        return Err(format!("{name} needs a finite number"));
    }
    Ok(v)
}

fn non_negative_count(args: &[String], index: &mut usize, name: &str) -> R<usize> {
    let raw = option(args, index, name)?;
    raw.trim()
        .parse::<usize>()
        .map_err(|_| format!("{name} needs a non-negative whole number, got {raw:?}"))
}

fn non_negative_number(args: &[String], index: &mut usize, name: &str) -> R<f64> {
    let v = number(args, index, name)?;
    if v < 0.0 {
        return Err(format!("{name} must be non-negative, got {v}"));
    }
    Ok(v)
}

fn unit_number(args: &[String], index: &mut usize, name: &str) -> R<f64> {
    let v = number(args, index, name)?;
    if !(0.0..=1.0).contains(&v) {
        return Err(format!("{name} must be between 0 and 1, got {v}"));
    }
    Ok(v)
}

/// Read an on|off switch value from the command line into the canonical
/// true|false form the configuration chain stores.
fn tbc_switch_value(flag: &str, value: &str) -> R<String> {
    match value.to_ascii_lowercase().as_str() {
        "on" | "true" | "yes" | "1" => Ok("true".to_string()),
        "off" | "false" | "no" | "0" => Ok("false".to_string()),
        other => Err(format!("{flag} needs on or off, got {other}")),
    }
}

/// Read a capture from a container file, from a real video file, or from raw
/// planar 4:2:0 pictures.
///
/// A tape capture is read as recorded. A file the media pipeline writes is
/// decoded with the owned decoder, so a restoration runs on a real video file
/// as well as on a capture, and carries its own geometry: [`size`] describes a
/// raw planar 4:2:0 file and nothing else.
pub fn load(path: &str, size: Option<(usize, usize)>, order: FieldOrder) -> R<Container> {
    let file = Path::new(path);
    let bytes = std::fs::read(file).msg()?;
    if bytes.starts_with(&CONTAINER_MAGIC) {
        return read_container(file);
    }
    let detected = crate::media_pipeline::source::detect(file);
    let is_media = matches!(
        detected,
        Ok(crate::media_pipeline::source::SourceKind::Mp4
            | crate::media_pipeline::source::SourceKind::Matroska
            | crate::media_pipeline::source::SourceKind::Avi
            | crate::media_pipeline::source::SourceKind::TransportStream
            | crate::media_pipeline::source::SourceKind::ProgramStream
            | crate::media_pipeline::source::SourceKind::Mpeg2Elementary)
    ) || crate::media_pipeline::mp4::read_tracks(file).is_ok();
    if is_media {
        return read_video(file, order);
    }
    let (w, h) = size.ok_or_else(|| {
        format!("{path} is a raw picture file. Give --size WIDTHxHEIGHT.")
    })?;
    if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    let plane = w * h * 3 / 2;
    if plane == 0 || bytes.len() % plane != 0 {
        return Err(format!("{path} does not hold whole {w}x{h} pictures"));
    }
    let mut frames = Vec::with_capacity(bytes.len() / plane);
    for chunk in bytes.chunks_exact(plane) {
        frames.push(Clip {
            width: w,
            height: h,
            luma: chunk[..w * h].to_vec(),
            cb: chunk[w * h..w * h + (w / 2) * (h / 2)].to_vec(),
            cr: chunk[w * h + (w / 2) * (h / 2)..].to_vec(),
            field_order: order,
        });
    }
    Ok(Container {
        width: w,
        height: h,
        channels: 0,
        sample_rate: 0,
        frames,
        samples: Vec::new(),
        fps: None,
        primary_audio_name: String::new(),
        primary_audio_language: *b"und",
        extra_audio: Vec::new(),
    })
}

/// Read the pictures, sound tracks, picture rate, and field order a real video
/// file holds as a capture.
fn read_video(file: &Path, order: FieldOrder) -> R<Container> {
    use crate::media_pipeline::container_mux::{read_media_file, MuxFieldOrder};
    let media = read_media_file(file)?;
    if media.frames.is_empty() {
        return Err(format!("{} holds no pictures", file.display()));
    }
    let width = media.width;
    let height = media.height;
    if width % 2 != 0 || height % 2 != 0 || width < 2 || height < 2 {
        return Err("Tape pictures use even 4:2:0 geometry".into());
    }
    let effective_order = if order != FieldOrder::Unknown {
        order
    } else {
        match media.field_order {
            MuxFieldOrder::Unknown => FieldOrder::Unknown,
            MuxFieldOrder::Progressive => FieldOrder::Progressive,
            MuxFieldOrder::TopFieldFirst => FieldOrder::TopFieldFirst,
            MuxFieldOrder::BottomFieldFirst => FieldOrder::BottomFieldFirst,
        }
    };
    let mut frames = Vec::with_capacity(media.frames.len());
    for picture in media.frames {
        if picture.width != width || picture.height != height {
            return Err("Every picture of a file shares one geometry".into());
        }
        frames.push(Clip {
            width,
            height,
            luma: picture.y,
            cb: picture.u,
            cr: picture.v,
            field_order: effective_order,
        });
    }
    let mut audio_iter = media.audio_tracks.into_iter();
    let (channels, sample_rate, samples, primary_audio_name, primary_audio_language) =
        if let Some(first) = audio_iter.next() {
            (
                first.channels,
                first.sample_rate,
                first.samples,
                first.name,
                first.language,
            )
        } else {
            (0, 0, Vec::new(), String::new(), *b"und")
        };
    let extra_audio: Vec<AudioTrack> = audio_iter
        .map(|t| AudioTrack {
            name: t.name,
            language: t.language,
            sample_rate: t.sample_rate,
            channels: t.channels,
            samples: t.samples,
        })
        .collect();
    Ok(Container {
        width,
        height,
        channels,
        sample_rate,
        frames,
        samples,
        fps: Some(media.fps),
        primary_audio_name,
        primary_audio_language,
        extra_audio,
    })
}

/// Command line entry for one restoration pass.
///
/// ```text
/// --vhs-restore INPUT OUTPUT [--deinterlace none|bob|weave|adaptive]
///     [--motion VALUE] [--luma VALUE] [--chroma VALUE] [--temporal VALUE]
///     [--tracking VALUE] [--jitter-limit N] [--head-switch auto|off|N]
///     [--no-chroma-align] [--hum auto|off|FREQ] [--hum-harmonics N]
///     [--hiss VALUE] [--clicks on|off] [--click-threshold VALUE]
///     [--workers N] [--size WIDTHxHEIGHT] [--tune FILE] [--report FILE]
/// ```
///
/// The time-base correction knobs are runtime settings. They resolve through
/// the configuration chain - command line, DISC_TBC_* environment, settings
/// file, built-in default - in that order:
///
/// ```text
///     [--tbc-crosstalk on|off] [--tbc-jitter-limit N]
///     [--tbc-jitter-strength N] [--tbc-jitter-confidence N]
///     [--tbc-chroma-align on|off] [--tbc-chroma-delay-limit N]
///     [--tbc-head-switch on|off] [--tbc-head-switch-inpaint on|off]
///     [--tbc-head-switch-max-lines N] [--tbc-dropouts on|off]
///     [--tbc-dropout-threshold N] [--tbc-dropout-max-run N]
///     [--tbc-temporal-reference on|off] [--tbc-temporal-motion-limit N]
///     [--tbc-workers N]
/// ```
pub fn run(args: &[String]) -> R<String> {
    let mut settings = Settings::default();
    let mut size: Option<(usize, usize)> = None;
    let mut order = FieldOrder::Unknown;
    let mut tuned: Option<String> = None;
    let mut report_path: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut index = 1usize;
    while index < args.len() {
        let arg = args[index].clone();
        match arg.as_str() {
            "--deinterlace" => settings.picture.deinterlace =
                DeinterlaceMode::parse(&option(args, &mut index, "--deinterlace")?)?,
            "--motion" => settings.picture.motion_threshold =
                non_negative_number(args, &mut index, "--motion")?,
            "--luma" => settings.picture.luma_denoise = unit_number(args, &mut index, "--luma")?,
            "--chroma" => settings.picture.chroma_denoise =
                unit_number(args, &mut index, "--chroma")?,
            "--temporal" => {
                settings.picture.temporal_denoise = unit_number(args, &mut index, "--temporal")?
            }
            "--tracking" => settings.picture.tracking = unit_number(args, &mut index, "--tracking")?,
            "--jitter-limit" => {
                settings.picture.jitter_limit =
                    non_negative_count(args, &mut index, "--jitter-limit")?
            }
            "--head-switch" => {
                settings.picture.head_switch =
                    HeadSwitch::parse(&option(args, &mut index, "--head-switch")?)?
            }
            "--no-chroma-align" => settings.picture.chroma_alignment = false,
            "--hum" => {
                let value = option(args, &mut index, "--hum")?;
                match value.to_ascii_lowercase().as_str() {
                    "off" | "none" => settings.sound.hum = false,
                    "auto" => settings.sound.hum = true,
                    other => {
                        settings.sound.hum = true;
                        let freq: f64 = other
                            .parse()
                            .map_err(|_| format!("--hum needs auto, off or a frequency, got {other}"))?;
                        if !freq.is_finite() || freq < 0.0 {
                            return Err(format!("--hum frequency must be non-negative, got {other}"));
                        }
                        settings.sound.hum_frequency = freq;
                    }
                }
            }
            "--hum-harmonics" => {
                settings.sound.hum_harmonics =
                    non_negative_count(args, &mut index, "--hum-harmonics")?
            }
            "--hiss" => settings.sound.hiss = unit_number(args, &mut index, "--hiss")?,
            "--clicks" => {
                let value = option(args, &mut index, "--clicks")?;
                settings.sound.clicks = match value.to_ascii_lowercase().as_str() {
                    "on" | "true" => true,
                    "off" | "false" => false,
                    other => return Err(format!("--clicks needs on or off, got {other}")),
                };
            }
            "--click-threshold" => {
                settings.sound.click_threshold =
                    non_negative_number(args, &mut index, "--click-threshold")?
            }
            "--dc" => {
                let value = option(args, &mut index, "--dc")?;
                settings.sound.dc_removal = match value.to_ascii_lowercase().as_str() {
                    "on" | "true" => true,
                    "off" | "false" => false,
                    other => return Err(format!("--dc needs on or off, got {other}")),
                };
            }
            "--workers" => settings.workers = non_negative_count(args, &mut index, "--workers")?,
            "--size" => {
                let value = option(args, &mut index, "--size")?;
                let (w, h) = value
                    .split_once('x')
                    .ok_or_else(|| format!("--size needs WIDTHxHEIGHT, got {value}"))?;
                size = Some((
                    w.parse().map_err(|_| format!("Invalid --size width in {value}"))?,
                    h.parse().map_err(|_| format!("Invalid --size height in {value}"))?,
                ));
            }
            "--field-order" => {
                order = FieldOrder::parse(&option(args, &mut index, "--field-order")?)?
            }
            "--tune" => tuned = Some(option(args, &mut index, "--tune")?),
            "--report" => report_path = Some(option(args, &mut index, "--report")?),
            "--tbc-crosstalk"
            | "--tbc-chroma-align"
            | "--tbc-head-switch"
            | "--tbc-head-switch-inpaint"
            | "--tbc-dropouts"
            | "--tbc-temporal-reference" => {
                let value = option(args, &mut index, &arg)?;
                let value = tbc_switch_value(&arg, &value)?;
                overrides::set_cli_override(&arg[2..].replace('-', "_"), &arg, &value);
            }
            "--tbc-jitter-limit"
            | "--tbc-jitter-strength"
            | "--tbc-jitter-confidence"
            | "--tbc-chroma-delay-limit"
            | "--tbc-head-switch-max-lines"
            | "--tbc-dropout-threshold"
            | "--tbc-dropout-max-run"
            | "--tbc-temporal-motion-limit"
            | "--tbc-workers" => {
                let value = option(args, &mut index, &arg)?;
                overrides::set_cli_override(&arg[2..].replace('-', "_"), &arg, &value);
            }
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
            "Use --vhs-restore INPUT OUTPUT [options]. INPUT is a tape capture or raw 4:2:0 \
             pictures with --size. OUTPUT is a tape capture."
                .into(),
        );
    };
    if positional.len() > 2 {
        return Err("Use --vhs-restore INPUT OUTPUT [options]".into());
    }
    // The time-base knobs resolve through the configuration chain: the command
    // line flags registered above outrank the environment, the settings file
    // and the built-in defaults.
    settings.tbc = tbc_settings(&overrides::load_extra_settings())?;
    let mut tape = load(input, size, order)?;
    let advisor = match tuned {
        Some(path) => Some(StoredAdvisor::load(Path::new(&path))?),
        None => None,
    };
    let report = restore_tape(&mut tape, &settings, advisor.as_ref().map(|a| a as &dyn TuningAdvisor))?;
    write_restore_output(Path::new(output), &tape, TAPE_PICTURE_RATE)?;
    if let Some(path) = report_path {
        let text = serde_json::to_string_pretty(&report_json(&report)).map_err(|e| e.to_string())?;
        std::fs::write(Path::new(&path), format!("{text}\n")).msg()?;
    }
    Ok(format!(
        "{} × {}   ·   {} pictures   ·   {}   ·   deinterlace {}   ·   {} worker bands   ·   time-base jitter {:.2} px, {} dropouts concealed{}",
        tape.width,
        tape.height,
        report.frames,
        report.field_order.label(),
        settings.picture.deinterlace.label(),
        report.workers,
        report.tbc.after.jitter,
        report.tbc.after.dropouts,
        if report.advised {
            format!("   ·   advisor applied to {}", report.applied.len())
        } else {
            String::new()
        }
    ))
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
            interlace(
                &picture(w, h, 0),
                &picture(w, h, 1),
                w,
                0,
            ),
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
        denoise_chroma(&plane, cw, ch, 1.0, &mut cleaned);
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
    fn temporal_denoise_settles_on_a_still_sequence() {
        let (w, h) = (48, 32);
        let mut temporal = TemporalDenoise::new(w, h);
        // Eight pictures of one scene, each with its own grain. Nothing moves
        // but the noise, which is exactly what the stage is for.
        let frames: Vec<Vec<u8>> = (0..8)
            .map(|i| still(w, h, 100 + i as u64 * 977))
            .collect();
        let mut quiet = vec![0u8; w * h];
        temporal.apply(&frames[0], 1.0, &mut quiet);
        assert_eq!(quiet, frames[0], "The first picture is kept as recorded");
        for frame in &frames[1..] {
            temporal.apply(frame, 1.0, &mut quiet);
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
                plane[10 * w + x], 20,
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
        temporal.apply(&first, 1.0, &mut quiet);
        temporal.apply(&second, 1.0, &mut quiet);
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
        let measured = measure_horizontal(&shifted, w, h, 8);
        // A line is only checkable where its four smoothing neighbours all
        // carry the same offset, and away from the two ends the running
        // integration has not settled on.
        let settled = |y: usize| {
            if y < 3 || y + 3 >= h {
                return false;
            }
            truth[y - 2] == truth[y - 1] && truth[y - 1] == truth[y + 1] && truth[y + 1] == truth[y + 2]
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
            head_switch_rows(&clip.luma, w, h, &lines).iter().filter(|&&f| f).count(),
            8
        );
        assert!(head_switch_rows(&clip.luma, w, h, &HeadSwitch::Off).iter().all(|&f| !f));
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
                frames.push(capture(w, h, frame, FieldOrder::BottomFieldFirst, 5, 23, 10.0));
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
        assert!(applied.iter().any(|(name, value)| name == "jitter_limit" && *value == 32.0));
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
        let report = restore(std::slice::from_mut(&mut clip), &single_worker(), Some(&Silent))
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
            let band = power[target - 3..target + 4].iter().cloned().fold(0f64, f64::max);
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
        assert!(mean.abs() < 1e-4, "The standing offset must be gone, got {mean}");
    }

    #[test]
    fn every_channel_of_a_multichannel_block_is_cleaned() {
        let rate = 8000;
        let channels = 6;
        let frames = 4096;
        // Alternate channels carry 50 hertz and 60 hertz hum so a correction
        // cannot be borrowed from a neighbour.
        let plane = |channel: usize| sound(frames, rate, 50.0 + 10.0 * (channel % 2) as f64, 41 + channel as u64);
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
            tape.frames
                .push(capture(64, 48, frame, FieldOrder::TopFieldFirst, 5, 61, 10.0));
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
        assert_eq!(clip.luma[19], 200, "The luma index must name its own sample");
        assert_eq!(clip.cb[11], 90, "The chroma index must name its own sample");
        assert_eq!(clip.luma[clip.luma_index(0, 0)], 7);
        assert_eq!(clip.cb[clip.chroma_index(0, 0)], 128);
    }
}