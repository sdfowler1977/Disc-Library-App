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
        if width == 0 || height == 0 || width > 512 || height > 512 {
            return Err("The shape needs both sides between 1 and 512".into());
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
        let map = value
            .as_object()
            .ok_or("A manual crop must be an object")?;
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
/// defaults are the ones the one-click choice uses.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The shape the pictures are written at.
    pub aspect: Aspect,
    /// How the picture fills the new shape.
    pub fill: Fill,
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
    /// The width of the written pictures, or zero to take it from the shape.
    pub output_width: u32,
    /// The height of the written pictures, or zero to keep the source height.
    pub output_height: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            aspect: Aspect {
                width: 9,
                height: 16,
            },
            fill: Fill::Crop,
            tracking_speed: 0.35,
            smoothing: 0.45,
            safe_margin: 0.08,
            keyframes: Vec::new(),
            output_width: 0,
            output_height: 0,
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
        if let Some(raw) = number(value, "tracking_speed", 0.0, 1.0)? {
            settings.tracking_speed = raw;
        }
        if let Some(raw) = number(value, "smoothing", 0.0, 1.0)? {
            settings.smoothing = raw;
        }
        if let Some(raw) = number(value, "safe_margin", 0.0, 0.45)? {
            settings.safe_margin = raw;
        }
        if let Some(raw) = whole(value, "output_width", 8192)? {
            settings.output_width = raw as u32;
        }
        if let Some(raw) = whole(value, "output_height", 4320)? {
            settings.output_height = raw as u32;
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
            "tracking_speed": self.tracking_speed,
            "smoothing": self.smoothing,
            "safe_margin": self.safe_margin,
            "keyframes": self.keyframes.iter().map(Keyframe::to_json).collect::<Vec<_>>(),
            "output_width": self.output_width,
            "output_height": self.output_height,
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

/// The smallest share of the widest cut that is ever made.
///
/// A cut that closed in on a small subject would shake, so the cut never
/// closes in past this share of the widest cut the shape allows.
const TIGHTEST_SHARE: f64 = 0.55;

/// The share of the weight of a picture the subject is taken to cover.
///
/// The parts that carry this share of the weight are the subject.
const SUBJECT_SHARE: f64 = 0.55;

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
/// The cells are the parts of the picture the cues are measured over. The
/// picture is measured on this grid and never on its own pixels, so the cost
/// of the reframe does not grow with the size of the recording.
fn build_grid(
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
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
    let cell = (width / 32).clamp(8, 96);
    let columns = (width + cell - 1) / cell;
    let rows = (height + cell - 1) / cell;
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
                    if (77..=127).contains(&blue) && (133..=173).contains(&red) {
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
    let histogram = luma_histogram(luma, 32);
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
/// The picture is measured on a sample of its pixels, so the cost of the
/// measure does not grow with the size of the recording.
fn luma_histogram(luma: &[u8], bins: usize) -> Vec<u32> {
    let bins = bins.clamp(2, 256);
    let step = (luma.len() / 65_536).max(1);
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
/// The motion cue, the saliency cue and the person cue are added together.
/// A mild centre prior keeps a picture that is busy everywhere from being
/// read as a subject that is nowhere.
fn cell_weights(grid: &Grid, previous: Option<&Grid>) -> Vec<f64> {
    let mut weights = vec![0.0f64; grid.cells()];
    let columns = grid.width as f64;
    let rows = grid.height as f64;
    for row in 0..grid.height {
        for column in 0..grid.width {
            let index = grid.cell(column, row);
            let here = grid.luma[index] as f64;
            let motion = match previous {
                Some(previous) => (here - previous.luma[index] as f64).abs() / 255.0,
                None => 0.0,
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
            let prior = 0.70 + 0.30 * (-(dx * dx + dy * dy) * 4.0).exp();
            weights[index] = (motion * 1.0 + saliency * 0.70 + person * 1.80) * prior;
        }
    }
    weights
}

/// The subject the weights point at.
///
/// The parts of the picture that carry the greater share of the weight are
/// the subject. The centre of the subject is the weighted middle of every
/// part of the picture, which moves gently, and its size is the box the
/// chosen parts fill.
fn subject_of(weights: &[f64], grid: &Grid) -> Subject {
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
    for index in order {
        taken += weights[index];
        let column = index % grid.width;
        let row = index / grid.width;
        min_column = min_column.min(column);
        max_column = max_column.max(column);
        min_row = min_row.min(row);
        max_row = max_row.max(row);
        if taken >= total * SUBJECT_SHARE {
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
        let followed = (
            followed.0 + (measured.0 - followed.0) * speed.clamp(0.02, 1.0),
            followed.1 + (measured.1 - followed.1) * speed.clamp(0.02, 1.0),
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
/// only as far as the subject needs, and never past the share that would make
/// it shake. The cut is placed so the subject sits in the middle of it, and
/// it never leaves the picture.
fn plan_crop(
    shape: (u32, u32),
    source_width: usize,
    source_height: usize,
    center: (f64, f64),
    subject: (f64, f64),
    margin: f64,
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
    let share = if widest > 0.0 && tallest > 0.0 {
        (needed_width / widest)
            .max(needed_height / tallest)
            .clamp(TIGHTEST_SHARE, 1.0)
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
            return Ok(ReframePlan::Filled);
        }
        let grid = build_grid(luma, cb, cr, width, height)?;
        let chapters = scene_chapters::ChapterSettings::default();
        let cut = match &self.grid {
            Some(previous) => {
                let distance =
                    scene_chapters::histogram_distance(&previous.histogram, &grid.histogram);
                let changed = scene_chapters::changed_block_percent(
                    &previous.luma,
                    &grid.luma,
                    u32::from(chapters.block_change_level),
                );
                distance >= chapters.cut_distance_percent
                    || changed >= chapters.cut_change_percent
            }
            None => false,
        };
        if cut {
            self.report.cuts += 1;
        }
        let weights = cell_weights(&grid, self.grid.as_ref());
        let subject = subject_of(&weights, &grid);
        let center = self.tracker.update(
            subject.center,
            self.settings.smoothing,
            self.settings.tracking_speed,
            cut,
        );
        self.grid = Some(grid);
        let shape = self.report.shape;
        let crop = match manual_crop(
            &self.settings,
            self.time_ms(),
            shape,
            width,
            height,
        ) {
            Some(crop) => crop,
            None => plan_crop(
                shape,
                width,
                height,
                center,
                subject.size,
                self.settings.safe_margin,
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

/// The size the pictures are written at.
///
/// The shape decides the size when the request does not name one. The size is
/// then the widest picture of that shape that fits inside the source, so the
/// picture is never scaled up for nothing and the written picture never
/// carries a bar.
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
    match (settings.output_width, settings.output_height) {
        (0, 0) => {
            let (width, height) = shape_box(
                (aspect.width, aspect.height),
                source_width,
                source_height,
            );
            Ok((width as u32, height as u32))
        }
        (width, 0) => {
            let height = (f64::from(width) / ratio).round() as u32;
            Ok((width.max(2) & !1, height.max(2) & !1))
        }
        (0, height) => {
            let width = (f64::from(height) * ratio).round() as u32;
            Ok((width.max(2) & !1, height.max(2) & !1))
        }
        (width, height) => Ok((width.max(2) & !1, height.max(2) & !1)),
    }
}

/// The shapes the surfaces offer.
///
/// The names are the ones the one-click choices carry, so the panel, the
/// command line and the served tool speak the same words.
pub const ASPECT_CHOICES: [&str; 8] = [
    "9:16", "1:1", "4:5", "16:9", "3:4", "4:3", "21:9", "2:3",
];

/// The ways a picture can fill a shape.
pub const FILL_CHOICES: [&str; 2] = ["crop", "blur"];

/// The fields a reframe request carries.
///
/// A request that names another field is refused by name, so a mistake in the
/// spelling is heard instead of being ignored.
pub const FIELDS: [&str; 10] = [
    "source",
    "output",
    "aspect",
    "fill",
    "tracking_speed",
    "smoothing",
    "safe_margin",
    "output_width",
    "output_height",
    "keyframes",
];

/// The fields a saved default may hold.
///
/// A saved default holds the choices the user made and never a file.
pub const DEFAULT_FIELDS: [&str; 8] = [
    "aspect",
    "fill",
    "tracking_speed",
    "smoothing",
    "safe_margin",
    "output_width",
    "output_height",
    "keyframes",
];

/// Refuse a request that names a field the operation does not read.
fn reject_unknown_fields(value: &Value, allowed: &[&str]) -> R<()> {
    let map = value
        .as_object()
        .ok_or("The reframe takes a JSON object")?;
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

/// Read a whole number the operation holds.
fn whole(value: &Value, name: &str, largest: u64) -> R<Option<u64>> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let number = raw
                .as_u64()
                .ok_or_else(|| format!("The {name} must be a whole number"))?;
            if number > largest {
                return Err(format!("The {name} must not be above {largest}").into());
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

/// Reframe one file and write the result.
fn reframe(options: &Options) -> R<Value> {
    let source = &options.source;
    let output = &options.output;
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
    let (out_width, out_height) = output_size(&settings, source_size)?;
    let frame_rate = if probe.fps.0 == 0 {
        (25, 1)
    } else {
        probe.fps
    };
    let engine = std::rc::Rc::new(std::cell::RefCell::new(Engine::new(
        settings.clone(),
        frame_rate,
    )));
    let shape = engine.borrow().shape();
    let driven = std::rc::Rc::clone(&engine);
    let hook: crate::media_pipeline::ReframeHook =
        Box::new(move |luma, cb, cr, width, height| {
            driven.borrow_mut().decide(luma, cb, cr, width, height)
        });
    let mut progress = |_fraction: f32| Ok(());
    let mut request = crate::media_pipeline::EncodeRequest {
        source,
        output,
        height: out_height,
        bitrate_kbps: 0,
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
    let report = engine.borrow().report().clone();
    // The written file is read back, so the receipt tells the truth about
    // what was kept. The reader that counts the sound tracks and the markers
    // reads MP4 files.
    let written = crate::media_pipeline::mp4::read_tracks(output).ok();
    let audio_tracks = written
        .as_ref()
        .map(|tracks| tracks.iter().filter(|track| track.is_audio()).count());
    let chapters = crate::media_pipeline::mp4::read_chapters(output)
        .ok()
        .map(|markers| markers.len());
    let summary = format!(
        "Reframed to {}  ·  {}x{}  ·  {} pictures",
        settings.aspect.name(),
        out_width,
        out_height,
        report.frames
    );
    Ok(json!({
        "operation": "auto_reframe",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "shape": settings.aspect.name(),
        "aspect": format!("{}:{}", shape.0, shape.1),
        "fill": settings.fill.label(),
        "width": out_width,
        "height": out_height,
        "source_width": source_size.0,
        "source_height": source_size.1,
        "frames": report.frames,
        "cuts": report.cuts,
        "average_tightness": report.average_tightness,
        "audio_tracks": audio_tracks,
        "chapters": chapters,
        "frame_rate": format!("{}:{}", frame_rate.0, frame_rate.1),
        "settings": settings.to_json(),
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
        assert_eq!(Aspect::parse("9:16").unwrap(), Aspect { width: 9, height: 16 });
        assert_eq!(Aspect::parse("9x16").unwrap(), Aspect { width: 9, height: 16 });
        assert_eq!(Aspect::parse("Vertical").unwrap(), Aspect { width: 9, height: 16 });
        assert_eq!(Aspect::parse("Square").unwrap(), Aspect { width: 1, height: 1 });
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
        let crop = plan_crop((9, 16), 1920, 1080, (0.5, 0.5), (1.0, 1.0), 0.08);
        assert_eq!(crop.width, 608);
        assert_eq!(crop.height, 1080);
        assert_eq!(crop.x, 656);
        assert_eq!(crop.y, 0);
    }

    #[test]
    fn a_wider_shape_cuts_the_top_and_the_bottom() {
        let crop = plan_crop((16, 9), 1024, 768, (0.5, 0.5), (1.0, 1.0), 0.08);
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
        let crop = plan_crop((9, 16), 1920, 1080, (0.5, 0.5), (0.2, 0.4), 0.08);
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
        let crop = plan_crop((9, 16), 1920, 1080, (0.0, 0.0), (0.2, 0.4), 0.08);
        assert_eq!(crop.x, 0);
        assert_eq!(crop.y, 0);
        let crop = plan_crop((9, 16), 1920, 1080, (1.0, 1.0), (0.2, 0.4), 0.08);
        assert_eq!(crop.x + crop.width, 1920);
        assert_eq!(crop.y + crop.height, 1080);
    }

    #[test]
    fn a_cut_always_starts_on_an_even_pixel() {
        // A small picture whose centred cut would land on an odd pixel.
        let crop = plan_crop((9, 16), 64, 32, (0.5, 0.5), (1.0, 1.0), 0.08);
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
        let wide = plan_crop((9, 16), 1920, 1080, (0.5, 0.5), (1.0, 1.0), 0.0);
        assert_eq!(wide.width, 608);
        let narrow = plan_crop((9, 16), 1920, 1080, (0.5, 0.5), (0.05, 0.05), 0.0);
        assert!(narrow.width < wide.width);
        assert!(narrow.width as f64 >= 608.0 * TIGHTEST_SHARE - 1.0);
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
        assert!(x > 160, "the subject on the right must sit on the right: {x}");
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
            aspect: Aspect { width: 9, height: 16 },
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (1920, 1080)).unwrap(), (608, 1080));
        let settings = Settings {
            aspect: Aspect { width: 1, height: 1 },
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (1920, 1080)).unwrap(), (1080, 1080));
        let settings = Settings {
            aspect: Aspect { width: 16, height: 9 },
            output_width: 1920,
            output_height: 1080,
            ..Settings::default()
        };
        assert_eq!(output_size(&settings, (1920, 1080)).unwrap(), (1920, 1080));
    }

    #[test]
    fn the_settings_round_trip_through_their_plain_form() {
        let mut settings = Settings::default();
        settings.aspect = Aspect { width: 4, height: 5 };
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
        assert_eq!(options.settings.aspect, Aspect { width: 4, height: 5 });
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
        assert_eq!(defaults.settings.aspect, Aspect { width: 1, height: 1 });
    }

    #[test]
    fn the_saved_defaults_are_held_to_their_bounds() {
        assert!(validate_defaults(&json!({})).is_ok());
        assert!(validate_defaults(&json!({ "aspect": "9:16" })).is_ok());
        assert!(validate_defaults(&json!({ "aspect": "wide" })).is_err());
        assert!(validate_defaults(&json!({ "fill": "stretch" })).is_err());
        assert!(validate_defaults(&json!({ "tracking_speed": 1.4 })).is_err());
        assert!(validate_defaults(&json!({ "smoothing": -0.1 })).is_err());
        assert!(validate_defaults(&json!({ "safe_margin": 0.6 })).is_err());
        assert!(validate_defaults(&json!({ "output_width": 9000 })).is_err());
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
            "output_width": 9000,
        });
        let error = parse_options(&request, true).expect_err("a width that is too wide is refused");
        assert!(error.contains("output_width"), "{error}");
    }

    #[test]
    fn a_saved_default_that_names_another_field_is_refused() {
        let error = validate_defaults(&json!({ "bogus": 1 })).expect_err("an unknown field is refused");
        assert!(error.contains("unknown field"), "{error}");
        let error = validate_defaults(&json!({ "smoothing": "quick" })).expect_err("a wrong kind is refused");
        assert!(error.contains("smoothing"), "{error}");
    }
}
