//! Rolling-shutter correction for video.
//!
//! A rolling shutter exposes each scanline of a picture at a slightly
//! different instant, so camera motion during the readout shears the picture:
//! vertical edges lean (skew), the lean changes from picture to picture
//! (wobble), and every scanline integrates motion over its own exposure
//! window (partial-exposure distortion). This module measures that distortion
//! on the decoded pictures themselves and warps each scanline back onto a
//! common reference instant.
//!
//! The measurement is two-fold and reads only the real pictures:
//!
//! * the motion of every picture pair, through the shipped optical-flow
//!   estimator in [`crate::time_remap`], reduced to one robust global shift;
//! * the within-picture shear of every picture, by aligning sampled scanlines
//!   to the picture's reference scanline and fitting the displacement profile
//!   with a straight line.
//!
//! The correction removes the measured shear, the temporal wobble of that
//! shear and the partial-exposure offset, each scaled by the correction
//! strength the operator sets. Scan direction is detected from the measured
//! shear and motion or fixed by the operator. Every picture is warped in
//! parallel and the result is written through the shipped clip codecs, so the
//! operation previews and renders through the same pipeline as every other
//! picture operation.
//!
//! Every operational setting is runtime-configurable: the request carries
//! them, the operations widget declares them, and the saved operation default
//! persists them between runs.

use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub type R<T> = Result<T, String>;

/// The actions the operation answers.
pub const ACTIONS: [&str; 3] = ["analyze", "correct", "preview"];
/// The scan directions the operation accepts.
pub const SCAN_DIRECTIONS: [&str; 3] = ["auto", "top_down", "bottom_up"];
/// The border modes the warp fills exposed edges with.
pub const BORDERS: [&str; 3] = ["reflect", "clamp", "crop"];

/// The default output bitrate in kilobits per second.
pub const DEFAULT_BITRATE_KBPS: u32 = 8_000;
/// The default correction strength: the measured shear removed in full.
pub const DEFAULT_CORRECTION_STRENGTH: f64 = 1.0;
/// The default wobble correction strength.
pub const DEFAULT_WOBBLE_STRENGTH: f64 = 0.5;
/// The largest search radius the operator may set.
pub const MAX_SEARCH_RADIUS: i64 = 512;
/// The number of scanlines sampled for the within-picture shear measurement.
const SHEAR_SAMPLE_ROWS: usize = 24;
/// The height the motion estimator works at unless the operator fixes one.
const AUTO_ANALYSIS_HEIGHT: usize = 160;

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// Every knob the rolling-shutter correction runs with. All of them arrive
/// through the request or the saved operation default; none is fixed in code.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The action: `analyze`, `correct` or `preview`.
    pub action: String,
    /// The clip to read.
    pub source: String,
    /// The corrected clip to write.
    pub output: String,
    /// An optional measurement report to write.
    pub report: Option<String>,
    /// How much of the measured distortion to remove.
    pub correction_strength: f64,
    /// How much of the temporal wobble to remove.
    pub wobble_strength: f64,
    /// The scan direction: `auto`, `top_down` or `bottom_up`.
    pub scan_direction: String,
    /// The sensor readout time in milliseconds; zero derives it from the frame
    /// rate.
    pub readout_ms: f64,
    /// The per-scanline exposure window in milliseconds; zero derives it from
    /// the readout time.
    pub exposure_ms: f64,
    /// The temporal smoothing window for the wobble measurement; zero derives
    /// it from the clip length.
    pub smoothing_window: usize,
    /// The search radius the motion and shear estimates measure over; zero
    /// derives it from the picture.
    pub search_radius: u32,
    /// The height the motion estimator works at; zero derives it from the
    /// picture.
    pub analysis_height: usize,
    /// How many times the flow estimate refines each level.
    pub refinements: u32,
    /// The border mode the warp fills exposed edges with.
    pub border: String,
    /// The worker threads the measurement and warp spread across; zero picks
    /// the machine width.
    pub workers: usize,
    /// The output bitrate in kilobits per second.
    pub bitrate_kbps: u32,
    /// The frame the preview action corrects; absent corrects the middle.
    pub frame: Option<usize>,
    /// The timestamp in milliseconds the preview action corrects.
    pub timestamp_ms: Option<f64>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            action: "correct".into(),
            source: String::new(),
            output: String::new(),
            report: None,
            correction_strength: DEFAULT_CORRECTION_STRENGTH,
            wobble_strength: DEFAULT_WOBBLE_STRENGTH,
            scan_direction: "auto".into(),
            readout_ms: 0.0,
            exposure_ms: 0.0,
            smoothing_window: 0,
            search_radius: 0,
            analysis_height: 0,
            refinements: 4,
            border: "reflect".into(),
            workers: 0,
            bitrate_kbps: DEFAULT_BITRATE_KBPS,
            frame: None,
            timestamp_ms: None,
        }
    }
}

/// A request once it has been measured, validated and reduced to settings.
#[derive(Clone, Debug)]
pub struct Request {
    /// The settings the operation runs with.
    pub settings: Settings,
}

fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} is not a finite number")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("{key} carries {text:?}, which is not a number")),
        Some(other) => Err(format!("{key} must be a number, found {other}")),
    }
}

fn count_of_u32(input: &Value, key: &str) -> R<Option<u32>> {
    Ok(number_of(input, key)?
        .map(|value| {
            if value < 0.0 || value.fract() != 0.0 || value > u32::MAX as f64 {
                return Err(format!("{key} carries {value}, which is not a whole count"));
            }
            Ok(value as u32)
        })
        .transpose()?)
}

fn count_of_usize(input: &Value, key: &str) -> R<Option<usize>> {
    Ok(count_of_u32(input, key)?.map(|value| value as usize))
}

fn choice_of<'a>(input: &'a Value, key: &str, allowed: &'a [&'static str]) -> R<Option<&'a str>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            let text = text.trim();
            if allowed.contains(&text) {
                Ok(Some(text))
            } else {
                Err(format!(
                    "{key} carries {text:?}, which is not one of {}",
                    allowed.join(", ")
                ))
            }
        }
        Some(other) => Err(format!("{key} must be a choice, found {other}")),
    }
}

fn path_field(input: &Value, key: &str, required: bool) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => {
            if required {
                Err(format!("Provide {key} with the operation"))
            } else {
                Ok(None)
            }
        }
        Some(Value::String(text)) => {
            let text = text.trim();
            if text.is_empty() {
                if required {
                    Err(format!("{key} is empty"))
                } else {
                    Ok(None)
                }
            } else {
                Ok(Some(text.to_owned()))
            }
        }
        Some(other) => Err(format!("{key} must be a path, found {other}")),
    }
}

fn bounded_strength(input: &Value, key: &str, default: f64, ceiling: f64) -> R<f64> {
    let value = number_of(input, key)?.unwrap_or(default);
    if !value.is_finite() {
        return Err(format!("{key} carries {value}, which is not finite"));
    }
    if value < 0.0 || value > ceiling {
        return Err(format!(
            "{key} carries {value}, which must sit between 0 and {ceiling}"
        ));
    }
    Ok(value)
}

/// Reads and validates every operational field from one request object.
fn read_settings(input: &Value) -> R<Settings> {
    let mut settings = Settings::default();
    if let Some(action) = choice_of(input, "action", &ACTIONS)? {
        settings.action = action.to_owned();
    }
    settings.source = path_field(input, "source", false)?.unwrap_or_default();
    settings.output = path_field(input, "output", false)?.unwrap_or_default();
    settings.report = path_field(input, "report", false)?;
    settings.correction_strength =
        bounded_strength(input, "correction_strength", DEFAULT_CORRECTION_STRENGTH, 4.0)?;
    settings.wobble_strength =
        bounded_strength(input, "wobble_strength", DEFAULT_WOBBLE_STRENGTH, 4.0)?;
    if let Some(direction) = choice_of(input, "scan_direction", &SCAN_DIRECTIONS)? {
        settings.scan_direction = direction.to_owned();
    }
    settings.readout_ms = number_of(input, "readout_ms")?.unwrap_or(0.0).max(0.0);
    settings.exposure_ms = number_of(input, "exposure_ms")?.unwrap_or(0.0).max(0.0);
    settings.smoothing_window = count_of_usize(input, "smoothing_window")?.unwrap_or(0);
    settings.search_radius = count_of_u32(input, "search_radius")?
        .map(|value| {
            if value as i64 > MAX_SEARCH_RADIUS {
                return Err(format!(
                    "search_radius carries {value}, which is above the {MAX_SEARCH_RADIUS} ceiling"
                ));
            }
            Ok(value)
        })
        .transpose()?
        .unwrap_or(0);
    settings.analysis_height = count_of_usize(input, "analysis_height")?.unwrap_or(0);
    settings.refinements = count_of_u32(input, "refinements")?.unwrap_or(4).clamp(1, 8);
    if let Some(border) = choice_of(input, "border", &BORDERS)? {
        settings.border = border.to_owned();
    }
    settings.workers = count_of_usize(input, "workers")?.unwrap_or(0);
    settings.bitrate_kbps = count_of_u32(input, "bitrate_kbps")?.unwrap_or(DEFAULT_BITRATE_KBPS);
    settings.frame = count_of_usize(input, "frame")?;
    settings.timestamp_ms = number_of(input, "timestamp_ms")?;
    Ok(settings)
}

/// Validates one saved operation default: every field it carries must be one
/// of the saved tuning fields, so the request-owned fields and any unknown
/// field are refused.
pub fn validate_defaults(values: &Value) -> R<()> {
    let object = values
        .as_object()
        .ok_or("A saved rolling-shutter default is not an object")?;
    for field in object.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&field.as_str()) {
            return Err(format!(
                "A saved rolling-shutter default carries {field}, which a request supplies"
            ));
        }
    }
    let _ = read_settings(values)?;
    Ok(())
}

/// Measures, validates and reduces one request to its settings.
pub fn validate_request(input: &Value) -> R<Request> {
    let settings = read_settings(input)?;
    if settings.source.is_empty() {
        return Err("Provide source with the operation".into());
    }
    if settings.output.is_empty() && settings.action == "correct" {
        return Err("Provide output with the operation, or use the analyze or preview action".into());
    }
    Ok(Request { settings })
}

// ---------------------------------------------------------------------------
// Memory budget lease
// ---------------------------------------------------------------------------

/// A share of the memory budget the operation holds for its whole run. The
/// share is released when the lease drops, so a refused or failed run never
/// leaves the budget charged.
struct BudgetLease(String);

impl Drop for BudgetLease {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let _ = crate::memory_budget::unload_shared(&self.0);
        }
    }
}

/// Charges `bytes` of resident memory to the shared budget for the lifetime of
/// the returned lease.
fn reserve_budget(bytes: u64) -> R<BudgetLease> {
    if bytes == 0 {
        return Ok(BudgetLease(String::new()));
    }
    static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);
    let id = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = format!("rolling_shutter:{id}");
    let fresh = crate::memory_budget::measure();
    {
        let mut ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ledger.refresh_host_capacity(fresh);
        ledger
            .load(&name, bytes, 0)
            .map(|_| ())
            .map_err(|failure| {
                format!(
                    "Rolling-shutter correction needs {} bytes of resident memory and the memory budget allows {}",
                    failure.system_bytes, failure.ceiling
                )
            })?;
        ledger.pin(&name);
    }
    Ok(BudgetLease(name))
}

// ---------------------------------------------------------------------------
// Picture helpers
// ---------------------------------------------------------------------------

/// Full-range luma of every pixel of one RGB24 picture.
fn rgb24_luma(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut luma = vec![0u8; width.saturating_mul(height)];
    for (index, luma_pixel) in luma.iter_mut().enumerate() {
        let base = index * 3;
        if base + 2 >= rgb.len() {
            break;
        }
        let red = u32::from(rgb[base]);
        let green = u32::from(rgb[base + 1]);
        let blue = u32::from(rgb[base + 2]);
        *luma_pixel = ((77 * red + 150 * green + 29 * blue) >> 8) as u8;
    }
    luma
}

/// Box-average downsample of one RGB24 picture by an integer scale.
fn downscale_rgb24(
    rgb: &[u8],
    width: usize,
    height: usize,
    scale: usize,
) -> (Vec<u8>, usize, usize) {
    let scale = scale.max(1);
    let out_width = width.div_ceil(scale);
    let out_height = height.div_ceil(scale);
    let mut out = vec![0u8; out_width * out_height * 3];
    for oy in 0..out_height {
        for ox in 0..out_width {
            let mut total = [0u32; 3];
            let mut count = 0u32;
            for y in (oy * scale)..((oy + 1) * scale).min(height) {
                for x in (ox * scale)..((ox + 1) * scale).min(width) {
                    let base = (y * width + x) * 3;
                    if base + 2 >= rgb.len() {
                        continue;
                    }
                    total[0] += u32::from(rgb[base]);
                    total[1] += u32::from(rgb[base + 1]);
                    total[2] += u32::from(rgb[base + 2]);
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let base = (oy * out_width + ox) * 3;
            for channel in 0..3 {
                out[base + channel] = (total[channel] / count) as u8;
            }
        }
    }
    (out, out_width, out_height)
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// Runs `body` over `0..total` on up to `workers` threads and returns the
/// results in index order.
fn parallel_map<T, F>(total: usize, workers: usize, body: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if total == 0 {
        return Vec::new();
    }
    let workers = workers.clamp(1, total);
    let chunk = total.div_ceil(workers);
    let body = &body;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut start = 0;
        while start < total {
            let end = (start + chunk).min(total);
            handles.push(scope.spawn(move || (start..end).map(|index| body(index)).collect::<Vec<T>>()));
            start = end;
        }
        let mut out = Vec::with_capacity(total);
        for handle in handles {
            out.extend(handle.join().expect("a rolling-shutter thread panicked"));
        }
        out
    })
}

// ---------------------------------------------------------------------------
// Within-picture shear measurement
// ---------------------------------------------------------------------------

/// The within-picture shear of one picture: the per-scanline displacement the
/// rolling shutter introduced, measured against the picture's reference
/// scanline.
#[derive(Clone, Debug)]
pub struct ShearMeasurement {
    /// The fitted displacement gradient across the picture, in pixels per
    /// scanline.
    pub slope: f64,
    /// The total displacement from the first to the last scanline, in pixels.
    pub total: f64,
    /// How well the scanlines aligned, between zero and one.
    pub confidence: f64,
    /// The scanline the displacement is measured against.
    pub reference_row: usize,
}

/// The horizontal shift, in pixels, that best aligns one scanline to another,
/// together with how confidently it aligned.
fn align_scanline(luma: &[u8], width: usize, row: usize, reference: usize, search: i32) -> (f64, f64) {
    let row_start = row * width;
    let reference_start = reference * width;
    let mut best_shift = 0i32;
    let mut best_sad = i64::MAX;
    let mut zero_sad = 0i64;
    for shift in -search..=search {
        let low = shift.max(0) as usize;
        let high = (width as i32 + shift).clamp(0, width as i32) as usize;
        let mut sad = 0i64;
        for x in low..high {
            let source = (x as i32 - shift) as usize;
            sad += (i64::from(luma[row_start + x]) - i64::from(luma[reference_start + source])).abs();
        }
        if shift == 0 {
            zero_sad = sad;
        }
        if sad < best_sad {
            best_sad = sad;
            best_shift = shift;
        }
    }
    let baseline = zero_sad.max(1) as f64;
    let confidence = ((baseline - best_sad as f64) / baseline).clamp(0.0, 1.0);
    (best_shift as f64, confidence)
}

/// Measures the within-picture shear of one luma plane by aligning sampled
/// scanlines to the reference scanline and fitting the displacement profile
/// with a straight line through that scanline.
fn measure_shear(
    luma: &[u8],
    width: usize,
    height: usize,
    search: i32,
    reference_row: usize,
) -> ShearMeasurement {
    let height = height.max(1);
    let reference_row = reference_row.min(height - 1);
    let samples = height.min(SHEAR_SAMPLE_ROWS).max(2);
    let step = if height > samples {
        (height - 1) as f64 / (samples - 1) as f64
    } else {
        1.0
    };
    let mut rows: Vec<usize> = Vec::with_capacity(samples);
    let mut seen = std::collections::BTreeSet::new();
    for index in 0..samples {
        let row = ((index as f64 * step).round() as usize).min(height - 1);
        if seen.insert(row) {
            rows.push(row);
        }
    }
    if !seen.contains(&reference_row) {
        rows.push(reference_row);
    }
    let mut sum_xx = 0.0;
    let mut sum_xy = 0.0;
    let mut confidence_sum = 0.0;
    for &row in &rows {
        let (shift, confidence) = align_scanline(luma, width, row, reference_row, search);
        let centre = row as f64 - reference_row as f64;
        let weight = (confidence + 0.05).max(0.0);
        sum_xx += weight * centre * centre;
        sum_xy += weight * centre * shift;
        confidence_sum += confidence;
    }
    // The reference scanline is displaced by definition, so the fit carries no
    // intercept: the line runs through the origin at the reference scanline.
    let slope = if sum_xx > 0.0 { sum_xy / sum_xx } else { 0.0 };
    let total = slope * (height as f64 - 1.0);
    let confidence = confidence_sum / rows.len().max(1) as f64;
    ShearMeasurement {
        slope,
        total,
        confidence,
        reference_row,
    }
}

// ---------------------------------------------------------------------------
// Inter-picture motion, through the shipped optical-flow estimator
// ---------------------------------------------------------------------------

/// The measured global motion of one picture pair, in full-picture pixels.
#[derive(Clone, Copy, Debug)]
struct PairMotion {
    /// The global horizontal shift, in pixels.
    horizontal: f64,
    /// The global vertical shift, in pixels.
    vertical: f64,
}

/// Measures the motion of one picture pair with the shipped optical-flow
/// estimator, working at the analysis resolution and returning shifts in
/// full-picture pixels.
fn measure_pair(
    first: &[u8],
    second: &[u8],
    width: usize,
    height: usize,
    analysis_height: usize,
    search_radius: u32,
    refinements: u32,
) -> R<PairMotion> {
    let target = if analysis_height == 0 {
        AUTO_ANALYSIS_HEIGHT
    } else {
        analysis_height
    };
    let scale = if target >= height { 1 } else { height.div_ceil(target) };
    let (first_small, small_width, small_height) = if scale > 1 {
        downscale_rgb24(first, width, height, scale)
    } else {
        (first.to_vec(), width, height)
    };
    let (second_small, _, _) = if scale > 1 {
        downscale_rgb24(second, width, height, scale)
    } else {
        (second.to_vec(), width, height)
    };
    let first_picture =
        crate::time_remap::Picture::from_rgb24(small_width, small_height, &first_small)
            .map_err(|e| e.to_string())?;
    let second_picture =
        crate::time_remap::Picture::from_rgb24(small_width, small_height, &second_small)
            .map_err(|e| e.to_string())?;
    let smaller = (small_width.min(small_height).max(1)) as u32;
    let window = ((smaller / 16).max(2)).min(64);
    let search = if search_radius > 0 {
        search_radius.max(window)
    } else {
        ((smaller / 4).max(window)).min(96)
    };
    let motion_settings = crate::time_remap::MotionSettings {
        search_radius: search,
        window_radius: window,
        refinements,
    };
    let flow =
        crate::time_remap::estimate_motion(&first_picture, &second_picture, motion_settings)
            .map_err(|e| e.to_string())?;
    let flow_width = flow.width() as usize;
    let flow_height = flow.height() as usize;
    let mut horizontal = Vec::with_capacity(flow_width * flow_height);
    let mut vertical = Vec::with_capacity(flow_width * flow_height);
    for y in 0..flow_height {
        for x in 0..flow_width {
            if let Some((shift_x, shift_y)) = flow.at(x as u32, y as u32) {
                horizontal.push(shift_x);
                vertical.push(shift_y);
            }
        }
    }
    let global_horizontal = median(&mut horizontal) * scale as f64;
    let global_vertical = median(&mut vertical) * scale as f64;
    Ok(PairMotion {
        horizontal: global_horizontal,
        vertical: global_vertical,
    })
}

// ---------------------------------------------------------------------------
// The warp
// ---------------------------------------------------------------------------

/// The border mode the warp fills exposed edges with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Border {
    Reflect,
    Clamp,
    Crop,
}

fn border_of(name: &str) -> Border {
    match name {
        "clamp" => Border::Clamp,
        "crop" => Border::Crop,
        _ => Border::Reflect,
    }
}

fn fold(value: f64, extent: f64, border: Border) -> f64 {
    match border {
        Border::Clamp | Border::Crop => value.clamp(0.0, extent),
        Border::Reflect => {
            if extent <= 0.0 {
                return 0.0;
            }
            let span = extent * 2.0;
            let mut folded = value.rem_euclid(span);
            if folded > extent {
                folded = span - folded;
            }
            folded
        }
    }
}

fn sample_bilinear(
    source: &[u8],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    border: Border,
) -> [u8; 3] {
    let extent_x = (width as f64 - 1.0).max(0.0);
    let extent_y = (height as f64 - 1.0).max(0.0);
    let x = fold(x, extent_x, border);
    let y = fold(y, extent_y, border);
    let left = (x.floor() as usize).min(width - 1);
    let top = (y.floor() as usize).min(height - 1);
    let share_x = x - left as f64;
    let share_y = y - top as f64;
    let right = (left + 1).min(width - 1);
    let bottom = (top + 1).min(height - 1);
    let mut accumulator = [0f64; 3];
    for (row_index, row_share) in [(top, 1.0 - share_y), (bottom, share_y)] {
        for (column_index, column_share) in [(left, 1.0 - share_x), (right, share_x)] {
            let weight = row_share * column_share;
            let base = (row_index * width + column_index) * 3;
            if base + 2 >= source.len() {
                continue;
            }
            for channel in 0..3 {
                accumulator[channel] += f64::from(source[base + channel]) * weight;
            }
        }
    }
    let mut out = [0u8; 3];
    for channel in 0..3 {
        out[channel] = accumulator[channel].round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Warps one picture through its per-scanline displacement into `destination`.
fn warp_frame(
    source: &[u8],
    width: usize,
    height: usize,
    destination: &mut [u8],
    row_dx: &[f64],
    row_dy: &[f64],
    border: Border,
) {
    for y in 0..height {
        let dx = row_dx.get(y).copied().unwrap_or(0.0);
        let dy = row_dy.get(y).copied().unwrap_or(0.0);
        let row = y * width * 3;
        for x in 0..width {
            let pixel = sample_bilinear(
                source,
                width,
                height,
                x as f64 + dx,
                y as f64 + dy,
                border,
            );
            destination[row + x * 3] = pixel[0];
            destination[row + x * 3 + 1] = pixel[1];
            destination[row + x * 3 + 2] = pixel[2];
        }
    }
}

// ---------------------------------------------------------------------------
// The correction plan
// ---------------------------------------------------------------------------

/// The per-picture correction the measurement produces.
#[derive(Clone, Debug)]
struct PictureCorrection {
    /// The per-scanline horizontal displacement applied to the picture.
    row_dx: Vec<f64>,
    /// The per-scanline vertical displacement applied to the picture.
    row_dy: Vec<f64>,
}

fn resolve_workers(workers: usize, pictures: usize) -> usize {
    let machine =
        std::thread::available_parallelism().map(|count| count.get()).unwrap_or(1);
    workers.clamp(1, machine.max(1)).min(pictures.max(1)).max(1)
}

fn search_radius_for(settings: &Settings, height: usize) -> i32 {
    if settings.search_radius > 0 {
        settings.search_radius as i32
    } else {
        ((height as f64 / 8.0).ceil() as i32).clamp(8, 96)
    }
}

fn moving_average(values: &[f64], window: usize) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    let window = window.clamp(1, values.len());
    let half = window / 2;
    values
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let low = index.saturating_sub(half);
            let high = (index + half + 1).min(values.len());
            let slice = &values[low..high];
            slice.iter().sum::<f64>() / slice.len() as f64
        })
        .collect()
}

/// Builds the measurement and the correction plan for a whole clip.
fn plan_clip(
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    fps: (u32, u32),
    settings: &Settings,
) -> R<(Vec<ShearMeasurement>, Vec<PairMotion>, Vec<PictureCorrection>)> {
    let frame_count = frames.len();
    if frame_count == 0 {
        return Err("The clip holds no pictures".into());
    }
    let workers = resolve_workers(settings.workers, frame_count);
    let search = search_radius_for(settings, height);
    let reference_row = match settings.scan_direction.as_str() {
        "top_down" => 0,
        "bottom_up" => height - 1,
        _ => height / 2,
    };

    // Pass one, part A: the within-picture shear of every picture. Each thread
    // measures the pictures it owns.
    let shears: Vec<ShearMeasurement> = parallel_map(frame_count, workers, |index| {
        let luma = rgb24_luma(&frames[index], width, height);
        measure_shear(&luma, width, height, search, reference_row)
    });

    // Pass one, part B: the motion of every picture pair, through the shipped
    // optical-flow estimator.
    let pair_count = frame_count.saturating_sub(1);
    let motions: Vec<PairMotion> = parallel_map(pair_count, workers, |index| {
        measure_pair(
            &frames[index],
            &frames[index + 1],
            width,
            height,
            settings.analysis_height,
            settings.search_radius,
            settings.refinements,
        )
        .unwrap_or(PairMotion {
            horizontal: 0.0,
            vertical: 0.0,
        })
    });

    // The temporal smoothing window for the wobble measurement.
    let smoothing = if settings.smoothing_window > 0 {
        settings.smoothing_window
    } else {
        (frame_count / 4).clamp(1, 9)
    };
    let shear_series: Vec<f64> = shears.iter().map(|shear| shear.total).collect();
    let smoothed_shear = moving_average(&shear_series, smoothing);
    let motion_series: Vec<f64> = motions.iter().map(|motion| motion.horizontal).collect();
    let smoothed_motion = moving_average(&motion_series, smoothing);

    // The scan direction the measurement reports when the operator left it to
    // auto: the sign of the shear against the sign of the motion.
    let detected_direction = detect_scan_direction(&shear_series, &motion_series);

    let frame_interval_ms =
        1000.0 * f64::from(fps.1.max(1)) / f64::from(fps.0.max(1));
    let readout_ms = if settings.readout_ms > 0.0 {
        settings.readout_ms
    } else {
        // Derive the readout from the frame rate: a tenth of a picture interval
        // is a typical sensor readout.
        frame_interval_ms / 10.0
    };
    let exposure_ms = if settings.exposure_ms > 0.0 {
        settings.exposure_ms
    } else {
        readout_ms / height.max(1) as f64
    };

    // Pass two: the per-picture correction. The skew removes the measured
    // within-picture shear, the wobble removes the temporal residual of that
    // shear, and the partial-exposure term removes the offset the exposure
    // window leaves against the measured motion.
    let motion_for = |index: usize| -> f64 {
        if motions.is_empty() {
            return 0.0;
        }
        motions[index.min(motions.len() - 1)].horizontal
    };
    let motion_residual_for = |index: usize| -> f64 {
        if smoothed_motion.is_empty() {
            return 0.0;
        }
        motion_for(index) - smoothed_motion[index.min(smoothed_motion.len() - 1)]
    };

    let mut corrections: Vec<PictureCorrection> = Vec::with_capacity(frame_count);
    for index in 0..frame_count {
        let scan_direction = match settings.scan_direction.as_str() {
            "auto" => detected_direction.clone(),
            other => other.to_owned(),
        };
        let scan_sign = if scan_direction == "bottom_up" { -1.0 } else { 1.0 };
        let wobble_residual = shear_series[index] - smoothed_shear[index];
        let motion = motion_for(index);
        let motion_residual = motion_residual_for(index);
        // The shift the scene travels during one scanline's exposure window.
        let exposure_shift = motion / frame_interval_ms * exposure_ms;
        let mut row_dx = vec![0.0f64; height];
        let mut row_dy = vec![0.0f64; height];
        for y in 0..height {
            let ramp = y as f64 / (height.max(1) - 1) as f64 - 0.5;
            let displacement = shears[index].slope * (y as f64 - reference_row as f64);
            let skew = settings.correction_strength * displacement;
            let wobble = settings.wobble_strength * wobble_residual * ramp * scan_sign;
            let exposure =
                settings.correction_strength * exposure_shift * ramp * scan_sign;
            let vertical_wobble = settings.wobble_strength * motion_residual * ramp * 0.5;
            row_dx[y] = -(skew + wobble + exposure);
            row_dy[y] = -vertical_wobble;
        }
        corrections.push(PictureCorrection { row_dx, row_dy });
    }
    Ok((shears, motions, corrections))
}

fn detect_scan_direction(shears: &[f64], motions: &[f64]) -> String {
    let mut score = 0.0;
    for (shear, motion) in shears.iter().zip(motions.iter()) {
        if motion.abs() > 0.01 {
            score += shear.signum() * motion.signum();
        }
    }
    if score < 0.0 {
        "bottom_up".to_owned()
    } else {
        "top_down".to_owned()
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs the rolling-shutter correction over one request.
pub fn operation(input: &Value) -> R<Value> {
    let request = validate_request(input)?;
    let settings = request.settings;
    let source = Path::new(&settings.source);
    let clip = crate::footage::read(source)
        .map_err(|e| format!("Could not read {}: {e}", settings.source))?;
    let width = clip.width;
    let height = clip.height;
    if width == 0 || height == 0 || clip.frames.is_empty() {
        return Err("The clip holds no pictures".into());
    }
    let frame_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture size overflows")?;
    let _lease = reserve_budget(
        (frame_bytes
            .saturating_mul(clip.frames.len())
            .saturating_mul(2)) as u64,
    )?;

    let (shears, motions, corrections) =
        plan_clip(&clip.frames, width, height, clip.fps, &settings)?;
    let search = search_radius_for(&settings, height);

    match settings.action.as_str() {
        "analyze" => {
            let report = measurement_report(
                &settings,
                width,
                height,
                clip.fps,
                &shears,
                &motions,
                &[],
                None,
            );
            write_report(&settings.report, &report)?;
            Ok(report)
        }
        "preview" => {
            let index = preview_index(&settings, clip.frames.len(), clip.fps)?;
            let mut destination = vec![0u8; frame_bytes];
            warp_frame(
                &clip.frames[index],
                width,
                height,
                &mut destination,
                &corrections[index].row_dx,
                &corrections[index].row_dy,
                border_of(&settings.border),
            );
            let preview_path = preview_path(&settings)?;
            write_ppm(Path::new(&preview_path), width, height, &destination)?;
            let corrected_shear = measure_shear(
                &rgb24_luma(&destination, width, height),
                width,
                height,
                search,
                shears[index].reference_row,
            );
            let report = measurement_report(
                &settings,
                width,
                height,
                clip.fps,
                &shears,
                &motions,
                &[corrected_shear.total],
                Some(&preview_path),
            );
            write_report(&settings.report, &report)?;
            Ok(report)
        }
        _ => {
            // correct: warp every picture in parallel and write the clip.
            let workers = resolve_workers(settings.workers, clip.frames.len());
            let border = border_of(&settings.border);
            let frames_ref = &clip.frames;
            let corrections_ref = &corrections;
            let warped = parallel_map(clip.frames.len(), workers, |index| {
                let mut destination = vec![0u8; frame_bytes];
                warp_frame(
                    &frames_ref[index],
                    width,
                    height,
                    &mut destination,
                    &corrections_ref[index].row_dx,
                    &corrections_ref[index].row_dy,
                    border,
                );
                destination
            });
            let output = Path::new(&settings.output);
            let mut corrected = clip.clone();
            corrected.frames = warped;
            crate::footage::write(output, &corrected, settings.bitrate_kbps)
                .map_err(|e| format!("Could not write {}: {e}", settings.output))?;
            // Re-read the written clip and measure its shear again, so the
            // report carries the distortion the delivered file actually holds.
            let written = crate::footage::read(output)
                .map_err(|e| format!("Could not re-read {}: {e}", settings.output))?;
            let output_shear = written
                .frames
                .iter()
                .map(|frame| {
                    measure_shear(
                        &rgb24_luma(frame, width, height),
                        width,
                        height,
                        search,
                        height / 2,
                    )
                    .total
                    .abs()
                })
                .fold(0.0f64, f64::max);
            let report = measurement_report(
                &settings,
                width,
                height,
                clip.fps,
                &shears,
                &motions,
                &[output_shear],
                Some(&settings.output),
            );
            write_report(&settings.report, &report)?;
            Ok(report)
        }
    }
}

fn preview_index(settings: &Settings, frame_count: usize, fps: (u32, u32)) -> R<usize> {
    if let Some(frame) = settings.frame {
        return Ok(frame.min(frame_count.saturating_sub(1)));
    }
    if let Some(timestamp_ms) = settings.timestamp_ms {
        let frame_rate = f64::from(fps.0.max(1)) / f64::from(fps.1.max(1));
        let frame = (timestamp_ms / 1000.0 * frame_rate).round();
        return Ok(frame.max(0.0) as usize);
    }
    Ok(frame_count / 2)
}

fn preview_path(settings: &Settings) -> R<String> {
    if !settings.output.is_empty() {
        let path = Path::new(&settings.output);
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("preview");
        let parent = path.parent().unwrap_or(Path::new("."));
        return Ok(parent.join(format!("{stem}.preview.ppm")).to_string_lossy().into_owned());
    }
    Ok("rolling-shutter.preview.ppm".into())
}

fn write_report(path: &Option<String>, report: &Value) -> R<()> {
    if let Some(path) = path {
        std::fs::write(path, serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?)
            .map_err(|e| format!("Could not write the report {path}: {e}"))?;
    }
    Ok(())
}

fn write_ppm(path: &Path, width: usize, height: usize, rgb: &[u8]) -> R<()> {
    let end = rgb.len().min(width * height * 3);
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    bytes.extend_from_slice(&rgb[..end]);
    std::fs::write(path, bytes).map_err(|e| format!("Could not write {}: {e}", path.display()))
}

fn measurement_report(
    settings: &Settings,
    width: usize,
    height: usize,
    fps: (u32, u32),
    shears: &[ShearMeasurement],
    motions: &[PairMotion],
    output_shears: &[f64],
    preview: Option<&str>,
) -> Value {
    let input_shear = shears
        .iter()
        .map(|shear| shear.total.abs())
        .fold(0.0f64, f64::max);
    let mean_confidence = if shears.is_empty() {
        0.0
    } else {
        shears.iter().map(|shear| shear.confidence).sum::<f64>() / shears.len() as f64
    };
    let mean_motion = if motions.is_empty() {
        0.0
    } else {
        motions.iter().map(|motion| motion.horizontal.abs()).sum::<f64>() / motions.len() as f64
    };
    let mean_vertical_motion = if motions.is_empty() {
        0.0
    } else {
        motions.iter().map(|motion| motion.vertical.abs()).sum::<f64>() / motions.len() as f64
    };
    let frame_interval_ms = 1000.0 * f64::from(fps.1.max(1)) / f64::from(fps.0.max(1));
    let readout_ms = if settings.readout_ms > 0.0 {
        settings.readout_ms
    } else {
        frame_interval_ms / 10.0
    };
    let scan_direction = if settings.scan_direction == "auto" {
        detect_scan_direction(
            &shears.iter().map(|shear| shear.total).collect::<Vec<_>>(),
            &motions.iter().map(|motion| motion.horizontal).collect::<Vec<_>>(),
        )
    } else {
        settings.scan_direction.clone()
    };
    let mut report = json!({
        "operation": "rolling_shutter",
        "action": settings.action,
        "source": settings.source,
        "width": width,
        "height": height,
        "fps": [fps.0, fps.1],
        "frames": shears.len(),
        "correction_strength": settings.correction_strength,
        "wobble_strength": settings.wobble_strength,
        "scan_direction": scan_direction,
        "scan_direction_setting": settings.scan_direction,
        "readout_ms": readout_ms,
        "measurement": {
            "input_shear_pixels": input_shear,
            "output_shear_pixels": output_shears.first().copied().unwrap_or(input_shear),
            "mean_motion_pixels": mean_motion,
            "mean_vertical_motion_pixels": mean_vertical_motion,
            "mean_confidence": mean_confidence,
            "per_picture_shear": shears.iter().map(|shear| shear.total).collect::<Vec<_>>(),
            "per_picture_motion": motions.iter().map(|motion| motion.horizontal).collect::<Vec<_>>(),
        },
    });
    if let Some(preview) = preview {
        report["preview"] = json!(preview);
    }
    if !settings.output.is_empty() {
        report["output"] = json!(settings.output);
        report["saved"] = json!(settings.output);
        report["video_frames"] = json!(shears.len());
    }
    report
}

/// The fields a saved rolling-shutter default may carry.
pub const SAVED_DEFAULT_FIELDS: [&str; 12] = [
    "correction_strength",
    "wobble_strength",
    "scan_direction",
    "readout_ms",
    "exposure_ms",
    "smoothing_window",
    "search_radius",
    "analysis_height",
    "refinements",
    "border",
    "workers",
    "bitrate_kbps",
];