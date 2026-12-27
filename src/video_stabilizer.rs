//! Two-pass video stabilisation with rolling-shutter compensation.
//!
//! Pass one measures the motion between every pair of consecutive pictures
//! with two in-house estimators: a whitened phase correlation on an
//! iterative radix-2 fast Fourier transform, and a block-matching search
//! over a sum-of-absolute-differences surface with median and inlier
//! refinement. The winning estimate per pair feeds a camera path that a
//! endpoint-clamped moving average smooths; the difference between the raw
//! path and the smoothed path is the per-picture correction. Pass two warps
//! every picture through the correction with a bilinear resampler, in one of
//! three border modes (crop, zoom, mirror), and optionally compensates the
//! rolling-shutter shear of each scanline with the measured inter-picture
//! motion and the configured sensor readout time.
//!
//! The module owns the estimation, path, smoothing, correction and warp
//! computation. Container reading and program writing are supplied by the
//! host through [`register_host`], which keeps this file dependent only on
//! the shared memory budget, the standard library and the JSON value type.

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

/// The result of an operation that can fail.
type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// Host-supplied media services
// ---------------------------------------------------------------------------

/// One decoded audio track carried from the source to the written program.
#[derive(Debug, Clone)]
pub struct HostAudioTrack {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
    pub language: [u8; 3],
    pub name: String,
}

/// A decoded picture program ready for stabilisation.
#[derive(Debug, Clone)]
pub struct StabilizationClip {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    /// RGB24 pictures, `width * height * 3` bytes each.
    pub frames: Vec<Vec<u8>>,
    pub audio: Vec<HostAudioTrack>,
}

/// Stabilised RGB24 pictures handed to the host for encoding and writing.
#[derive(Debug, Clone)]
pub struct StabilizedVideo {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: Vec<Vec<u8>>,
}

/// Reads a source path into a decoded clip.
pub type ClipReaderFn = fn(&Path) -> R<StabilizationClip>;

/// Encodes and writes a stabilised program to the destination path.
pub type ProgramWriterFn =
    fn(&Path, &StabilizedVideo, &[HostAudioTrack], u32, u32) -> R<()>;

static CLIP_READER: OnceLock<ClipReaderFn> = OnceLock::new();
static PROGRAM_WRITER: OnceLock<ProgramWriterFn> = OnceLock::new();

/// Registers the host media services the operation runs through.
pub fn register_host(reader: ClipReaderFn, writer: ProgramWriterFn) {
    let _ = CLIP_READER.set(reader);
    let _ = PROGRAM_WRITER.set(writer);
}

fn clip_reader() -> R<ClipReaderFn> {
    CLIP_READER
        .get()
        .copied()
        .ok_or_else(|| "The video stabilisation operation has no clip reader registered".to_owned())
}

fn program_writer() -> R<ProgramWriterFn> {
    PROGRAM_WRITER
        .get()
        .copied()
        .ok_or_else(|| "The video stabilisation operation has no program writer registered".to_owned())
}

// ---------------------------------------------------------------------------
// Operation surface
// ---------------------------------------------------------------------------

/// Every field the operation reads.
const FIELDS: [&str; 15] = [
    "source",
    "output",
    "smoothing_window",
    "strength",
    "max_shift",
    "border",
    "rolling_shutter",
    "readout_ms",
    "estimator",
    "block_size",
    "search_range",
    "estimator_scale",
    "workers",
    "bitrate_kbps",
    "audio_bitrate_kbps",
];

/// The fields a saved default may carry.
const DEFAULT_FIELDS: [&str; 13] = [
    "smoothing_window",
    "strength",
    "max_shift",
    "border",
    "rolling_shutter",
    "readout_ms",
    "estimator",
    "block_size",
    "search_range",
    "estimator_scale",
    "workers",
    "bitrate_kbps",
    "audio_bitrate_kbps",
];

/// The fields only a request may carry.
const REQUEST_ONLY_DEFAULT_FIELDS: [&str; 2] = ["source", "output"];

/// The container extensions the operation writes.
const OUTPUT_EXTENSIONS: [&str; 3] = ["mp4", "mov", "mkv"];

/// The estimators the estimator field accepts.
const ESTIMATORS: [&str; 3] = ["phase", "block", "both"];

/// The border modes the border field accepts.
const BORDERS: [&str; 3] = ["crop", "zoom", "mirror"];

const DEFAULT_SMOOTHING_WINDOW: usize = 31;
const DEFAULT_STRENGTH: f64 = 1.0;
const DEFAULT_MAX_SHIFT: f64 = 24.0;
const DEFAULT_READOUT_MS: f64 = 16.0;
const DEFAULT_BLOCK_SIZE: usize = 32;
const DEFAULT_SEARCH_RANGE: usize = 16;
const DEFAULT_ESTIMATOR_SCALE: usize = 1;
const DEFAULT_BITRATE_KBPS: u32 = 4000;
const DEFAULT_AUDIO_BITRATE_KBPS: u32 = 0;

/// The worker ceiling of the standard and performance resource modes. The
/// performance mode lifts it to the measured core count and the uncapped
/// mode removes the bound entirely.
const MAX_WORKERS: usize = 8;

/// The smallest picture edge the resampler and encoder both accept.
const MIN_PICTURE_EDGE: usize = 16;

/// The smallest working edge an estimator scale may leave.
const MIN_WORKING_EDGE: usize = 8;

/// The rate of the silent track synthesized for a video-only source.
const SILENT_AUDIO_SAMPLE_RATE: u32 = 48000;

/// The motion estimator selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Estimator {
    Phase,
    Block,
    Both,
}

/// The border mode of the second pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Border {
    Crop,
    Zoom,
    Mirror,
}

/// The runtime-configurable parameters of one stabilisation run.
#[derive(Debug, Clone, Copy)]
pub struct StabilizationParams {
    pub smoothing_window: usize,
    pub strength: f64,
    pub max_shift: f64,
    pub border: Border,
    pub rolling_shutter: bool,
    pub readout_ms: f64,
    pub estimator: Estimator,
    pub block_size: usize,
    pub search_range: usize,
    pub estimator_scale: usize,
    /// Resolved worker count; zero means auto.
    pub workers: usize,
}

impl Default for StabilizationParams {
    fn default() -> Self {
        Self {
            smoothing_window: DEFAULT_SMOOTHING_WINDOW,
            strength: DEFAULT_STRENGTH,
            max_shift: DEFAULT_MAX_SHIFT,
            border: Border::Crop,
            rolling_shutter: false,
            readout_ms: DEFAULT_READOUT_MS,
            estimator: Estimator::Both,
            block_size: DEFAULT_BLOCK_SIZE,
            search_range: DEFAULT_SEARCH_RANGE,
            estimator_scale: DEFAULT_ESTIMATOR_SCALE,
            workers: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Request and saved-default validation
// ---------------------------------------------------------------------------

/// Validates one operation request.
pub fn validate_request(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or("The request is not a JSON object")?;
    refuse_unknown_keys(
        map,
        &FIELDS,
        "The request",
        "the video stabilisation operation",
    )?;
    let _ = required_path(input, "source")?;
    let _ = required_path(input, "output")?;
    validate_tuning_fields(input)
}

/// Validates one saved default document.
pub fn validate_defaults(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or("The saved defaults are not a JSON object")?;
    for field in REQUEST_ONLY_DEFAULT_FIELDS {
        if map.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    refuse_unknown_keys(
        map,
        &DEFAULT_FIELDS,
        "The saved defaults",
        "the video stabilisation operation",
    )?;
    validate_tuning_fields(input)
}

fn validate_tuning_fields(input: &Value) -> R<()> {
    if let Some(window) = count_of(input, "smoothing_window")? {
        if window == 0 {
            return Err("A smoothing window needs at least one frame".into());
        }
        if window % 2 == 0 {
            return Err(format!(
                "smoothing_window carries {window}, which is not an odd frame count"
            ));
        }
    }
    if let Some(strength) = number_of(input, "strength")? {
        if !(0.0..=1.0).contains(&strength) {
            return Err(format!(
                "strength carries {strength}, which is not between 0 and 1"
            ));
        }
    }
    if let Some(max_shift) = number_of(input, "max_shift")? {
        if max_shift < 0.0 {
            return Err(format!(
                "max_shift carries {max_shift}, which cannot be negative"
            ));
        }
    }
    if let Some(border) = choice_of(input, "border", &BORDERS)? {
        let _ = border;
    }
    let _ = flag_of(input, "rolling_shutter")?;
    if let Some(readout) = number_of(input, "readout_ms")? {
        if readout <= 0.0 {
            return Err(format!(
                "readout_ms carries {readout}, which must be positive"
            ));
        }
    }
    if let Some(estimator) = choice_of(input, "estimator", &ESTIMATORS)? {
        let _ = estimator;
    }
    if let Some(block) = count_of(input, "block_size")? {
        if block < 8 {
            return Err(format!(
                "block_size carries {block}, which is below the 8 pixel minimum"
            ));
        }
    }
    if let Some(range) = count_of(input, "search_range")? {
        if range == 0 {
            return Err("A search range needs at least one pixel".into());
        }
    }
    if let Some(scale) = count_of(input, "estimator_scale")? {
        if scale == 0 {
            return Err("An estimator scale needs at least one".into());
        }
    }
    let _ = validate_workers(input)?;
    if let Some(bitrate) = count_of(input, "bitrate_kbps")? {
        if bitrate == 0 {
            return Err("The video bitrate needs at least one kilobit per second".into());
        }
    }
    let _ = count_of(input, "audio_bitrate_kbps")?;
    Ok(())
}

fn validate_workers(input: &Value) -> R<usize> {
    let workers = count_of(input, "workers")?.unwrap_or(0);
    if workers > MAX_WORKERS && !crate::memory_budget::shared_config().mode.is_yolo() {
        return Err(format!(
            "workers carries {workers}, which exceeds the maximum of {MAX_WORKERS} workers"
        ));
    }
    Ok(workers)
}

/// The resolved worker count for one run.
fn resolve_workers(configured: usize) -> R<usize> {
    if configured > 0 {
        return Ok(configured);
    }
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .max(1);
    if crate::memory_budget::shared_config().mode.is_yolo() {
        return Ok(available);
    }
    Ok(available.clamp(1, MAX_WORKERS))
}

// ---------------------------------------------------------------------------
// Value extraction helpers
// ---------------------------------------------------------------------------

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
        allowed.join(", "),
    ))
}

/// The non-empty text a request carries for a field, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not text")),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Err(format!("{key} carries empty text"));
            }
            Ok(Some(text.clone()))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The path a request must carry for a field, refusing `..`.
fn required_path(input: &Value, key: &str) -> R<PathBuf> {
    let path = path_of(input, key)?.ok_or_else(|| format!("The request carries no {key}"))?;
    refuse_parent_traversal(&path, key)?;
    Ok(path)
}

/// Refuses any parent-directory traversal (`..`) component in a path.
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

fn count_of(input: &Value, key: &str) -> R<Option<usize>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a whole count")),
        Some(Value::Number(value)) => {
            let raw = value
                .as_u64()
                .ok_or_else(|| format!("{key} carries {value}, which is not a whole count"))?;
            let count = usize::try_from(raw)
                .map_err(|_| format!("{key} carries {raw}, which exceeds host address range"))?;
            Ok(Some(count))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a whole count")),
    }
}

/// The whole count of one field constrained to the 32-bit range.
fn count_of_u32(input: &Value, key: &str) -> R<Option<u32>> {
    match count_of(input, key)? {
        None => Ok(None),
        Some(value) => u32::try_from(value)
            .map(Some)
            .map_err(|_| format!("{key} carries {value}, which exceeds the 32-bit range")),
    }
}

fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a number")),
        Some(Value::Number(value)) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("{key} carries {value}, which is not a finite number"))?;
            if !number.is_finite() {
                return Err(format!(
                    "{key} carries {number}, which is not a finite number"
                ));
            }
            Ok(Some(number))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

fn flag_of(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a switch")),
        Some(value) => Err(format!("{key} carries {value}, which is not a switch")),
    }
}

fn choice_of(input: &Value, key: &str, allowed: &[&str]) -> R<Option<String>> {
    let Some(value) = text_of(input, key)? else {
        return Ok(None);
    };
    if !allowed.contains(&value.as_str()) {
        return Err(format!(
            "{key} carries {value}, which is not one of {}",
            allowed.join(", "),
        ));
    }
    Ok(Some(value))
}

fn parse_estimator(value: &str) -> Estimator {
    match value {
        "phase" => Estimator::Phase,
        "block" => Estimator::Block,
        _ => Estimator::Both,
    }
}

fn parse_border(value: &str) -> Border {
    match value {
        "zoom" => Border::Zoom,
        "mirror" => Border::Mirror,
        _ => Border::Crop,
    }
}

/// The fully resolved request: both paths, every tuning parameter and the
/// two encoder bitrates the host writer consumes.
struct Request {
    source: PathBuf,
    output: PathBuf,
    params: StabilizationParams,
    bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
}

fn parse_request(input: &Value) -> R<Request> {
    validate_request(input)?;
    let source = path_of(input, "source")?.ok_or("The request carries no source")?;
    let output = path_of(input, "output")?.ok_or("The request carries no output")?;
    let defaults = StabilizationParams::default();
    let params = StabilizationParams {
        smoothing_window: count_of(input, "smoothing_window")?
            .unwrap_or(defaults.smoothing_window),
        strength: number_of(input, "strength")?.unwrap_or(defaults.strength),
        max_shift: number_of(input, "max_shift")?.unwrap_or(defaults.max_shift),
        border: choice_of(input, "border", &BORDERS)?
            .map(|value| parse_border(&value))
            .unwrap_or(defaults.border),
        rolling_shutter: flag_of(input, "rolling_shutter")?.unwrap_or(defaults.rolling_shutter),
        readout_ms: number_of(input, "readout_ms")?.unwrap_or(defaults.readout_ms),
        estimator: choice_of(input, "estimator", &ESTIMATORS)?
            .map(|value| parse_estimator(&value))
            .unwrap_or(defaults.estimator),
        block_size: count_of(input, "block_size")?.unwrap_or(defaults.block_size),
        search_range: count_of(input, "search_range")?.unwrap_or(defaults.search_range),
        estimator_scale: count_of(input, "estimator_scale")?
            .unwrap_or(defaults.estimator_scale),
        workers: validate_workers(input)?,
    };
    Ok(Request {
        source,
        output,
        params,
        bitrate_kbps: count_of_u32(input, "bitrate_kbps")?
            .unwrap_or(DEFAULT_BITRATE_KBPS),
        audio_bitrate_kbps: count_of_u32(input, "audio_bitrate_kbps")?
            .unwrap_or(DEFAULT_AUDIO_BITRATE_KBPS),
    })
}

// ---------------------------------------------------------------------------
// Memory budget lease
// ---------------------------------------------------------------------------

struct BudgetLease(String);

impl Drop for BudgetLease {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let _ = crate::memory_budget::unload_shared(&self.0);
        }
    }
}

fn charge_ledger(
    ledger: &mut crate::memory_budget::ResidencyLedger,
    lease_name: &str,
    bytes: u64,
) -> R<()> {
    if bytes == 0 {
        return Ok(());
    }
    ledger
        .load(lease_name, bytes, 0)
        .map(|_| ())
        .map_err(|failure| {
            format!(
                "Video stabilisation needs {} bytes of resident memory and the memory budget allows {}",
                failure.system_bytes, failure.ceiling
            )
        })
}

fn reserve_budget(bytes: u64) -> R<BudgetLease> {
    if bytes == 0 {
        return Ok(BudgetLease(String::new()));
    }
    static LEASE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = LEASE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("video_stabilizer:{id}");
    let fresh = crate::memory_budget::measure();
    {
        let mut ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ledger.refresh_host_capacity(fresh);
        charge_ledger(&mut ledger, &name, bytes)?;
        ledger.pin(&name);
    }
    Ok(BudgetLease(name))
}

// ---------------------------------------------------------------------------
// Luma conversion and estimator downsample
// ---------------------------------------------------------------------------

/// Full-range BT.601 luma of every pixel of one RGB24 picture.
pub fn rgb24_luma(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut luma = vec![0u8; width * height];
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

/// Box-average downsample of one luma plane by an integer scale.
fn downsample_luma(luma: &[u8], width: usize, height: usize, scale: usize) -> (Vec<u8>, usize, usize) {
    let out_width = width.div_ceil(scale);
    let out_height = height.div_ceil(scale);
    let mut out = vec![0u8; out_width * out_height];
    for oy in 0..out_height {
        let y0 = oy * scale;
        let y1 = (y0 + scale).min(height);
        for ox in 0..out_width {
            let x0 = ox * scale;
            let x1 = (x0 + scale).min(width);
            let mut total = 0u32;
            let mut count = 0u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    total += u32::from(luma[y * width + x]);
                    count += 1;
                }
            }
            out[oy * out_width + ox] = if count == 0 { 0 } else { (total / count) as u8 };
        }
    }
    (out, out_width, out_height)
}

/// Normalized copy of one luma plane: zero mean, unit standard deviation.
fn normalize_luma(luma: &[u8]) -> Vec<f64> {
    let count = luma.len();
    if count == 0 {
        return Vec::new();
    }
    let mean = luma.iter().map(|v| f64::from(*v)).sum::<f64>() / count as f64;
    let variance = luma
        .iter()
        .map(|v| {
            let delta = f64::from(*v) - mean;
            delta * delta
        })
        .sum::<f64>()
        / count as f64;
    let deviation = variance.sqrt();
    if deviation <= 1e-9 {
        return vec![0.0; count];
    }
    luma
        .iter()
        .map(|v| (f64::from(*v) - mean) / deviation)
        .collect()
}

// ---------------------------------------------------------------------------
// In-house radix-2 fast Fourier transform
// ---------------------------------------------------------------------------

/// In-place iterative radix-2 transform of one power-of-two-length vector.
fn fft1d(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && n > 0);
    let mut j = 0usize;
    for i in 0..n {
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
        let mut m = n >> 1;
        while m & j != 0 {
            j ^= m;
            m >>= 1;
        }
        j ^= m;
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * std::f64::consts::PI / len as f64;
        let root_re = angle.cos();
        let root_im = angle.sin();
        let mut start = 0;
        while start < n {
            let mut twiddle_re = 1.0;
            let mut twiddle_im = 0.0;
            for k in 0..half {
                let a = start + k;
                let b = a + half;
                let tr = re[b] * twiddle_re - im[b] * twiddle_im;
                let ti = re[b] * twiddle_im + im[b] * twiddle_re;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let next_re = twiddle_re * root_re - twiddle_im * root_im;
                twiddle_im = twiddle_re * root_im + twiddle_im * root_re;
                twiddle_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Two-dimensional transform of one zero-padded plane of `n * n` samples.
fn fft2d(re: &mut [f64], im: &mut [f64], n: usize) {
    // Row pass.
    for row in 0..n {
        let base = row * n;
        fft1d(&mut re[base..base + n], &mut im[base..base + n]);
    }
    // Column pass.
    let mut column_re = vec![0.0; n];
    let mut column_im = vec![0.0; n];
    for column in 0..n {
        for row in 0..n {
            column_re[row] = re[row * n + column];
            column_im[row] = im[row * n + column];
        }
        fft1d(&mut column_re, &mut column_im);
        for row in 0..n {
            re[row * n + column] = column_re[row];
            im[row * n + column] = column_im[row];
        }
    }
}

/// Inverse two-dimensional transform, scaled by `1 / (n * n)`.
fn ifft2d(re: &mut [f64], im: &mut [f64], n: usize) {
    for value in im.iter_mut() {
        *value = -*value;
    }
    fft2d(re, im, n);
    let scale = 1.0 / ((n * n) as f64);
    for value in re.iter_mut() {
        *value *= scale;
    }
    for value in im.iter_mut() {
        *value *= -scale;
    }
}

fn next_power_of_two(value: usize) -> usize {
    let mut n = 2;
    while n < value {
        n <<= 1;
    }
    n
}

// ---------------------------------------------------------------------------
// Estimator one: whitened phase correlation
// ---------------------------------------------------------------------------

/// The peak of one correlation surface, wrapped to `[-n/2, n/2)` and
/// refined to subpixel accuracy by parabolic interpolation.
struct PhasePeak {
    x: f64,
    y: f64,
    confidence: f64,
}

/// Whitened phase correlation between two normalized luma planes.
///
/// The second picture is the first displaced by the returned motion: a
/// positive x means the content moved right between the two pictures.
fn phase_correlation(a: &[f64], b: &[f64], width: usize, height: usize) -> Option<PhasePeak> {
    let n = next_power_of_two(width.max(height).max(2));
    let mut re_a = vec![0.0; n * n];
    let mut im_a = vec![0.0; n * n];
    let mut re_b = vec![0.0; n * n];
    let mut im_b = vec![0.0; n * n];
    for y in 0..height {
        let row = y * n;
        let source = y * width;
        for x in 0..width {
            re_a[row + x] = a[source + x];
            re_b[row + x] = b[source + x];
        }
    }
    fft2d(&mut re_a, &mut im_a, n);
    fft2d(&mut re_b, &mut im_b, n);
    // Whitened cross-power spectrum: A * conj(B) over its own magnitude.
    for index in 0..n * n {
        let ar = re_a[index];
        let ai = im_a[index];
        let br = re_b[index];
        let bi = im_b[index];
        let pr = ar * br + ai * bi;
        let pi = ai * br - ar * bi;
        let magnitude = (pr * pr + pi * pi).sqrt();
        if magnitude > 1e-12 {
            re_a[index] = pr / magnitude;
            im_a[index] = pi / magnitude;
        } else {
            re_a[index] = 0.0;
            im_a[index] = 0.0;
        }
    }
    ifft2d(&mut re_a, &mut im_a, n);
    // Peak search with a squared-energy confidence.
    let mut peak_index = 0usize;
    let mut peak_value = (re_a[0] * re_a[0] + im_a[0] * im_a[0]).sqrt();
    let mut energy = 0.0;
    for index in 0..n * n {
        let magnitude = (re_a[index] * re_a[index] + im_a[index] * im_a[index]).sqrt();
        energy += magnitude * magnitude;
        if magnitude > peak_value {
            peak_value = magnitude;
            peak_index = index;
        }
    }
    if energy <= 0.0 {
        return None;
    }
    let px = peak_index % n;
    let py = peak_index / n;
    // Subpixel refinement along each axis, then wrap both coordinates.
    let sample = |x: i64, y: i64| -> f64 {
        let wrapped_x = x.rem_euclid(n as i64) as usize;
        let wrapped_y = y.rem_euclid(n as i64) as usize;
        let index = wrapped_y * n + wrapped_x;
        (re_a[index] * re_a[index] + im_a[index] * im_a[index]).sqrt()
    };
    let parabola = |left: f64, center: f64, right: f64| -> f64 {
        let denominator = left - 2.0 * center + right;
        if denominator.abs() <= 1e-12 {
            return 0.0;
        }
        let offset = 0.5 * (left - right) / denominator;
        offset.clamp(-1.0, 1.0)
    };
    let center = sample(px as i64, py as i64);
    let offset_x = parabola(
        sample(px as i64 - 1, py as i64),
        center,
        sample(px as i64 + 1, py as i64),
    );
    let offset_y = parabola(
        sample(px as i64, py as i64 - 1),
        center,
        sample(px as i64, py as i64 + 1),
    );
    let x = px as f64 + offset_x;
    let y = py as f64 + offset_y;
    let half = n as f64 / 2.0;
    let wrapped_x = if x > half { x - n as f64 } else { x };
    let wrapped_y = if y > half { y - n as f64 } else { y };
    // A peak at -d means the content moved by d.
    Some(PhasePeak {
        x: -wrapped_x,
        y: -wrapped_y,
        confidence: (peak_value * peak_value / energy).clamp(0.0, 1.0),
    })
}

// ---------------------------------------------------------------------------
// Estimator two: block matching
// ---------------------------------------------------------------------------

/// One block measurement with its texture confidence.
#[derive(Debug, Clone, Copy)]
struct BlockSample {
    x: f64,
    y: f64,
    confidence: f64,
}

/// Block-matching motion between two luma planes, refined by two median
/// passes over the inlier blocks of each pass.
fn block_matching(
    a: &[f64],
    b: &[f64],
    width: usize,
    height: usize,
    block_size: usize,
    search_range: usize,
) -> Option<PhasePeak> {
    // The block size never exceeds the smaller picture edge, so the grid
    // always carries at least one full block.
    let bs = block_size.min(width.min(height)).max(1);
    let mut samples: Vec<BlockSample> = Vec::new();
    let mut y0 = 0;
    while y0 + bs <= height {
        let mut x0 = 0;
        while x0 + bs <= width {
            if let Some(sample) = match_block(a, b, width, height, x0, y0, bs, search_range) {
                samples.push(sample);
            }
            x0 += bs;
        }
        y0 += bs;
    }
    if samples.is_empty() {
        return None;
    }
    let usable = samples
        .iter()
        .filter(|sample| sample.confidence > 0.01)
        .count();
    if usable == 0 {
        return None;
    }
    let mut median = median_of(&samples);
    for _ in 0..2 {
        let inliers: Vec<BlockSample> = samples
            .iter()
            .filter(|sample| {
                sample.confidence > 0.01 && (sample.x - median.0).abs() <= 1.5 && (sample.y - median.1).abs() <= 1.5
            })
            .copied()
            .collect();
        if inliers.is_empty() {
            break;
        }
        median = median_of(&inliers);
    }
    let inliers = samples
        .iter()
        .filter(|sample| {
            sample.confidence > 0.01 && (sample.x - median.0).abs() <= 1.5 && (sample.y - median.1).abs() <= 1.5
        })
        .count();
    let mean_confidence: f64 =
        samples.iter().map(|sample| sample.confidence).sum::<f64>() / samples.len() as f64;
    let inlier_ratio = inliers as f64 / samples.len() as f64;
    Some(PhasePeak {
        x: median.0,
        y: median.1,
        confidence: (mean_confidence * inlier_ratio).clamp(0.0, 1.0),
    })
}

fn median_of(samples: &[BlockSample]) -> (f64, f64) {
    let mut xs: Vec<f64> = samples.iter().map(|sample| sample.x).collect();
    let mut ys: Vec<f64> = samples.iter().map(|sample| sample.y).collect();
    xs.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    ys.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    let middle = xs.len() / 2;
    if xs.len() % 2 == 0 {
        (
            (xs[middle - 1] + xs[middle]) / 2.0,
            (ys[middle - 1] + ys[middle]) / 2.0,
        )
    } else {
        (xs[middle], ys[middle])
    }
}

/// One block of the block-matching grid, scored over a fixed pixel set.
fn match_block(
    a: &[f64],
    b: &[f64],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    bs: usize,
    search_range: usize,
) -> Option<BlockSample> {
    // Texture confidence: a flat block carries no motion evidence.
    let mut total = 0.0;
    for y in y0..y0 + bs {
        for x in x0..x0 + bs {
            total += a[y * width + x];
        }
    }
    let mean = total / (bs * bs) as f64;
    let mut variance = 0.0;
    for y in y0..y0 + bs {
        for x in x0..x0 + bs {
            let delta = a[y * width + x] - mean;
            variance += delta * delta;
        }
    }
    let variance = variance / (bs * bs) as f64;
    let texture = (variance / 64.0).min(1.0);
    // The search window stays inside the picture for every candidate, so
    // every candidate scores the same fixed pixel set.
    let limit = search_range.min(width / 2).min(height / 2) as i64;
    let low_x = (-(x0 as i64)).max(-limit);
    let high_x = (width as i64 - x0 as i64 - bs as i64).min(limit);
    let low_y = (-(y0 as i64)).max(-limit);
    let high_y = (height as i64 - y0 as i64 - bs as i64).min(limit);
    if low_x > high_x || low_y > high_y {
        return None;
    }
    let sad = |dx: i64, dy: i64| -> f64 {
        let mut sum = 0.0;
        for y in y0..y0 + bs {
            let row = (y as i64 + dy) as usize;
            for x in x0..x0 + bs {
                let column = (x as i64 + dx) as usize;
                sum += (a[y * width + x] - b[row * width + column]).abs();
            }
        }
        sum
    };
    let mut best = (0i64, 0i64, f64::INFINITY);
    for dy in low_y..=high_y {
        for dx in low_x..=high_x {
            let cost = sad(dx, dy);
            if cost < best.2 {
                best = (dx, dy, cost);
            }
        }
    }
    // Subpixel refinement of the winning block.
    let parabola = |left: f64, center: f64, right: f64| -> f64 {
        let denominator = left - 2.0 * center + right;
        if denominator.abs() <= 1e-9 {
            return 0.0;
        }
        (0.5 * (left - right) / denominator).clamp(-1.0, 1.0)
    };
    let (bdx, bdy, best_cost) = best;
    let offset_x = if bdx - 1 >= low_x && bdx + 1 <= high_x {
        parabola(
            sad(bdx - 1, bdy),
            best_cost,
            sad(bdx + 1, bdy),
        )
    } else {
        0.0
    };
    let offset_y = if bdy - 1 >= low_y && bdy + 1 <= high_y {
        parabola(
            sad(bdx, bdy - 1),
            best_cost,
            sad(bdx, bdy + 1),
        )
    } else {
        0.0
    };
    Some(BlockSample {
        x: bdx as f64 + offset_x,
        y: bdy as f64 + offset_y,
        confidence: texture,
    })
}

// ---------------------------------------------------------------------------
// Estimator fusion
// ---------------------------------------------------------------------------

/// The motion of one picture pair, in working-plane pixels.
#[derive(Debug, Clone, Copy)]
struct PairMotion {
    x: f64,
    y: f64,
    measured: bool,
    phase_won: bool,
}

fn fuse_pair(
    estimator: Estimator,
    phase: Option<PhasePeak>,
    block: Option<PhasePeak>,
    scale: usize,
) -> PairMotion {
    let scale = scale as f64;
    let chosen: Option<(PhasePeak, bool)> = match estimator {
        Estimator::Phase => phase.map(|peak| (peak, true)),
        Estimator::Block => block.map(|peak| (peak, false)),
        Estimator::Both => match (phase, block) {
            (Some(left), Some(right)) => {
                if right.confidence >= left.confidence {
                    Some((right, false))
                } else {
                    Some((left, true))
                }
            }
            (Some(left), None) => Some((left, true)),
            (None, Some(right)) => Some((right, false)),
            (None, None) => None,
        },
    };
    match chosen {
        Some((peak, phase_won)) => PairMotion {
            x: peak.x * scale,
            y: peak.y * scale,
            measured: true,
            phase_won,
        },
        None => PairMotion {
            x: 0.0,
            y: 0.0,
            measured: false,
            phase_won: false,
        },
    }
}

/// Measures the motion between two RGB24 pictures of identical geometry.
///
/// Both estimators run at their default tuning and the stronger measurement
/// wins; a positive x means the content moved right between the pictures.
pub fn measure_pair_motion(previous: &[u8], next: &[u8], width: usize, height: usize) -> (f64, f64) {
    let luma_a = rgb24_luma(previous, width, height);
    let luma_b = rgb24_luma(next, width, height);
    let norm_a = normalize_luma(&luma_a);
    let norm_b = normalize_luma(&luma_b);
    let phase = phase_correlation(&norm_a, &norm_b, width, height);
    let block = block_matching(&norm_a, &norm_b, width, height, DEFAULT_BLOCK_SIZE, DEFAULT_SEARCH_RANGE);
    let motion = fuse_pair(Estimator::Both, phase, block, 1);
    (motion.x, motion.y)
}

// ---------------------------------------------------------------------------
// Camera path, smoothing and correction
// ---------------------------------------------------------------------------

/// The cumulative content path: `path[0]` is zero and every later entry is
/// the running sum of the measured picture-pair motions.
fn camera_path(motions: &[PairMotion]) -> Vec<(f64, f64)> {
    let mut path = vec![(0.0, 0.0); motions.len() + 1];
    for index in 0..motions.len() {
        path[index + 1] = (
            path[index].0 + motions[index].x,
            path[index].1 + motions[index].y,
        );
    }
    path
}

/// Endpoint-clamped moving average of one path.
fn smooth_path(path: &[(f64, f64)], window: usize) -> Vec<(f64, f64)> {
    let count = path.len();
    if count == 0 {
        return Vec::new();
    }
    let half = window / 2;
    let mut prefix_x = vec![0.0; count + 1];
    let mut prefix_y = vec![0.0; count + 1];
    for index in 0..count {
        prefix_x[index + 1] = prefix_x[index] + path[index].0;
        prefix_y[index + 1] = prefix_y[index] + path[index].1;
    }
    (0..count)
        .map(|index| {
            let low = index.saturating_sub(half);
            let high = (index + half).min(count - 1);
            let span = (high - low + 1) as f64;
            (
                (prefix_x[high + 1] - prefix_x[low]) / span,
                (prefix_y[high + 1] - prefix_y[low]) / span,
            )
        })
        .collect()
}

/// The per-picture correction: the strength-scaled difference between the
/// raw path and the smoothed path, clamped to the maximum shift while
/// preserving its direction.
fn corrections(
    path: &[(f64, f64)],
    smooth: &[(f64, f64)],
    strength: f64,
    max_shift: f64,
) -> Vec<(f64, f64)> {
    path.iter()
        .zip(smooth.iter())
        .map(|(raw, smoothed)| {
            let mut x = strength * (raw.0 - smoothed.0);
            let mut y = strength * (raw.1 - smoothed.1);
            let magnitude = (x * x + y * y).sqrt();
            if magnitude > max_shift && magnitude > 0.0 {
                let factor = max_shift / magnitude;
                x *= factor;
                y *= factor;
            }
            (x, y)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Border resolution and the bilinear resampler
// ---------------------------------------------------------------------------

/// Reflects one coordinate into `[0, limit]` with the period `2 * limit`.
fn fold_reflect(value: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let period = 2.0 * limit;
    let mut folded = value.rem_euclid(period);
    if folded > limit {
        folded = period - folded;
    }
    folded
}

/// The per-picture sampling geometry of one border mode.
struct BorderPlan {
    /// Crop: the cropped width and height and the per-frame left offset.
    crop: Option<(usize, usize)>,
    /// Zoom: the fixed margins and the inner width and height.
    zoom: Option<(f64, f64, f64, f64)>,
}

fn border_plan(
    border: Border,
    width: usize,
    height: usize,
    corrections: &[(f64, f64)],
) -> BorderPlan {
    let max_abs_x = corrections
        .iter()
        .map(|entry| entry.0.abs())
        .fold(0.0f64, f64::max);
    let max_abs_y = corrections
        .iter()
        .map(|entry| entry.1.abs())
        .fold(0.0f64, f64::max);
    match border {
        Border::Crop => BorderPlan {
            crop: Some((
                (max_abs_x.ceil() as usize).min(((width as f64) * 0.49).floor() as usize),
                (max_abs_y.ceil() as usize).min(((height as f64) * 0.49).floor() as usize),
            )),
            zoom: None,
        },
        Border::Zoom => {
            let margin_x = max_abs_x.ceil().min((width as f64) * 0.49);
            let margin_y = max_abs_y.ceil().min((height as f64) * 0.49);
            let inner_x = (width as f64) - 2.0 * margin_x;
            let inner_y = (height as f64) - 2.0 * margin_y;
            BorderPlan {
                crop: None,
                zoom: Some((margin_x, margin_y, inner_x, inner_y)),
            }
        }
        Border::Mirror => BorderPlan {
            crop: None,
            zoom: None,
        },
    }
}

/// Samples one bilinearly interpolated RGB24 pixel.
fn sample_bilinear(source: &[u8], width: usize, height: usize, x: f64, y: f64) -> [u8; 3] {
    let x = x.clamp(0.0, (width - 1) as f64);
    let y = y.clamp(0.0, (height - 1) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let mut out = [0u8; 3];
    for channel in 0..3 {
        let top = f64::from(source[(y0 * width + x0) * 3 + channel]) * (1.0 - fx)
            + f64::from(source[(y0 * width + x1) * 3 + channel]) * fx;
        let bottom = f64::from(source[(y1 * width + x0) * 3 + channel]) * (1.0 - fx)
            + f64::from(source[(y1 * width + x1) * 3 + channel]) * fx;
        let value = top * (1.0 - fy) + bottom * fy;
        out[channel] = value.round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// Warps one picture through its correction, border mode and rolling-shutter
/// shear into `destination`.
fn warp_frame(
    source: &[u8],
    width: usize,
    height: usize,
    destination: &mut [u8],
    correction: (f64, f64),
    roll: (f64, f64),
    border: Border,
    plan: &BorderPlan,
) {
    let (cx, cy) = correction;
    let (roll_x, roll_y) = roll;
    let width_f = width as f64;
    let height_f = height as f64;
    for v in 0..height {
        let vf = v as f64;
        // The scanline shear of one rolling-shutter readout.
        let rsx = roll_x * (vf / height_f - 0.5);
        let rsy = roll_y * (vf / height_f - 0.5);
        let row = v * width * 3;
        for u in 0..width {
            let uf = u as f64;
            let (sx, sy) = match border {
                Border::Crop => {
                    let (crop_x, crop_y) = plan.crop.unwrap_or((0, 0));
                    let inner_x = (width - 2 * crop_x) as f64;
                    let inner_y = (height - 2 * crop_y) as f64;
                    // The crop rectangle fills the frame and the correction
                    // shifts within it, so the sampling window never leaves
                    // the source: crop_x bounds the correction on both sides.
                    (
                        crop_x as f64 + cx + uf * inner_x / width_f + rsx,
                        crop_y as f64 + cy + vf * inner_y / height_f + rsy,
                    )
                }
                Border::Zoom => {
                    let (margin_x, margin_y, inner_x, inner_y) =
                        plan.zoom.unwrap_or((0.0, 0.0, width_f, height_f));
                    (
                        margin_x + cx + uf * inner_x / width_f + rsx,
                        margin_y + cy + vf * inner_y / height_f + rsy,
                    )
                }
                Border::Mirror => {
                    let raw_x = uf + cx + rsx;
                    let raw_y = vf + cy + rsy;
                    (
                        fold_reflect(raw_x, width_f - 1.0),
                        fold_reflect(raw_y, height_f - 1.0),
                    )
                }
            };
            let pixel = sample_bilinear(source, width, height, sx, sy);
            destination[row + u * 3] = pixel[0];
            destination[row + u * 3 + 1] = pixel[1];
            destination[row + u * 3 + 2] = pixel[2];
        }
    }
}

// ---------------------------------------------------------------------------
// The two-pass core
// ---------------------------------------------------------------------------

/// The measured motion of every picture pair plus the correction of every
/// picture, the evidence the operation reports.
struct StabilizationEvidence {
    motions: Vec<PairMotion>,
    corrections: Vec<(f64, f64)>,
    estimator_mix: (usize, usize),
}

fn measure_all(
    params: &StabilizationParams,
    working: &[(Vec<f64>, usize, usize)],
) -> Vec<PairMotion> {
    let pairs = working.len().saturating_sub(1);
    if pairs == 0 {
        return Vec::new();
    }
    let workers = resolve_workers(params.workers).unwrap_or(1).max(1);
    let workers = workers.min(pairs.max(1));
    let chunk = pairs.div_ceil(workers);
    let measured = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut start = 0;
        while start < pairs {
            let end = (start + chunk).min(pairs);
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for pair in start..end {
                    let (a, aw, ah) = &working[pair];
                    let (b, _, _) = &working[pair + 1];
                    let phase = if params.estimator != Estimator::Block {
                        phase_correlation(a, b, *aw, *ah)
                    } else {
                        None
                    };
                    let block = if params.estimator != Estimator::Phase {
                        block_matching(
                            a,
                            b,
                            *aw,
                            *ah,
                            params.block_size,
                            params.search_range,
                        )
                    } else {
                        None
                    };
                    local.push(fuse_pair(
                        params.estimator,
                        phase,
                        block,
                        params.estimator_scale,
                    ));
                }
                local
            }));
            start = end;
        }
        let mut measured = Vec::with_capacity(pairs);
        for handle in handles {
            measured.extend(handle.join().expect("a measurement thread panicked"));
        }
        measured
    });
    measured
}

fn stabilize_core(
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    fps: (u32, u32),
    params: &StabilizationParams,
) -> R<(Vec<Vec<u8>>, StabilizationEvidence)> {
    // The budget covers the input pictures, the working planes, the output
    // pictures and the transform buffers of the largest estimator scale.
    let frame_bytes = (width * height * 3) as u64;
    let working_width = width.div_ceil(params.estimator_scale);
    let working_height = height.div_ceil(params.estimator_scale);
    if working_width < MIN_WORKING_EDGE || working_height < MIN_WORKING_EDGE {
        return Err(format!(
            "estimator_scale carries {}, which leaves the {}x{} picture below the {MIN_WORKING_EDGE} pixel working minimum",
            params.estimator_scale, width, height
        ));
    }
    let transform_edge = next_power_of_two(working_width.max(working_height).max(2)) as u64;
    let transform_bytes = transform_edge * transform_edge * 16 * 2;
    let budget = frame_bytes
        .saturating_mul(frames.len() as u64)
        .saturating_mul(2)
        .saturating_add(transform_bytes)
        .saturating_add(frame_bytes);
    let _lease = reserve_budget(budget)?;

    // Pass one: the motion of every picture pair.
    let luma_planes: Vec<Vec<u8>> = frames
        .iter()
        .map(|frame| rgb24_luma(frame, width, height))
        .collect();
    let working: Vec<(Vec<u8>, usize, usize)> = if params.estimator_scale <= 1 {
        luma_planes
            .iter()
            .map(|plane| (plane.clone(), width, height))
            .collect()
    } else {
        luma_planes
            .iter()
            .map(|plane| downsample_luma(plane, width, height, params.estimator_scale))
            .collect()
    };
    let working: Vec<(Vec<f64>, usize, usize)> = working
        .into_iter()
        .map(|(plane, w, h)| (normalize_luma(&plane), w, h))
        .collect();
    let motions = measure_all(params, &working);

    // Camera path, smoothing and correction.
    let path = camera_path(&motions);
    let smooth = smooth_path(&path, params.smoothing_window);
    let corr = corrections(&path, &smooth, params.strength, params.max_shift);

    // The rolling-shutter shear of every picture: the motion leading into
    // it times the readout time over the picture interval. Picture 0 has no
    // leading motion. The shear applies only when the rolling shutter is on.
    let interval_ms = 1000.0 * f64::from(fps.1.max(1)) / f64::from(fps.0.max(1));
    let rs_factor = params.readout_ms / interval_ms;
    let rolls: Vec<(f64, f64)> = {
        let mut out = vec![(0.0, 0.0); motions.len() + 1];
        if params.rolling_shutter {
            for index in 1..out.len() {
                out[index] = (
                    params.strength * motions[index - 1].x * rs_factor,
                    params.strength * motions[index - 1].y * rs_factor,
                );
            }
        }
        out
    };

    let plan = border_plan(params.border, width, height, &corr);

    // Pass two: warp every picture through its correction in parallel. Each
    // thread owns the pictures it warps and hands them back, so the shared
    // output buffer is never borrowed twice at once.
    let frame_len = frames.first().map_or(0, |frame| frame.len());
    let workers = resolve_workers(params.workers).unwrap_or(1).max(1);
    let workers = workers.min(frames.len().max(1));
    let chunk = frames.len().div_ceil(workers);
    let plan_ref = &plan;
    let params_ref = params.border;
    let output = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut start = 0;
        while start < frames.len() {
            let end = (start + chunk).min(frames.len());
            let frames_ref = &frames[start..end];
            let corr_ref = &corr[start..end];
            let rolls_ref = &rolls[start..end];
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(frames_ref.len());
                for index in 0..frames_ref.len() {
                    let mut dest = vec![0u8; frame_len];
                    warp_frame(
                        &frames_ref[index],
                        width,
                        height,
                        &mut dest,
                        corr_ref[index],
                        rolls_ref[index],
                        params_ref,
                        plan_ref,
                    );
                    local.push(dest);
                }
                local
            }));
            start = end;
        }
        let mut output = Vec::with_capacity(frames.len());
        for handle in handles {
            output.extend(handle.join().expect("a warp thread panicked"));
        }
        output
    });

    let estimator_mix = {
        let mut phase = 0;
        let mut block = 0;
        for motion in &motions {
            if motion.measured {
                if motion.phase_won {
                    phase += 1;
                } else {
                    block += 1;
                }
            }
        }
        (phase, block)
    };
    Ok((
        output,
        StabilizationEvidence {
            motions,
            corrections: corr,
            estimator_mix,
        },
    ))
}

/// Runs the full two-pass stabilisation over decoded pictures.
pub fn stabilize_frames(
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    fps: (u32, u32),
    params: &StabilizationParams,
) -> R<StabilizedVideo> {
    let (output, _) = stabilize_core(frames, width, height, fps, params)?;
    Ok(StabilizedVideo {
        width,
        height,
        fps,
        frames: output,
    })
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs the video stabilisation operation.
pub fn operation(input: &Value) -> R<Value> {
    let started = Instant::now();
    let request = parse_request(input)?;
    let reader = clip_reader()?;
    let writer = program_writer()?;

    if !request.source.is_file() {
        return Err(format!(
            "The source {} is not a readable file",
            request.source.display()
        ));
    }
    let extension = request
        .output
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    if !OUTPUT_EXTENSIONS.contains(&extension.as_str()) {
        return Err(format!(
            "The output {} carries .{extension}, which is not one of {}",
            request.output.display(),
            OUTPUT_EXTENSIONS.join(", "),
        ));
    }
    if request.source == request.output {
        return Err(format!(
            "The source and the output are the same path: {}",
            request.output.display()
        ));
    }
    if std::fs::symlink_metadata(&request.output).is_ok() {
        return Err(format!(
            "The output {} already exists",
            request.output.display()
        ));
    }

    let clip = reader(&request.source)?;
    let width = clip.width;
    let height = clip.height;
    if width < MIN_PICTURE_EDGE
        || height < MIN_PICTURE_EDGE
        || width % 2 != 0
        || height % 2 != 0
    {
        return Err(format!(
            "The source picture is {width}x{height}, which the encoder needs at {MIN_PICTURE_EDGE} pixels along each even edge"
        ));
    }
    if clip.frames.is_empty() {
        return Err("The source carries no pictures".into());
    }
    let frame_bytes = width * height * 3;
    if clip.frames.iter().any(|frame| frame.len() != frame_bytes) {
        return Err("A source picture carries the wrong byte count".into());
    }
    if clip.fps.0 == 0 || clip.fps.1 == 0 {
        return Err("The source carries no frame rate".into());
    }

    let (stabilized, evidence) = stabilize_core(
        &clip.frames,
        width,
        height,
        clip.fps,
        &request.params,
    )?;
    let video = StabilizedVideo {
        width,
        height,
        fps: clip.fps,
        frames: stabilized,
    };

    // A video-only source carries a silent track so the written program
    // always has one audio stream.
    let mut tracks = clip.audio.clone();
    let silent_audio = tracks.is_empty();
    if silent_audio {
        let duration_frames = video.frames.len() as f64;
        let seconds = duration_frames / (f64::from(clip.fps.0) / f64::from(clip.fps.1.max(1)));
        let sample_count = (seconds * f64::from(SILENT_AUDIO_SAMPLE_RATE) * 2.0).round() as usize;
        tracks.push(HostAudioTrack {
            sample_rate: SILENT_AUDIO_SAMPLE_RATE,
            channels: 2,
            samples: vec![0.0; sample_count],
            language: *b"eng",
            name: "Silent audio".to_owned(),
        });
    }

    writer(
        &request.output,
        &video,
        &tracks,
        request.bitrate_kbps,
        request.audio_bitrate_kbps,
    )?;

    Ok(result_json(
        &request,
        &video,
        &clip,
        &evidence,
        silent_audio,
        started,
    ))
}

fn border_name(border: Border) -> &'static str {
    match border {
        Border::Crop => "crop",
        Border::Zoom => "zoom",
        Border::Mirror => "mirror",
    }
}

fn estimator_name(estimator: Estimator) -> &'static str {
    match estimator {
        Estimator::Phase => "phase",
        Estimator::Block => "block",
        Estimator::Both => "both",
    }
}

/// A reported number rounded to three decimals so the result stays stable
/// across runs.
fn report_number(value: f64) -> Value {
    json!((value * 1000.0).round() / 1000.0)
}

fn result_json(
    request: &Request,
    video: &StabilizedVideo,
    clip: &StabilizationClip,
    evidence: &StabilizationEvidence,
    silent_audio: bool,
    started: Instant,
) -> Value {
    let measured: Vec<f64> = evidence
        .motions
        .iter()
        .filter(|motion| motion.measured)
        .map(|motion| (motion.x * motion.x + motion.y * motion.y).sqrt())
        .collect();
    let pairs_measured = measured.len();
    let mean_shift = if measured.is_empty() {
        0.0
    } else {
        measured.iter().sum::<f64>() / pairs_measured as f64
    };
    let max_shift_px = measured.iter().cloned().fold(0.0f64, f64::max);
    let correction_magnitudes: Vec<f64> = evidence
        .corrections
        .iter()
        .map(|(x, y)| (x * x + y * y).sqrt())
        .collect();
    let applied = correction_magnitudes
        .iter()
        .filter(|value| **value > 1e-9)
        .count();
    let mean_correction = if correction_magnitudes.is_empty() {
        0.0
    } else {
        correction_magnitudes.iter().sum::<f64>() / correction_magnitudes.len() as f64
    };
    let max_correction = correction_magnitudes.iter().cloned().fold(0.0f64, f64::max);
    let workers = resolve_workers(request.params.workers).unwrap_or(1);
    let yolo = crate::memory_budget::shared_config().mode.is_yolo();
    json!({
        "operation": "video_stabilizer",
        "source": request.source.to_string_lossy(),
        "output": request.output.to_string_lossy(),
        "frames": video.frames.len(),
        "width": video.width,
        "height": video.height,
        "fps_num": video.fps.0,
        "fps_den": video.fps.1,
        "smoothing_window": request.params.smoothing_window,
        "strength": request.params.strength,
        "max_shift": request.params.max_shift,
        "border": border_name(request.params.border),
        "rolling_shutter": request.params.rolling_shutter,
        "readout_ms": request.params.readout_ms,
        "estimator": estimator_name(request.params.estimator),
        "block_size": request.params.block_size,
        "search_range": request.params.search_range,
        "estimator_scale": request.params.estimator_scale,
        "workers": workers,
        "yolo": yolo,
        "bitrate_kbps": request.bitrate_kbps,
        "audio_bitrate_kbps": request.audio_bitrate_kbps,
        "motion": {
            "pairs_measured": pairs_measured,
            "mean_shift_px": report_number(mean_shift),
            "max_shift_px": report_number(max_shift_px),
        },
        "correction": {
            "applied": applied,
            "mean_px": report_number(mean_correction),
            "max_px": report_number(max_correction),
        },
        "estimator_mix": {
            "phase": evidence.estimator_mix.0,
            "block": evidence.estimator_mix.1,
        },
        "audio_tracks": clip.audio.len(),
        "silent_audio": silent_audio,
        "elapsed_ms": started.elapsed().as_millis(),
    })
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn texture(width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .map(|pixel| {
                let x = pixel % width;
                let y = pixel / width;
                ((x * 37 + y * 91 + x * y * 13) % 197) as u8
            })
            .collect()
    }

    fn to_rgb(gray: &[u8]) -> Vec<u8> {
        gray.iter().flat_map(|&value| [value, value, value]).collect()
    }

    /// The picture whose content moved by (dx, dy), sampled on a torus so
    /// every block of the matcher sees the true shift.
    fn shifted(gray: &[u8], width: usize, height: usize, dx: i64, dy: i64) -> Vec<u8> {
        (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| {
                        let sx =
                            (((x as i64 - dx) % width as i64) + width as i64) % width as i64;
                        let sy =
                            (((y as i64 - dy) % height as i64) + height as i64) % height as i64;
                        gray[sy as usize * width + sx as usize]
                    })
                    .collect::<Vec<_>>()
            })
            .flatten()
            .collect()
    }

    fn jitter_frames(width: usize, height: usize, shifts: &[i64]) -> Vec<Vec<u8>> {
        let base = texture(width, height);
        shifts
            .iter()
            .map(|dx| to_rgb(&shifted(&base, width, height, *dx, 0)))
            .collect()
    }

    fn rms(values: &[f64]) -> f64 {
        (values.iter().map(|value| value * value).sum::<f64>() / values.len() as f64).sqrt()
    }

    fn measured_rms(frames: &[Vec<u8>], width: usize, height: usize) -> f64 {
        let mut motions = Vec::new();
        for pair in frames.windows(2) {
            let (x, y) = measure_pair_motion(&pair[0], &pair[1], width, height);
            motions.push((x * x + y * y).sqrt());
        }
        rms(&motions)
    }

    #[test]
    fn fft_round_trips_an_impulse() {
        let n = 16;
        let mut re = vec![0.0; n * n];
        let mut im = vec![0.0; n * n];
        re[5 * n + 3] = 1.0;
        let original = re.clone();
        fft2d(&mut re, &mut im, n);
        ifft2d(&mut re, &mut im, n);
        for index in 0..n * n {
            assert!((re[index] - original[index]).abs() < 1e-9, "index {index}");
            assert!(im[index].abs() < 1e-9, "index {index}");
        }
    }

    #[test]
    fn next_power_of_two_covers_the_edges() {
        assert_eq!(next_power_of_two(1), 2);
        assert_eq!(next_power_of_two(2), 2);
        assert_eq!(next_power_of_two(3), 4);
        assert_eq!(next_power_of_two(5), 8);
        assert_eq!(next_power_of_two(32), 32);
    }

    #[test]
    fn rgb24_luma_matches_the_bt601_weights() {
        let rgb = [255u8, 0, 0, 0, 255, 0, 0, 0, 255];
        assert_eq!(rgb24_luma(&rgb, 3, 1), vec![76, 149, 28]);
    }

    #[test]
    fn downsample_luma_averages_every_cell() {
        let luma: Vec<u8> = (1..=16).map(|value| value * 10).collect();
        let (out, width, height) = downsample_luma(&luma, 4, 4, 2);
        assert_eq!((width, height), (2, 2));
        assert_eq!(out, vec![35, 55, 115, 135]);
    }

    #[test]
    fn normalize_luma_centers_and_scales() {
        let norm = normalize_luma(&vec![10u8, 20, 30, 40]);
        let mean: f64 = norm.iter().sum::<f64>() / norm.len() as f64;
        assert!(mean.abs() < 1e-12);
        let variance: f64 = norm.iter().map(|value| value * value).sum::<f64>() / norm.len() as f64;
        assert!((variance - 1.0).abs() < 1e-12);
        let flat = normalize_luma(&vec![128u8; 8]);
        assert!(flat.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn phase_correlation_recovers_a_known_shift() {
        let (width, height) = (32, 32);
        let a = texture(width, height);
        let b = shifted(&a, width, height, 3, -2);
        let peak = phase_correlation(&normalize_luma(&a), &normalize_luma(&b), width, height)
            .expect("a phase peak");
        assert!((peak.x - 3.0).abs() < 0.35, "x is {}", peak.x);
        assert!((peak.y + 2.0).abs() < 0.35, "y is {}", peak.y);
        assert!(peak.confidence > 0.5, "confidence is {}", peak.confidence);
    }

    #[test]
    fn block_matching_recovers_a_known_shift() {
        let (width, height) = (64, 48);
        let a = texture(width, height);
        let b = shifted(&a, width, height, 3, -2);
        let peak =
            block_matching(&normalize_luma(&a), &normalize_luma(&b), width, height, 8, 8)
                .expect("a block peak");
        assert!((peak.x - 3.0).abs() < 0.6, "x is {}", peak.x);
        assert!((peak.y + 2.0).abs() < 0.6, "y is {}", peak.y);
    }

    #[test]
    fn flat_planes_carry_no_motion_evidence() {
        let flat = normalize_luma(&vec![128u8; 32 * 32]);
        assert!(flat.iter().all(|value| *value == 0.0));
        assert!(phase_correlation(&flat, &flat, 32, 32).is_none());
        assert!(block_matching(&flat, &flat, 32, 32, 8, 8).is_none());
    }

    #[test]
    fn fuse_pair_takes_the_stronger_estimator_and_scales_it() {
        let phase = PhasePeak { x: 2.0, y: 1.0, confidence: 0.9 };
        let block = PhasePeak { x: 5.0, y: 5.0, confidence: 0.4 };
        let both = fuse_pair(Estimator::Both, Some(phase), Some(block), 2);
        assert!(both.measured && both.phase_won);
        assert_eq!((both.x, both.y), (4.0, 2.0));

        let weak_phase = PhasePeak { x: 2.0, y: 1.0, confidence: 0.2 };
        let strong_block = PhasePeak { x: 5.0, y: 5.0, confidence: 0.8 };
        let fused = fuse_pair(Estimator::Both, Some(weak_phase), Some(strong_block), 1);
        assert!(fused.measured && !fused.phase_won);
        assert_eq!((fused.x, fused.y), (5.0, 5.0));

        let phase_only = fuse_pair(
            Estimator::Phase,
            Some(PhasePeak { x: 2.0, y: 1.0, confidence: 0.9 }),
            None,
            1,
        );
        assert!(phase_only.measured && phase_only.phase_won);

        let nothing = fuse_pair(Estimator::Block, None, None, 1);
        assert!(!nothing.measured && nothing.x == 0.0 && nothing.y == 0.0);
    }

    #[test]
    fn measure_pair_motion_reports_the_shift_of_a_moving_pattern() {
        let (width, height) = (64, 48);
        let previous = to_rgb(&texture(width, height));
        let next = to_rgb(&shifted(&texture(width, height), width, height, 3, -2));
        let (x, y) = measure_pair_motion(&previous, &next, width, height);
        assert!((x - 3.0).abs() < 0.6, "x is {x}");
        assert!((y + 2.0).abs() < 0.6, "y is {y}");
    }

    #[test]
    fn camera_path_accumulates_the_pair_motions() {
        let motions = vec![
            PairMotion { x: 2.0, y: 0.0, measured: true, phase_won: true },
            PairMotion { x: -1.0, y: 3.0, measured: true, phase_won: false },
            PairMotion { x: 0.5, y: 0.0, measured: false, phase_won: false },
        ];
        let path = camera_path(&motions);
        assert_eq!(path[0], (0.0, 0.0));
        assert_eq!(path[1], (2.0, 0.0));
        assert_eq!(path[2], (1.0, 3.0));
        assert_eq!(path[3], (1.5, 3.0));
    }

    #[test]
    fn smooth_path_clamps_at_the_endpoints() {
        let path = vec![(0.0, 0.0), (2.0, 0.0), (1.0, 3.0), (1.5, 3.0)];
        let smooth = smooth_path(&path, 3);
        let expected = [(1.0, 0.0), (1.0, 1.0), (1.5, 2.0), (1.25, 3.0)];
        for (got, want) in smooth.iter().zip(expected.iter()) {
            assert!(
                (got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12,
                "{got:?} against {want:?}"
            );
        }
        assert!(smooth_path(&[], 5).is_empty());
    }

    #[test]
    fn corrections_scale_clamp_and_keep_their_direction() {
        let path = vec![(0.0, 0.0), (10.0, 0.0)];
        let zero = vec![(0.0, 0.0); 2];
        let clamped = corrections(&path, &zero, 1.0, 4.0);
        assert_eq!(clamped[0], (0.0, 0.0));
        assert!((clamped[1].0 - 4.0).abs() < 1e-12);
        assert!(clamped[1].1.abs() < 1e-12);

        let scaled = corrections(&path, &zero, 0.5, 100.0);
        assert!((scaled[1].0 - 5.0).abs() < 1e-12);

        let diagonal = corrections(&[(3.0, 4.0)], &[(0.0, 0.0)], 1.0, 2.5);
        assert!((diagonal[0].0 - 1.5).abs() < 1e-12);
        assert!((diagonal[0].1 - 2.0).abs() < 1e-12);
    }

    #[test]
    fn fold_reflect_bounces_at_the_edges() {
        assert!((fold_reflect(5.0, 10.0) - 5.0).abs() < 1e-12);
        assert!((fold_reflect(-5.0, 10.0) - 5.0).abs() < 1e-12);
        assert!((fold_reflect(15.0, 10.0) - 5.0).abs() < 1e-12);
        assert!((fold_reflect(25.0, 10.0) - 5.0).abs() < 1e-12);
        assert!((fold_reflect(-15.0, 10.0) - 5.0).abs() < 1e-12);
        assert_eq!(fold_reflect(3.0, 0.0), 0.0);
    }

    #[test]
    fn border_plan_sizes_the_crop_and_the_zoom() {
        let corrections = [(2.4, -1.2), (-0.5, 3.0)];
        let crop = border_plan(Border::Crop, 100, 80, &corrections);
        assert_eq!(crop.crop.unwrap(), (3, 3));
        let zoom = border_plan(Border::Zoom, 100, 80, &corrections);
        let (margin_x, margin_y, inner_x, inner_y) = zoom.zoom.unwrap();
        assert_eq!((margin_x, margin_y), (3.0, 3.0));
        assert_eq!((inner_x, inner_y), (94.0, 74.0));
        let mirror = border_plan(Border::Mirror, 100, 80, &corrections);
        assert!(mirror.crop.is_none() && mirror.zoom.is_none());
    }

    #[test]
    fn bilinear_sampling_interpolates_and_clamps() {
        let mut source = vec![0u8; 4 * 4 * 3];
        source[0] = 255;
        source[1] = 255;
        source[2] = 255;
        assert_eq!(sample_bilinear(&source, 4, 4, 0.0, 0.0), [255, 255, 255]);
        assert_eq!(sample_bilinear(&source, 4, 4, 0.5, 0.0), [128, 128, 128]);
        assert_eq!(sample_bilinear(&source, 4, 4, -5.0, 9.0), [0, 0, 0]);
    }

    #[test]
    fn the_rolling_shutter_shear_slants_every_scanline_differently() {
        let (width, height) = (32, 32);
        let mut source = vec![0u8; width * height * 3];
        for y in 0..height {
            let base = (y * width + 16) * 3;
            source[base] = 255;
            source[base + 1] = 255;
            source[base + 2] = 255;
        }
        let plan = border_plan(Border::Crop, width, height, &[(0.0, 0.0)]);

        // A positive roll_x samples the top rows two pixels left and the
        // bottom rows right, so the white column lands at different
        // columns per scanline.
        let mut sheared = vec![0u8; width * height * 3];
        warp_frame(
            &source,
            width,
            height,
            &mut sheared,
            (0.0, 0.0),
            (4.0, 0.0),
            Border::Crop,
            &plan,
        );
        assert_eq!(sheared[(0 * width + 18) * 3], 255);
        assert_eq!(sheared[(0 * width + 16) * 3], 0);
        assert!(sheared[(31 * width + 14) * 3] >= 200, "the bottom row shear");
        assert_eq!(sheared[(31 * width + 16) * 3], 0);

        let mut straight = vec![0u8; width * height * 3];
        warp_frame(
            &source,
            width,
            height,
            &mut straight,
            (0.0, 0.0),
            (0.0, 0.0),
            Border::Crop,
            &plan,
        );
        for y in [0usize, 16, 31] {
            assert_eq!(straight[(y * width + 16) * 3], 255, "row {y}");
            assert_eq!(straight[(y * width + 18) * 3], 0, "row {y}");
        }
    }

    #[test]
    fn the_rolling_shutter_flag_gates_the_shear() {
        let (width, height) = (64, 48);
        let shifts: Vec<i64> = (0..8).map(|index| index as i64 * 2).collect();
        let frames = jitter_frames(width, height, &shifts);
        let sheared = stabilize_frames(
            &frames,
            width,
            height,
            (25, 1),
            &StabilizationParams {
                rolling_shutter: true,
                ..StabilizationParams::default()
            },
        )
        .expect("stabilize with the shutter on");
        let straight = stabilize_frames(
            &frames,
            width,
            height,
            (25, 1),
            &StabilizationParams {
                rolling_shutter: false,
                ..StabilizationParams::default()
            },
        )
        .expect("stabilize with the shutter off");
        assert_eq!(sheared.frames.len(), straight.frames.len());
        assert_ne!(
            sheared.frames, straight.frames,
            "the rolling-shutter flag changes the written pictures"
        );
    }

    #[test]
    fn zero_strength_leaves_every_picture_unchanged() {
        let (width, height) = (32, 24);
        let frames = jitter_frames(width, height, &[0, 3, 0, 3]);
        let params = StabilizationParams {
            strength: 0.0,
            ..StabilizationParams::default()
        };
        let video =
            stabilize_frames(&frames, width, height, (30, 1), &params).expect("stabilize");
        assert_eq!(video.width, width);
        assert_eq!(video.height, height);
        assert_eq!(video.fps, (30, 1));
        assert_eq!(video.frames.len(), frames.len());
        for (out, source) in video.frames.iter().zip(frames.iter()) {
            assert_eq!(out, source);
        }
    }

    #[test]
    fn stabilization_reduces_the_jitter_of_a_shifting_clip() {
        let (width, height) = (64, 48);
        let frames = jitter_frames(width, height, &[0, 2, 0, 2, 0, 2, 0, 2]);
        let input_rms = measured_rms(&frames, width, height);
        assert!(input_rms > 1.5, "the test material must carry jitter: {input_rms}");

        for border in [Border::Crop, Border::Zoom] {
            let params = StabilizationParams {
                smoothing_window: 3,
                border,
                ..StabilizationParams::default()
            };
            let video =
                stabilize_frames(&frames, width, height, (30, 1), &params).expect("stabilize");
            let output_rms = measured_rms(&video.frames, width, height);
            assert!(
                output_rms < 0.6 * input_rms,
                "{border:?} left {output_rms} of {input_rms} jitter"
            );
        }
    }

    #[test]
    fn validate_request_refuses_unknown_fields_and_bad_values() {
        let good = json!({"source": "in.mp4", "output": "out.mp4"});
        assert!(validate_request(&good).is_ok());

        let mut unknown = good.clone();
        unknown["shaky"] = json!(true);
        let error = validate_request(&unknown).unwrap_err();
        assert!(error.contains("shaky"), "{error}");

        let traversal = json!({"source": "../in.mp4", "output": "out.mp4"});
        assert!(validate_request(&traversal).unwrap_err().contains("traversal"));

        let missing = json!({"source": "in.mp4"});
        assert!(validate_request(&missing).unwrap_err().contains("output"));

        let strength = json!({"source": "in.mp4", "output": "out.mp4", "strength": 1.5});
        assert!(validate_request(&strength).is_err());

        let even = json!({"source": "in.mp4", "output": "out.mp4", "smoothing_window": 30});
        assert!(validate_request(&even).unwrap_err().contains("odd"));

        let border = json!({"source": "in.mp4", "output": "out.mp4", "border": "diagonal"});
        assert!(validate_request(&border).is_err());

        let readout = json!({"source": "in.mp4", "output": "out.mp4", "readout_ms": 0.0});
        assert!(validate_request(&readout).is_err());

        let block = json!({"source": "in.mp4", "output": "out.mp4", "block_size": 4});
        assert!(validate_request(&block).unwrap_err().contains("8 pixel"));
    }

    #[test]
    fn validate_defaults_refuse_the_request_only_fields() {
        let good = json!({"strength": 0.8, "border": "zoom"});
        assert!(validate_defaults(&good).is_ok());

        let with_source = json!({"source": "in.mp4"});
        let error = validate_defaults(&with_source).unwrap_err();
        assert!(error.contains("source"), "{error}");
        assert!(error.contains("saved default"), "{error}");

        let with_output = json!({"output": "out.mp4"});
        assert!(validate_defaults(&with_output).is_err());

        let unknown = json!({"shaky": true});
        assert!(validate_defaults(&unknown).unwrap_err().contains("shaky"));

        let bad = json!({"smoothing_window": 2});
        assert!(validate_defaults(&bad).is_err());
    }

    #[test]
    fn parse_request_fills_the_defaults_and_the_overrides() {
        let request =
            parse_request(&json!({"source": "in.mp4", "output": "out.mp4"})).expect("parse");
        assert_eq!(request.source, Path::new("in.mp4"));
        assert_eq!(request.output, Path::new("out.mp4"));
        assert_eq!(request.params.smoothing_window, DEFAULT_SMOOTHING_WINDOW);
        assert_eq!(request.params.strength, DEFAULT_STRENGTH);
        assert_eq!(request.params.max_shift, DEFAULT_MAX_SHIFT);
        assert_eq!(request.params.border, Border::Crop);
        assert!(!request.params.rolling_shutter);
        assert_eq!(request.params.readout_ms, DEFAULT_READOUT_MS);
        assert_eq!(request.params.estimator, Estimator::Both);
        assert_eq!(request.params.block_size, DEFAULT_BLOCK_SIZE);
        assert_eq!(request.params.search_range, DEFAULT_SEARCH_RANGE);
        assert_eq!(request.params.estimator_scale, DEFAULT_ESTIMATOR_SCALE);
        assert_eq!(request.params.workers, 0);
        assert_eq!(request.bitrate_kbps, DEFAULT_BITRATE_KBPS);
        assert_eq!(request.audio_bitrate_kbps, DEFAULT_AUDIO_BITRATE_KBPS);

        let request = parse_request(&json!({
            "source": "in.mov",
            "output": "out.mkv",
            "smoothing_window": 5,
            "strength": 0.5,
            "max_shift": 8.0,
            "border": "mirror",
            "rolling_shutter": true,
            "readout_ms": 8.0,
            "estimator": "phase",
            "block_size": 16,
            "search_range": 8,
            "estimator_scale": 2,
            "workers": 4,
            "bitrate_kbps": 8000,
            "audio_bitrate_kbps": 128,
        }))
        .expect("parse");
        assert_eq!(request.params.smoothing_window, 5);
        assert_eq!(request.params.strength, 0.5);
        assert_eq!(request.params.max_shift, 8.0);
        assert_eq!(request.params.border, Border::Mirror);
        assert!(request.params.rolling_shutter);
        assert_eq!(request.params.readout_ms, 8.0);
        assert_eq!(request.params.estimator, Estimator::Phase);
        assert_eq!(request.params.block_size, 16);
        assert_eq!(request.params.search_range, 8);
        assert_eq!(request.params.estimator_scale, 2);
        assert_eq!(request.params.workers, 4);
        assert_eq!(request.bitrate_kbps, 8000);
        assert_eq!(request.audio_bitrate_kbps, 128);
    }

    #[test]
    fn result_json_reports_every_field_of_the_contract() {
        let request =
            parse_request(&json!({"source": "in.mp4", "output": "out.mp4"})).expect("parse");
        let video = StabilizedVideo {
            width: 64,
            height: 48,
            fps: (30, 1),
            frames: vec![vec![0u8; 64 * 48 * 3]; 3],
        };
        let clip = StabilizationClip {
            width: 64,
            height: 48,
            fps: (30, 1),
            frames: Vec::new(),
            audio: Vec::new(),
        };
        let evidence = StabilizationEvidence {
            motions: vec![
                PairMotion { x: 1.0, y: 0.0, measured: true, phase_won: true },
                PairMotion { x: 0.0, y: 0.0, measured: false, phase_won: false },
            ],
            corrections: vec![(1.0, 0.0), (0.0, 0.0)],
            estimator_mix: (1, 0),
        };
        let result = result_json(&request, &video, &clip, &evidence, true, Instant::now());
        for key in [
            "operation",
            "source",
            "output",
            "frames",
            "width",
            "height",
            "fps_num",
            "fps_den",
            "smoothing_window",
            "strength",
            "max_shift",
            "border",
            "rolling_shutter",
            "readout_ms",
            "estimator",
            "block_size",
            "search_range",
            "estimator_scale",
            "workers",
            "yolo",
            "bitrate_kbps",
            "audio_bitrate_kbps",
            "motion",
            "correction",
            "estimator_mix",
            "audio_tracks",
            "silent_audio",
            "elapsed_ms",
        ] {
            assert!(result.get(key).is_some(), "the result carries no {key}");
        }
        assert_eq!(result["operation"], "video_stabilizer");
        assert_eq!(result["frames"], 3);
        assert_eq!(result["motion"]["pairs_measured"], 1);
        assert_eq!(result["motion"]["mean_shift_px"], 1.0);
        assert_eq!(result["motion"]["max_shift_px"], 1.0);
        assert_eq!(result["correction"]["applied"], 1);
        assert_eq!(result["estimator_mix"]["phase"], 1);
        assert_eq!(result["estimator_mix"]["block"], 0);
        assert_eq!(result["silent_audio"], true);
        assert_eq!(result["audio_tracks"], 0);
    }

    struct Capture {
        video: StabilizedVideo,
        tracks: Vec<HostAudioTrack>,
        bitrate_kbps: u32,
        audio_bitrate_kbps: u32,
    }

    impl Clone for Capture {
        fn clone(&self) -> Self {
            Self {
                video: self.video.clone(),
                tracks: self.tracks.clone(),
                bitrate_kbps: self.bitrate_kbps,
                audio_bitrate_kbps: self.audio_bitrate_kbps,
            }
        }
    }

    static CAPTURED: Mutex<Option<Capture>> = Mutex::new(None);

    fn synthetic_reader(_path: &Path) -> R<StabilizationClip> {
        let (width, height) = (32, 24);
        Ok(StabilizationClip {
            width,
            height,
            fps: (30, 1),
            frames: jitter_frames(width, height, &[0, 3, 0, 3]),
            audio: Vec::new(),
        })
    }

    fn capturing_writer(
        _path: &Path,
        video: &StabilizedVideo,
        tracks: &[HostAudioTrack],
        bitrate_kbps: u32,
        audio_bitrate_kbps: u32,
    ) -> R<()> {
        *CAPTURED.lock().unwrap() = Some(Capture {
            video: video.clone(),
            tracks: tracks.to_vec(),
            bitrate_kbps,
            audio_bitrate_kbps,
        });
        Ok(())
    }

    fn register_dummy_host() {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| register_host(synthetic_reader, capturing_writer));
    }

    #[test]
    fn operation_enforces_the_source_and_output_gates() {
        register_dummy_host();
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = crate::media_pipeline::scratch_dir("vs-unit-gates", "gates");

        let missing = operation(&json!({
            "source": manifest.join("no-such-source.mp4").to_string_lossy(),
            "output": dir.join("out.mp4").to_string_lossy(),
        }))
        .unwrap_err();
        assert!(missing.contains("not a readable file"), "{missing}");

        let wrong_extension = operation(&json!({
            "source": manifest.join("Cargo.toml").to_string_lossy(),
            "output": dir.join("out.avi").to_string_lossy(),
        }))
        .unwrap_err();
        assert!(
            wrong_extension.contains("not one of mp4, mov, mkv"),
            "{wrong_extension}"
        );

        let same = dir.join("same.mp4");
        std::fs::write(&same, b"x").expect("write");
        let same_path = operation(&json!({
            "source": same.to_string_lossy(),
            "output": same.to_string_lossy(),
        }))
        .unwrap_err();
        assert!(same_path.contains("same path"), "{same_path}");

        let taken = dir.join("taken.mp4");
        std::fs::write(&taken, b"x").expect("write");
        let existing = operation(&json!({
            "source": same.to_string_lossy(),
            "output": taken.to_string_lossy(),
        }))
        .unwrap_err();
        assert!(existing.contains("already exists"), "{existing}");
    }

    #[test]
    fn operation_stabilizes_a_synthetic_clip_and_reports_the_result() {
        register_dummy_host();
        let dir = crate::media_pipeline::scratch_dir("vs-unit-operation", "operation");
        let source = dir.join("in.mp4");
        std::fs::write(&source, b"synthetic").expect("write");
        let output = dir.join("out.mp4");

        let result = operation(&json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }))
        .expect("the operation runs");

        assert_eq!(result["operation"], "video_stabilizer");
        assert_eq!(result["frames"], 4);
        assert_eq!(result["width"], 32);
        assert_eq!(result["height"], 24);
        assert_eq!(result["silent_audio"], true);
        assert_eq!(result["audio_tracks"], 0);
        assert!(result["motion"]["pairs_measured"].as_u64().expect("pairs") >= 2);
        assert!(result["correction"]["applied"].as_u64().expect("applied") >= 1);

        let captured = CAPTURED.lock().unwrap().clone().expect("a capture");
        assert_eq!(captured.video.frames.len(), 4);
        assert_eq!(captured.video.frames[0].len(), 32 * 24 * 3);
        assert_eq!(captured.tracks.len(), 1);
        assert_eq!(captured.tracks[0].sample_rate, SILENT_AUDIO_SAMPLE_RATE);
        assert_eq!(captured.tracks[0].channels, 2);
        assert!(!captured.tracks[0].samples.is_empty());
        assert_eq!(captured.bitrate_kbps, DEFAULT_BITRATE_KBPS);
        assert_eq!(captured.audio_bitrate_kbps, DEFAULT_AUDIO_BITRATE_KBPS);
    }
}