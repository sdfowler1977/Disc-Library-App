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
//! The measurement is two-fold and reads only the real pictures at full source
//! precision:
//!
//! * the motion of every picture pair, through the shipped optical-flow
//!   estimator in [`crate::time_remap`], reduced to one robust global shift;
//! * the within-picture shear of every picture, by aligning sampled scanlines
//!   to the picture's centre scanline with normalized mean absolute difference
//!   and sub-pixel refinement, then fitting the displacement profile with a
//!   straight line.
//!
//! Source precision (8/10/12/16-bit, 4:2:0/4:2:2/4:4:4 chroma, optional alpha,
//! and colourimetry) is preserved end-to-end across decode, warp, preview, and
//! output encoding. Memory budgets are probed from container headers and
//! reserved for the true peak working set before decoding pixels, while YOLO
//! mode lifts software budget and search/analysis caps per R16.
//!
//! Every operational setting is runtime-configurable: the request carries
//! them, the operations widget declares them, and the saved operation default
//! persists them between runs.

use crate::audio_mastering::Soundtrack;
use crate::footage::{
    pack_b64a, pack_yuv16, probe_precision_header, read_precision_budgeted, yuv16_fourcc,
    PrecisionClip, PrecisionFrame, PrecisionHeader, PrecisionVideoReader,
};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    aac::{resample_pcm_i16, AacEncoder},
    h264::{RateControlMode, RealH264Encoder},
    mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer},
    types::MediaTags,
};
use crate::memory_budget::{host_cpu_cores, shared_mode, BudgetLease, ResourceMode};
use crate::time_remap::{ChromaSubsampling, ColorMetadata, Colour, Picture, YuvPicture};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};

pub type R<T> = Result<T, String>;

/// The actions the operation answers.
pub const ACTIONS: [&str; 3] = ["analyze", "correct", "preview"];
/// The scan directions the operation accepts.
pub const SCAN_DIRECTIONS: [&str; 3] = ["auto", "top_down", "bottom_up"];
/// The border modes the warp fills exposed edges with.
pub const BORDERS: [&str; 3] = ["reflect", "clamp", "crop"];

/// The default output bitrate in kilobits per second.
pub const DEFAULT_BITRATE_KBPS: u32 = 8_000;
/// The default output audio bitrate in kilobits per second.
pub const DEFAULT_AUDIO_BITRATE_KBPS: u32 = 256;
/// The default correction strength: the measured shear removed in full.
pub const DEFAULT_CORRECTION_STRENGTH: f64 = 1.0;
/// The default wobble correction strength.
pub const DEFAULT_WOBBLE_STRENGTH: f64 = 0.5;
/// The default optical-flow refinement pass count.
pub const DEFAULT_REFINEMENTS: u32 = 4;
/// The default number of scanlines sampled for the within-picture shear
/// measurement.
pub const DEFAULT_SHEAR_SAMPLE_ROWS: usize = 24;
/// The default height the motion estimator works at in Standard/Performance
/// mode unless the operator fixes one or YOLO mode lifts it.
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
    /// How many scanlines to sample for the within-picture shear measurement.
    pub shear_sample_rows: usize,
    /// The height the motion estimator works at; zero derives it from the
    /// picture (or uses full height in YOLO mode).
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
    /// The output audio bitrate in kilobits per second.
    pub audio_bitrate_kbps: u32,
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
            shear_sample_rows: DEFAULT_SHEAR_SAMPLE_ROWS,
            analysis_height: 0,
            refinements: DEFAULT_REFINEMENTS,
            border: "reflect".into(),
            workers: 0,
            bitrate_kbps: DEFAULT_BITRATE_KBPS,
            audio_bitrate_kbps: DEFAULT_AUDIO_BITRATE_KBPS,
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
            .ok()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} carries {text:?}, which is not a finite number")),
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

fn non_negative_strength(input: &Value, key: &str, default: f64) -> R<f64> {
    let value = number_of(input, key)?.unwrap_or(default);
    if !value.is_finite() {
        return Err(format!("{key} carries {value}, which is not finite"));
    }
    if value < 0.0 {
        return Err(format!("{key} carries {value}, which must be non-negative"));
    }
    Ok(value)
}

/// Reads and validates every operational field from one request object.
///
/// Search radius, refinement passes, strengths, analysis height, smoothing
/// window, and worker counts carry no unconditional software ceilings; YOLO
/// mode further lifts auto-derived software defaults per R16.
fn read_settings(input: &Value) -> R<Settings> {
    let mut settings = Settings::default();
    if let Some(action) = choice_of(input, "action", &ACTIONS)? {
        settings.action = action.to_owned();
    }
    settings.source = path_field(input, "source", false)?.unwrap_or_default();
    settings.output = path_field(input, "output", false)?.unwrap_or_default();
    settings.report = path_field(input, "report", false)?;
    settings.correction_strength =
        non_negative_strength(input, "correction_strength", DEFAULT_CORRECTION_STRENGTH)?;
    settings.wobble_strength =
        non_negative_strength(input, "wobble_strength", DEFAULT_WOBBLE_STRENGTH)?;
    if let Some(direction) = choice_of(input, "scan_direction", &SCAN_DIRECTIONS)? {
        settings.scan_direction = direction.to_owned();
    }
    settings.readout_ms = number_of(input, "readout_ms")?.unwrap_or(0.0).max(0.0);
    settings.exposure_ms = number_of(input, "exposure_ms")?.unwrap_or(0.0).max(0.0);
    settings.smoothing_window = count_of_usize(input, "smoothing_window")?.unwrap_or(0);
    settings.search_radius = count_of_u32(input, "search_radius")?.unwrap_or(0);
    settings.shear_sample_rows = match count_of_usize(input, "shear_sample_rows")? {
        None => DEFAULT_SHEAR_SAMPLE_ROWS,
        Some(value) if value < 2 => return Err("shear_sample_rows must be at least 2".into()),
        Some(value) => value,
    };
    settings.analysis_height = count_of_usize(input, "analysis_height")?.unwrap_or(0);
    settings.refinements = match count_of_u32(input, "refinements")? {
        None => DEFAULT_REFINEMENTS,
        Some(0) => return Err("refinements must be at least 1".into()),
        Some(value) => value,
    };
    if let Some(border) = choice_of(input, "border", &BORDERS)? {
        settings.border = border.to_owned();
    }
    settings.workers = count_of_usize(input, "workers")?.unwrap_or(0);
    settings.bitrate_kbps = count_of_u32(input, "bitrate_kbps")?.unwrap_or(DEFAULT_BITRATE_KBPS);
    settings.audio_bitrate_kbps = match count_of_u32(input, "audio_bitrate_kbps")? {
        None => DEFAULT_AUDIO_BITRATE_KBPS,
        Some(0) => return Err("audio_bitrate_kbps must be at least 1".into()),
        Some(value) => value,
    };
    settings.frame = count_of_usize(input, "frame")?;
    settings.timestamp_ms = number_of(input, "timestamp_ms")?
        .map(|value| {
            if value < 0.0 {
                return Err(format!(
                    "timestamp_ms carries {value}, which must be non-negative"
                ));
            }
            Ok(value)
        })
        .transpose()?;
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
    validate_output_paths(&settings)?;
    Ok(Request { settings })
}

fn resolve_path_components(path: &Path, symlink_hops: usize) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    if let Ok(canon) = std::fs::canonicalize(&absolute) {
        return canon;
    }
    let mut resolved = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            Component::RootDir => resolved.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if let Ok(canon) = std::fs::canonicalize(&resolved) {
                    resolved = canon;
                }
                resolved.pop();
            }
            Component::Normal(segment) => {
                resolved.push(segment);
                if let Ok(canon) = std::fs::canonicalize(&resolved) {
                    resolved = canon;
                } else if symlink_hops > 0 {
                    if let Ok(target) = std::fs::read_link(&resolved) {
                        let base = resolved.parent().map(Path::to_path_buf).unwrap_or_default();
                        let next = if target.is_absolute() {
                            target
                        } else {
                            base.join(target)
                        };
                        resolved = resolve_path_components(&next, symlink_hops - 1);
                    }
                }
            }
        }
    }
    resolved
}

/// Normalizes a path to a canonicalized absolute form, resolving symlinks
/// (including symlinked ancestors and dangling symlinks) and collapsing `.`/`..`
/// components even when the final file does not yet exist on disk.
fn normalize_path(path: &Path) -> PathBuf {
    resolve_path_components(path, 16)
}

#[cfg(windows)]
fn path_comparison_key(path: &Path) -> String {
    let normalized = normalize_path(path);
    let raw = normalized.to_string_lossy();
    let stripped = if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        raw.into_owned()
    };
    stripped.to_lowercase()
}

/// True when two paths refer to the same underlying file or planned target,
/// including relative vs absolute forms, `.`/`..`, symlinks, and hard links.
fn same_path(left: &Path, right: &Path) -> bool {
    if disc_os_ffi::fs::same_file_identity(left, right) {
        return true;
    }
    #[cfg(windows)]
    {
        path_comparison_key(left) == path_comparison_key(right)
    }
    #[cfg(not(windows))]
    {
        normalize_path(left) == normalize_path(right)
    }
}

fn check_report_path_aliases(
    report: &Path,
    source: &Path,
    output: Option<&Path>,
    preview: Option<&Path>,
) -> R<()> {
    if same_path(report, source) {
        return Err(format!(
            "Refusing to write report to {}: report path aliases source {}",
            report.display(),
            source.display()
        ));
    }
    if let Some(output) = output {
        if same_path(report, output) {
            return Err(format!(
                "Refusing to write report to {}: report path aliases output {}",
                report.display(),
                output.display()
            ));
        }
    }
    if let Some(preview) = preview {
        if same_path(report, preview) {
            return Err(format!(
                "Refusing to write report to {}: report path aliases preview output {}",
                report.display(),
                preview.display()
            ));
        }
    }
    Ok(())
}

fn validate_output_paths(settings: &Settings) -> R<()> {
    let source = Path::new(&settings.source);
    let output = (!settings.output.is_empty()).then_some(Path::new(&settings.output));
    if settings.action == "correct" {
        if let Some(out) = output {
            if same_path(source, out) {
                return Err(format!(
                    "Refusing to write output to {}: output path aliases source {}",
                    out.display(),
                    source.display()
                ));
            }
        }
    }
    let preview = if settings.action == "preview" {
        let preview_str = preview_path(settings)?;
        let preview_p = PathBuf::from(preview_str);
        if same_path(source, &preview_p) {
            return Err(format!(
                "Refusing to write preview to {}: preview path aliases source {}",
                preview_p.display(),
                source.display()
            ));
        }
        Some(preview_p)
    } else {
        None
    };
    if let Some(ref report) = settings.report {
        check_report_path_aliases(Path::new(report), source, output, preview.as_deref())?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Mode-aware resolution & pre-decode memory accounting (R4, R16)
// ---------------------------------------------------------------------------

fn resolve_workers(workers: usize, pictures: usize, _mode: ResourceMode) -> usize {
    let machine = host_cpu_cores();
    let work_items = pictures.max(1);
    if workers == 0 {
        machine.min(work_items).max(1)
    } else {
        workers.min(work_items).max(1)
    }
}

fn effective_analysis_height(settings: &Settings, height: usize, mode: ResourceMode) -> usize {
    if settings.analysis_height > 0 {
        settings.analysis_height
    } else if mode.is_yolo() {
        height.max(1)
    } else {
        AUTO_ANALYSIS_HEIGHT
    }
}

fn effective_shear_search_radius(
    settings: &Settings,
    width: usize,
    height: usize,
    mode: ResourceMode,
) -> i32 {
    if settings.search_radius > 0 {
        settings.search_radius.min(i32::MAX as u32) as i32
    } else if mode.is_yolo() {
        ((width.min(height) as f64 / 2.0).ceil() as i32).max(4)
    } else {
        ((height as f64 / 8.0).ceil() as i32).max(4)
    }
}

fn effective_smoothing_window(
    settings: &Settings,
    frame_count: usize,
    mode: ResourceMode,
) -> usize {
    if frame_count == 0 {
        return 1;
    }
    if settings.smoothing_window > 0 {
        settings.smoothing_window.clamp(1, frame_count)
    } else if mode.is_yolo() {
        (frame_count / 4).max(1)
    } else {
        (frame_count / 4).clamp(1, 9)
    }
}

fn estimate_precision_frame_bytes(
    width: usize,
    height: usize,
    chroma: ChromaSubsampling,
    has_alpha: bool,
    is_native_yuv: bool,
) -> R<u64> {
    let w_u64 = u64::try_from(width).map_err(|_| "Picture width overflows memory accounting")?;
    let h_u64 = u64::try_from(height).map_err(|_| "Picture height overflows memory accounting")?;
    let pixels = w_u64
        .checked_mul(h_u64)
        .ok_or("Picture dimensions overflow memory accounting")?;
    if is_native_yuv {
        let w_u32 =
            u32::try_from(width).map_err(|_| "Picture width overflows chroma dimensions")?;
        let h_u32 =
            u32::try_from(height).map_err(|_| "Picture height overflows chroma dimensions")?;
        let (cw, ch) = chroma.chroma_dimensions(w_u32, h_u32);
        let chroma_pixels = u64::from(cw)
            .checked_mul(u64::from(ch))
            .ok_or("Chroma dimensions overflow memory accounting")?;
        let alpha_pixels = if has_alpha { pixels } else { 0 };
        let samples = pixels
            .checked_add(chroma_pixels.checked_mul(2).ok_or("Chroma bytes overflow")?)
            .and_then(|n| n.checked_add(alpha_pixels))
            .ok_or("Plane sample count overflows memory accounting")?;
        samples
            .checked_mul(std::mem::size_of::<u16>() as u64)
            .ok_or_else(|| "Frame byte size overflows memory accounting".into())
    } else {
        let per_pixel = if has_alpha { 8u64 } else { 6u64 };
        pixels
            .checked_mul(per_pixel)
            .ok_or_else(|| "Frame byte size overflows memory accounting".into())
    }
}

/// Computes the peak live buffers allocated during `preview` on top of the
/// resident decoded clip and audio tracks:
/// - the warped `PrecisionFrame` (`warped_bytes`),
/// - the RGB16 `Picture` produced by `frame_as_rgb16` (`rgb16_bytes`),
/// - for 8-bit previews, the RGB24 conversion (`rgb24_bytes`) held alive while
///   `write_preview_ppm` builds the PPM byte buffer, and
/// - the PPM byte buffer (`ppm_header_bytes + ppm_pixel_bytes`).
fn estimate_preview_buffers_bytes(
    width: usize,
    height: usize,
    bit_depth: u8,
    chroma: ChromaSubsampling,
    has_alpha: bool,
    is_native_yuv: bool,
) -> R<u64> {
    let w_u64 =
        u64::try_from(width).map_err(|_| "Preview width overflows memory accounting")?;
    let h_u64 =
        u64::try_from(height).map_err(|_| "Preview height overflows memory accounting")?;
    let pixels = w_u64
        .checked_mul(h_u64)
        .ok_or("Preview picture dimensions overflow memory accounting")?;
    let warped_bytes =
        estimate_precision_frame_bytes(width, height, chroma, has_alpha, is_native_yuv)?;
    let rgb16_per_px = if has_alpha { 8u64 } else { 6u64 };
    let rgb16_bytes = pixels
        .checked_mul(rgb16_per_px)
        .ok_or("Preview RGB16 conversion buffer overflows memory accounting")?;
    let max_val = if bit_depth > 8 { 65535u16 } else { 255u16 };
    let ppm_header_bytes = format!("P6\n{width} {height}\n{max_val}\n").len() as u64;
    let (rgb24_bytes, ppm_pixel_bytes) = if bit_depth > 8 {
        let ppm_pixels = pixels
            .checked_mul(6)
            .ok_or("16-bit preview PPM buffer overflows memory accounting")?;
        (0u64, ppm_pixels)
    } else {
        let rgb24 = pixels
            .checked_mul(3)
            .ok_or("8-bit preview RGB24 conversion buffer overflows memory accounting")?;
        (rgb24, rgb24)
    };
    let ppm_bytes = ppm_header_bytes
        .checked_add(ppm_pixel_bytes)
        .ok_or("Preview PPM buffer overflows memory accounting")?;
    let ppm_peak = warped_bytes
        .checked_add(rgb16_bytes)
        .and_then(|b| b.checked_add(rgb24_bytes))
        .and_then(|b| b.checked_add(ppm_bytes))
        .ok_or("Preview working set overflows memory accounting")?;
    let luma_u16_bytes = pixels
        .checked_mul(std::mem::size_of::<u16>() as u64)
        .ok_or("Preview luma buffer overflows memory accounting")?;
    let measure_peak = warped_bytes
        .checked_add(luma_u16_bytes)
        .ok_or("Preview measurement working set overflows memory accounting")?;
    Ok(ppm_peak.max(measure_peak))
}

/// Extra RGB24 video-buffer residency incurred during fallback decode paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeFallbackOverhead {
    /// Native precision decode (MP4/MOV, Matroska, or AVI v210/yuv16/BGRA32),
    /// or post-decode accounting after temporary decode buffers are dropped.
    None,
    /// Generic sequential fallback (`footage::read_precision_budgeted`): builds
    /// RGB16 frames one at a time and drops each RGB24 frame as it converts,
    /// so at most one RGB24 frame (`3 B/px`) coexists with RGB16 output.
    SequentialRgb24,
    /// Standard AVI fallback (`legacy_footage::read_avi_precision` -> `read_avi`):
    /// retains the full RGB24 frame list (`3 B/px * frames`) while building
    /// RGB16 output (`6 B/px * frames`), totaling `9 B/px` of video buffers.
    AviRetainedRgb24,
}

fn classify_decode_fallback(source: &Path, header: &PrecisionHeader) -> DecodeFallbackOverhead {
    if matches!(
        crate::media_pipeline::source::detect(source),
        Ok(crate::media_pipeline::source::SourceKind::Avi)
    ) {
        // `read_avi_precision` decodes v210 (10-bit), yuv16 (16-bit), and
        // 32-bit BGRA (`has_alpha == true`) directly; all other 8-bit opaque
        // AVI paths fall through to `read_avi` and retain the full RGB24 list.
        if header.bit_depth == 8 && !header.has_alpha {
            return DecodeFallbackOverhead::AviRetainedRgb24;
        }
        return DecodeFallbackOverhead::None;
    }
    if !header.supports_streaming {
        return DecodeFallbackOverhead::SequentialRgb24;
    }
    DecodeFallbackOverhead::None
}

/// Computes the realistic peak resident memory footprint before decoding pixels
/// so the R16 budget is acquired prior to the large allocation.
#[allow(clippy::too_many_arguments)]
fn estimate_peak_bytes(
    width: usize,
    height: usize,
    frame_count: usize,
    bit_depth: u8,
    chroma: ChromaSubsampling,
    has_alpha: bool,
    is_native_yuv: bool,
    fallback_overhead: DecodeFallbackOverhead,
    audio_peak_bytes: u64,
    source_file_bytes: u64,
    settings: &Settings,
    workers: usize,
    mode: ResourceMode,
) -> R<u64> {
    let w_u64 = u64::try_from(width).map_err(|_| "Picture width overflows memory accounting")?;
    let h_u64 = u64::try_from(height).map_err(|_| "Picture height overflows memory accounting")?;
    let pixels = w_u64
        .checked_mul(h_u64)
        .ok_or("Picture dimensions overflow memory accounting")?;
    let frame_count_u64 =
        u64::try_from(frame_count).map_err(|_| "Frame count overflows memory accounting")?;
    let workers_u64 =
        u64::try_from(workers).map_err(|_| "Worker count overflows memory accounting")?;

    let frame_bytes =
        estimate_precision_frame_bytes(width, height, chroma, has_alpha, is_native_yuv)?;
    let clip_video_bytes = frame_bytes
        .checked_mul(frame_count_u64)
        .ok_or("Clip video memory footprint overflows memory accounting")?;

    let decode_peak = match fallback_overhead {
        DecodeFallbackOverhead::None => clip_video_bytes
            .checked_add(source_file_bytes)
            .and_then(|b| b.checked_add(audio_peak_bytes))
            .ok_or("Decode peak memory footprint overflows memory accounting")?,
        DecodeFallbackOverhead::SequentialRgb24 => {
            // Sequential fallback builds RGB16 frames one at a time and drops
            // converted RGB24 frames during the loop, so it does not retain a
            // full RGB24 clip beside the RGB16 clip:
            // - Phase 1 (generic `footage::read`): N RGB24 frames + compressed input
            // - Phase 2 (conversion / streaming MPEG-2): N RGB16 frames + 1 RGB24 frame
            let one_rgb24 = pixels
                .checked_mul(3)
                .ok_or("Sequential RGB24 scratch overflows memory accounting")?;
            let all_rgb24 = one_rgb24
                .checked_mul(frame_count_u64)
                .ok_or("Sequential RGB24 phase overflows memory accounting")?;
            let read_phase = all_rgb24
                .checked_add(source_file_bytes)
                .ok_or("Sequential decode input working set overflows memory accounting")?;
            let convert_phase = clip_video_bytes
                .checked_add(one_rgb24)
                .ok_or("Sequential conversion working set overflows memory accounting")?;
            read_phase
                .max(convert_phase)
                .checked_add(audio_peak_bytes)
                .ok_or("Decode peak memory footprint overflows memory accounting")?
        }
        DecodeFallbackOverhead::AviRetainedRgb24 => {
            // Standard AVI fallback (`read_avi_precision` -> `read_avi`)
            // retains the full RGB24 frame list (3 B/px) alongside the RGB16
            // output clip (6 B/px), totaling 9 B/px of video buffers plus
            // compressed input.
            let avi_video_bytes = pixels
                .checked_mul(9)
                .and_then(|b| b.checked_mul(frame_count_u64))
                .ok_or("AVI retained RGB24 decode working set overflows memory accounting")?;
            avi_video_bytes
                .checked_add(source_file_bytes)
                .and_then(|b| b.checked_add(audio_peak_bytes))
                .ok_or("Decode peak memory footprint overflows memory accounting")?
        }
    };

    let target_h = effective_analysis_height(settings, height, mode);
    let scale = if target_h >= height {
        1
    } else {
        height.div_ceil(target_h)
    };
    let small_w = u64::try_from(width.div_ceil(scale))
        .map_err(|_| "Analysis width overflows memory accounting")?;
    let small_h = u64::try_from(height.div_ceil(scale))
        .map_err(|_| "Analysis height overflows memory accounting")?;
    let luma_scratch = pixels
        .checked_mul(std::mem::size_of::<u16>() as u64)
        .ok_or("Luma scratch buffer overflows memory accounting")?;
    // Two downscaled 16-bit pictures + pyramid + optical flow buffers per worker.
    let motion_scratch = small_w
        .checked_mul(small_h)
        .and_then(|n| n.checked_mul(128))
        .ok_or("Motion scratch buffer overflows memory accounting")?;
    let per_worker_scratch = luma_scratch
        .checked_add(motion_scratch)
        .ok_or("Per-worker analysis scratch overflows memory accounting")?;
    let analysis_scratch = workers_u64
        .checked_mul(per_worker_scratch)
        .ok_or("Analysis scratch buffer overflows memory accounting")?;

    let plan_peak = clip_video_bytes
        .checked_add(audio_peak_bytes)
        .and_then(|b| b.checked_add(analysis_scratch))
        .ok_or("Analysis peak memory footprint overflows memory accounting")?;

    let action_peak = match settings.action.as_str() {
        "analyze" => plan_peak,
        "preview" => {
            let preview_buffers = estimate_preview_buffers_bytes(
                width,
                height,
                bit_depth,
                chroma,
                has_alpha,
                is_native_yuv,
            )?;
            clip_video_bytes
                .checked_add(preview_buffers)
                .and_then(|b| b.checked_add(audio_peak_bytes))
                .ok_or("Preview peak memory footprint overflows memory accounting")?
        }
        _ => {
            // Source frames + warped output frames coexist during parallel warp
            // (no third clone copy: source frames are dropped before encoding,
            // and warped frames are dropped before streaming re-read).
            let encoder_state = pixels
                .checked_mul(6)
                .ok_or("Encoder working set overflows memory accounting")?;
            clip_video_bytes
                .checked_mul(2)
                .and_then(|b| b.checked_add(audio_peak_bytes))
                .and_then(|b| b.checked_add(encoder_state))
                .ok_or("Correction working set overflows memory accounting")?
        }
    };

    Ok(decode_peak.max(plan_peak).max(action_peak))
}

fn header_audio_peak_bytes(header: &PrecisionHeader) -> R<u64> {
    let mut per_track_sum = 0u64;
    for &bytes in &header.audio_track_decode_peak_bytes {
        per_track_sum = per_track_sum
            .checked_add(bytes)
            .ok_or("Audio decode peak bytes overflow memory accounting")?;
    }
    Ok(per_track_sum.max(header.estimated_audio_bytes))
}

// ---------------------------------------------------------------------------
// High-precision picture helpers
// ---------------------------------------------------------------------------

/// Extracts full-precision luma (`u16`) from a `PrecisionFrame` without 8-bit
/// truncation.
fn frame_luma_u16(frame: &PrecisionFrame) -> Vec<u16> {
    match frame {
        PrecisionFrame::Yuv(yuv) => yuv.y().to_vec(),
        PrecisionFrame::Rgb16(pic) => pic
            .pixels()
            .iter()
            .map(|c| ((77 * u32::from(c.r) + 150 * u32::from(c.g) + 29 * u32::from(c.b)) >> 8) as u16)
            .collect(),
    }
}

/// Box-average downsample of one `PrecisionFrame` into a 16-bit `Picture` for
/// optical-flow motion estimation, preserving full source bit depth.
fn frame_to_downscaled_picture16(frame: &PrecisionFrame, scale: usize) -> R<Picture> {
    let scale = scale.max(1);
    match frame {
        PrecisionFrame::Yuv(yuv) => {
            let width = yuv.width() as usize;
            let height = yuv.height() as usize;
            let out_width = width.div_ceil(scale);
            let out_height = height.div_ceil(scale);
            let max_sample = f64::from(yuv.max_sample()).max(1.0);
            let y_plane = yuv.y();
            let mut pixels = Vec::with_capacity(out_width * out_height);
            for oy in 0..out_height {
                for ox in 0..out_width {
                    let mut sum = 0u64;
                    let mut count = 0u64;
                    for y in (oy * scale)..((oy + 1) * scale).min(height) {
                        for x in (ox * scale)..((ox + 1) * scale).min(width) {
                            sum += u64::from(y_plane[y * width + x]);
                            count += 1;
                        }
                    }
                    let normalized = if count > 0 {
                        ((sum as f64 / count as f64) / max_sample * 65535.0)
                            .round()
                            .clamp(0.0, 65535.0) as u16
                    } else {
                        0
                    };
                    pixels.push(Colour::new(normalized, normalized, normalized));
                }
            }
            Picture::with_alpha(out_width as u32, out_height as u32, pixels, None)
                .map_err(|e| e.to_string())
        }
        PrecisionFrame::Rgb16(pic) => {
            let width = pic.width() as usize;
            let height = pic.height() as usize;
            if scale == 1 {
                return Ok(pic.clone());
            }
            let out_width = width.div_ceil(scale);
            let out_height = height.div_ceil(scale);
            let src = pic.pixels();
            let mut pixels = Vec::with_capacity(out_width * out_height);
            for oy in 0..out_height {
                for ox in 0..out_width {
                    let mut total = [0u64; 3];
                    let mut count = 0u64;
                    for y in (oy * scale)..((oy + 1) * scale).min(height) {
                        for x in (ox * scale)..((ox + 1) * scale).min(width) {
                            let c = src[y * width + x];
                            total[0] += u64::from(c.r);
                            total[1] += u64::from(c.g);
                            total[2] += u64::from(c.b);
                            count += 1;
                        }
                    }
                    if count == 0 {
                        pixels.push(Colour::new(0, 0, 0));
                    } else {
                        pixels.push(Colour::new(
                            (total[0] / count) as u16,
                            (total[1] / count) as u16,
                            (total[2] / count) as u16,
                        ));
                    }
                }
            }
            Picture::with_alpha(out_width as u32, out_height as u32, pixels, None)
                .map_err(|e| e.to_string())
        }
    }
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

/// Computes the normalized mean absolute difference (MAD) between `row` and
/// `reference` at integer horizontal shift `shift`, where a positive `shift`
/// means `luma[row, x] ≈ luma[reference, x - shift]`.
fn scanline_mad(
    luma: &[u16],
    width: usize,
    row: usize,
    reference: usize,
    shift: i32,
    min_overlap: usize,
) -> Option<f64> {
    let low = shift.max(0) as usize;
    let high = (width as i32 + shift).clamp(0, width as i32) as usize;
    let overlap = high.saturating_sub(low);
    if overlap < min_overlap || overlap == 0 {
        return None;
    }
    let row_start = row * width;
    let reference_start = reference * width;
    let mut sad = 0u64;
    for x in low..high {
        let source = (x as i32 - shift) as usize;
        sad += i64::from(luma[row_start + x]).abs_diff(i64::from(luma[reference_start + source]));
    }
    Some(sad as f64 / overlap as f64)
}

/// The horizontal shift, in pixels, that best aligns one scanline to another,
/// together with how confidently it aligned.
///
/// Uses normalized MAD over valid overlapping pixels (preventing overlap-shrinkage
/// bias on small rasters), continuity tie-breaking near `expected_shift` (preventing
/// periodic aliasing), and parabolic sub-pixel refinement.
fn align_scanline(
    luma: &[u16],
    width: usize,
    row: usize,
    reference: usize,
    search: i32,
    expected_shift: f64,
    min_overlap: usize,
) -> (f64, f64) {
    let max_shift = search
        .min(width.saturating_sub(min_overlap) as i32)
        .max(0);
    if max_shift == 0 {
        return (0.0, 0.0);
    }
    let zero_mad = scanline_mad(luma, width, row, reference, 0, min_overlap).unwrap_or(0.0);
    let span = (2 * max_shift + 1) as usize;
    let mut mads = Vec::with_capacity(span);
    let mut min_mad = f64::INFINITY;
    for shift in -max_shift..=max_shift {
        let mad = scanline_mad(luma, width, row, reference, shift, min_overlap)
            .unwrap_or(f64::INFINITY);
        if mad < min_mad {
            min_mad = mad;
        }
        mads.push((shift, mad));
    }
    if !min_mad.is_finite() {
        return (0.0, 0.0);
    }
    // Flat or identical scanline: no horizontal gradient to align.
    if zero_mad <= 1e-6 && min_mad <= 1e-6 {
        return (0.0, 0.0);
    }
    let tol = (zero_mad * 0.02).max(min_mad * 0.05).max(1e-6);
    let mut best_shift = 0i32;
    let mut best_mad = f64::INFINITY;
    let mut best_dist = f64::INFINITY;
    for &(shift, mad) in &mads {
        if mad <= min_mad + tol {
            let dist = (f64::from(shift) - expected_shift).abs();
            let better = dist + 1e-6 < best_dist
                || ((dist - best_dist).abs() <= 1e-6
                    && (mad + 1e-6 < best_mad
                        || ((mad - best_mad).abs() <= 1e-6 && shift.abs() < best_shift.abs())));
            if better {
                best_shift = shift;
                best_mad = mad;
                best_dist = dist;
            }
        }
    }
    // Parabolic sub-pixel refinement around best_shift when it is an interior local minimum.
    let mut refined = f64::from(best_shift);
    let idx = (best_shift + max_shift) as usize;
    if idx > 0 && idx + 1 < mads.len() {
        let ml = mads[idx - 1].1;
        let mc = mads[idx].1;
        let mr = mads[idx + 1].1;
        if ml.is_finite() && mc.is_finite() && mr.is_finite() && ml >= mc && mr >= mc {
            let denom = ml - 2.0 * mc + mr;
            if denom > 1e-6 {
                let delta = (0.5 * (ml - mr) / denom).clamp(-0.5, 0.5);
                refined += delta;
            }
        }
    }
    let confidence = if zero_mad > 1e-6 {
        ((zero_mad - best_mad) / zero_mad).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (refined, confidence)
}

/// Measures the within-picture shear of one full-precision luma plane by
/// aligning sampled scanlines outward from the picture's centre scanline and
/// fitting the displacement profile with a straight line through that scanline.
fn measure_shear(
    luma: &[u16],
    width: usize,
    height: usize,
    search: i32,
    reference_row: usize,
    explicit_search: bool,
    shear_sample_rows: usize,
) -> ShearMeasurement {
    let height = height.max(1);
    let mid = height / 2;
    let reference_row = reference_row.min(height - 1);
    let min_overlap = if explicit_search {
        (width / 4).max(2).min(width)
    } else {
        (width / 2).max(4).min(width)
    };

    let samples = height.min(shear_sample_rows.max(2)).max(2);
    let step = if height > samples {
        (height - 1) as f64 / (samples - 1) as f64
    } else {
        1.0
    };
    let mut seen = std::collections::BTreeSet::new();
    for index in 0..samples {
        let row = ((index as f64 * step).round() as usize).min(height - 1);
        seen.insert(row);
    }
    seen.insert(mid);

    let above: Vec<usize> = seen.iter().copied().filter(|&r| r < mid).rev().collect();
    let below: Vec<usize> = seen.iter().copied().filter(|&r| r > mid).collect();

    let mut sum_xx = 0.0;
    let mut sum_xy = 0.0;
    let mut confidence_sum = 0.0;
    let mut count = 1usize; // includes `mid` at (0, 0)

    for branch in [&above, &below] {
        let mut prev_shift = 0.0f64;
        let mut prev_dy = 0.0f64;
        for &row in branch {
            let dy = row as f64 - mid as f64;
            let expected = if prev_dy.abs() > 0.5 {
                prev_shift * (dy / prev_dy)
            } else {
                prev_shift
            };
            let (shift, confidence) =
                align_scanline(luma, width, row, mid, search, expected, min_overlap);
            let weight = (confidence + 0.05).max(0.0);
            sum_xx += weight * dy * dy;
            sum_xy += weight * dy * shift;
            confidence_sum += confidence;
            count += 1;
            if confidence > 0.05 {
                prev_shift = shift;
                prev_dy = dy;
            }
        }
    }

    let slope = if sum_xx > 0.0 { sum_xy / sum_xx } else { 0.0 };
    let total = slope * (height.saturating_sub(1) as f64);
    let confidence = confidence_sum / count.max(1) as f64;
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
    first: &PrecisionFrame,
    second: &PrecisionFrame,
    height: usize,
    analysis_height: usize,
    search_radius: u32,
    refinements: u32,
) -> R<PairMotion> {
    let target = analysis_height.max(1);
    let scale = if target >= height {
        1
    } else {
        height.div_ceil(target)
    };
    let first_picture = frame_to_downscaled_picture16(first, scale)?;
    let second_picture = frame_to_downscaled_picture16(second, scale)?;
    let small_width = first_picture.width() as usize;
    let small_height = first_picture.height() as usize;
    let smaller = (small_width.min(small_height).max(1)) as u32;
    let window = (smaller / 16).max(2);
    let search = if search_radius > 0 {
        search_radius.max(window)
    } else {
        (smaller / 4).max(window)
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
    if !global_horizontal.is_finite() || !global_vertical.is_finite() {
        return Err("Optical-flow motion estimation produced a non-finite shift".into());
    }
    Ok(PairMotion {
        horizontal: global_horizontal,
        vertical: global_vertical,
    })
}

// ---------------------------------------------------------------------------
// High-precision warp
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

fn sample_plane_u16_bilinear(
    plane: &[u16],
    width: usize,
    height: usize,
    x: f64,
    y: f64,
    max_val: f64,
    border: Border,
) -> u16 {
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
    let s00 = f64::from(plane[top * width + left]);
    let s10 = f64::from(plane[top * width + right]);
    let s01 = f64::from(plane[bottom * width + left]);
    let s11 = f64::from(plane[bottom * width + right]);
    let upper = s00 + (s10 - s00) * share_x;
    let lower = s01 + (s11 - s01) * share_x;
    let value = upper + (lower - upper) * share_y;
    value.round().clamp(0.0, max_val) as u16
}

fn warp_plane_u16(
    plane: &[u16],
    width: usize,
    height: usize,
    row_dx: &[f64],
    row_dy: &[f64],
    max_val: u16,
    border: Border,
) -> Vec<u16> {
    let max_f = f64::from(max_val);
    let mut out = vec![0u16; width * height];
    for y in 0..height {
        let dx = row_dx.get(y).copied().unwrap_or(0.0);
        let dy = row_dy.get(y).copied().unwrap_or(0.0);
        let row = y * width;
        for x in 0..width {
            out[row + x] = sample_plane_u16_bilinear(
                plane,
                width,
                height,
                x as f64 + dx,
                y as f64 + dy,
                max_f,
                border,
            );
        }
    }
    out
}

fn warp_rgb16(
    pic: &Picture,
    row_dx: &[f64],
    row_dy: &[f64],
    border: Border,
) -> R<Picture> {
    let width = pic.width() as usize;
    let height = pic.height() as usize;
    let src = pic.pixels();
    let extent_x = (width as f64 - 1.0).max(0.0);
    let extent_y = (height as f64 - 1.0).max(0.0);
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        let dx = row_dx.get(y).copied().unwrap_or(0.0);
        let dy = row_dy.get(y).copied().unwrap_or(0.0);
        for x in 0..width {
            let sx = fold(x as f64 + dx, extent_x, border);
            let sy = fold(y as f64 + dy, extent_y, border);
            let left = (sx.floor() as usize).min(width - 1);
            let top = (sy.floor() as usize).min(height - 1);
            let fx = sx - left as f64;
            let fy = sy - top as f64;
            let right = (left + 1).min(width - 1);
            let bottom = (top + 1).min(height - 1);
            let c00 = src[top * width + left];
            let c10 = src[top * width + right];
            let c01 = src[bottom * width + left];
            let c11 = src[bottom * width + right];
            let interp = |v00: u16, v10: u16, v01: u16, v11: u16| -> u16 {
                let top_v = f64::from(v00) + (f64::from(v10) - f64::from(v00)) * fx;
                let bot_v = f64::from(v01) + (f64::from(v11) - f64::from(v01)) * fx;
                (top_v + (bot_v - top_v) * fy).round().clamp(0.0, 65535.0) as u16
            };
            pixels.push(Colour::new(
                interp(c00.r, c10.r, c01.r, c11.r),
                interp(c00.g, c10.g, c01.g, c11.g),
                interp(c00.b, c10.b, c01.b, c11.b),
            ));
        }
    }
    let alpha = pic
        .alpha()
        .map(|plane| warp_plane_u16(plane, width, height, row_dx, row_dy, u16::MAX, border));
    Picture::with_alpha(pic.width(), pic.height(), pixels, alpha).map_err(|e| e.to_string())
}

/// Warps one `PrecisionFrame` through its per-scanline displacement while
/// preserving full source bit depth, chroma subsampling, colourimetry, and
/// optional alpha.
fn warp_precision_frame(
    frame: &PrecisionFrame,
    row_dx: &[f64],
    row_dy: &[f64],
    border: Border,
) -> R<PrecisionFrame> {
    match frame {
        PrecisionFrame::Yuv(yuv) => {
            let width = yuv.width() as usize;
            let height = yuv.height() as usize;
            let max_val = yuv.max_sample();
            let y_out = warp_plane_u16(yuv.y(), width, height, row_dx, row_dy, max_val, border);
            let (cw, ch) = yuv.chroma_dimensions();
            let cwu = cw as usize;
            let chu = ch as usize;
            let (sub_x, sub_y) = match yuv.chroma() {
                ChromaSubsampling::Yuv420 => (2usize, 2usize),
                ChromaSubsampling::Yuv422 => (2usize, 1usize),
                ChromaSubsampling::Yuv444 => (1usize, 1usize),
            };
            let mut chroma_dx = Vec::with_capacity(chu);
            let mut chroma_dy = Vec::with_capacity(chu);
            for cy in 0..chu {
                if sub_y == 1 {
                    chroma_dx.push(row_dx.get(cy).copied().unwrap_or(0.0) / sub_x as f64);
                    chroma_dy.push(row_dy.get(cy).copied().unwrap_or(0.0));
                } else {
                    let y0 = (cy * 2).min(height.saturating_sub(1));
                    let y1 = (y0 + 1).min(height.saturating_sub(1));
                    let dx = 0.5
                        * (row_dx.get(y0).copied().unwrap_or(0.0)
                            + row_dx.get(y1).copied().unwrap_or(0.0));
                    let dy = 0.5
                        * (row_dy.get(y0).copied().unwrap_or(0.0)
                            + row_dy.get(y1).copied().unwrap_or(0.0));
                    chroma_dx.push(dx / sub_x as f64);
                    chroma_dy.push(dy / sub_y as f64);
                }
            }
            let cb_out =
                warp_plane_u16(yuv.cb(), cwu, chu, &chroma_dx, &chroma_dy, max_val, border);
            let cr_out =
                warp_plane_u16(yuv.cr(), cwu, chu, &chroma_dx, &chroma_dy, max_val, border);
            let alpha_out = yuv
                .alpha()
                .map(|a| warp_plane_u16(a, width, height, row_dx, row_dy, max_val, border));
            Ok(PrecisionFrame::Yuv(
                YuvPicture::new(
                    yuv.width(),
                    yuv.height(),
                    yuv.bit_depth(),
                    yuv.chroma(),
                    yuv.color(),
                    y_out,
                    cb_out,
                    cr_out,
                    alpha_out,
                )
                .map_err(|e| e.to_string())?,
            ))
        }
        PrecisionFrame::Rgb16(pic) => Ok(PrecisionFrame::Rgb16(warp_rgb16(
            pic, row_dx, row_dy, border,
        )?)),
    }
}

// ---------------------------------------------------------------------------
// The correction plan
// ---------------------------------------------------------------------------

/// The per-picture correction the measurement produces.
#[derive(Clone, Debug)]
struct PictureCorrection {
    /// The per-scanline horizontal source-sampling offset (`dst[x] = src[x + row_dx[y]]`).
    row_dx: Vec<f64>,
    /// The per-scanline vertical source-sampling offset (`dst[y] = src[y + row_dy[y]]`).
    row_dy: Vec<f64>,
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

/// Builds the measurement and the correction plan for a whole clip at full
/// source precision.
fn plan_clip(
    frames: &[PrecisionFrame],
    width: usize,
    height: usize,
    fps: (u32, u32),
    settings: &Settings,
    mode: ResourceMode,
) -> R<(Vec<ShearMeasurement>, Vec<PairMotion>, Vec<PictureCorrection>)> {
    let frame_count = frames.len();
    if frame_count == 0 {
        return Err("The clip holds no pictures".into());
    }
    let workers = resolve_workers(settings.workers, frame_count, mode);
    let search = effective_shear_search_radius(settings, width, height, mode);
    let analysis_h = effective_analysis_height(settings, height, mode);
    let reference_row = match settings.scan_direction.as_str() {
        "top_down" => 0,
        "bottom_up" => height.saturating_sub(1),
        _ => height / 2,
    };

    // Pass one, part A: the within-picture shear of every picture at full
    // source luma precision.
    let shears: Vec<ShearMeasurement> = parallel_map(frame_count, workers, |index| {
        let luma = frame_luma_u16(&frames[index]);
        measure_shear(
            &luma,
            width,
            height,
            search,
            reference_row,
            settings.search_radius > 0,
            settings.shear_sample_rows,
        )
    });

    // Pass one, part B: the motion of every picture pair, through the shipped
    // optical-flow estimator. Propagate estimator errors as scoped failures
    // rather than substituting fabricated zero motion.
    let pair_count = frame_count.saturating_sub(1);
    let motion_results: Vec<R<PairMotion>> = parallel_map(pair_count, workers, |index| {
        measure_pair(
            &frames[index],
            &frames[index + 1],
            height,
            analysis_h,
            settings.search_radius,
            settings.refinements,
        )
        .map_err(|err| {
            format!(
                "Motion estimation failed for picture pair {index}->{}: {err}",
                index + 1
            )
        })
    });
    let mut motions = Vec::with_capacity(motion_results.len());
    for item in motion_results {
        motions.push(item?);
    }

    // The temporal smoothing window for the wobble measurement.
    let smoothing = effective_smoothing_window(settings, frame_count, mode);
    let slope_series: Vec<f64> = shears.iter().map(|shear| shear.slope).collect();
    let smoothed_slope = moving_average(&slope_series, smoothing);
    let shear_series: Vec<f64> = shears.iter().map(|shear| shear.total).collect();
    let horiz_motion_series: Vec<f64> = motions.iter().map(|motion| motion.horizontal).collect();
    let vert_motion_series: Vec<f64> = motions.iter().map(|motion| motion.vertical).collect();
    let smoothed_vert_motion = moving_average(&vert_motion_series, smoothing);

    // The scan direction the measurement reports when the operator left it to
    // auto: the sign of the shear against the sign of the motion.
    let detected_direction = detect_scan_direction(&shear_series, &horiz_motion_series);

    let frame_interval_ms = 1000.0 * f64::from(fps.1.max(1)) / f64::from(fps.0.max(1));
    let readout_ms = if settings.readout_ms > 0.0 {
        settings.readout_ms
    } else {
        frame_interval_ms / 10.0
    };
    let exposure_ms = if settings.exposure_ms > 0.0 {
        settings.exposure_ms
    } else {
        readout_ms / height.max(1) as f64
    };

    let horiz_motion_for = |index: usize| -> f64 {
        if motions.is_empty() {
            return 0.0;
        }
        motions[index.min(motions.len() - 1)].horizontal
    };
    let vert_motion_residual_for = |index: usize| -> f64 {
        if smoothed_vert_motion.is_empty() {
            return 0.0;
        }
        let i = index.min(smoothed_vert_motion.len() - 1);
        vert_motion_series[i] - smoothed_vert_motion[i]
    };

    // Pass two: the per-picture correction.
    // Because `align_scanline` satisfies `src[y, x + slope * (y - ref)] ≈ src[ref, x]`,
    // backward sampling `dst[y, x] = src[y, x + row_dx[y]]` removes shear with
    // `+displacement` (not `-displacement`). Steady shear is scaled by
    // `correction_strength` and temporal wobble residual by `wobble_strength`.
    let mut corrections: Vec<PictureCorrection> = Vec::with_capacity(frame_count);
    for index in 0..frame_count {
        let scan_direction = match settings.scan_direction.as_str() {
            "auto" => detected_direction.clone(),
            other => other.to_owned(),
        };
        let scan_sign = if scan_direction == "bottom_up" { -1.0 } else { 1.0 };
        let steady_slope = smoothed_slope[index];
        let wobble_slope = shears[index].slope - steady_slope;
        let horiz_motion = horiz_motion_for(index);
        let vert_residual = vert_motion_residual_for(index);
        // Only apply explicit partial-exposure compensation when the operator
        // configured an explicit exposure_ms beyond the default per-row readout
        // share (the measured pixel slope already captures natural readout skew).
        let exposure_shift = if settings.exposure_ms > 0.0 {
            horiz_motion / frame_interval_ms * exposure_ms
        } else {
            0.0
        };
        let mut row_dx = vec![0.0f64; height];
        let mut row_dy = vec![0.0f64; height];
        let denom = height.saturating_sub(1) as f64;
        for y in 0..height {
            let dy_ref = y as f64 - reference_row as f64;
            let ramp = if denom > 0.0 { y as f64 / denom - 0.5 } else { 0.0 };
            let skew = settings.correction_strength * steady_slope * dy_ref;
            let wobble = settings.wobble_strength * wobble_slope * dy_ref;
            let exposure = settings.correction_strength * exposure_shift * ramp * scan_sign;
            let vertical_wobble = settings.wobble_strength * vert_residual * ramp * 0.5;
            row_dx[y] = skew + wobble + exposure;
            row_dy[y] = vertical_wobble;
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
// Precision output encoding (R7)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputVideoCodec {
    H264,
    HevcPrecision,
    Yuv16,
    Rgba16,
}

impl OutputVideoCodec {
    fn label(self, bit_depth: u8, chroma: ChromaSubsampling) -> &'static str {
        match self {
            OutputVideoCodec::H264 => "h264",
            OutputVideoCodec::HevcPrecision => {
                if bit_depth == 10 && chroma == ChromaSubsampling::Yuv420 {
                    "hevc_main10"
                } else {
                    "hevc_rext"
                }
            }
            OutputVideoCodec::Yuv16 => "yuv16",
            OutputVideoCodec::Rgba16 => "b64a",
        }
    }
}

fn select_output_codec(
    bit_depth: u8,
    chroma: ChromaSubsampling,
    has_alpha: bool,
) -> (OutputVideoCodec, u8) {
    if has_alpha {
        (OutputVideoCodec::Rgba16, 16)
    } else if bit_depth >= 16 {
        (OutputVideoCodec::Yuv16, 16)
    } else if bit_depth > 8 || chroma != ChromaSubsampling::Yuv420 {
        let bd = match bit_depth {
            10 | 12 => bit_depth,
            _ if bit_depth > 10 => 12,
            _ if bit_depth > 8 => 10,
            _ => 8,
        };
        (OutputVideoCodec::HevcPrecision, bd)
    } else {
        (OutputVideoCodec::H264, 8)
    }
}

fn frame_as_yuv(
    frame: &PrecisionFrame,
    bit_depth: u8,
    chroma: ChromaSubsampling,
    color: ColorMetadata,
) -> YuvPicture {
    match frame {
        PrecisionFrame::Yuv(yuv) => {
            if yuv.bit_depth() == bit_depth && yuv.chroma() == chroma {
                yuv.clone()
            } else {
                yuv.convert(bit_depth, chroma)
            }
        }
        PrecisionFrame::Rgb16(pic) => YuvPicture::from_picture(pic, bit_depth, chroma, color),
    }
}

fn frame_as_rgb16(frame: &PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Rgb16(pic) => pic.clone(),
        PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
    }
}

#[allow(clippy::too_many_arguments)]
fn write_precision_clip(
    path: &Path,
    width: usize,
    height: usize,
    fps: (u32, u32),
    bit_depth: u8,
    chroma: ChromaSubsampling,
    has_alpha: bool,
    color: ColorMetadata,
    frames: &[PrecisionFrame],
    audio: &[Soundtrack],
    bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    yolo: bool,
) -> R<(&'static str, u8)> {
    if path.exists() {
        return Err("The output already exists".into());
    }
    if frames.is_empty() {
        return Err("Video has no pictures".into());
    }
    if fps.0 == 0 || fps.1 == 0 {
        return Err("The picture rate is invalid".into());
    }
    let brand = match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp4" | "m4v") => Mp4Brand::Isom,
        Some("mov") => Mp4Brand::QuickTime,
        _ => return Err("Video output must be MP4 or MOV".into()),
    };

    if audio_bitrate_kbps == 0 {
        return Err("audio_bitrate_kbps must be at least 1".into());
    }
    for sound in audio {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
        {
            return Err("The soundtrack format is unsupported by the AAC encoder".into());
        }
        if sound.samples.iter().any(|sample| !sample.is_finite()) {
            return Err("The soundtrack contains a nonfinite sample".into());
        }
        let rate = if matches!(
            sound.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            sound.sample_rate
        } else {
            48_000
        };
        let approx_frame_bytes = u128::from(audio_bitrate_kbps)
            .saturating_mul(1_000)
            .saturating_mul(1024)
            / (u128::from(rate) * 8);
        if approx_frame_bytes > u128::from(u32::MAX) {
            return Err(format!(
                "audio_bitrate_kbps {audio_bitrate_kbps} exceeds the MP4 sample size limit at {rate} Hz"
            ));
        }
    }

    let (codec, out_bit_depth) = select_output_codec(bit_depth, chroma, has_alpha);
    if codec == OutputVideoCodec::H264
        && (width < 16
            || height < 16
            || width % 2 != 0
            || height % 2 != 0
            || width > u32::MAX as usize
            || height > u32::MAX as usize)
    {
        return Err("H.264 requires even picture dimensions of at least 16 pixels".into());
    }

    let fps_rounded = (u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1);
    let fps_rounded =
        u32::try_from(fps_rounded.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;

    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps_rounded,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_yolo(yolo)?;
    writer.set_brand(brand);
    writer.set_picture_rate(fps.0, fps.1)?;
    writer.set_color_info(
        color.primaries,
        color.transfer_characteristics,
        color.matrix_coefficients,
        color.full_range,
    );

    let mut audio_encoders = Vec::with_capacity(audio.len());
    for track in audio {
        let rate = if matches!(
            track.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            track.sample_rate
        } else {
            48_000
        };
        let enc = AacEncoder::new(rate, track.channels as u16, audio_bitrate_kbps);
        let index = writer.add_audio(AudioTrackSpec::aac(
            &track.name,
            track.language,
            enc.sample_rate,
            enc.channels,
            enc.audio_specific_config(),
        ));
        audio_encoders.push((index, enc, track));
    }

    match codec {
        OutputVideoCodec::H264 => {
            let eff_bitrate = if bitrate_kbps > 0 {
                bitrate_kbps
            } else {
                DEFAULT_BITRATE_KBPS
            };
            let mut encoder = RealH264Encoder::new(width, height, fps_rounded, eff_bitrate);
            let topology =
                crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
            writer.set_video_config(encoder.avcc_record());
            for (index, frame) in frames.iter().enumerate() {
                let yuv = frame_as_yuv(frame, 8, ChromaSubsampling::Yuv420, color);
                let (y, u, v) = yuv.to_yuv420p8();
                let pts = (index as u128 * 1_000_000 * u128::from(fps.1) / u128::from(fps.0)) as u64;
                let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts, index == 0);
                writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
            }
        }
        OutputVideoCodec::HevcPrecision => {
            let rc_mode = if bitrate_kbps == 0 {
                RateControlMode::Lossless
            } else {
                RateControlMode::Vbr
            };
            let mut encoder = HevcPrecisionIntraEncoder::with_rate_control(
                width,
                height,
                fps,
                out_bit_depth,
                chroma,
                color,
                bitrate_kbps.max(1),
                None,
                rc_mode,
            )?;
            writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
            for frame in frames {
                let yuv = frame_as_yuv(frame, out_bit_depth, chroma, color);
                let (sample, _) = encoder.encode_idr_hvcc_rc(&yuv)?;
                writer.write_video_sample(&sample, true)?;
            }
        }
        OutputVideoCodec::Yuv16 => {
            let fourcc = yuv16_fourcc(chroma);
            writer.set_video_codec(fourcc, [0; 4], Vec::new());
            for frame in frames {
                let yuv = frame_as_yuv(frame, 16, chroma, color);
                let (_, packed) = pack_yuv16(&yuv)?;
                writer.write_video_sample(&packed, true)?;
            }
        }
        OutputVideoCodec::Rgba16 => {
            writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
            for frame in frames {
                let pic = frame_as_rgb16(frame);
                let packed = pack_b64a(&pic);
                writer.write_video_sample(&packed, true)?;
            }
        }
    }

    for (track, enc, sound) in &audio_encoders {
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if enc.sample_rate != sound.sample_rate {
            pcm = resample_pcm_i16(&pcm, sound.channels, sound.sample_rate, enc.sample_rate);
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        for sample in enc.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(*track, sample.samples_per_channel as u32);
            writer.write_audio_sample(*track, &sample.data)?;
        }
    }

    writer.finish()?;
    Ok((codec.label(out_bit_depth, chroma), out_bit_depth))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs the rolling-shutter correction over one request.
pub fn operation(input: &Value) -> R<Value> {
    let request = validate_request(input)?;
    let settings = request.settings;
    let source = Path::new(&settings.source);
    let mode = shared_mode();
    let yolo = mode.is_yolo();

    // 1. Header-only probe BEFORE decoding any pixels or audio (R16).
    let header = probe_precision_header(source)
        .map_err(|e| format!("Could not read {}: {e}", settings.source))?;
    if header.width == 0 || header.height == 0 || header.frame_count == 0 {
        return Err("The clip holds no pictures".into());
    }
    // Only fail fast on preview bounds when the container header provides an
    // exact frame count (`supports_streaming`). Fallback formats estimate
    // `header.frame_count` from duration/FPS and must be checked against the
    // decoded frame count instead.
    if settings.action == "preview" && header.supports_streaming {
        let _ = preview_index(&settings, header.frame_count, header.fps)?;
    }

    // 2. Reserve the realistic peak working set BEFORE full decode (R16).
    let source_file_bytes = std::fs::metadata(source).map(|m| m.len()).unwrap_or(0);
    let planned_workers = resolve_workers(settings.workers, header.frame_count, mode);
    let fallback_overhead = classify_decode_fallback(source, &header);
    let header_audio_bytes = header_audio_peak_bytes(&header)?;
    let est_peak = estimate_peak_bytes(
        header.width,
        header.height,
        header.frame_count,
        header.bit_depth,
        header.chroma,
        header.has_alpha,
        header.is_native_yuv,
        fallback_overhead,
        header_audio_bytes,
        source_file_bytes,
        &settings,
        planned_workers,
        mode,
    )?;
    let mut lease = BudgetLease::reserve("rolling_shutter", est_peak, yolo)?;

    // 3. Full-precision decode (R7) with active in-decode R16 budget enforcement
    //    so fallback formats whose headers underestimate frame_count refuse
    //    BEFORE allocating beyond the active memory budget.
    let clip = read_precision_budgeted(source, |progress| {
        let mut required = progress.live_bytes;
        if progress.width > 0 && progress.height > 0 && progress.frame_count > 0 {
            let step_workers = resolve_workers(settings.workers, progress.frame_count, mode);
            let step_peak = estimate_peak_bytes(
                progress.width,
                progress.height,
                progress.frame_count,
                header.bit_depth,
                header.chroma,
                header.has_alpha,
                progress.is_native_yuv,
                fallback_overhead,
                progress.audio_bytes,
                source_file_bytes,
                &settings,
                step_workers,
                mode,
            )?;
            required = required.max(step_peak);
        }
        if required > lease.reserved_bytes() {
            lease.resize("rolling_shutter", required, yolo)?;
        }
        Ok(())
    })
    .map_err(|e| {
        if e.contains("memory budget") {
            e
        } else {
            format!("Could not read {}: {e}", settings.source)
        }
    })?;
    let PrecisionClip {
        width,
        height,
        fps,
        bit_depth,
        chroma,
        has_alpha,
        color,
        frames,
        audio,
    } = clip;
    if width == 0 || height == 0 || frames.is_empty() {
        return Err("The clip holds no pictures".into());
    }

    // Validate preview bounds against the exact decoded frame count before
    // running motion analysis or allocating preview buffers.
    let validated_preview_index = if settings.action == "preview" {
        Some(preview_index(&settings, frames.len(), fps)?)
    } else {
        None
    };

    // Reconcile the lease if a legacy container's header frame count or audio
    // footprint differed from the header estimate.
    let workers = resolve_workers(settings.workers, frames.len(), mode);
    let actual_is_native_yuv = matches!(frames.first(), Some(PrecisionFrame::Yuv(_)));
    let mut actual_audio_bytes = 0u64;
    for sound in &audio {
        let track_bytes = u64::try_from(sound.samples.len())
            .ok()
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>() as u64))
            .ok_or("Decoded audio track size overflows memory accounting")?;
        actual_audio_bytes = actual_audio_bytes
            .checked_add(track_bytes)
            .ok_or("Decoded audio footprint overflows memory accounting")?;
    }
    let actual_peak = estimate_peak_bytes(
        width,
        height,
        frames.len(),
        bit_depth,
        chroma,
        has_alpha,
        actual_is_native_yuv,
        DecodeFallbackOverhead::None,
        actual_audio_bytes.max(header_audio_bytes),
        source_file_bytes,
        &settings,
        workers,
        mode,
    )?;
    if actual_peak > lease.reserved_bytes() {
        lease.resize("rolling_shutter", actual_peak, yolo)?;
    }

    let (shears, motions, corrections) = plan_clip(&frames, width, height, fps, &settings, mode)?;
    let search = effective_shear_search_radius(&settings, width, height, mode);
    let analysis_h = effective_analysis_height(&settings, height, mode);
    let explicit_search = settings.search_radius > 0;

    match settings.action.as_str() {
        "analyze" => {
            let report = measurement_report(
                &settings,
                width,
                height,
                fps,
                bit_depth,
                bit_depth,
                chroma,
                has_alpha,
                None,
                &shears,
                &motions,
                &[],
                None,
                search,
                analysis_h,
                workers,
                mode,
            );
            write_report(&settings, None, &report)?;
            Ok(report)
        }
        "preview" => {
            let index = match validated_preview_index {
                Some(idx) => idx,
                None => preview_index(&settings, frames.len(), fps)?,
            };
            let source_frame = frames.get(index).ok_or_else(|| {
                format!(
                    "Preview picture {index} is out of range for a clip with {} picture(s)",
                    frames.len()
                )
            })?;
            let correction = corrections.get(index).ok_or_else(|| {
                format!(
                    "Preview correction {index} is out of range for a clip with {} picture(s)",
                    corrections.len()
                )
            })?;
            // Ensure the active memory budget covers all live preview buffers
            // (warped frame + RGB16 + 8-bit RGB24 + PPM buffer) before allocating.
            let frame_bytes = estimate_precision_frame_bytes(
                width,
                height,
                chroma,
                has_alpha,
                actual_is_native_yuv,
            )?;
            let clip_video_bytes = frame_bytes
                .checked_mul(
                    u64::try_from(frames.len())
                        .map_err(|_| "Frame count overflows memory accounting")?,
                )
                .ok_or("Clip video memory footprint overflows memory accounting")?;
            let preview_buffers = estimate_preview_buffers_bytes(
                width,
                height,
                bit_depth,
                chroma,
                has_alpha,
                actual_is_native_yuv,
            )?;
            let preview_peak = clip_video_bytes
                .checked_add(preview_buffers)
                .and_then(|b| b.checked_add(actual_audio_bytes))
                .ok_or("Preview peak memory footprint overflows memory accounting")?;
            if preview_peak > lease.reserved_bytes() {
                lease.resize("rolling_shutter", preview_peak, yolo)?;
            }
            let warped = warp_precision_frame(
                source_frame,
                &correction.row_dx,
                &correction.row_dy,
                border_of(&settings.border),
            )?;
            let preview_path = preview_path(&settings)?;
            write_preview_ppm(Path::new(&preview_path), &warped, bit_depth)?;
            let corrected_shear = measure_shear(
                &frame_luma_u16(&warped),
                width,
                height,
                search,
                shears[index].reference_row,
                explicit_search,
                settings.shear_sample_rows,
            );
            let report = measurement_report(
                &settings,
                width,
                height,
                fps,
                bit_depth,
                bit_depth,
                chroma,
                has_alpha,
                None,
                &shears,
                &motions,
                &[corrected_shear.total.abs()],
                Some(&preview_path),
                search,
                analysis_h,
                workers,
                mode,
            );
            write_report(&settings, Some(&preview_path), &report)?;
            Ok(report)
        }
        _ => {
            // correct: warp every picture in parallel at full source precision,
            // drop the source frames before encoding (avoiding any 3x clone peak),
            // write the high-precision clip, then drop warped frames before
            // streaming re-read verification.
            let border = border_of(&settings.border);
            let warped_results: Vec<R<PrecisionFrame>> =
                parallel_map(frames.len(), workers, |index| {
                    warp_precision_frame(
                        &frames[index],
                        &corrections[index].row_dx,
                        &corrections[index].row_dy,
                        border,
                    )
                });
            let mut warped = Vec::with_capacity(warped_results.len());
            for item in warped_results {
                warped.push(item?);
            }
            // Release source frames immediately so encoding never coexists with
            // both source and warped frame buffers.
            drop(frames);

            let output = Path::new(&settings.output);
            let (output_codec, output_bit_depth) = write_precision_clip(
                output,
                width,
                height,
                fps,
                bit_depth,
                chroma,
                has_alpha,
                color,
                &warped,
                &audio,
                settings.bitrate_kbps,
                settings.audio_bitrate_kbps,
                yolo,
            )
            .map_err(|e| format!("Could not write {}: {e}", settings.output))?;

            // Release warped frames and audio before streaming re-read verification.
            drop(warped);
            drop(audio);

            let mut reader = PrecisionVideoReader::open(output, 2)
                .map_err(|e| format!("Could not re-read {}: {e}", settings.output))?;
            let written_count = reader.header().frame_count;
            let mut output_shear = 0.0f64;
            for index in 0..written_count {
                let frame = reader
                    .load_frame(index)
                    .map_err(|e| format!("Could not re-read picture {index} of {}: {e}", settings.output))?;
                let measured = measure_shear(
                    &frame_luma_u16(&frame),
                    width,
                    height,
                    search,
                    height / 2,
                    explicit_search,
                    settings.shear_sample_rows,
                )
                .total
                .abs();
                output_shear = output_shear.max(measured);
            }
            drop(reader);
            lease.release();

            let report = measurement_report(
                &settings,
                width,
                height,
                fps,
                bit_depth,
                output_bit_depth,
                chroma,
                has_alpha,
                Some(output_codec),
                &shears,
                &motions,
                &[output_shear],
                Some(&settings.output),
                search,
                analysis_h,
                workers,
                mode,
            );
            write_report(&settings, None, &report)?;
            Ok(report)
        }
    }
}

fn preview_index(settings: &Settings, frame_count: usize, fps: (u32, u32)) -> R<usize> {
    if frame_count == 0 {
        return Err("The clip holds no pictures".into());
    }
    let last = frame_count - 1;
    if let Some(frame) = settings.frame {
        if frame >= frame_count {
            return Err(format!(
                "Preview frame {frame} is out of range for a clip with {frame_count} picture(s) (valid range: 0..={last})"
            ));
        }
        return Ok(frame);
    }
    if let Some(timestamp_ms) = settings.timestamp_ms {
        if !timestamp_ms.is_finite() || timestamp_ms < 0.0 {
            return Err(format!(
                "Preview timestamp_ms {timestamp_ms} is out of range"
            ));
        }
        let frame_rate = f64::from(fps.0.max(1)) / f64::from(fps.1.max(1));
        let raw = timestamp_ms / 1000.0 * frame_rate;
        if !raw.is_finite() || raw < 0.0 {
            return Err(format!(
                "Preview timestamp_ms {timestamp_ms} is out of range"
            ));
        }
        let rounded = raw.round();
        if rounded >= frame_count as f64 {
            return Err(format!(
                "Preview timestamp_ms {timestamp_ms} maps to picture {}, which is out of range for a clip with {frame_count} picture(s) (valid range: 0..={last})",
                rounded as u128
            ));
        }
        let index = rounded as usize;
        if index >= frame_count {
            return Err(format!(
                "Preview timestamp_ms {timestamp_ms} maps to picture {index}, which is out of range for a clip with {frame_count} picture(s) (valid range: 0..={last})"
            ));
        }
        return Ok(index);
    }
    Ok(frame_count / 2)
}

fn preview_path(settings: &Settings) -> R<String> {
    if !settings.output.is_empty() {
        let path = Path::new(&settings.output);
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("preview");
        let parent = path.parent().unwrap_or(Path::new("."));
        return Ok(parent
            .join(format!("{stem}.preview.ppm"))
            .to_string_lossy()
            .into_owned());
    }
    Ok("rolling-shutter.preview.ppm".into())
}

fn write_report(settings: &Settings, preview: Option<&str>, report: &Value) -> R<()> {
    if let Some(ref path) = settings.report {
        let output = (!settings.output.is_empty()).then_some(Path::new(&settings.output));
        check_report_path_aliases(
            Path::new(path),
            Path::new(&settings.source),
            output,
            preview.map(Path::new),
        )?;
        std::fs::write(
            path,
            serde_json::to_vec_pretty(report).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("Could not write the report {path}: {e}"))?;
    }
    Ok(())
}

fn write_preview_ppm(path: &Path, frame: &PrecisionFrame, bit_depth: u8) -> R<()> {
    let pic = frame_as_rgb16(frame);
    let width = pic.width() as usize;
    let height = pic.height() as usize;
    let pixels = width
        .checked_mul(height)
        .ok_or("Preview picture dimensions overflow")?;
    if bit_depth > 8 {
        let payload_len = pixels
            .checked_mul(6)
            .ok_or("16-bit preview PPM buffer overflows")?;
        let header = format!("P6\n{width} {height}\n65535\n");
        let total_len = header
            .len()
            .checked_add(payload_len)
            .ok_or("16-bit preview PPM buffer overflows")?;
        let mut bytes = Vec::with_capacity(total_len);
        bytes.extend_from_slice(header.as_bytes());
        for c in pic.pixels() {
            bytes.extend_from_slice(&c.r.to_be_bytes());
            bytes.extend_from_slice(&c.g.to_be_bytes());
            bytes.extend_from_slice(&c.b.to_be_bytes());
        }
        std::fs::write(path, bytes)
            .map_err(|e| format!("Could not write {}: {e}", path.display()))
    } else {
        let rgb = pic.to_rgb24();
        let payload_len = pixels
            .checked_mul(3)
            .ok_or("8-bit preview PPM buffer overflows")?;
        let end = rgb.len().min(payload_len);
        let header = format!("P6\n{width} {height}\n255\n");
        let total_len = header
            .len()
            .checked_add(end)
            .ok_or("8-bit preview PPM buffer overflows")?;
        let mut bytes = Vec::with_capacity(total_len);
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&rgb[..end]);
        std::fs::write(path, bytes)
            .map_err(|e| format!("Could not write {}: {e}", path.display()))
    }
}

fn chroma_label(chroma: ChromaSubsampling) -> &'static str {
    match chroma {
        ChromaSubsampling::Yuv420 => "4:2:0",
        ChromaSubsampling::Yuv422 => "4:2:2",
        ChromaSubsampling::Yuv444 => "4:4:4",
    }
}

#[allow(clippy::too_many_arguments)]
fn measurement_report(
    settings: &Settings,
    width: usize,
    height: usize,
    fps: (u32, u32),
    bit_depth: u8,
    output_bit_depth: u8,
    chroma: ChromaSubsampling,
    has_alpha: bool,
    output_codec: Option<&str>,
    shears: &[ShearMeasurement],
    motions: &[PairMotion],
    output_shears: &[f64],
    preview: Option<&str>,
    effective_search_radius: i32,
    effective_analysis_height: usize,
    effective_workers: usize,
    mode: ResourceMode,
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
        "bit_depth": bit_depth,
        "output_bit_depth": output_bit_depth,
        "chroma": chroma_label(chroma),
        "has_alpha": has_alpha,
        "correction_strength": settings.correction_strength,
        "wobble_strength": settings.wobble_strength,
        "scan_direction": scan_direction,
        "scan_direction_setting": settings.scan_direction,
        "readout_ms": readout_ms,
        "search_radius": settings.search_radius,
        "effective_search_radius": effective_search_radius,
        "shear_sample_rows": settings.shear_sample_rows,
        "effective_shear_sample_rows": height.min(settings.shear_sample_rows.max(2)).max(1),
        "refinements": settings.refinements,
        "analysis_height": settings.analysis_height,
        "effective_analysis_height": effective_analysis_height,
        "workers": effective_workers,
        "bitrate_kbps": settings.bitrate_kbps,
        "audio_bitrate_kbps": settings.audio_bitrate_kbps,
        "resource_mode": mode.key(),
        "yolo_uncapped": mode.is_yolo(),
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
    if let Some(codec) = output_codec {
        report["output_codec"] = json!(codec);
    }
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
pub const SAVED_DEFAULT_FIELDS: [&str; 14] = [
    "correction_strength",
    "wobble_strength",
    "scan_direction",
    "readout_ms",
    "exposure_ms",
    "smoothing_window",
    "search_radius",
    "shear_sample_rows",
    "analysis_height",
    "refinements",
    "border",
    "workers",
    "bitrate_kbps",
    "audio_bitrate_kbps",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::footage::read_precision;
    use crate::memory_budget::{apply_shared_config, shared_config, BudgetConfig, Ceiling};
    use std::path::PathBuf;
    use std::sync::Mutex;

    static BUDGET_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct BudgetTestGuard {
        saved: BudgetConfig,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl BudgetTestGuard {
        fn lock() -> Self {
            let lock = BUDGET_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let saved = shared_config();
            Self { saved, _lock: lock }
        }
    }

    impl Drop for BudgetTestGuard {
        fn drop(&mut self) {
            apply_shared_config(self.saved);
        }
    }

    fn test_dir(label: &str) -> PathBuf {
        let base = std::env::var_os("CARGO_TARGET_TMPDIR")
            .or_else(|| std::env::var_os("TMPDIR"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("bloat/tmp"));
        let dir = base.join(format!(
            "rolling-shutter-unit-{label}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create unit test dir");
        dir
    }

    fn write_sheared_hevc10_mp4(
        path: &Path,
        width: usize,
        height: usize,
        frames: usize,
        total_shear: f64,
    ) {
        let color = ColorMetadata::bt709();
        let mut enc = HevcPrecisionIntraEncoder::with_rate_control(
            width,
            height,
            (25, 1),
            10,
            ChromaSubsampling::Yuv420,
            color,
            8_000,
            None,
            RateControlMode::Lossless,
        )
        .expect("init 10-bit HEVC encoder");
        let mut writer =
            Mp4Writer::create(path, width as u32, height as u32, 25, &MediaTags::default(), &[])
                .expect("create mp4 writer");
        writer.set_picture_rate(25, 1).unwrap();
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
        let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
        let denom = height.saturating_sub(1).max(1) as f64;
        for f in 0..frames {
            let mut y_plane = vec![0u16; width * height];
            for y in 0..height {
                let shift = total_shear * (y as f64 / denom) + f as f64;
                for x in 0..width {
                    // Single non-periodic vertical bar + 10-bit fine gradient to prove
                    // both shear sign and >8-bit sample precision.
                    let bar_center = width as f64 * 0.45 + shift;
                    let half_w = (width as f64 * 0.12).max(2.0);
                    let val = if (x as f64 - bar_center).abs() <= half_w {
                        883u16 // non-multiple of 4 (distinct 10-bit code)
                    } else {
                        101u16 + ((x * 3) as u16 % 64)
                    };
                    y_plane[y * width + x] = val;
                }
            }
            let cb = vec![512u16; (cw * ch) as usize];
            let cr = vec![512u16; (cw * ch) as usize];
            let yuv = YuvPicture::new(
                width as u32,
                height as u32,
                10,
                ChromaSubsampling::Yuv420,
                color,
                y_plane,
                cb,
                cr,
                None,
            )
            .expect("build 10-bit YuvPicture");
            let (sample, _) = enc.encode_idr_hvcc_rc(&yuv).expect("encode 10-bit HEVC");
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().expect("finish 10-bit HEVC MP4");
    }

    #[test]
    fn preview_out_of_range_timestamp_and_frame_return_scoped_errors() {
        let _guard = BudgetTestGuard::lock();
        let dir = test_dir("preview-oob");
        let source = dir.join("two_frames.mp4");
        write_sheared_hevc10_mp4(&source, 32, 32, 2, 4.0);
        let preview_out = dir.join("out.mp4");

        let err_ts = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": preview_out.to_string_lossy(),
            "timestamp_ms": 10000.0,
        }))
        .expect_err("out-of-range timestamp_ms must return scoped error, not panic");
        assert!(
            err_ts.contains("out of range"),
            "unexpected error for out-of-range timestamp_ms: {err_ts}"
        );
        assert!(!dir.join("out.preview.ppm").exists());

        let err_neg = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "timestamp_ms": -5.0,
        }))
        .expect_err("negative timestamp_ms must return scoped error");
        assert!(err_neg.contains("non-negative"), "unexpected error: {err_neg}");

        let err_frame = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "frame": 5,
        }))
        .expect_err("out-of-range frame must return scoped error");
        assert!(err_frame.contains("out of range"), "unexpected error: {err_frame}");
    }

    #[test]
    fn correction_preserves_10bit_hevc_precision_and_reduces_shear() {
        let _guard = BudgetTestGuard::lock();
        let dir = test_dir("hevc10-precision");
        let source = dir.join("in10.mp4");
        let output = dir.join("out10.mp4");
        write_sheared_hevc10_mp4(&source, 64, 64, 2, 8.0);

        let report = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "bitrate_kbps": 0,
        }))
        .expect("10-bit HEVC correction succeeds");

        assert_eq!(report["bit_depth"], json!(10));
        assert_eq!(report["output_bit_depth"], json!(10));
        assert_eq!(report["output_codec"], json!("hevc_main10"));

        let out_header = probe_precision_header(&output).expect("probe corrected 10-bit MP4");
        assert_eq!(out_header.bit_depth, 10, "delivered clip must stay 10-bit");
        assert_eq!(out_header.chroma, ChromaSubsampling::Yuv420);

        let input_shear = report["measurement"]["input_shear_pixels"].as_f64().unwrap();
        let output_shear = report["measurement"]["output_shear_pixels"].as_f64().unwrap();
        assert!(
            input_shear > 5.0,
            "expected measurable input shear, got {input_shear}"
        );
        assert!(
            output_shear < input_shear * 0.25,
            "expected 10-bit correction to strongly reduce shear: in={input_shear}, out={output_shear}"
        );

        // Verify distinct 10-bit code values (not quantized to multiples of 4) survived.
        let decoded = read_precision(&output).expect("re-read corrected 10-bit clip");
        let y = match &decoded.frames[0] {
            PrecisionFrame::Yuv(p) => p.y(),
            _ => panic!("expected native 10-bit YUV frame"),
        };
        assert!(
            y.iter().any(|&v| v % 4 != 0),
            "10-bit sample LSBs must survive correction rather than being truncated to 8-bit"
        );
    }

    #[test]
    fn small_32x32_clip_correction_reduces_shear_instead_of_reversing() {
        let _guard = BudgetTestGuard::lock();
        let dir = test_dir("small-32x32");
        let source = dir.join("small32.mp4");
        let output = dir.join("small32_out.mp4");
        write_sheared_hevc10_mp4(&source, 32, 32, 2, 4.0);

        let report = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }))
        .expect("32x32 correction succeeds");

        let input_shear = report["measurement"]["input_shear_pixels"].as_f64().unwrap();
        let output_shear = report["measurement"]["output_shear_pixels"].as_f64().unwrap();
        assert!(
            input_shear > 2.5,
            "expected ~4px input shear on 32x32 clip, got {input_shear}"
        );
        assert!(
            output_shear < input_shear * 0.5,
            "32x32 correction must reduce shear, not increase it: in={input_shear}, out={output_shear}"
        );
    }

    #[test]
    fn budget_acquired_before_decode_and_yolo_lifts_limits() {
        let _guard = BudgetTestGuard::lock();

        let dir = test_dir("budget-yolo");
        let source = dir.join("clip.mp4");
        let output = dir.join("clip_out.mp4");
        write_sheared_hevc10_mp4(&source, 64, 64, 2, 6.0);

        // Tight Standard ceiling smaller than the pre-decode working set must refuse before decode.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        });
        let budget_err = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }))
        .expect_err("tight Standard ceiling must refuse before decoding");
        assert!(
            budget_err.contains("memory budget"),
            "expected memory budget refusal, got: {budget_err}"
        );
        assert!(!output.exists(), "refused run must not create output");

        // YOLO mode lifts software memory ceiling as well as search/refinement/analysis limits.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        });
        let yolo_report = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "search_radius": 1024,
            "refinements": 12,
        }))
        .expect("YOLO mode must accept uncapped search_radius, refinements, and lift memory budget");
        assert_eq!(yolo_report["resource_mode"], json!("yolo"));
        assert_eq!(yolo_report["yolo_uncapped"], json!(true));
        assert_eq!(yolo_report["search_radius"], json!(1024));
        assert_eq!(yolo_report["refinements"], json!(12));
        assert_eq!(yolo_report["effective_analysis_height"], json!(64));
    }

    #[test]
    fn search_radius_and_refinements_have_no_unconditional_ceilings() {
        let req = validate_request(&json!({
            "action": "analyze",
            "source": "clip.mp4",
            "search_radius": 2048,
            "refinements": 16,
            "correction_strength": 5.5,
            "wobble_strength": 6.0,
        }))
        .expect("large search_radius, refinements, and strengths must be accepted");
        assert_eq!(req.settings.search_radius, 2048);
        assert_eq!(req.settings.refinements, 16);
        assert_eq!(req.settings.correction_strength, 5.5);
        assert_eq!(req.settings.wobble_strength, 6.0);

        let err = validate_request(&json!({
            "action": "analyze",
            "source": "clip.mp4",
            "refinements": 0,
        }))
        .expect_err("refinements=0 must be refused");
        assert!(err.contains("at least 1"));
    }

    fn write_h264_mp4(path: &Path, width: usize, height: usize, frames: usize) {
        let mut enc = RealH264Encoder::new(width, height, 25, 8_000);
        let topology = crate::media_pipeline::active_topology(false);
        let mut writer =
            Mp4Writer::create(path, width as u32, height as u32, 25, &MediaTags::default(), &[])
                .expect("create mp4 writer");
        writer.set_picture_rate(25, 1).unwrap();
        writer.set_video_config(enc.avcc_record());
        let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
        for f in 0..frames {
            let mut y = vec![32u8; width * height];
            for row in 0..height {
                for col in 0..width {
                    if (col + f + row / 16) % 32 < 16 {
                        y[row * width + col] = 220;
                    }
                }
            }
            let u = vec![128u8; (cw * ch) as usize];
            let v = vec![128u8; (cw * ch) as usize];
            let pts = (f as u64) * 40_000;
            let (sample, _) = enc.encode_yuv420p(&topology, &y, &u, &v, pts, f == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        writer.finish().expect("finish H.264 MP4");
    }

    fn encode_pts_90k(pts: u64) -> [u8; 5] {
        [
            (2u8 << 4) | (((pts >> 30) as u8 & 7) << 1) | 1,
            ((pts >> 22) & 0xFF) as u8,
            ((((pts >> 15) & 0x7F) as u8) << 1) | 1,
            ((pts >> 7) & 0xFF) as u8,
            (((pts & 0x7F) as u8) << 1) | 1,
        ]
    }

    fn pes_video_with_pts(pts: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 1, 0xE0];
        let pes_len = (payload.len() + 8) as u16;
        out.extend_from_slice(&pes_len.to_be_bytes());
        out.extend_from_slice(&[0x80, 0x80, 0x05]);
        out.extend_from_slice(&encode_pts_90k(pts));
        out.extend_from_slice(payload);
        out
    }

    fn write_mpeg2_ps(path: &Path, width: usize, height: usize, frames: usize, end_pts_90k: u64) {
        use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
        let es = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: width as u16,
            height: height as u16,
            frame_count: frames as u32,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 160,
        });
        let split = (es.len() / 2).max(1);
        let mut ps = Vec::new();
        // MPEG-2 pack header (14 bytes).
        ps.extend_from_slice(&[0, 0, 1, 0xBA, 0x44, 0, 4, 0, 4, 1, 0, 0, 3, 0xF8]);
        let mut offset = 0usize;
        let max_chunk = 32 * 1024;
        while offset < es.len() {
            let end = (offset + max_chunk).min(es.len());
            let pts = if offset < split { 0 } else { end_pts_90k };
            ps.extend(pes_video_with_pts(pts, &es[offset..end]));
            offset = end;
        }
        ps.extend_from_slice(&[0, 0, 1, 0xB9]);
        std::fs::write(path, ps).expect("write MPEG-2 program stream");
    }

    fn write_rgb24_avi(path: &Path, width: usize, height: usize, frames: usize) {
        fn avi_chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
            let mut out = Vec::with_capacity(8 + body.len() + 1);
            out.extend_from_slice(tag);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
            if body.len() % 2 != 0 {
                out.push(0);
            }
            out
        }
        fn avi_list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
            let mut content = kind.to_vec();
            content.extend_from_slice(body);
            avi_chunk(b"LIST", &content)
        }
        let mut strh = vec![0u8; 56];
        strh[0..4].copy_from_slice(b"vids");
        strh[4..8].copy_from_slice(b"DIB ");
        strh[20..24].copy_from_slice(&1u32.to_le_bytes());
        strh[24..28].copy_from_slice(&25u32.to_le_bytes());
        let mut strf = vec![0u8; 40];
        strf[0..4].copy_from_slice(&40u32.to_le_bytes());
        strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
        strf[8..12].copy_from_slice(&(height as u32).to_le_bytes());
        strf[12..14].copy_from_slice(&1u16.to_le_bytes());
        strf[14..16].copy_from_slice(&24u16.to_le_bytes());
        let strl = avi_list(
            b"strl",
            &[avi_chunk(b"strh", &strh), avi_chunk(b"strf", &strf)].concat(),
        );
        let hdrl = avi_list(b"hdrl", &strl);
        let stride = (width * 3 + 3) & !3;
        let mut movi_frames = Vec::new();
        for f in 0..frames {
            let mut dib = vec![0u8; stride * height];
            for y in 0..height {
                for x in 0..width {
                    let level = if (x + f + y / 8) % 32 < 16 { 220u8 } else { 32u8 };
                    let off = y * stride + x * 3;
                    dib[off] = level;
                    dib[off + 1] = level;
                    dib[off + 2] = level;
                }
            }
            movi_frames.extend(avi_chunk(b"00db", &dib));
        }
        let movi = avi_list(b"movi", &movi_frames);
        let mut avi = b"RIFF".to_vec();
        let riff_body_len = (4 + hdrl.len() + movi.len()) as u32;
        avi.extend_from_slice(&riff_body_len.to_le_bytes());
        avi.extend_from_slice(b"AVI ");
        avi.extend_from_slice(&hdrl);
        avi.extend_from_slice(&movi);
        std::fs::write(path, avi).expect("write 24-bit RGB AVI");
    }

    #[test]
    fn fallback_decode_enforces_memory_budget_before_overallocating() {
        let _guard = BudgetTestGuard::lock();
        let dir = test_dir("fallback-decode-budget-guard");
        let source = dir.join("short_pts_640x480.mpg");
        // Real 640x480 MPEG-2 PS with 6 decoded frames and a 40ms PTS span, so
        // probe_precision_header estimates frame_count == 1 while decode yields 6.
        write_mpeg2_ps(&source, 640, 480, 6, 3600);

        let header = probe_precision_header(&source).expect("probe 640x480 MPEG-2 PS");
        assert!(
            !header.supports_streaming,
            "MPEG-2 PS must be probed as non-streaming fallback"
        );
        assert_eq!(header.width, 640);
        assert_eq!(header.height, 480);
        assert_eq!(
            header.frame_count, 1,
            "short PTS span must make header estimate 1 frame"
        );

        let settings = Settings {
            action: "analyze".into(),
            workers: 1,
            analysis_height: 160,
            ..Settings::default()
        };
        let file_bytes = std::fs::metadata(&source).unwrap().len();
        let ceiling = 6_840_320u64;
        let one_frame_est = estimate_peak_bytes(
            640,
            480,
            1,
            header.bit_depth,
            header.chroma,
            header.has_alpha,
            header.is_native_yuv,
            DecodeFallbackOverhead::SequentialRgb24,
            0,
            file_bytes,
            &settings,
            1,
            ResourceMode::Standard,
        )
        .expect("1-frame peak estimate");
        assert_eq!(
            one_frame_est, ceiling,
            "1-frame 640x480 analyze peak must match the 6,840,320-byte ceiling"
        );

        // Verify directly via read_precision_budgeted that fallback decode halts
        // BEFORE allocating frame 2 (max 1 admitted frame, never 6 frames = 11.06 MB).
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(ceiling),
            reserve: None,
        });
        let mut lease = BudgetLease::reserve("rolling_shutter", one_frame_est, false)
            .expect("header lease fits ceiling");
        let mut max_admitted_frames = 0usize;
        let decode_err = read_precision_budgeted(&source, |progress| {
            let mut required = progress.live_bytes;
            if progress.width > 0 && progress.height > 0 && progress.frame_count > 0 {
                let step_peak = estimate_peak_bytes(
                    progress.width,
                    progress.height,
                    progress.frame_count,
                    header.bit_depth,
                    header.chroma,
                    header.has_alpha,
                    progress.is_native_yuv,
                    DecodeFallbackOverhead::SequentialRgb24,
                    progress.audio_bytes,
                    file_bytes,
                    &settings,
                    1,
                    ResourceMode::Standard,
                )?;
                required = required.max(step_peak);
            }
            if required > lease.reserved_bytes() {
                lease.resize("rolling_shutter", required, false)?;
            }
            max_admitted_frames = max_admitted_frames.max(progress.frame_count);
            Ok(())
        })
        .expect_err("fallback decode must refuse before allocating beyond ceiling");
        assert!(
            decode_err.contains("memory budget") && decode_err.contains("8683520"),
            "expected refusal at frame 2 (8683520 bytes) before over-allocating, got: {decode_err}"
        );
        assert_eq!(
            max_admitted_frames, 1,
            "fallback decode must stop after 1 frame rather than decoding all 6 frames"
        );
        drop(lease);

        // Operation path must return the same pre-over-allocation refusal (8,683,520,
        // NOT post-decode 16,056,320) under Standard ceiling 6,840,320.
        let op_err = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 160,
        }))
        .expect_err("operation must refuse before over-allocating during fallback decode");
        assert!(
            op_err.contains("memory budget") && op_err.contains("8683520"),
            "expected in-decode refusal at 2 frames (8683520), not post-decode 16056320; got: {op_err}"
        );

        // YOLO mode lifts the ceiling and analyzes all 6 frames cleanly.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(ceiling),
            reserve: None,
        });
        let yolo_ok = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 160,
        }))
        .expect("YOLO mode must lift ceiling on 640x480 fallback MPEG-2 PS");
        assert_eq!(yolo_ok["frames"], json!(6));

        // Standard mode also succeeds once the ceiling covers the 6-frame plan peak.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16_500_000),
            reserve: None,
        });
        let ok = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 160,
        }))
        .expect("Standard mode must succeed when ceiling covers 6-frame peak");
        assert_eq!(ok["frames"], json!(6));
    }

    #[test]
    fn sequential_fallback_omits_avi_retained_allowance_while_avi_keeps_9bpp() {
        let _guard = BudgetTestGuard::lock();
        let dir = test_dir("fallback-sequential-vs-avi");

        // 1. Sequential fallback (real 128x128 25-frame MPEG-2 PS): must NOT
        //    charge the AVI 9 B/px retained-RGB24 allowance, and must succeed
        //    at the 2,630,000-byte ceiling where the 25-frame plan peak is 2,621,440.
        let mpg_source = dir.join("seq_25.mpg");
        write_mpeg2_ps(&mpg_source, 128, 128, 25, 20 * 3600);
        let mpg_header = probe_precision_header(&mpg_source).expect("probe 128x128 MPEG-2 PS");
        assert_eq!(
            classify_decode_fallback(&mpg_source, &mpg_header),
            DecodeFallbackOverhead::SequentialRgb24
        );
        let mpg_file_bytes = std::fs::metadata(&mpg_source).unwrap().len();
        let settings = Settings {
            action: "analyze".into(),
            workers: 1,
            analysis_height: 32,
            ..Settings::default()
        };
        let seq_est = estimate_peak_bytes(
            128,
            128,
            25,
            8,
            ChromaSubsampling::Yuv420,
            false,
            false,
            DecodeFallbackOverhead::SequentialRgb24,
            0,
            mpg_file_bytes,
            &settings,
            1,
            ResourceMode::Standard,
        )
        .expect("sequential 25-frame peak estimate");
        assert_eq!(
            seq_est, 2_621_440,
            "sequential 25-frame 128x128 analyze peak must be 2,621,440 bytes"
        );

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(2_630_000),
            reserve: None,
        });
        let mpg_ok = operation(&json!({
            "action": "analyze",
            "source": mpg_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect("128x128 25-frame MPEG-2 PS must succeed at 2,630,000-byte ceiling");
        assert_eq!(mpg_ok["frames"], json!(25));

        // Below the true 2,621,440-byte peak, Standard mode still refuses cleanly.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(2_500_000),
            reserve: None,
        });
        let mpg_err = operation(&json!({
            "action": "analyze",
            "source": mpg_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect_err("ceiling below 2,621,440-byte sequential peak must refuse");
        assert!(mpg_err.contains("memory budget"), "got: {mpg_err}");

        // 2. Standard AVI fallback (real 128x128 10-frame 24-bit RGB AVI):
        //    retains full RGB24 frame list alongside RGB16 output, so 9 B/px
        //    video-buffer estimate remains enforced.
        let avi_source = dir.join("retained_10.avi");
        write_rgb24_avi(&avi_source, 128, 128, 10);
        let avi_header = probe_precision_header(&avi_source).expect("probe 24-bit RGB AVI");
        assert_eq!(avi_header.width, 128);
        assert_eq!(avi_header.height, 128);
        assert_eq!(avi_header.frame_count, 10);
        assert_eq!(
            classify_decode_fallback(&avi_source, &avi_header),
            DecodeFallbackOverhead::AviRetainedRgb24
        );
        let avi_file_bytes = std::fs::metadata(&avi_source).unwrap().len();
        let avi_without_retained = estimate_peak_bytes(
            avi_header.width,
            avi_header.height,
            avi_header.frame_count,
            avi_header.bit_depth,
            avi_header.chroma,
            avi_header.has_alpha,
            avi_header.is_native_yuv,
            DecodeFallbackOverhead::SequentialRgb24,
            0,
            avi_file_bytes,
            &settings,
            1,
            ResourceMode::Standard,
        )
        .expect("estimate without AVI retained copy");
        let avi_with_retained = estimate_peak_bytes(
            avi_header.width,
            avi_header.height,
            avi_header.frame_count,
            avi_header.bit_depth,
            avi_header.chroma,
            avi_header.has_alpha,
            avi_header.is_native_yuv,
            DecodeFallbackOverhead::AviRetainedRgb24,
            0,
            avi_file_bytes,
            &settings,
            1,
            ResourceMode::Standard,
        )
        .expect("estimate with AVI retained copy");
        let avi_9bpp_bytes = (128u64 * 128 * 9) * 10;
        assert!(
            avi_with_retained >= avi_9bpp_bytes + avi_file_bytes,
            "AVI predecode lease must cover 9 B/px retained RGB24+RGB16 + file: got {avi_with_retained}"
        );
        assert!(
            avi_with_retained > avi_without_retained,
            "AVI retained estimate ({avi_with_retained}) must exceed sequential ({avi_without_retained})"
        );

        let mid_ceiling = avi_without_retained + (avi_with_retained - avi_without_retained) / 2;
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(mid_ceiling),
            reserve: None,
        });
        let avi_err = operation(&json!({
            "action": "analyze",
            "source": avi_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect_err("ceiling below 9 B/px AVI retained-frame peak must refuse before decode");
        assert!(
            avi_err.contains("memory budget"),
            "expected memory budget refusal for AVI, got: {avi_err}"
        );

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(avi_with_retained),
            reserve: None,
        });
        let avi_ok = operation(&json!({
            "action": "analyze",
            "source": avi_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect("AVI analyze must succeed when ceiling covers 9 B/px retained peak");
        assert_eq!(avi_ok["frames"], json!(10));

        // Checked arithmetic must reject overflowing dimensions/counts/audio instead of saturating.
        assert!(
            estimate_precision_frame_bytes(usize::MAX, 2, ChromaSubsampling::Yuv420, false, false)
                .is_err()
        );
        assert!(
            estimate_preview_buffers_bytes(usize::MAX, 2, 8, ChromaSubsampling::Yuv420, false, true)
                .is_err()
        );
        assert!(estimate_peak_bytes(
            128,
            128,
            usize::MAX,
            8,
            ChromaSubsampling::Yuv420,
            false,
            false,
            DecodeFallbackOverhead::AviRetainedRgb24,
            0,
            0,
            &settings,
            1,
            ResourceMode::Standard,
        )
        .is_err());
        let mut bad_header = avi_header;
        bad_header.audio_track_decode_peak_bytes = vec![u64::MAX, 1];
        assert!(header_audio_peak_bytes(&bad_header).is_err());
    }

    #[test]
    fn preview_bounds_validate_against_decoded_count_for_estimated_headers() {
        let _guard = BudgetTestGuard::lock();
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Uncapped,
            reserve: None,
        });

        let dir = test_dir("preview-estimated-header");
        let source = dir.join("estimated.mpg");
        // 6 real MPEG-2 frames at 25 fps, with PES PTS spanning only 40ms (1 frame),
        // so probe_precision_header estimates frame_count = 1 while decode yields 6 frames.
        write_mpeg2_ps(&source, 64, 48, 6, 3600);

        let header = probe_precision_header(&source).expect("probe MPEG-2 PS header");
        assert!(
            !header.supports_streaming,
            "MPEG-2 PS must be probed as non-streaming fallback"
        );
        assert!(
            header.frame_count < 6,
            "expected estimated header frame_count < 6, got {}",
            header.frame_count
        );

        // Requesting valid decoded frame 5 (exceeding estimated header count) must succeed.
        let out_frame = dir.join("by_frame.mp4");
        let report_frame = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_frame.to_string_lossy(),
            "frame": 5,
        }))
        .expect("valid decoded frame exceeding estimated header count must succeed");
        assert_eq!(report_frame["frames"], json!(6));
        assert!(dir.join("by_frame.preview.ppm").is_file());

        // Requesting valid decoded timestamp_ms for the last frame (exceeding estimated header count) must succeed.
        let fps_hz = f64::from(header.fps.0) / f64::from(header.fps.1);
        let last_ts_ms = (5.0 / fps_hz) * 1000.0;
        let oob_ts_ms = (6.0 / fps_hz) * 1000.0;
        let out_ts = dir.join("by_ts.mp4");
        let report_ts = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_ts.to_string_lossy(),
            "timestamp_ms": last_ts_ms,
        }))
        .expect("valid decoded timestamp_ms exceeding estimated header count must succeed");
        assert_eq!(report_ts["frames"], json!(6));
        assert!(dir.join("by_ts.preview.ppm").is_file());

        // Requesting a frame past the actual decoded count (6) must still fail cleanly.
        let out_oob = dir.join("oob.mp4");
        let err_frame = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_oob.to_string_lossy(),
            "frame": 6,
        }))
        .expect_err("frame past actual decoded count must return scoped error");
        assert!(
            err_frame.contains("out of range") && err_frame.contains("6 picture(s)"),
            "expected exact decoded count in error, got: {err_frame}"
        );
        assert!(!dir.join("oob.preview.ppm").exists());

        let err_ts = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_oob.to_string_lossy(),
            "timestamp_ms": oob_ts_ms,
        }))
        .expect_err("timestamp_ms past actual decoded count must return scoped error");
        assert!(
            err_ts.contains("out of range") && err_ts.contains("6 picture(s)"),
            "expected exact decoded count in timestamp error, got: {err_ts}"
        );
        assert!(!dir.join("oob.preview.ppm").exists());
    }

    #[test]
    fn preview_budget_covers_live_rgb16_rgb24_and_ppm_buffers_8bit_and_10bit() {
        let _guard = BudgetTestGuard::lock();

        let dir = test_dir("preview-buffers-budget");
        let src8 = dir.join("clip8.mp4");
        let src10 = dir.join("clip10.mp4");
        write_h264_mp4(&src8, 256, 256, 2);
        write_sheared_hevc10_mp4(&src10, 256, 256, 2, 8.0);

        let pixels = 256u64 * 256;
        let yuv420_frame = pixels * 3;
        let clip_bytes = yuv420_frame * 2;
        let rgb16_bytes = pixels * 6;
        let rgb24_bytes = pixels * 3;
        let ppm8_bytes = "P6\n256 256\n255\n".len() as u64 + pixels * 3;
        let ppm16_bytes = "P6\n256 256\n65535\n".len() as u64 + pixels * 6;

        // 8-bit preview: warped + rgb16 + rgb24 + ppm8 must all be accounted for.
        let preview_bufs_8 = estimate_preview_buffers_bytes(
            256,
            256,
            8,
            ChromaSubsampling::Yuv420,
            false,
            true,
        )
        .expect("8-bit preview buffer estimate");
        assert_eq!(
            preview_bufs_8,
            yuv420_frame + rgb16_bytes + rgb24_bytes + ppm8_bytes
        );

        let old_undercount_8 = clip_bytes + yuv420_frame + pixels * 3;
        let true_peak_8 = clip_bytes + preview_bufs_8;
        let ceiling_between_8 = old_undercount_8 + (true_peak_8 - old_undercount_8) / 2;

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(ceiling_between_8),
            reserve: None,
        });
        let out8 = dir.join("out8.mp4");
        let err8 = operation(&json!({
            "action": "preview",
            "source": src8.to_string_lossy(),
            "output": out8.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect_err("ceiling below full 8-bit preview buffer peak must refuse");
        assert!(err8.contains("memory budget"), "got: {err8}");
        assert!(!dir.join("out8.preview.ppm").exists());

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(true_peak_8),
            reserve: None,
        });
        let ok8 = operation(&json!({
            "action": "preview",
            "source": src8.to_string_lossy(),
            "output": out8.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect("8-bit preview must succeed when ceiling covers full preview peak");
        assert_eq!(ok8["action"], json!("preview"));
        let ppm8 = std::fs::read(dir.join("out8.preview.ppm")).expect("read 8-bit preview");
        assert!(ppm8.starts_with(b"P6\n256 256\n255\n"));

        // 10-bit preview: warped + rgb16 + ppm16 must all be accounted for.
        let preview_bufs_10 = estimate_preview_buffers_bytes(
            256,
            256,
            10,
            ChromaSubsampling::Yuv420,
            false,
            true,
        )
        .expect("10-bit preview buffer estimate");
        assert_eq!(preview_bufs_10, yuv420_frame + rgb16_bytes + ppm16_bytes);

        let old_undercount_10 = clip_bytes + yuv420_frame + pixels * 6;
        let true_peak_10 = clip_bytes + preview_bufs_10;
        let ceiling_between_10 = old_undercount_10 + (true_peak_10 - old_undercount_10) / 2;

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(ceiling_between_10),
            reserve: None,
        });
        let out10 = dir.join("out10.mp4");
        let err10 = operation(&json!({
            "action": "preview",
            "source": src10.to_string_lossy(),
            "output": out10.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect_err("ceiling below full 10-bit preview buffer peak must refuse");
        assert!(err10.contains("memory budget"), "got: {err10}");
        assert!(!dir.join("out10.preview.ppm").exists());

        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(true_peak_10),
            reserve: None,
        });
        let ok10 = operation(&json!({
            "action": "preview",
            "source": src10.to_string_lossy(),
            "output": out10.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }))
        .expect("10-bit preview must succeed when ceiling covers full preview peak");
        assert_eq!(ok10["action"], json!("preview"));
        let ppm10 = std::fs::read(dir.join("out10.preview.ppm")).expect("read 16-bit preview");
        assert!(ppm10.starts_with(b"P6\n256 256\n65535\n"));
    }

    fn write_h264_mp4_with_audio(path: &Path, width: usize, height: usize, frames: usize) {
        let mut enc = RealH264Encoder::new(width, height, 25, 8_000);
        let topology = crate::media_pipeline::active_topology(false);
        let mut writer =
            Mp4Writer::create(path, width as u32, height as u32, 25, &MediaTags::default(), &[])
                .expect("create mp4 writer with audio");
        writer.set_picture_rate(25, 1).unwrap();
        writer.set_video_config(enc.avcc_record());

        let sr = 48_000u32;
        let aac = AacEncoder::new(sr, 2, 256);
        let audio_track = writer.add_audio(AudioTrackSpec::aac(
            "Main",
            *b"eng",
            aac.sample_rate,
            aac.channels,
            aac.audio_specific_config(),
        ));

        let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
        for f in 0..frames {
            let mut y = vec![32u8; width * height];
            for row in 0..height {
                for col in 0..width {
                    if (col + f + row / 8) % 32 < 16 {
                        y[row * width + col] = 220;
                    }
                }
            }
            let u = vec![128u8; (cw * ch) as usize];
            let v = vec![128u8; (cw * ch) as usize];
            let pts = (f as u64) * 40_000;
            let (sample, _) = enc.encode_yuv420p(&topology, &y, &u, &v, pts, f == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }

        // Write 8 AAC frames (~170 ms) of loud stereo tones so bitrate changes
        // measurably affect both quantization and coded frame size.
        let total_samples = 1024 * 8;
        let mut pcm = Vec::with_capacity(total_samples * 2);
        for i in 0..total_samples {
            let t = i as f64 / f64::from(sr);
            let l = (0.75 * (std::f64::consts::TAU * 440.0 * t).sin() * 32767.0) as i16;
            let r = (0.75 * (std::f64::consts::TAU * 880.0 * t).sin() * 32767.0) as i16;
            pcm.push(l);
            pcm.push(r);
        }
        for sample in aac.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(audio_track, sample.samples_per_channel);
            writer
                .write_audio_sample(audio_track, &sample.data)
                .unwrap();
        }
        writer.finish().expect("finish h264+aac mp4");
    }

    fn try_symlink_file(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link).expect("create unix file symlink");
            true
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(target, link).is_ok()
        }
    }

    fn try_symlink_dir(target: &Path, link: &Path) -> bool {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, link).expect("create unix dir symlink");
            true
        }
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_dir(target, link).is_ok()
        }
    }

    #[test]
    fn report_path_aliasing_source_or_output_is_rejected_without_overwriting_media() {
        let _guard = BudgetTestGuard::lock();
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Uncapped,
            reserve: None,
        });

        let dir = test_dir("report-path-alias");
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let source = dir.join("clip.mp4");
        write_h264_mp4(&source, 64, 64, 4);
        let source_bytes = std::fs::read(&source).expect("read original source bytes");

        // 1. Exact, dot-dot, hard-link, and symlink aliases against source during analyze.
        let mut source_aliases = vec![
            source.clone(),
            sub.join("..").join("clip.mp4"),
            dir.join(".").join("clip.mp4"),
        ];
        let hard_source = dir.join("hard_clip.mp4");
        if std::fs::hard_link(&source, &hard_source).is_ok() {
            source_aliases.push(hard_source);
        }
        let sym_source = dir.join("sym_clip.mp4");
        if try_symlink_file(&source, &sym_source) {
            source_aliases.push(sym_source);
        }
        let sym_dir = dir.join("sym_dir");
        let has_sym_dir = try_symlink_dir(&dir, &sym_dir);
        if has_sym_dir {
            source_aliases.push(sym_dir.join("clip.mp4"));
        }

        for alias in &source_aliases {
            let err = operation(&json!({
                "action": "analyze",
                "source": source.to_string_lossy(),
                "report": alias.to_string_lossy(),
                "analysis_height": 32,
                "workers": 1,
            }))
            .expect_err(&format!(
                "analyze must reject report path aliasing source: {}",
                alias.display()
            ));
            assert!(
                err.contains("aliases source"),
                "expected scoped alias error, got: {err}"
            );
            assert_eq!(
                std::fs::read(&source).unwrap(),
                source_bytes,
                "source bytes must be untouched after rejected report alias {}",
                alias.display()
            );
        }

        // 2. Existing delivered output: rejected alias must preserve both source and output bytes.
        let existing_out = dir.join("delivered.mp4");
        let valid_report_1 = dir.join("delivered.report.json");
        let first_ok = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": existing_out.to_string_lossy(),
            "report": valid_report_1.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("initial valid correct succeeds");
        assert_eq!(first_ok["action"], json!("correct"));
        let existing_out_bytes = std::fs::read(&existing_out).expect("read delivered output");

        let mut existing_out_aliases = vec![
            existing_out.clone(),
            sub.join("..").join("delivered.mp4"),
        ];
        let sym_out = dir.join("sym_delivered.mp4");
        if try_symlink_file(&existing_out, &sym_out) {
            existing_out_aliases.push(sym_out);
        }
        if has_sym_dir {
            existing_out_aliases.push(sym_dir.join("delivered.mp4"));
        }
        for alias in &existing_out_aliases {
            let err = operation(&json!({
                "action": "correct",
                "source": source.to_string_lossy(),
                "output": existing_out.to_string_lossy(),
                "report": alias.to_string_lossy(),
                "analysis_height": 32,
                "workers": 1,
            }))
            .expect_err("correct must reject report aliasing existing output");
            assert!(
                err.contains("aliases output"),
                "expected output alias error, got: {err}"
            );
            assert_eq!(std::fs::read(&source).unwrap(), source_bytes);
            assert_eq!(std::fs::read(&existing_out).unwrap(), existing_out_bytes);
        }

        // 3. Brand-new output path: report aliasing planned output (including via symlinked dir
        //    or dangling symlink) must fail before writing either output or report.
        let fresh_out = dir.join("fresh.mp4");
        let mut fresh_aliases = vec![fresh_out.clone(), sub.join("..").join("fresh.mp4")];
        if has_sym_dir {
            fresh_aliases.push(sym_dir.join("fresh.mp4"));
        }
        let dangling_report = dir.join("dangling_to_fresh.json");
        if try_symlink_file(&fresh_out, &dangling_report) {
            fresh_aliases.push(dangling_report);
        }
        for alias in &fresh_aliases {
            let err = operation(&json!({
                "action": "correct",
                "source": source.to_string_lossy(),
                "output": fresh_out.to_string_lossy(),
                "report": alias.to_string_lossy(),
                "analysis_height": 32,
                "workers": 1,
            }))
            .expect_err("correct must reject report aliasing planned output");
            assert!(
                err.contains("aliases output"),
                "expected planned output alias error, got: {err}"
            );
            assert_eq!(std::fs::read(&source).unwrap(), source_bytes);
            assert!(
                !fresh_out.exists(),
                "planned output must not be created or overwritten with JSON"
            );
        }

        // 4. Preview action: report aliasing the preview PPM path must be rejected cleanly.
        let preview_base = dir.join("prev.mp4");
        let preview_ppm = dir.join("prev.preview.ppm");
        let preview_err = operation(&json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": preview_base.to_string_lossy(),
            "report": preview_ppm.to_string_lossy(),
            "frame": 0,
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect_err("preview must reject report aliasing preview output");
        assert!(
            preview_err.contains("aliases preview"),
            "expected preview alias error, got: {preview_err}"
        );
        assert_eq!(std::fs::read(&source).unwrap(), source_bytes);
        assert!(!preview_ppm.exists());

        // 5. Direct write_report defense-in-depth rejects source/output/preview aliases.
        let mut direct_settings = Settings::default();
        direct_settings.source = source.to_string_lossy().into_owned();
        direct_settings.output = existing_out.to_string_lossy().into_owned();
        direct_settings.report = Some(source.to_string_lossy().into_owned());
        assert!(write_report(&direct_settings, None, &json!({"ok": true})).is_err());
        assert_eq!(std::fs::read(&source).unwrap(), source_bytes);
        direct_settings.report = Some(existing_out.to_string_lossy().into_owned());
        assert!(write_report(&direct_settings, None, &json!({"ok": true})).is_err());
        assert_eq!(std::fs::read(&existing_out).unwrap(), existing_out_bytes);

        // 6. Later valid call succeeds and writes both valid MP4 and valid JSON report.
        let valid_report_2 = dir.join("fresh.report.json");
        let recovered = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": fresh_out.to_string_lossy(),
            "report": valid_report_2.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("later valid correct call must succeed");
        assert_eq!(recovered["action"], json!("correct"));
        assert!(fresh_out.is_file());
        let fresh_bytes = std::fs::read(&fresh_out).unwrap();
        assert!(
            fresh_bytes.len() > 8 && &fresh_bytes[4..8] == b"ftyp",
            "delivered output must remain a real MP4 container"
        );
        let written_report: Value =
            serde_json::from_slice(&std::fs::read(&valid_report_2).unwrap())
                .expect("report JSON parses");
        assert_eq!(written_report["operation"], json!("rolling_shutter"));
        assert_eq!(std::fs::read(&source).unwrap(), source_bytes);
    }

    #[test]
    fn audio_bitrate_kbps_defaults_to_256_is_uncapped_and_rejects_invalid() {
        let _guard = BudgetTestGuard::lock();
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Uncapped,
            reserve: None,
        });

        assert_eq!(Settings::default().audio_bitrate_kbps, 256);
        let default_req = validate_request(&json!({
            "action": "analyze",
            "source": "clip.mp4",
        }))
        .expect("default request validates");
        assert_eq!(default_req.settings.audio_bitrate_kbps, 256);

        // Saved defaults accept values below 96 kbps and above 512 kbps (no artificial clamp),
        // and reject invalid values as scoped errors.
        for valid in [1u32, 32, 64, 256, 768, 1024] {
            validate_defaults(&json!({"audio_bitrate_kbps": valid}))
                .unwrap_or_else(|e| panic!("expected audio_bitrate_kbps={valid} to validate: {e}"));
        }
        for invalid in [json!(0), json!(-32), json!(128.5), json!("high")] {
            assert!(
                validate_defaults(&json!({"audio_bitrate_kbps": invalid})).is_err(),
                "expected invalid audio_bitrate_kbps={invalid} to fail"
            );
        }

        // Real H.264 + stereo AAC MP4: encode at 64 kbps, default 256 kbps, and 768 kbps
        // (both sides of the removed 96-512 kbps clamp) and verify decodable audio bytes scale.
        let dir = test_dir("audio-bitrate-kbps");
        let source = dir.join("av_source.mp4");
        write_h264_mp4_with_audio(&source, 64, 64, 4);

        let total_audio_bytes = |mp4_path: &Path| -> (usize, usize) {
            let tracks = crate::media_pipeline::mp4::read_tracks(mp4_path).expect("read MP4 tracks");
            let audio = tracks
                .iter()
                .find(|t| !t.is_video())
                .expect("output MP4 must retain audio track");
            let mut file = std::fs::File::open(mp4_path).expect("open output MP4");
            let mut samples = Vec::with_capacity(audio.sizes.len());
            let mut total_bytes = 0usize;
            for i in 0..audio.sizes.len() {
                let s = crate::media_pipeline::mp4::read_sample(&mut file, audio, i)
                    .expect("read AAC sample");
                total_bytes += s.len();
                samples.push(s);
            }
            let decoded = crate::media_pipeline::aac_lc::decode_audio_with_rate(
                &samples,
                audio.channels.max(1) as usize,
                audio.sample_rate.max(8_000),
            )
            .expect("encoded AAC frames must decode cleanly");
            assert!(!decoded.is_empty());
            (total_bytes, decoded.len())
        };

        let out_low = dir.join("out_64.mp4");
        let rep_low = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_low.to_string_lossy(),
            "audio_bitrate_kbps": 64,
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("correct at 64 kbps succeeds");
        assert_eq!(rep_low["audio_bitrate_kbps"], json!(64));

        let out_default = dir.join("out_default.mp4");
        let rep_default = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_default.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("correct at default 256 kbps succeeds");
        assert_eq!(rep_default["audio_bitrate_kbps"], json!(256));

        let out_high = dir.join("out_768.mp4");
        let rep_high = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_high.to_string_lossy(),
            "audio_bitrate_kbps": 768,
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("correct at 768 kbps succeeds");
        assert_eq!(rep_high["audio_bitrate_kbps"], json!(768));

        let (bytes_64, _) = total_audio_bytes(&out_low);
        let (bytes_256, _) = total_audio_bytes(&out_default);
        let (bytes_768, _) = total_audio_bytes(&out_high);
        assert!(
            bytes_64 < bytes_256 && bytes_256 < bytes_768,
            "expected encoded AAC bytes to scale across 64 / 256 / 768 kbps without clamping: 64={bytes_64}, 256={bytes_256}, 768={bytes_768}"
        );

        // Zero and overflowing bitrates fail as scoped errors without leaving a corrupt file.
        let out_zero = dir.join("out_zero.mp4");
        let err_zero = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_zero.to_string_lossy(),
            "audio_bitrate_kbps": 0,
        }))
        .expect_err("audio_bitrate_kbps=0 must fail");
        assert!(err_zero.contains("at least 1"), "got: {err_zero}");
        assert!(!out_zero.exists());

        let out_overflow = dir.join("out_overflow.mp4");
        let err_overflow = operation(&json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_overflow.to_string_lossy(),
            "audio_bitrate_kbps": u32::MAX,
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect_err("overflowing audio_bitrate_kbps must fail as scoped error");
        assert!(
            err_overflow.contains("MP4 sample size limit"),
            "got: {err_overflow}"
        );
        assert!(!out_overflow.exists());
    }

    #[test]
    fn plan_clip_returns_scoped_error_when_motion_estimation_fails() {
        let color = ColorMetadata::bt709();
        let make_yuv = |w: u32, h: u32, bar_offset: isize| -> PrecisionFrame {
            let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(w, h);
            let mut y = vec![128u16; (w * h) as usize];
            for row in 0..h as usize {
                for col in 0..w as usize {
                    let center = (w as isize / 2) + bar_offset;
                    if (col as isize - center).abs() <= 4 {
                        y[row * w as usize + col] = 900;
                    }
                }
            }
            let cb = vec![512u16; (cw * ch) as usize];
            let cr = vec![512u16; (cw * ch) as usize];
            PrecisionFrame::Yuv(
                YuvPicture::new(
                    w,
                    h,
                    10,
                    ChromaSubsampling::Yuv420,
                    color,
                    y,
                    cb,
                    cr,
                    None,
                )
                .expect("build test YuvPicture"),
            )
        };

        let settings = Settings {
            action: "analyze".into(),
            analysis_height: 64,
            workers: 1,
            ..Settings::default()
        };

        // Mismatched frame dimensions (32x32 followed by 64x64) make `measure_pair`
        // fail in `time_remap::estimate_motion`. `plan_clip` must propagate that
        // failure as a scoped error rather than substituting zero motion.
        let mismatched = vec![make_yuv(32, 32, 0), make_yuv(64, 64, 0)];
        let err = plan_clip(&mismatched, 32, 32, (25, 1), &settings, ResourceMode::Standard)
            .expect_err("motion estimation failure must return a scoped error, not zero motion");
        assert!(
            err.contains("Motion estimation failed") && err.contains("0->1"),
            "expected scoped pair motion error, got: {err}"
        );
        assert!(
            err.contains("not the same size"),
            "expected underlying estimator error cause, got: {err}"
        );

        // Matching frames with a real horizontal pan succeed and report nonzero motion.
        let matching = vec![make_yuv(32, 32, 0), make_yuv(32, 32, 4)];
        let (shears, motions, corrections) =
            plan_clip(&matching, 32, 32, (25, 1), &settings, ResourceMode::Standard)
                .expect("matching frames plan cleanly");
        assert_eq!(shears.len(), 2);
        assert_eq!(motions.len(), 1);
        assert_eq!(corrections.len(), 2);
        assert!(
            motions[0].horizontal.abs() > 1.0,
            "expected measured horizontal pan motion, got {:?}",
            motions[0]
        );
    }

    #[test]
    fn shear_sample_rows_is_runtime_configurable_uncapped_and_affects_measurement() {
        let _guard = BudgetTestGuard::lock();
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Uncapped,
            reserve: None,
        });

        assert_eq!(Settings::default().shear_sample_rows, DEFAULT_SHEAR_SAMPLE_ROWS);
        assert_eq!(DEFAULT_SHEAR_SAMPLE_ROWS, 24);
        assert!(SAVED_DEFAULT_FIELDS.contains(&"shear_sample_rows"));

        // Explicit user-requested worker counts are honored without clamping to CPU count.
        let requested_workers = host_cpu_cores() + 4;
        assert_eq!(
            resolve_workers(requested_workers, requested_workers + 10, ResourceMode::Standard),
            requested_workers
        );

        // Saved defaults accept arbitrary sample counts >= 2 without an upper cap
        // and refuse invalid values (< 2, negative, fractional, non-numeric).
        for valid in [2usize, 4, 24, 128, 1024] {
            validate_defaults(&json!({"shear_sample_rows": valid}))
                .unwrap_or_else(|e| panic!("expected shear_sample_rows={valid} to validate: {e}"));
        }
        for invalid in [json!(0), json!(1), json!(-4), json!(12.5), json!("many")] {
            assert!(
                validate_defaults(&json!({"shear_sample_rows": invalid})).is_err(),
                "expected invalid shear_sample_rows={invalid} to fail"
            );
        }

        let err_one = validate_request(&json!({
            "action": "analyze",
            "source": "clip.mp4",
            "shear_sample_rows": 1,
        }))
        .expect_err("shear_sample_rows=1 must fail");
        assert!(err_one.contains("at least 2"), "got: {err_one}");

        let uncapped_req = validate_request(&json!({
            "action": "analyze",
            "source": "clip.mp4",
            "shear_sample_rows": 1024,
        }))
        .expect("large shear_sample_rows must be accepted without cap");
        assert_eq!(uncapped_req.settings.shear_sample_rows, 1024);

        // Build a real 64x64 10-bit HEVC MP4 whose top/bottom 4 border rows are
        // uniform flat gray while interior rows carry a crisp sheared bar.
        // Sampling only 2 rows hits only the flat border rows (0 and 63) against
        // mid (32), yielding ~0 shear; sampling 48 or 1024 rows hits interior
        // rows and recovers the full shear.
        let dir = test_dir("shear-sample-rows");
        let source = dir.join("bordered_shear.mp4");
        let width = 64usize;
        let height = 64usize;
        let color = ColorMetadata::bt709();
        let mut enc = HevcPrecisionIntraEncoder::with_rate_control(
            width,
            height,
            (25, 1),
            10,
            ChromaSubsampling::Yuv420,
            color,
            8_000,
            None,
            RateControlMode::Lossless,
        )
        .expect("init 10-bit HEVC encoder");
        let mut writer =
            Mp4Writer::create(&source, width as u32, height as u32, 25, &MediaTags::default(), &[])
                .expect("create mp4 writer");
        writer.set_picture_rate(25, 1).unwrap();
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
        let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
        let denom = (height - 1) as f64;
        for f in 0..2usize {
            let mut y_plane = vec![128u16; width * height];
            for y in 4..(height - 4) {
                let shift = 10.0 * (y as f64 / denom) + f as f64;
                let bar_center = width as f64 * 0.42 + shift;
                for x in 0..width {
                    y_plane[y * width + x] = if (x as f64 - bar_center).abs() <= 6.0 {
                        883u16
                    } else {
                        101u16
                    };
                }
            }
            let yuv = YuvPicture::new(
                width as u32,
                height as u32,
                10,
                ChromaSubsampling::Yuv420,
                color,
                y_plane,
                vec![512u16; (cw * ch) as usize],
                vec![512u16; (cw * ch) as usize],
                None,
            )
            .expect("build bordered YuvPicture");
            let (sample, _) = enc.encode_idr_hvcc_rc(&yuv).expect("encode HEVC");
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().expect("finish bordered MP4");

        let coarse = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "shear_sample_rows": 2,
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("analyze with shear_sample_rows=2 succeeds");
        assert_eq!(coarse["shear_sample_rows"], json!(2));
        assert_eq!(coarse["effective_shear_sample_rows"], json!(2));
        let coarse_shear = coarse["measurement"]["input_shear_pixels"].as_f64().unwrap();

        let dense = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "shear_sample_rows": 48,
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("analyze with shear_sample_rows=48 succeeds");
        assert_eq!(dense["shear_sample_rows"], json!(48));
        assert_eq!(dense["effective_shear_sample_rows"], json!(48));
        let dense_shear = dense["measurement"]["input_shear_pixels"].as_f64().unwrap();

        let uncapped = operation(&json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "shear_sample_rows": 1024,
            "analysis_height": 32,
            "workers": 1,
        }))
        .expect("analyze with uncapped shear_sample_rows=1024 succeeds");
        assert_eq!(uncapped["shear_sample_rows"], json!(1024));
        assert_eq!(uncapped["effective_shear_sample_rows"], json!(height));
        let uncapped_shear = uncapped["measurement"]["input_shear_pixels"].as_f64().unwrap();

        assert!(
            coarse_shear < 1.0 && dense_shear > 6.0 && uncapped_shear > 6.0,
            "expected shear_sample_rows to change real scanline sampling: coarse={coarse_shear}, dense={dense_shear}, uncapped={uncapped_shear}"
        );
    }
}
