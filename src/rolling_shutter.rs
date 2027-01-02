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
            let (cb_out, cr_out) = if yuv.chroma() == ChromaSubsampling::Yuv400 {
                (Vec::new(), Vec::new())
            } else {
                let (sub_x, sub_y) = match yuv.chroma() {
                    ChromaSubsampling::Yuv400 => unreachable!(),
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
                (
                    warp_plane_u16(yuv.cb(), cwu, chu, &chroma_dx, &chroma_dy, max_val, border),
                    warp_plane_u16(yuv.cr(), cwu, chu, &chroma_dx, &chroma_dy, max_val, border),
                )
            };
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
        ChromaSubsampling::Yuv400 => "4:0:0",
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
