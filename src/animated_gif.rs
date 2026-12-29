//! Animated GIF export.
//!
//! The encoder is the product's own. A GIF89a file is streamed byte by byte to
//! a sibling staging file and published atomically: the logical screen
//! descriptor, one global colour table, the NETSCAPE2.0 loop extension, a
//! Graphic Control Extension and an image descriptor per frame, GIF-variant
//! LZW compression of every frame, and the trailer. No third-party engine is
//! linked and nothing is shelled out, so the same request always gives the
//! same file.
//!
//! Four palette strategies are available - median-cut adaptive, the 216 entry
//! web-safe cube, a greyscale ramp and a caller-fixed table - and four
//! dithering strategies: none, ordered Bayer, Floyd-Steinberg error diffusion
//! and Atkinson. The frame rate, the output geometry and its framing, the
//! palette, the adaptive palette sample budget, the dither, the loop count,
//! the frame pixel budget, the worker count and YOLO mode are all
//! runtime-configurable, and the operations panel, the command line, the
//! served tool and the settings registry all derive from this one operation.
//!
//! Frames are streamed in memory-budget-sized batches against the active R16
//! residency ledger rather than holding every source picture, every output
//! picture, and the complete output file in memory at once. Per-frame delays
//! use telescoping cumulative centisecond rounding so high and fractional
//! frame rates up to the GIF89a 100 fps (1 centisecond) limit play back with
//! zero cumulative drift.
//!
//! A GIF carries no metadata of its own beyond the geometry and the timing
//! needed to play it back, so nothing has to be stripped: no encoder string,
//! no geodata and no watermark is ever written.

use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::footage::{
    probe_precision_header, PrecisionFrame, PrecisionHeader, PrecisionVideoReader,
};
use crate::media_pipeline::compute::{parallel_map_scheduled, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{AccountedVec, BudgetLease, UNBOUNDED_CEILING};

pub type R<T> = Result<T, String>;

/// The actions the operation runs.
pub const ACTIONS: &[&str] = &["export", "probe"];

/// The palette strategies the encoder can build.
pub const PALETTES: &[&str] = &["adaptive", "web", "grayscale", "fixed"];

/// The dithering strategies the encoder can apply.
pub const DITHERS: &[&str] = &["none", "bayer", "floyd_steinberg", "atkinson"];

/// The ways a source picture is mapped onto the output box.
pub const FITS: &[&str] = &["stretch", "fit", "fill"];

/// The Bayer matrices an ordered dither may use, named by their edge length.
pub const DITHER_MATRICES: &[u32] = &[2, 4, 8, 16];

/// The largest dimension a GIF89a logical screen or image descriptor carries,
/// in pixels (unsigned 16-bit integer).
pub const GIF_MAX_DIMENSION: u32 = u16::MAX as u32;

/// The largest colour table a GIF89a file carries, in entries.
const MAX_TABLE_ENTRIES: usize = 256;

/// The smallest colour table a GIF89a file carries, in entries.
const MIN_TABLE_ENTRIES: usize = 2;

/// The largest frame delay a GIF89a file can express, in centiseconds.
const MAX_DELAY_CS: u16 = u16::MAX;

/// The fastest frame rate GIF89a can express with a positive centisecond delay
/// (1 centisecond = 10 ms = 100 frames per second).
pub const GIF_MAX_FRAME_RATE: f64 = 100.0;

/// The slowest frame rate GIF89a can express within its 16-bit centisecond
/// delay field (65,535 centiseconds per frame).
pub const GIF_MIN_FRAME_RATE: f64 = 100.0 / (MAX_DELAY_CS as f64);

/// Size of the open-addressing LZW hash table in entries (power of two, < 50%
/// load factor for 4,096 maximum 12-bit LZW codes).
const LZW_HASH_SIZE: usize = 8192;
const LZW_HASH_MASK: usize = LZW_HASH_SIZE - 1;

/// Working memory of one LZW encoder hash table, in bytes (32 KiB).
const LZW_TABLE_BYTES: u64 = (LZW_HASH_SIZE * std::mem::size_of::<u32>()) as u64;

/// Buffered streaming writer capacity for direct-to-disk staging, in bytes.
const STAGING_BUF_BYTES: usize = 64 * 1024;

/// Fixed non-pixel per-frame working overhead (LZW table + staging buffer).
const FIXED_FRAME_OVERHEAD_BYTES: u64 = LZW_TABLE_BYTES + STAGING_BUF_BYTES as u64;

/// Estimated host working bytes per output pixel for one concurrent frame slot
/// (3B resampled RGB24 + 1B quantized indices + ~3B worst-case LZW output + 1B
/// container/scratch overhead).
const PER_PIXEL_WORKING_BYTES: u64 = 8;

/// Estimated host working bytes per adaptive palette sample (3B RGB sample +
/// median-cut partitioning/sort overhead).
const PALETTE_SAMPLE_WORKING_BYTES: u64 = 8;

/// The fields the operations panel draws and every surface may carry.
const FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "start_ms",
    "end_ms",
    "frame_rate",
    "width",
    "height",
    "fit",
    "palette",
    "palette_colors",
    "palette_hex",
    "palette_samples",
    "dither",
    "dither_matrix",
    "dither_amount",
    "loop_count",
    "pixel_budget",
    "workers",
    "yolo",
];

/// The fields a saved default may not carry, because each job supplies them.
const REQUEST_ONLY_DEFAULT_FIELDS: &[&str] = &["action", "source", "output"];

/// How a source picture is mapped onto the output box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The output box is filled exactly, ignoring the source proportions.
    Stretch,
    /// The source is scaled inside the box and centred on a black ground.
    Fit,
    /// The source is scaled over the box and cropped at its edges.
    Fill,
}

impl Fit {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "stretch" => Ok(Self::Stretch),
            "fit" => Ok(Self::Fit),
            "fill" => Ok(Self::Fill),
            other => Err(format!(
                "The framing {other:?} is not one of {}",
                FITS.join(", ")
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Stretch => "stretch",
            Self::Fit => "fit",
            Self::Fill => "fill",
        }
    }
}

/// The palette strategy the encoder builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteChoice {
    /// Median cut over the pictures the export actually carries.
    Adaptive,
    /// The 216 entry web-safe cube.
    Web,
    /// A greyscale ramp.
    Grayscale,
    /// The table the request fixes itself.
    Fixed,
}

impl PaletteChoice {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "adaptive" => Ok(Self::Adaptive),
            "web" => Ok(Self::Web),
            "grayscale" => Ok(Self::Grayscale),
            "fixed" => Ok(Self::Fixed),
            other => Err(format!(
                "The palette {other:?} is not one of {}",
                PALETTES.join(", ")
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Adaptive => "adaptive",
            Self::Web => "web",
            Self::Grayscale => "grayscale",
            Self::Fixed => "fixed",
        }
    }
}

/// The dithering strategy the encoder applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dither {
    /// Every pixel takes its nearest palette colour.
    None,
    /// Ordered dithering on a Bayer matrix.
    Bayer,
    /// Floyd-Steinberg error diffusion.
    FloydSteinberg,
    /// Atkinson error diffusion, which carries three quarters of the error.
    Atkinson,
}

impl Dither {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "none" => Ok(Self::None),
            "bayer" => Ok(Self::Bayer),
            "floyd_steinberg" | "floydsteinsberg" | "fs" => Ok(Self::FloydSteinberg),
            "atkinson" => Ok(Self::Atkinson),
            other => Err(format!(
                "The dithering {other:?} is not one of {}",
                DITHERS.join(", ")
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bayer => "bayer",
            Self::FloydSteinberg => "floyd_steinberg",
            Self::Atkinson => "atkinson",
        }
    }
}

/// Everything one export is configured by.
pub struct Settings {
    pub source: Option<PathBuf>,
    pub output: PathBuf,
    pub start_ms: u64,
    pub end_ms: u64,
    pub frame_rate: f64,
    pub width: u32,
    pub height: u32,
    pub fit: Fit,
    pub palette: PaletteChoice,
    pub palette_colors: usize,
    pub palette_hex: String,
    pub palette_samples: usize,
    pub dither: Dither,
    pub dither_matrix: u32,
    pub dither_amount: f64,
    pub loop_count: u16,
    pub pixel_budget: u64,
    pub workers: usize,
    pub yolo: bool,
}

impl Settings {
    /// Reads the settings a request carries, applying the shipped defaults to
    /// every field the request leaves out.
    pub fn read(input: &Value) -> R<Settings> {
        let source = path_of(input, "source")?;
        let output = required_write_path(input, "output")?;
        let start_ms = unsigned_of(input, "start_ms", u64::MAX)?;
        let end_ms = unsigned_of(input, "end_ms", u64::MAX)?;
        let frame_rate = match number_of(input, "frame_rate")? {
            Some(rate) if !rate.is_finite() || rate <= 0.0 => {
                return Err(format!(
                    "The frame rate of {rate} is not a positive number of frames per second"
                ));
            }
            Some(rate) if rate > GIF_MAX_FRAME_RATE => {
                return Err(format!(
                    "The frame rate of {rate} frames per second exceeds the GIF89a 1-centisecond delay limit of {GIF_MAX_FRAME_RATE} frames per second"
                ));
            }
            Some(rate) if rate < GIF_MIN_FRAME_RATE => {
                return Err(format!(
                    "The frame rate of {rate} frames per second requires a frame delay above the GIF89a limit of {MAX_DELAY_CS} centiseconds"
                ));
            }
            Some(rate) => rate,
            None => 12.5,
        };
        let raw_width = unsigned_of(input, "width", u64::MAX)?;
        if raw_width > u64::from(GIF_MAX_DIMENSION) {
            return Err(format!(
                "The width of {raw_width} pixels exceeds the GIF89a 16-bit dimension limit of {GIF_MAX_DIMENSION} pixels"
            ));
        }
        let raw_height = unsigned_of(input, "height", u64::MAX)?;
        if raw_height > u64::from(GIF_MAX_DIMENSION) {
            return Err(format!(
                "The height of {raw_height} pixels exceeds the GIF89a 16-bit dimension limit of {GIF_MAX_DIMENSION} pixels"
            ));
        }
        let width = raw_width as u32;
        let height = raw_height as u32;
        let fit = match text_of(input, "fit")?.as_deref() {
            None | Some("stretch") => Fit::Stretch,
            Some(other) => Fit::parse(other)?,
        };
        let palette = match text_of(input, "palette")?.as_deref() {
            None | Some("adaptive") => PaletteChoice::Adaptive,
            Some(other) => PaletteChoice::parse(other)?,
        };
        let palette_colors =
            match unsigned_of(input, "palette_colors", MAX_TABLE_ENTRIES as u64)? {
                0 => MAX_TABLE_ENTRIES,
                count if (MIN_TABLE_ENTRIES..=MAX_TABLE_ENTRIES).contains(&(count as usize)) => {
                    count as usize
                }
                count => {
                    return Err(format!(
                        "The palette size of {count} is outside the range {MIN_TABLE_ENTRIES} to {MAX_TABLE_ENTRIES}"
                    ))
                }
            };
        let palette_hex = text_of(input, "palette_hex")?.unwrap_or_default();
        let palette_samples = unsigned_of(input, "palette_samples", usize::MAX as u64)? as usize;
        let dither = match text_of(input, "dither")?.as_deref() {
            None | Some("floyd_steinberg") => Dither::FloydSteinberg,
            Some(other) => Dither::parse(other)?,
        };
        let dither_matrix = match unsigned_of(input, "dither_matrix", u32::MAX as u64)? {
            0 => 8u32,
            size if size <= u32::MAX as u64 && DITHER_MATRICES.contains(&(size as u32)) => {
                size as u32
            }
            size => {
                return Err(format!(
                    "The dither matrix of {size} is not one of {}",
                    DITHER_MATRICES
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            }
        };
        let dither_amount = match number_of(input, "dither_amount")? {
            Some(amount) if amount.is_finite() && (0.0..=100.0).contains(&amount) => amount,
            Some(amount) => {
                return Err(format!(
                    "The dithering strength of {amount} is outside the range 0 to 100 percent"
                ))
            }
            None => 100.0,
        };
        let loop_count = match unsigned_of(input, "loop_count", u64::MAX)? {
            count if count <= MAX_DELAY_CS as u64 => count as u16,
            count => {
                return Err(format!(
                    "The loop count of {count} is outside the range 0 to {MAX_DELAY_CS}"
                ))
            }
        };
        let pixel_budget = unsigned_of(input, "pixel_budget", u64::MAX)?;
        let workers = unsigned_of(input, "workers", usize::MAX as u64)? as usize;
        let yolo = bool_of(input, "yolo")?.unwrap_or(false);
        Ok(Settings {
            source,
            output,
            start_ms,
            end_ms,
            frame_rate,
            width,
            height,
            fit,
            palette,
            palette_colors,
            palette_hex,
            palette_samples,
            dither,
            dither_matrix,
            dither_amount,
            loop_count,
            pixel_budget,
            workers,
            yolo,
        })
    }

    /// The number of entries the colour table carries, rounded up to the size
    /// a GIF colour table can express.
    pub fn table_entries(&self) -> usize {
        self.palette_colors
            .next_power_of_two()
            .clamp(MIN_TABLE_ENTRIES, MAX_TABLE_ENTRIES)
    }

    /// The nominal frame delay one picture is held for, in centiseconds.
    /// Individual frames use [`frame_delay_cs`] so non-integer centisecond
    /// periods (e.g. 24, 30, 60, or 8 fps) hold exact playback timing without
    /// cumulative drift.
    pub fn delay_cs(&self) -> u16 {
        frame_delay_cs(0, self.frame_rate)
    }
}

/// Exact delay in centiseconds for output frame `index` (0-based) at
/// `frame_rate`. Telescoping cumulative rounding keeps total playback duration
/// within half a centisecond (±5 ms) of `frames / frame_rate` with zero
/// cumulative drift across any frame count.
fn frame_delay_cs(index: usize, frame_rate: f64) -> u16 {
    let start = ((index as f64) * 100.0 / frame_rate).round() as u64;
    let end = (((index + 1) as f64) * 100.0 / frame_rate).round() as u64;
    end.saturating_sub(start).clamp(1, MAX_DELAY_CS as u64) as u16
}

/// Exact sum of per-frame delays in centiseconds for `frames` frames at
/// `frame_rate`.
fn total_delay_cs(frames: usize, frame_rate: f64) -> u64 {
    if frames == 0 {
        return 0;
    }
    ((frames as f64) * 100.0 / frame_rate).round() as u64
}

/// Effective playback frame rate achieved by `frames` frames spanning
/// `total_cs` encoded centiseconds.
fn effective_frame_rate(frames: usize, total_cs: u64) -> f64 {
    if frames == 0 || total_cs == 0 {
        return 0.0;
    }
    (frames as f64) * 100.0 / (total_cs as f64)
}

// ---------------------------------------------------------------------------
// R16 resource policy, topology, and runtime-configurable ceilings
// ---------------------------------------------------------------------------

/// Resolves the compute topology and effective YOLO state for this operation.
/// Per-operation `settings.yolo` elevates both worker scheduling and memory
/// policy to YOLO for this call without mutating process-wide settings.
fn build_topology(settings: &Settings, work_items: usize) -> (ComputeTopology, bool) {
    let mut topology =
        crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let effective_yolo = settings.yolo
        || topology.memory.policy == MemoryPolicy::Yolo
        || crate::memory_budget::shared_mode().is_yolo();
    if effective_yolo {
        topology.memory.policy = MemoryPolicy::Yolo;
        topology.memory.resident_ceiling_bytes = u64::MAX;
    }
    topology.default_workers = topology.resolve_workers(settings.workers, work_items);
    (topology, effective_yolo)
}

/// Active system memory ceiling in bytes for this operation (`UNBOUNDED_CEILING`
/// when YOLO mode is active or host memory is unmeasured/unbounded).
fn active_memory_ceiling_bytes(effective_yolo: bool) -> u64 {
    if effective_yolo || crate::memory_budget::shared_mode().is_yolo() {
        return UNBOUNDED_CEILING;
    }
    let policy = crate::memory_budget::shared_system_policy();
    policy.system_ceiling()
}

/// Remaining system memory bytes available for a new pinned lease under the
/// active R16 residency ledger (`UNBOUNDED_CEILING` in YOLO mode).
fn available_budget_bytes(effective_yolo: bool) -> u64 {
    if effective_yolo || crate::memory_budget::shared_mode().is_yolo() {
        return UNBOUNDED_CEILING;
    }
    let fresh = crate::memory_budget::measure_system();
    let mut ledger = crate::memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    ledger.available_system_for_pinned(0)
}

/// Resolves the effective maximum pixels per frame from measured host memory
/// and user settings. Returns `None` when software caps are lifted (YOLO mode
/// or unmeasured unbounded host with `pixel_budget == 0`).
fn effective_pixel_budget(settings: &Settings, effective_yolo: bool) -> Option<u64> {
    if effective_yolo {
        return None;
    }
    let ceiling = active_memory_ceiling_bytes(false);
    let measured_limit = if ceiling == UNBOUNDED_CEILING {
        None
    } else {
        Some(ceiling.saturating_sub(FIXED_FRAME_OVERHEAD_BYTES) / PER_PIXEL_WORKING_BYTES)
    };
    if settings.pixel_budget > 0 {
        Some(match measured_limit {
            Some(limit) => settings.pixel_budget.min(limit),
            None => settings.pixel_budget,
        })
    } else {
        measured_limit
    }
}

/// Resolves the sample count for adaptive median-cut palette construction from
/// measured host memory and user settings, with YOLO lifting software caps.
fn resolve_palette_sample_budget(
    settings: &Settings,
    total_unique_pixels: usize,
    effective_yolo: bool,
) -> usize {
    if total_unique_pixels == 0 {
        return 0;
    }
    if settings.palette_samples > 0 {
        return settings.palette_samples.min(total_unique_pixels);
    }
    if effective_yolo {
        return total_unique_pixels;
    }
    let ceiling = active_memory_ceiling_bytes(false);
    if ceiling == UNBOUNDED_CEILING {
        return total_unique_pixels;
    }
    // Scale proportionally with the active measured or configured memory ceiling
    // (1/4096 of the active ceiling -> 4 MiB / 524,288 samples on a 16 GiB
    // Standard ceiling, scaling linearly with host RAM and configured ceilings).
    let sample_bytes = (ceiling / 4096).max(PALETTE_SAMPLE_WORKING_BYTES);
    let derived = (sample_bytes / PALETTE_SAMPLE_WORKING_BYTES) as usize;
    derived.max(1).min(total_unique_pixels)
}

/// Estimates peak host memory for opening a `PrecisionVideoReader`.
fn estimate_video_reader_peak(
    header: &PrecisionHeader,
    source_len: u64,
    cache_frames: usize,
) -> R<u64> {
    let pixels = (header.width as u128)
        .checked_mul(header.height as u128)
        .ok_or("Video dimensions overflow")?;
    let count = header.frame_count as u128;
    let frame_bytes = pixels
        .saturating_mul(8)
        .saturating_add(std::mem::size_of::<PrecisionFrame>() as u128);
    let decoder = frame_bytes.saturating_mul(3);
    let total = if header.supports_streaming {
        decoder
            .saturating_add(count.saturating_mul(160))
            .saturating_add(frame_bytes.saturating_mul(cache_frames.max(2) as u128))
    } else {
        let audio = u128::from(header.estimated_audio_bytes);
        decoder
            .saturating_add(frame_bytes)
            .saturating_add(u128::from(source_len).saturating_mul(2))
            .saturating_add(audio.saturating_mul(2))
            .saturating_add(
                count.saturating_mul(
                    frame_bytes
                        .saturating_add(pixels.saturating_mul(3))
                        .saturating_add(24),
                ),
            )
    };
    u64::try_from(total).map_err(|_| "Video working size overflow".into())
}

/// Validates the action a request names and the fields it carries.
pub fn validate_request(input: &Value) -> R<String> {
    let map = match input.as_object() {
        Some(map) => map,
        None => return Err("A request must be an object".into()),
    };
    let action = match map.get("action") {
        None => return Err("The request carries no action".into()),
        Some(Value::String(text)) => text.trim().to_string(),
        Some(Value::Null) => String::new(),
        Some(other) => {
            return Err(format!(
                "The action {other} is not text naming the work to do"
            ))
        }
    };
    if action.is_empty() {
        return Ok("export".to_string());
    }
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "The action {action:?} is not one of {}",
            ACTIONS.join(", ")
        ));
    }
    refuse_unknown_keys(map, FIELDS, "The request", "the action")?;
    Settings::read(input)?;
    Ok(action)
}

/// Validates the saved defaults of the operation before they are written or
/// loaded. The paths and the action belong to each job, so a saved default
/// may not carry them.
pub fn validate_defaults(input: &Value) -> R<()> {
    let map = match input.as_object() {
        Some(map) => map,
        None => return Err("The saved defaults must be an object".into()),
    };
    for field in REQUEST_ONLY_DEFAULT_FIELDS {
        if map.contains_key(*field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    refuse_unknown_keys(map, FIELDS, "The saved defaults", "the operation")?;
    let probe = json!({"action": "export", "output": "out.gif"});
    for (field, value) in map {
        let mut request = probe.clone();
        request
            .as_object_mut()
            .unwrap()
            .insert(field.clone(), value.clone());
        Settings::read(&request)?;
    }
    Ok(())
}

/// Runs the animated GIF operation.
pub fn operation(input: &Value) -> R<Value> {
    let action = validate_request(input)?;
    let settings = Settings::read(input)?;
    match action.as_str() {
        "probe" => probe(&settings),
        _ => export(&settings),
    }
}

/// Reports what the source carries and what the export would write, without
/// touching the output path.
fn probe(settings: &Settings) -> R<Value> {
    let (_base_topology, effective_yolo) = build_topology(settings, 1);
    let mut source = StreamingSource::open(settings, effective_yolo, 2)?;
    let (width, height, pixel_budget_applied) =
        output_geometry(source.width, source.height, settings, effective_yolo)?;
    let selected = select_frames(&source.timestamps_ms, settings, effective_yolo)?;
    let frames = selected.len();
    let (topology, _) = build_topology(settings, frames);
    let resolved_workers = topology.resolve_workers(settings.workers, frames);
    let entries = settings.table_entries();
    let palette = build_palette(
        &mut source,
        selected.as_slice(),
        settings,
        entries,
        effective_yolo,
    )?;
    let delay = settings.delay_cs();
    let total_cs = total_delay_cs(frames, settings.frame_rate);
    let duration_ms = total_cs.saturating_mul(10);
    let achieved_rate = effective_frame_rate(frames, total_cs);
    Ok(json!({
        "action": "probe",
        "source": settings.source.as_ref().map(|path| path.to_string_lossy()).unwrap_or_default(),
        "output": settings.output.to_string_lossy(),
        "source_kind": source.kind,
        "source_width": source.width,
        "source_height": source.height,
        "source_frames": source.frame_count,
        "source_frame_rate": format!("{}/{}", source.rate.0, source.rate.1),
        "start_ms": settings.start_ms,
        "end_ms": settings.end_ms,
        "frames": frames,
        "frame_rate": settings.frame_rate,
        "effective_frame_rate": achieved_rate,
        "delay_centiseconds": delay,
        "total_delay_centiseconds": total_cs,
        "duration_ms": duration_ms,
        "width": width,
        "height": height,
        "fit": settings.fit.label(),
        "palette": settings.palette.label(),
        "palette_colors": entries,
        "palette_samples": palette.samples_used,
        "palette_first": format!(
            "#{:02X}{:02X}{:02X}",
            palette.colors[0][0], palette.colors[0][1], palette.colors[0][2]
        ),
        "dither": settings.dither.label(),
        "dither_matrix": settings.dither_matrix,
        "dither_amount": settings.dither_amount,
        "loop_count": settings.loop_count,
        "pixel_budget": pixel_budget_applied,
        "workers": resolved_workers,
        "yolo": effective_yolo,
        "estimated_bytes": estimate_bytes(usize::from(width), usize::from(height), frames, delay),
    }))
}

/// Encodes the source to an animated GIF in memory-budgeted streaming batches
/// written directly to a sibling staging file, then publishes it atomically.
fn export(settings: &Settings) -> R<Value> {
    let source_path = settings
        .source
        .as_ref()
        .ok_or_else(|| "The export needs a source".to_string())?;
    if settings.source.as_deref() == Some(settings.output.as_path()) {
        return Err("The source and the output are the same file".into());
    }
    refuse_existing_destination(&settings.output, "output")?;

    let (base_topology, effective_yolo) = build_topology(settings, 1);
    let initial_cache = base_topology.cpu_cores.min(4).max(2);
    let mut source = StreamingSource::open(settings, effective_yolo, initial_cache)?;
    let (width, height, pixel_budget_applied) =
        output_geometry(source.width, source.height, settings, effective_yolo)?;
    let selected = select_frames(&source.timestamps_ms, settings, effective_yolo)?;
    let frames = selected.len();
    let (topology, _) = build_topology(settings, frames);
    let desired_workers = topology.resolve_workers(settings.workers, frames).max(1);

    let entries = settings.table_entries();
    let palette = build_palette(
        &mut source,
        selected.as_slice(),
        settings,
        entries,
        effective_yolo,
    )?;

    // Account for the streaming staging I/O buffer before sizing encode slots.
    let _staging_io_lease = BudgetLease::reserve(
        "animated_gif:staging_io",
        STAGING_BUF_BYTES as u64,
        effective_yolo,
    )?;

    // Size the streaming frame batch against remaining R16 headroom so peak
    // resident memory stays bounded in Standard/Performance modes while YOLO
    // lifts software caps.
    let slot_bytes = frame_slot_bytes(&source, width, height)?;
    let (batch_size, _batch_lease) =
        reserve_streaming_batch(desired_workers, frames, slot_bytes, effective_yolo)?;
    source.set_cache_capacity(batch_size.max(2));

    let mut staging = StagingFile::create_beside(&settings.output)?;
    let staging_path = staging.path().to_path_buf();
    let mut bytes_written = 0u64;
    let mut max_threads = 1usize;
    let mut last_receipt: Option<crate::media_pipeline::types::ExecReceipt> = None;

    {
        let mut writer = BufWriter::with_capacity(STAGING_BUF_BYTES, staging.file_mut()?);
        bytes_written = bytes_written
            .checked_add(write_header(&mut writer, width, height, entries)?)
            .ok_or("GIF output size overflow")?;
        bytes_written = bytes_written
            .checked_add(write_palette(&mut writer, &palette)?)
            .ok_or("GIF output size overflow")?;
        bytes_written = bytes_written
            .checked_add(write_netscape(&mut writer, settings.loop_count)?)
            .ok_or("GIF output size overflow")?;

        let selected_slice = selected.as_slice();
        let mut chunk_start = 0usize;
        while chunk_start < frames {
            let chunk_end = (chunk_start + batch_size).min(frames);
            let chunk = &selected_slice[chunk_start..chunk_end];

            // Deduplicate unique source frames needed by this streaming batch
            // so upsampled rates never decode the same source picture twice.
            let mut local_map: HashMap<usize, usize> = HashMap::with_capacity(chunk.len());
            let mut chunk_frames: Vec<Vec<u8>> = Vec::new();
            let mut batch_items: Vec<(usize, u16)> = Vec::with_capacity(chunk.len());
            for (offset, &source_idx) in chunk.iter().enumerate() {
                let local_slot = if let Some(&slot) = local_map.get(&source_idx) {
                    slot
                } else {
                    let rgb = source.load_frame_rgb24(source_idx, effective_yolo)?;
                    let slot = chunk_frames.len();
                    chunk_frames.push(rgb);
                    local_map.insert(source_idx, slot);
                    slot
                };
                let delay_cs = frame_delay_cs(chunk_start + offset, settings.frame_rate);
                batch_items.push((local_slot, delay_cs));
            }

            let batch_requested = if settings.workers > 0 {
                settings.workers.min(batch_items.len())
            } else {
                0
            };
            let source_width = source.width;
            let source_height = source.height;
            let (encoded_blocks, receipt) = parallel_map_scheduled(
                &topology,
                "animated-gif-encode",
                batch_requested,
                &batch_items,
                |&(local_slot, delay_cs)| -> R<Vec<u8>> {
                    let prepared = prepare_one_frame(
                        &chunk_frames[local_slot],
                        source_width,
                        source_height,
                        settings.fit,
                        usize::from(width),
                        usize::from(height),
                    )?;
                    let indices = quantise(
                        &prepared,
                        usize::from(width),
                        usize::from(height),
                        &palette,
                        settings,
                    )?;
                    drop(prepared);
                    encode_frame(&indices, width, height, delay_cs, &palette)
                },
            );
            max_threads = max_threads.max(receipt.threads);
            last_receipt = Some(receipt);

            for block_result in encoded_blocks {
                let block = block_result?;
                writer
                    .write_all(&block)
                    .map_err(|error| format!("Cannot write {}: {error}", staging_path.display()))?;
                bytes_written = bytes_written
                    .checked_add(block.len() as u64)
                    .ok_or("GIF output size overflow")?;
            }
            chunk_start = chunk_end;
        }

        writer
            .write_all(&[GIF_TRAILER])
            .map_err(|error| format!("Cannot write {}: {error}", staging_path.display()))?;
        bytes_written = bytes_written
            .checked_add(1)
            .ok_or("GIF output size overflow")?;
        writer
            .flush()
            .map_err(|error| format!("Cannot flush {}: {error}", staging_path.display()))?;
    }

    staging.sync_and_publish(&settings.output)?;
    let meta = std::fs::metadata(&settings.output).map_err(|error| {
        format!(
            "The output at {} could not be read back: {error}",
            settings.output.display()
        )
    })?;
    if meta.len() == 0 || meta.len() != bytes_written {
        return Err(format!(
            "The output at {} has {} bytes instead of the {} written",
            settings.output.display(),
            meta.len(),
            bytes_written
        ));
    }

    let delay = settings.delay_cs();
    let total_cs = total_delay_cs(frames, settings.frame_rate);
    let duration_ms = total_cs.saturating_mul(10);
    let achieved_rate = effective_frame_rate(frames, total_cs);
    let receipt = last_receipt.unwrap_or(crate::media_pipeline::types::ExecReceipt {
        operation: "animated-gif-encode".to_string(),
        device_id: "cpu:0".to_string(),
        engine: "cpu-single".to_string(),
        threads: max_threads,
        bytes_processed: bytes_written,
        host_device_transfers: 0,
        fallback_used: !topology.accelerators_enabled,
        fallback_reason: if topology.accelerators_enabled {
            None
        } else {
            Some("accelerators disabled by policy".to_string())
        },
        elapsed_us: 0,
    });
    let engine = if max_threads > 1 {
        "cpu-multicore"
    } else {
        "cpu-single"
    };
    Ok(json!({
        "action": "export",
        "source": source_path.to_string_lossy(),
        "output": settings.output.to_string_lossy(),
        "source_kind": source.kind,
        "source_width": source.width,
        "source_height": source.height,
        "source_frames": source.frame_count,
        "bytes": bytes_written,
        "width": width,
        "height": height,
        "frames": frames,
        "frame_rate": settings.frame_rate,
        "effective_frame_rate": achieved_rate,
        "delay_centiseconds": delay,
        "total_delay_centiseconds": total_cs,
        "duration_ms": duration_ms,
        "fit": settings.fit.label(),
        "palette": settings.palette.label(),
        "palette_colors": entries,
        "palette_samples": palette.samples_used,
        "dither": settings.dither.label(),
        "dither_matrix": settings.dither_matrix,
        "dither_amount": settings.dither_amount,
        "loop_count": settings.loop_count,
        "pixel_budget": pixel_budget_applied,
        "yolo": effective_yolo,
        "workers": max_threads,
        "accelerators_enabled": topology.accelerators_enabled,
        "execution_device": receipt.device_id,
        "execution_engine": engine,
        "fallback_used": receipt.fallback_used,
        "fallback_reason": receipt.fallback_reason,
    }))
}

/// Working memory required for one concurrent streaming encode slot.
fn frame_slot_bytes(source: &StreamingSource, width: u16, height: u16) -> R<u64> {
    let src_pixels = (source.width as u128)
        .checked_mul(source.height as u128)
        .ok_or("Source frame dimensions overflow")?;
    let out_pixels = (u128::from(width))
        .checked_mul(u128::from(height))
        .ok_or("Output frame dimensions overflow")?;
    let src_decode = match &source.backend {
        SourceBackend::Video { .. } => src_pixels.saturating_mul(11),
        SourceBackend::Sequence { max_file_bytes, .. } => {
            u128::from(*max_file_bytes).saturating_add(src_pixels.saturating_mul(9))
        }
        SourceBackend::Still { .. } => src_pixels.saturating_mul(3),
    };
    let out_rgb = out_pixels.saturating_mul(3);
    let indices = out_pixels;
    let dither_rows = u128::from(width).saturating_mul(36);
    let encoded_est = out_pixels.saturating_mul(3).div_ceil(2).saturating_add(288);
    let total = src_decode
        .saturating_add(out_rgb)
        .saturating_add(indices)
        .saturating_add(dither_rows)
        .saturating_add(u128::from(LZW_TABLE_BYTES))
        .saturating_add(encoded_est);
    u64::try_from(total).map_err(|_| "Frame working size overflow".into())
}

/// Reserves memory for a streaming batch of up to `desired_workers` frames.
/// In Standard/Performance modes, scales the batch down to fit live headroom
/// and refuses truthfully if even one frame cannot fit; in YOLO mode, software
/// memory caps are lifted.
fn reserve_streaming_batch(
    desired_workers: usize,
    total_frames: usize,
    slot_bytes: u64,
    effective_yolo: bool,
) -> R<(usize, BudgetLease)> {
    let max_batch = desired_workers.min(total_frames).max(1);
    if effective_yolo {
        return Ok((max_batch, BudgetLease::empty()));
    }
    let avail = available_budget_bytes(false);
    let mut slots = if avail == UNBOUNDED_CEILING {
        max_batch
    } else {
        ((avail / slot_bytes.max(1)) as usize).clamp(1, max_batch)
    };
    loop {
        let needed = slot_bytes
            .checked_mul(slots as u64)
            .ok_or("Streaming batch memory size overflow")?;
        match BudgetLease::reserve("animated_gif:frame_batch", needed, false) {
            Ok(lease) => return Ok((slots, lease)),
            Err(err) if slots > 1 => {
                slots = (slots / 2).max(1);
                let _ = err;
            }
            Err(err) => return Err(err),
        }
    }
}

/// A rough size estimate for a planned export, in bytes.
fn estimate_bytes(width: usize, height: usize, frames: usize, delay: u16) -> u64 {
    let header = 13 + 768;
    let per_frame = 19 + (width * height) as u64 / 2 + 20;
    header + per_frame * frames as u64 + delay as u64
}

// ---------------------------------------------------------------------------
// Streaming source loading
// ---------------------------------------------------------------------------

enum SourceBackend {
    Still {
        rgb: Vec<u8>,
        _lease: BudgetLease,
    },
    Sequence {
        paths: Vec<PathBuf>,
        max_file_bytes: u64,
    },
    Video {
        reader: PrecisionVideoReader,
        _reader_lease: BudgetLease,
    },
}

/// A streaming picture source that decodes frames on demand instead of holding
/// every source frame in RAM simultaneously.
struct StreamingSource {
    kind: &'static str,
    width: usize,
    height: usize,
    frame_count: usize,
    /// The instant each source frame occupies, in milliseconds from the first.
    timestamps_ms: Vec<u64>,
    /// The rate the source runs at, as a numerator and a denominator.
    rate: (u32, u32),
    backend: SourceBackend,
}

/// The extensions a still picture may carry.
const PICTURE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "bmp", "ppm", "pnm", "pbm", "pgm"];

/// Whether a path names a still picture the encoder can read.
fn is_picture_path(path: &Path) -> bool {
    path.extension()
        .and_then(|text| text.to_str())
        .is_some_and(|text| PICTURE_EXTENSIONS.contains(&text.to_ascii_lowercase().as_str()))
}

impl StreamingSource {
    /// Opens the source without decoding all frames into memory.
    fn open(settings: &Settings, effective_yolo: bool, cache_frames: usize) -> R<Self> {
        let path = settings
            .source
            .as_ref()
            .ok_or_else(|| "The operation needs a source".to_string())?;
        let meta = std::fs::metadata(path).map_err(|error| {
            format!(
                "The source at {} could not be read: {error}",
                path.display()
            )
        })?;
        if meta.is_dir() {
            return Self::open_sequence(path, settings, effective_yolo);
        }
        if is_picture_path(path) {
            return Self::open_still(path, meta.len(), effective_yolo);
        }
        Self::open_video(path, meta.len(), effective_yolo, cache_frames)
    }

    fn open_still(path: &Path, file_len: u64, effective_yolo: bool) -> R<Self> {
        let (width, height, rgb, rgb_lease) = decode_still_rgb24(path, file_len, effective_yolo)?;
        Ok(Self {
            kind: "still",
            width,
            height,
            frame_count: 1,
            timestamps_ms: vec![0],
            rate: (1, 1),
            backend: SourceBackend::Still {
                rgb,
                _lease: rgb_lease,
            },
        })
    }

    fn open_sequence(directory: &Path, settings: &Settings, effective_yolo: bool) -> R<Self> {
        let mut names = Vec::new();
        for entry in std::fs::read_dir(directory).map_err(|error| {
            format!(
                "The source directory at {} could not be listed: {error}",
                directory.display()
            )
        })? {
            let entry = entry.map_err(|error| error.to_string())?;
            let path = entry.path();
            if !is_picture_path(&path) || !path.is_file() {
                continue;
            }
            names.push(path);
        }
        if names.is_empty() {
            return Err(format!(
                "The source directory at {} carries no pictures",
                directory.display()
            ));
        }
        names.sort();
        let max_file_bytes = names
            .iter()
            .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
            .max()
            .unwrap_or(0);
        // Decode only the first picture to establish sequence geometry, then
        // drop its pixels immediately so sequence loading stays O(1) in RAM.
        let first_len = std::fs::metadata(&names[0]).map(|m| m.len()).unwrap_or(0);
        let (width, height, first_rgb, first_lease) =
            decode_still_rgb24(&names[0], first_len, effective_yolo)?;
        drop(first_rgb);
        drop(first_lease);

        let frame_count = names.len();
        let rate = frame_rate_pair(settings.frame_rate);
        let timestamps_ms = (0..frame_count)
            .map(|index| (index as f64 * 1000.0 / settings.frame_rate).round() as u64)
            .collect();
        Ok(Self {
            kind: "image sequence",
            width,
            height,
            frame_count,
            timestamps_ms,
            rate,
            backend: SourceBackend::Sequence {
                paths: names,
                max_file_bytes,
            },
        })
    }

    fn open_video(
        path: &Path,
        file_len: u64,
        effective_yolo: bool,
        cache_frames: usize,
    ) -> R<Self> {
        let probe = probe_precision_header(path).map_err(|error| {
            format!(
                "The source at {} could not be decoded: {error}",
                path.display()
            )
        })?;
        if probe.frame_count == 0 {
            return Err(format!(
                "The source at {} carries no pictures",
                path.display()
            ));
        }
        let peak = estimate_video_reader_peak(&probe, file_len, cache_frames)?;
        let mut reader_lease =
            BudgetLease::reserve("animated_gif:video_reader", peak, effective_yolo)?;
        let reader = PrecisionVideoReader::open(path, cache_frames).map_err(|error| {
            format!(
                "The source at {} could not be decoded: {error}",
                path.display()
            )
        })?;
        let header = reader.header();
        let width = header.width;
        let height = header.height;
        let frame_count = header.frame_count;
        if frame_count == 0 {
            return Err(format!(
                "The source at {} carries no pictures",
                path.display()
            ));
        }
        let actual_bytes = if header.supports_streaming {
            let group_bytes = reader.decode_group_bytes().unwrap_or(0);
            peak.saturating_add(group_bytes)
        } else {
            let frame_meta =
                (frame_count as u64).saturating_mul(std::mem::size_of::<PrecisionFrame>() as u64);
            reader
                .cache_resident_bytes()
                .saturating_add(header.estimated_audio_bytes)
                .saturating_add(frame_meta)
        };
        reader_lease.resize("animated_gif:video_reader", actual_bytes, effective_yolo)?;
        let rate = if header.fps.0 == 0 {
            (25, 1)
        } else {
            header.fps
        };
        let timestamps_ms = match &header.presentation_ns {
            Some(ns) if ns.len() == frame_count && !ns.is_empty() => {
                let base = ns[0];
                ns.iter()
                    .map(|&t| t.saturating_sub(base) / 1_000_000)
                    .collect()
            }
            _ => (0..frame_count)
                .map(|index| {
                    (index as u64)
                        .saturating_mul(rate.1 as u64)
                        .saturating_mul(1000)
                        / rate.0.max(1) as u64
                })
                .collect(),
        };
        Ok(Self {
            kind: "video",
            width,
            height,
            frame_count,
            timestamps_ms,
            rate,
            backend: SourceBackend::Video {
                reader,
                _reader_lease: reader_lease,
            },
        })
    }

    fn set_cache_capacity(&mut self, cache_frames: usize) {
        if matches!(self.backend, SourceBackend::Video { .. }) {
            let placeholder = std::mem::replace(
                &mut self.backend,
                SourceBackend::Still {
                    rgb: Vec::new(),
                    _lease: BudgetLease::empty(),
                },
            );
            if let SourceBackend::Video {
                reader,
                _reader_lease,
            } = placeholder
            {
                self.backend = SourceBackend::Video {
                    reader: reader.with_cache_capacity(cache_frames.max(2)),
                    _reader_lease,
                };
            }
        }
    }

    /// Streams and decodes a single source frame to 8-bit RGB24.
    fn load_frame_rgb24(&mut self, index: usize, effective_yolo: bool) -> R<Vec<u8>> {
        match &mut self.backend {
            SourceBackend::Still { rgb, .. } => {
                if index != 0 {
                    return Err(format!("Requested still frame {index} is out of range"));
                }
                Ok(rgb.clone())
            }
            SourceBackend::Sequence { paths, .. } => {
                let path = paths
                    .get(index)
                    .ok_or_else(|| format!("Requested sequence frame {index} is out of range"))?;
                let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                let (w, h, rgb, _lease) = decode_still_rgb24(path, file_len, effective_yolo)?;
                if w != self.width || h != self.height {
                    return Err(format!(
                        "The picture at {} is {w} by {h} while the first is {} by {}",
                        path.display(),
                        self.width,
                        self.height
                    ));
                }
                Ok(rgb)
            }
            SourceBackend::Video { reader, .. } => {
                let frame = reader
                    .load_frame(index)
                    .map_err(|error| format!("Cannot read frame {index}: {error}"))?;
                Ok(precision_frame_to_rgb24(frame))
            }
        }
    }
}

/// Decodes one still picture under an active R16 memory lease and returns its
/// dimensions, RGB24 bytes, and the live lease backing the RGB24 buffer.
fn decode_still_rgb24(
    path: &Path,
    file_len: u64,
    effective_yolo: bool,
) -> R<(usize, usize, Vec<u8>, BudgetLease)> {
    let file_lease = BudgetLease::reserve("animated_gif:picture", file_len, effective_yolo)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(file_len).unwrap_or(0))
        .map_err(|e| format!("Cannot allocate buffer for {}: {e}", path.display()))?;
    std::fs::File::open(path)
        .map_err(|error| {
            format!(
                "The source picture at {} could not be opened: {error}",
                path.display()
            )
        })?
        .read_to_end(&mut bytes)
        .map_err(|error| {
            format!(
                "The source picture at {} could not be read: {error}",
                path.display()
            )
        })?;
    let (frame, _format) = crate::color_scopes::decode_still_picture(path, &bytes, false)?;
    drop(bytes);
    drop(file_lease);
    let width = frame.width;
    let height = frame.height;
    let rgb_len = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or("Picture RGB buffer size overflow")?;
    let rgb_lease =
        BudgetLease::reserve("animated_gif:picture_rgb", rgb_len as u64, effective_yolo)?;
    let rgb = rgb24_of(&frame)?;
    drop(frame);
    Ok((width, height, rgb, rgb_lease))
}

fn precision_frame_to_rgb24(frame: PrecisionFrame) -> Vec<u8> {
    match frame {
        PrecisionFrame::Yuv(yuv) => yuv.to_rgb24(),
        PrecisionFrame::Rgb16(pic) => pic.to_rgb24(),
    }
}

/// The rate a whole number of frames per second becomes as a numerator and a
/// denominator pair.
fn frame_rate_pair(rate: f64) -> (u32, u32) {
    let scaled = (rate * 1000.0).round() as u64;
    if scaled == 0 {
        return (1, 1000);
    }
    let divisor = gcd(scaled, 1000);
    ((scaled / divisor) as u32, (1000 / divisor) as u32)
}

/// The greatest common divisor of two whole numbers.
fn gcd(mut left: u64, mut right: u64) -> u64 {
    while right != 0 {
        let next = left % right;
        left = right;
        right = next;
    }
    left.max(1)
}

/// Narrows one decoded picture to 8-bit RGB with fallible allocation.
fn rgb24_of(frame: &crate::color_scopes::Frame) -> R<Vec<u8>> {
    let (red, green, blue) = frame.to_eight_bit();
    let total = frame
        .width
        .checked_mul(frame.height)
        .and_then(|p| p.checked_mul(3))
        .ok_or("RGB24 buffer size overflow")?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|e| format!("Cannot allocate RGB24 frame buffer: {e}"))?;
    for index in 0..frame.width * frame.height {
        out.push(red[index]);
        out.push(green[index]);
        out.push(blue[index]);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Range selection and geometry
// ---------------------------------------------------------------------------

/// The indices of the source frames the requested range and rate carry.
/// No artificial 64x frame cap is imposed; the index vector is tracked against
/// the active R16 memory budget.
fn select_frames(
    timestamps_ms: &[u64],
    settings: &Settings,
    effective_yolo: bool,
) -> R<AccountedVec<usize>> {
    let last = *timestamps_ms
        .last()
        .ok_or_else(|| "The source carries no pictures".to_string())?;
    let start = settings.start_ms.min(last);
    let end = if settings.end_ms == 0 {
        last
    } else {
        settings.end_ms.min(last)
    };
    if end < start {
        return Err(format!(
            "The range from {} ms to {} ms is empty",
            start, end
        ));
    }
    let step = 1000.0 / settings.frame_rate;
    let estimated_frames = ((((end - start) as f64) / step).floor() as usize).saturating_add(1);
    let mut selected = AccountedVec::try_with_exact_capacity(
        estimated_frames,
        "animated_gif:frame_schedule",
        "animated GIF frame schedule",
        effective_yolo,
    )?;
    let mut index = 0usize;
    let mut frame = 0u64;
    loop {
        let instant = start.saturating_add((frame as f64 * step).round() as u64);
        if instant > end {
            break;
        }
        while index + 1 < timestamps_ms.len() && timestamps_ms[index + 1] <= instant {
            index += 1;
        }
        selected.push(index)?;
        frame = frame.checked_add(1).ok_or("Frame index overflow")?;
    }
    if selected.is_empty() {
        return Err(format!(
            "The range from {start} ms to {end} ms at {} frames per second carries no pictures",
            settings.frame_rate
        ));
    }
    Ok(selected)
}

/// The geometry the output carries, resolved from the source and the request,
/// refusing dimensions above the GIF89a 16-bit limit (65,535) and enforcing
/// the runtime-configurable pixel budget unless lifted by YOLO mode.
fn output_geometry(
    source_width: usize,
    source_height: usize,
    settings: &Settings,
    effective_yolo: bool,
) -> R<(u16, u16, Option<u64>)> {
    if source_width == 0 || source_height == 0 {
        return Err("The source picture carries zero width or height".into());
    }
    let mut width = u64::from(settings.width);
    let mut height = u64::from(settings.height);
    if width == 0 && height == 0 {
        width = source_width as u64;
        height = source_height as u64;
    } else if width == 0 {
        width = (((height as f64) * source_width as f64) / source_height as f64)
            .round()
            .max(1.0) as u64;
    } else if height == 0 {
        height = (((width as f64) * source_height as f64) / source_width as f64)
            .round()
            .max(1.0) as u64;
    }
    if width == 0 || height == 0 {
        return Err("The output geometry collapsed to nothing".into());
    }
    if width > u64::from(GIF_MAX_DIMENSION) || height > u64::from(GIF_MAX_DIMENSION) {
        return Err(format!(
            "The output geometry of {width} by {height} pixels exceeds the GIF89a 16-bit dimension limit of {GIF_MAX_DIMENSION} pixels"
        ));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("Output pixel count overflow")?;
    let budget = effective_pixel_budget(settings, effective_yolo);
    if let Some(limit) = budget {
        if pixels > limit {
            return Err(format!(
                "The output box of {width} by {height} carries {pixels} pixels, exceeding the active pixel budget of {limit} pixels (raise pixel_budget, adjust the memory budget, or enable yolo)"
            ));
        }
    }
    Ok((width as u16, height as u16, budget))
}

/// The source rectangle and the destination size one output picture is built
/// from, according to the requested framing.
fn placement(
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
    fit: Fit,
) -> (usize, usize, usize, usize, usize, usize) {
    match fit {
        Fit::Stretch => (0, 0, source_width, source_height, width, height),
        Fit::Fill => {
            let scale =
                ((width as f64) / source_width as f64).max((height as f64) / source_height as f64);
            let crop_width = ((width as f64) / scale).round() as usize;
            let crop_height = ((height as f64) / scale).round() as usize;
            let x0 = (source_width.saturating_sub(crop_width)) / 2;
            let y0 = (source_height.saturating_sub(crop_height)) / 2;
            (
                x0,
                y0,
                (x0 + crop_width).min(source_width),
                (y0 + crop_height).min(source_height),
                width,
                height,
            )
        }
        Fit::Fit => (0, 0, source_width, source_height, width, height),
    }
}

/// The size a source is scaled to inside the output box, keeping its
/// proportions.
fn letterboxed(
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
) -> (usize, usize) {
    let scale = ((width as f64) / source_width as f64).min((height as f64) / source_height as f64);
    let scaled_width = ((source_width as f64) * scale).round() as usize;
    let scaled_height = ((source_height as f64) * scale).round() as usize;
    (scaled_width.max(1), scaled_height.max(1))
}

/// Resamples one source rectangle to a destination picture by area averaging,
/// which degrades to nearest-neighbour sampling when the box grows.
fn resample(
    source: &[u8],
    source_width: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    let span_x = x1.saturating_sub(x0).max(1);
    let span_y = y1.saturating_sub(y0).max(1);
    let len = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or("Resampled picture size overflow")?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate resampled frame ({len} bytes): {e}"))?;
    out.resize(len, 0);
    for row in 0..height {
        let sy0 = y0 + (row * span_y) / height;
        let sy1 = (y0 + (((row + 1) * span_y + height - 1) / height))
            .max(sy0 + 1)
            .min(y1);
        for column in 0..width {
            let sx0 = x0 + (column * span_x) / width;
            let sx1 = (x0 + (((column + 1) * span_x + width - 1) / width))
                .max(sx0 + 1)
                .min(x1);
            let mut red = 0u32;
            let mut green = 0u32;
            let mut blue = 0u32;
            let mut count = 0u32;
            for y in sy0..sy1 {
                let base = y * source_width;
                for x in sx0..sx1 {
                    let index = (base + x) * 3;
                    red += u32::from(source[index]);
                    green += u32::from(source[index + 1]);
                    blue += u32::from(source[index + 2]);
                    count += 1;
                }
            }
            let count = count.max(1);
            let target = (row * width + column) * 3;
            out[target] = (red / count) as u8;
            out[target + 1] = (green / count) as u8;
            out[target + 2] = (blue / count) as u8;
        }
    }
    Ok(out)
}

/// Scales one source RGB24 frame onto the output box according to `fit`.
fn prepare_one_frame(
    frame: &[u8],
    source_width: usize,
    source_height: usize,
    fit: Fit,
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    match fit {
        Fit::Stretch | Fit::Fill => {
            let (x0, y0, x1, y1, _, _) = placement(source_width, source_height, width, height, fit);
            resample(frame, source_width, x0, y0, x1, y1, width, height)
        }
        Fit::Fit => {
            let (inner_width, inner_height) =
                letterboxed(source_width, source_height, width, height);
            let scaled = resample(
                frame,
                source_width,
                0,
                0,
                source_width,
                source_height,
                inner_width,
                inner_height,
            )?;
            let canvas_len = width
                .checked_mul(height)
                .and_then(|p| p.checked_mul(3))
                .ok_or("Letterbox canvas size overflow")?;
            let mut canvas = Vec::new();
            canvas.try_reserve_exact(canvas_len).map_err(|e| {
                format!("Cannot allocate letterbox canvas ({canvas_len} bytes): {e}")
            })?;
            canvas.resize(canvas_len, 0);
            let offset_x = (width.saturating_sub(inner_width)) / 2;
            let offset_y = (height.saturating_sub(inner_height)) / 2;
            for row in 0..inner_height {
                let from = row * inner_width * 3;
                let to = ((row + offset_y) * width + offset_x) * 3;
                canvas[to..to + inner_width * 3]
                    .copy_from_slice(&scaled[from..from + inner_width * 3]);
            }
            Ok(canvas)
        }
    }
}

// ---------------------------------------------------------------------------
// Palettes
// ---------------------------------------------------------------------------

/// A colour table and the spacing its own entries sit apart by.
struct Palette {
    colors: Vec<[u8; 3]>,
    spacing: f64,
    samples_used: usize,
}

/// Builds the colour table one export uses.
fn build_palette(
    source: &mut StreamingSource,
    selected: &[usize],
    settings: &Settings,
    entries: usize,
    effective_yolo: bool,
) -> R<Palette> {
    let (mut colors, samples_used) = match settings.palette {
        PaletteChoice::Web => (web_safe(entries), 0),
        PaletteChoice::Grayscale => (greyscale(entries), 0),
        PaletteChoice::Fixed => (fixed_table(&settings.palette_hex, entries)?, 0),
        PaletteChoice::Adaptive => {
            adaptive_table(source, selected, settings, entries, effective_yolo)?
        }
    };
    let spacing = mean_nearest_neighbour(&colors);
    // The logical screen declares one power-of-two table size, so a source
    // with fewer colours than the job asked for pads its table out rather
    // than leaving the header describing bytes the file never writes.
    let size = entries
        .next_power_of_two()
        .clamp(MIN_TABLE_ENTRIES, MAX_TABLE_ENTRIES);
    while colors.len() < size {
        let last = *colors.last().unwrap_or(&[0, 0, 0]);
        colors.push(last);
    }
    colors.truncate(size);
    Ok(Palette {
        colors,
        spacing,
        samples_used,
    })
}

/// The 216 entry web-safe cube, extended with a greyscale ramp when the table
/// is larger than the cube.
fn web_safe(entries: usize) -> Vec<[u8; 3]> {
    let mut colors = Vec::with_capacity(entries);
    for red in 0..6u8 {
        for green in 0..6u8 {
            for blue in 0..6u8 {
                colors.push([red * 51, green * 51, blue * 51]);
            }
        }
    }
    while colors.len() < entries {
        let step = colors.len() - 216;
        let value = (step * 255 / entries.max(1)) as u8;
        colors.push([value, value, value]);
    }
    colors.truncate(entries);
    colors
}

/// A greyscale ramp of `entries` evenly spaced levels.
fn greyscale(entries: usize) -> Vec<[u8; 3]> {
    let span = entries.saturating_sub(1).max(1);
    (0..entries)
        .map(|index| {
            let value = (index as f64 * 255.0 / span as f64).round() as u8;
            [value, value, value]
        })
        .collect()
}

/// The table a request fixes itself, padded or truncated to the table size.
fn fixed_table(text: &str, entries: usize) -> R<Vec<[u8; 3]>> {
    let mut colors = Vec::new();
    for token in text.split([',', ';', ' ', '\t', '\r', '\n']) {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let digits = token.strip_prefix('#').unwrap_or(token);
        if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(format!(
                "The palette colour {token:?} is not a six digit hexadecimal RGB value"
            ));
        }
        let mut buffer = [0u8; 3];
        for (slot, pair) in buffer.iter_mut().zip([0, 2, 4]) {
            *slot = u8::from_str_radix(&digits[pair..pair + 2], 16)
                .map_err(|error| error.to_string())?;
        }
        colors.push(buffer);
        if colors.len() >= entries {
            break;
        }
    }
    if colors.is_empty() {
        return Err(
            "The fixed palette carries no colours; supply palette_hex or choose another palette"
                .into(),
        );
    }
    while colors.len() < entries {
        let last = *colors.last().unwrap();
        colors.push(last);
    }
    colors.truncate(entries);
    Ok(colors)
}

/// Builds the median-cut table by streaming unique selected frames one at a
/// time under an active R16 memory lease, using the runtime-configurable and
/// resource-derived sample budget.
fn adaptive_table(
    source: &mut StreamingSource,
    selected: &[usize],
    settings: &Settings,
    entries: usize,
    effective_yolo: bool,
) -> R<(Vec<[u8; 3]>, usize)> {
    if entries <= 1 {
        return Ok((vec![[0, 0, 0]], 0));
    }
    // Deduplicate unique source frames in presentation order with their
    // occurrence weight so each needed source picture is decoded at most once.
    let mut unique: Vec<(usize, usize)> = Vec::new();
    let mut seen: HashMap<usize, usize> = HashMap::new();
    for &idx in selected {
        if let Some(&pos) = seen.get(&idx) {
            unique[pos].1 += 1;
        } else {
            seen.insert(idx, unique.len());
            unique.push((idx, 1));
        }
    }
    let pixels_per_frame = source.width.saturating_mul(source.height);
    let total_unique_pixels_u128 = (unique.len() as u128).saturating_mul(pixels_per_frame as u128);
    let total_unique_pixels = usize::try_from(total_unique_pixels_u128).unwrap_or(usize::MAX);
    if total_unique_pixels == 0 || unique.is_empty() {
        return Ok((greyscale(entries), 0));
    }

    let target_budget =
        resolve_palette_sample_budget(settings, total_unique_pixels, effective_yolo);
    let sample_lease_bytes = (target_budget as u64)
        .checked_mul(PALETTE_SAMPLE_WORKING_BYTES)
        .ok_or("Adaptive palette sample memory size overflow")?;
    let _sample_lease = BudgetLease::reserve(
        "animated_gif:palette_samples",
        sample_lease_bytes,
        effective_yolo,
    )?;

    let mut samples: Vec<[u8; 3]> = Vec::new();
    samples
        .try_reserve_exact(target_budget)
        .map_err(|e| format!("Cannot allocate adaptive palette sample buffer: {e}"))?;

    let total_weight = selected.len().max(1);
    let mut taken = 0usize;
    let remaining_frames = unique.len();
    for (slot_idx, &(source_idx, weight)) in unique.iter().enumerate() {
        if taken >= target_budget {
            break;
        }
        let frame = source.load_frame_rgb24(source_idx, effective_yolo)?;
        let pixels = frame.len() / 3;
        if pixels == 0 {
            continue;
        }
        let quota = if slot_idx + 1 == remaining_frames {
            target_budget - taken
        } else {
            let proportional =
                ((target_budget as u128) * (weight as u128) / (total_weight as u128)) as usize;
            proportional.max(1).min(target_budget - taken)
        };
        let to_take = quota.min(pixels);
        let stride = (pixels / to_take.max(1)).max(1);
        let mut position = 0usize;
        let mut frame_taken = 0usize;
        while position < pixels && frame_taken < to_take && taken < target_budget {
            let at = position * 3;
            samples.push([frame[at], frame[at + 1], frame[at + 2]]);
            frame_taken += 1;
            taken += 1;
            position += stride;
        }
        drop(frame);
    }
    if samples.is_empty() {
        return Ok((greyscale(entries), 0));
    }
    let samples_used = samples.len();
    let colors = median_cut(&mut samples, entries);
    Ok((colors, samples_used))
}

/// Splits a sample cloud until it holds `entries` boxes, then averages each.
fn median_cut(samples: &mut Vec<[u8; 3]>, entries: usize) -> Vec<[u8; 3]> {
    let mut boxes = std::mem::take(samples);
    boxes.sort_unstable();
    let mut boxes = vec![boxes];
    while boxes.len() < entries {
        let mut best: Option<(usize, u64, usize)> = None;
        for (position, candidate) in boxes.iter().enumerate() {
            if candidate.len() < 2 {
                continue;
            }
            let mut low = [255u8; 3];
            let mut high = [0u8; 3];
            for pixel in candidate.iter() {
                for channel in 0..3 {
                    low[channel] = low[channel].min(pixel[channel]);
                    high[channel] = high[channel].max(pixel[channel]);
                }
            }
            let mut channel = 0usize;
            let mut range = 0i64;
            for candidate_channel in 0..3 {
                let span = i64::from(high[candidate_channel]) - i64::from(low[candidate_channel]);
                if span > range {
                    range = span;
                    channel = candidate_channel;
                }
            }
            if range == 0 {
                continue;
            }
            let score = u64::try_from(range).unwrap_or(u64::MAX) * candidate.len() as u64;
            if best.is_none_or(|(_, held, _)| score > held) {
                best = Some((position, score, channel));
            }
        }
        let Some((position, _, channel)) = best else {
            break;
        };
        let mut split = boxes.remove(position);
        split.sort_unstable_by_key(|pixel| pixel[channel]);
        let middle = split.len() / 2;
        let upper = split.split_off(middle);
        boxes.push(split);
        boxes.push(upper);
    }
    let mut colors: Vec<[u8; 3]> = boxes
        .iter()
        .map(|candidate| {
            if candidate.is_empty() {
                return [0, 0, 0];
            }
            let mut red = 0u64;
            let mut green = 0u64;
            let mut blue = 0u64;
            for pixel in candidate.iter() {
                red += u64::from(pixel[0]);
                green += u64::from(pixel[1]);
                blue += u64::from(pixel[2]);
            }
            let count = candidate.len() as u64;
            [
                (red / count) as u8,
                (green / count) as u8,
                (blue / count) as u8,
            ]
        })
        .collect();
    colors.sort_unstable();
    colors.dedup();
    while colors.len() < entries {
        colors.push([0, 0, 0]);
    }
    colors.truncate(entries);
    colors
}

/// The mean distance between each colour and its nearest other colour.
fn mean_nearest_neighbour(colors: &[[u8; 3]]) -> f64 {
    if colors.len() < 2 {
        return 1.0;
    }
    let mut total = 0f64;
    for (position, color) in colors.iter().enumerate() {
        let mut nearest = f64::MAX;
        for (other_position, other) in colors.iter().enumerate() {
            if other_position == position {
                continue;
            }
            let distance = squared_distance(color, other) as f64;
            nearest = nearest.min(distance);
        }
        total += nearest.sqrt();
    }
    (total / colors.len() as f64).max(1.0)
}

/// The squared distance between two colours.
fn squared_distance(left: &[u8; 3], right: &[u8; 3]) -> u32 {
    let red = i32::from(left[0]) - i32::from(right[0]);
    let green = i32::from(left[1]) - i32::from(right[1]);
    let blue = i32::from(left[2]) - i32::from(right[2]);
    (red * red + green * green + blue * blue) as u32
}

// ---------------------------------------------------------------------------
// Quantisation and dithering
// ---------------------------------------------------------------------------

/// The Bayer threshold matrix of one edge length, normalised to 0..1.
fn bayer_thresholds(size: usize) -> Vec<f32> {
    fn build(size: usize) -> Vec<u32> {
        if size == 1 {
            return vec![0];
        }
        let half = build(size / 2);
        let edge = size / 2;
        let mut out = vec![0u32; size * size];
        for row in 0..size {
            for column in 0..size {
                let value = half[(row / 2) * edge + column / 2];
                let placement = match (row % 2, column % 2) {
                    (0, 0) => 4 * value,
                    (0, 1) => 4 * value + 2,
                    (1, 0) => 4 * value + 3,
                    _ => 4 * value + 1,
                };
                out[row * size + column] = placement;
            }
        }
        out
    }
    let matrix = build(size);
    let span = (size * size) as f32;
    matrix
        .iter()
        .map(|value| (*value as f32 + 0.5) / span)
        .collect()
}

/// Turns one scaled picture into palette indices, applying the dither.
/// Error diffusion uses a 3-row sliding buffer instead of a full-frame `f32`
/// copy so working memory stays O(width) rather than O(width * height).
fn quantise(
    picture: &[u8],
    width: usize,
    height: usize,
    palette: &Palette,
    settings: &Settings,
) -> R<Vec<u8>> {
    let pixels = width
        .checked_mul(height)
        .ok_or("Quantised frame pixel count overflow")?;
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(pixels)
        .map_err(|e| format!("Cannot allocate palette index plane ({pixels} bytes): {e}"))?;
    indices.resize(pixels, 0);
    let strength = (settings.dither_amount / 100.0) as f32;
    match settings.dither {
        Dither::None => {
            for index in 0..pixels {
                let at = index * 3;
                let color = [
                    f32::from(picture[at]),
                    f32::from(picture[at + 1]),
                    f32::from(picture[at + 2]),
                ];
                indices[index] = nearest_index(&color, palette);
            }
        }
        Dither::Bayer => {
            let thresholds = bayer_thresholds(settings.dither_matrix as usize);
            let edge = settings.dither_matrix as usize;
            let bias = palette.spacing as f32 * strength;
            for index in 0..pixels {
                let row = index / width;
                let column = index % width;
                let shift = (thresholds[(row % edge) * edge + column % edge] - 0.5) * bias;
                let at = index * 3;
                let shifted = [
                    (f32::from(picture[at]) + shift).clamp(0.0, 255.0),
                    (f32::from(picture[at + 1]) + shift).clamp(0.0, 255.0),
                    (f32::from(picture[at + 2]) + shift).clamp(0.0, 255.0),
                ];
                indices[index] = nearest_index(&shifted, palette);
            }
        }
        Dither::FloydSteinberg | Dither::Atkinson => {
            diffuse_sliding(
                picture,
                &mut indices,
                width,
                height,
                palette,
                strength,
                settings.dither,
            )?;
        }
    }
    Ok(indices)
}

/// The index of the palette colour nearest to one picture colour.
fn nearest_index(color: &[f32], palette: &Palette) -> u8 {
    let mut best = 0usize;
    let mut best_distance = u32::MAX;
    for (position, entry) in palette.colors.iter().enumerate() {
        let red = color[0] - f32::from(entry[0]);
        let green = color[1] - f32::from(entry[1]);
        let blue = color[2] - f32::from(entry[2]);
        let distance = (red * red + green * green + blue * blue) as i64;
        if distance < best_distance as i64 {
            best_distance = distance as u32;
            best = position;
            if distance == 0 {
                break;
            }
        }
    }
    best.min(u8::MAX as usize) as u8
}

/// Spreads quantisation error across subsequent pixels using a 3-row ring
/// buffer (`O(width)` scratch memory).
fn diffuse_sliding(
    picture: &[u8],
    indices: &mut [u8],
    width: usize,
    height: usize,
    palette: &Palette,
    strength: f32,
    dither: Dither,
) -> R<()> {
    // Floyd-Steinberg carries seven sixteenths right, five sixteenths down,
    // three sixteenths down-left and one sixteenth down-right.
    const FS: [(isize, usize, f32); 4] = [
        (1, 0, 7.0 / 16.0),
        (-1, 1, 3.0 / 16.0),
        (0, 1, 5.0 / 16.0),
        (1, 1, 1.0 / 16.0),
    ];
    // Atkinson carries one eighth to each of six neighbours, so only three
    // quarters of the error ever leaves a pixel.
    const ATK: [(isize, usize, f32); 6] = [
        (1, 0, 0.125),
        (2, 0, 0.125),
        (-1, 1, 0.125),
        (0, 1, 0.125),
        (1, 1, 0.125),
        (0, 2, 0.125),
    ];
    let row_len = width.checked_mul(3).ok_or("Dither row length overflow")?;
    let ring_len = row_len
        .checked_mul(3)
        .ok_or("Dither ring buffer overflow")?;
    let mut ring = Vec::new();
    ring.try_reserve_exact(ring_len)
        .map_err(|e| format!("Cannot allocate dither scratch rows: {e}"))?;
    ring.resize(ring_len, 0.0f32);

    let load_row = |ring: &mut [f32], src_row: usize| {
        let dst_offset = (src_row % 3) * row_len;
        let src_offset = src_row * row_len;
        for i in 0..row_len {
            ring[dst_offset + i] = f32::from(picture[src_offset + i]);
        }
    };
    for r in 0..height.min(3) {
        load_row(&mut ring, r);
    }

    let kernel: &[(isize, usize, f32)] = if matches!(dither, Dither::Atkinson) {
        &ATK
    } else {
        &FS
    };

    for row in 0..height {
        let cur_offset = (row % 3) * row_len;
        for column in 0..width {
            let at = cur_offset + column * 3;
            let color = [ring[at], ring[at + 1], ring[at + 2]];
            let chosen = nearest_index(&color, palette);
            indices[row * width + column] = chosen;
            let entry = &palette.colors[chosen as usize];
            let error = [
                (color[0] - f32::from(entry[0])) * strength,
                (color[1] - f32::from(entry[1])) * strength,
                (color[2] - f32::from(entry[2])) * strength,
            ];
            for &(offset_x, offset_y, weight) in kernel {
                let target_x = column as isize + offset_x;
                let target_y = row + offset_y;
                if target_x < 0 || target_x >= width as isize || target_y >= height {
                    continue;
                }
                let target = (target_y % 3) * row_len + (target_x as usize) * 3;
                ring[target] += error[0] * weight;
                ring[target + 1] += error[1] * weight;
                ring[target + 2] += error[2] * weight;
            }
        }
        if row + 3 < height {
            load_row(&mut ring, row + 3);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The GIF89a container
// ---------------------------------------------------------------------------

/// The signature every GIF89a file opens with.
const GIF_SIGNATURE: [u8; 6] = *b"GIF89a";
/// The trailer that closes every GIF file.
const GIF_TRAILER: u8 = 0x3B;
/// The extension label that introduces a Graphic Control Extension.
const GIF_EXTENSION: u8 = 0x21;
/// The label of the Graphic Control Extension itself.
const GIF_GRAPHIC_CONTROL: u8 = 0xF9;
/// The label of the application extension block.
const GIF_APPLICATION: u8 = 0xFF;
/// The image descriptor label.
const GIF_IMAGE_DESCRIPTOR: u8 = 0x2C;
/// The NETSCAPE2.0 application block that carries the loop count.
const NETSCAPE_APPLICATION: [u8; 11] = *b"NETSCAPE2.0";

/// Writes the signature and the logical screen descriptor directly to `out`.
/// Width and height are validated `u16` values so silent truncation cannot occur.
fn write_header<W: Write>(out: &mut W, width: u16, height: u16, entries: usize) -> R<u64> {
    let table_bits = (entries as u32).next_power_of_two().ilog2() - 1;
    let mut header = [0u8; 13];
    header[0..6].copy_from_slice(&GIF_SIGNATURE);
    header[6..8].copy_from_slice(&width.to_le_bytes());
    header[8..10].copy_from_slice(&height.to_le_bytes());
    // The global colour table flag, the colour resolution and the table size.
    header[10] = 0x80 | 0x70 | (table_bits as u8 & 0x07);
    header[11] = 0;
    header[12] = 0;
    out.write_all(&header)
        .map_err(|error| format!("Cannot write GIF header: {error}"))?;
    Ok(header.len() as u64)
}

/// Writes the NETSCAPE2.0 application extension that carries the loop count.
/// It sits after the colour table and before the first picture, the position
/// an animated GIF reader looks for it in.
fn write_netscape<W: Write>(out: &mut W, loop_count: u16) -> R<u64> {
    let mut block = [0u8; 19];
    block[0] = GIF_EXTENSION;
    block[1] = GIF_APPLICATION;
    block[2] = NETSCAPE_APPLICATION.len() as u8;
    block[3..14].copy_from_slice(&NETSCAPE_APPLICATION);
    block[14] = 3;
    block[15] = 1;
    block[16..18].copy_from_slice(&loop_count.to_le_bytes());
    block[18] = 0;
    out.write_all(&block)
        .map_err(|error| format!("Cannot write GIF loop extension: {error}"))?;
    Ok(block.len() as u64)
}

/// Writes the global colour table directly to `out`.
fn write_palette<W: Write>(out: &mut W, palette: &Palette) -> R<u64> {
    let mut bytes = 0u64;
    for color in palette.colors.iter() {
        out.write_all(color)
            .map_err(|error| format!("Cannot write GIF palette: {error}"))?;
        bytes += 3;
    }
    Ok(bytes)
}

/// Encodes one frame as its graphic control extension, its image descriptor
/// and its compressed picture. Width and height are validated `u16` values.
fn encode_frame(
    indices: &[u8],
    width: u16,
    height: u16,
    delay: u16,
    palette: &Palette,
) -> R<Vec<u8>> {
    let mut out = Vec::new();
    // The disposal method leaves the picture in place, because every frame of
    // an export covers the whole logical screen.
    out.push(GIF_EXTENSION);
    out.push(GIF_GRAPHIC_CONTROL);
    out.push(4);
    out.push(0x00);
    out.extend_from_slice(&delay.to_le_bytes());
    out.push(0);
    out.push(0);
    out.push(GIF_IMAGE_DESCRIPTOR);
    // The frame sits at the origin and carries no local colour table and no
    // interlacing, because every frame of an export covers the whole screen.
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.push(0);
    let table_entries = palette.colors.len();
    let minimum_code_size = (table_entries as u32).next_power_of_two().ilog2().max(2) as usize;
    out.push(minimum_code_size as u8);
    lzw_encode(indices, minimum_code_size, &mut out)?;
    Ok(out)
}

/// Writes one run of bytes as length-prefixed sub-blocks closed by a zero.
fn write_sub_blocks(out: &mut Vec<u8>, data: &[u8]) {
    for chunk in data.chunks(255) {
        out.push(chunk.len() as u8);
        out.extend_from_slice(chunk);
    }
    out.push(0);
}

/// Packs codes into bytes, least significant bit first, the way GIF does.
struct BitWriter {
    out: Vec<u8>,
    accumulator: u32,
    filled: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            accumulator: 0,
            filled: 0,
        }
    }

    fn write(&mut self, code: u32, width: u32) {
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        self.accumulator |= (code & mask) << self.filled;
        self.filled += width;
        while self.filled >= 8 {
            self.out.push((self.accumulator & 0xff) as u8);
            self.accumulator >>= 8;
            self.filled -= 8;
        }
    }

    /// Emits any bits that do not fill a whole byte, padded with zeros, so a
    /// code that ends mid-byte is never truncated out of the stream.
    fn flush(&mut self) {
        if self.filled > 0 {
            self.out.push((self.accumulator & 0xff) as u8);
            self.accumulator = 0;
            self.filled = 0;
        }
    }
}

#[inline]
fn lzw_hash(prefix: u32, symbol: u32) -> usize {
    (((prefix << 8) ^ symbol.wrapping_mul(0x9E37)) as usize) & LZW_HASH_MASK
}

/// Compresses one index plane with GIF-variant LZW using a compact 32 KiB
/// open-addressing hash table.
///
/// The dictionary grows one entry per emitted code. A decoder can only rebuild
/// an entry once it reads the code that follows it, so the decoder's table
/// always trails this encoder's next free slot by one. The width therefore
/// widens one entry after the encoder's own next free slot reaches the next
/// power of two, which is the same point at which the decoder widens its own.
/// When the table fills at 4096 entries the encoder emits a clear code and
/// starts again.
fn lzw_encode(indices: &[u8], minimum_code_size: usize, out: &mut Vec<u8>) -> R<()> {
    let clear = 1u32 << minimum_code_size;
    let end = clear + 1;
    let mut code_size = (minimum_code_size + 1) as u32;
    let mut next = end + 1;
    // Each non-empty slot packs `(prefix << 20) | (symbol << 12) | code`.
    // Since `next` starts at `end + 1 >= 6`, `0` unambiguously marks an empty
    // slot and the table stays below 50% load factor across all 4,096 codes.
    let mut table = Vec::new();
    table
        .try_reserve_exact(LZW_HASH_SIZE)
        .map_err(|e| format!("Cannot allocate LZW table: {e}"))?;
    table.resize(LZW_HASH_SIZE, 0u32);
    let mut writer = BitWriter::new();
    writer.write(clear, code_size);
    if indices.is_empty() {
        writer.write(end, code_size);
        writer.flush();
        write_sub_blocks(out, &writer.out);
        return Ok(());
    }
    let mut prefix = u32::from(indices[0]);
    for &index in indices.iter().skip(1) {
        let symbol = u32::from(index);
        let key_tag = (prefix << 20) | (symbol << 12);
        let mut slot = lzw_hash(prefix, symbol);
        let mut found = 0u32;
        loop {
            let entry = table[slot];
            if entry == 0 {
                break;
            }
            if (entry & 0xFFFF_F000) == key_tag {
                found = entry & 0x0FFF;
                break;
            }
            slot = (slot + 1) & LZW_HASH_MASK;
        }
        if found != 0 {
            prefix = found;
            continue;
        }
        writer.write(prefix, code_size);
        table[slot] = key_tag | next;
        next += 1;
        if next == (1u32 << code_size) + 1 && code_size < 12 {
            code_size += 1;
        }
        if next > 4095 {
            writer.write(clear, code_size);
            table.fill(0);
            next = end + 1;
            code_size = (minimum_code_size + 1) as u32;
        }
        prefix = symbol;
    }
    writer.write(prefix, code_size);
    writer.write(end, code_size);
    writer.flush();
    write_sub_blocks(out, &writer.out);
    Ok(())
}

// ---------------------------------------------------------------------------
// Direct-to-disk staging and atomic publication
// ---------------------------------------------------------------------------

/// Sibling staging file that cleans itself up on drop unless published.
struct StagingFile {
    path: PathBuf,
    file: Option<std::fs::File>,
    armed: bool,
}

impl StagingFile {
    fn create_beside(destination: &Path) -> R<Self> {
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).map_err(|error| format!("Cannot allocate a name: {error}"))?;
        let path = destination.with_file_name(format!(
            ".animated-gif-{:032x}.part",
            u128::from_ne_bytes(nonce)
        ));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| format!("Cannot write {}: {error}", path.display()))?;
        Ok(Self {
            path,
            file: Some(file),
            armed: true,
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn file_mut(&mut self) -> R<&mut std::fs::File> {
        self.file
            .as_mut()
            .ok_or_else(|| "Staging file handle is closed".to_string())
    }

    fn sync_and_publish(mut self, destination: &Path) -> R<()> {
        if let Some(file) = self.file.take() {
            file.sync_all()
                .map_err(|error| format!("Cannot sync {}: {error}", self.path.display()))?;
        }
        crate::queue::publish(&self.path, destination).map_err(|error| {
            format!(
                "Cannot publish {} without overwriting: {error}",
                destination.display()
            )
        })?;
        self.armed = false;
        Ok(())
    }
}

impl Drop for StagingFile {
    fn drop(&mut self) {
        self.file.take();
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// ---------------------------------------------------------------------------
// Request fields
// ---------------------------------------------------------------------------

/// Refuses every key a request or a saved default carries that the operation
/// does not read.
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
        allowed.join(", ")
    ))
}

/// The text a request carries for a field, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not text")),
        Some(Value::String(text)) => {
            if text.chars().any(char::is_control) {
                return Err(format!("{key} carries a control character"));
            }
            Ok(Some(text.clone()))
        }
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The path a request carries for a field, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The switch a request carries for a field, when it carries one.
fn bool_of(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a switch")),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(value) => Err(format!("{key} carries {value}, which is not a switch")),
    }
}

/// The number a request carries for a field, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a number")),
        Some(Value::Number(value)) => match value.as_f64() {
            Some(number) if number.is_finite() => Ok(Some(number)),
            _ => Err(format!(
                "{key} carries {value}, which is not a finite number"
            )),
        },
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The whole number a request carries for a field, refused when negative or
/// above `ceiling`.
fn unsigned_of(input: &Value, key: &str, ceiling: u64) -> R<u64> {
    match input.get(key) {
        None => Ok(0),
        Some(Value::Null) => Err(format!("{key} carries null, which is not a whole number")),
        Some(Value::Number(value)) => {
            if let Some(u) = value.as_u64() {
                if u > ceiling {
                    return Err(format!(
                        "{key} carries {u}, which is outside the range 0 to {ceiling}"
                    ));
                }
                Ok(u)
            } else if let Some(signed) = value.as_i64() {
                if signed < 0 {
                    return Err(format!("{key} carries {signed}, which is negative"));
                }
                let u = signed as u64;
                if u > ceiling {
                    return Err(format!(
                        "{key} carries {u}, which is outside the range 0 to {ceiling}"
                    ));
                }
                Ok(u)
            } else {
                Err(format!(
                    "{key} carries {value}, which is not a whole number"
                ))
            }
        }
        Some(value) => Err(format!(
            "{key} carries {value}, which is not a whole number"
        )),
    }
}

/// Refuses parent-directory traversal on a destination path.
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

/// The destination path a request must carry for a write field, refusing `..`.
fn required_write_path(input: &Value, key: &str) -> R<PathBuf> {
    let Some(path) = path_of(input, key)? else {
        return Err(format!("The request carries no {key}"));
    };
    refuse_parent_traversal(&path, key)?;
    Ok(path)
}

/// Refuses to overwrite any existing regular file, directory or symlink.
fn refuse_existing_destination(path: &Path, key: &str) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(format!(
            "The {key} at {} already exists; existing files and symlinks are never overwritten",
            path.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let parent = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            if !parent.is_dir() {
                return Err(format!(
                    "The {key} directory {} does not exist or is inaccessible",
                    parent.display()
                ));
            }
            Ok(())
        }
        Err(error) => Err(format!(
            "The {key} destination at {} could not be created: {error}",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_settings() -> Settings {
        Settings {
            source: None,
            output: PathBuf::from("out.gif"),
            start_ms: 0,
            end_ms: 0,
            frame_rate: 12.5,
            width: 0,
            height: 0,
            fit: Fit::Stretch,
            palette: PaletteChoice::Adaptive,
            palette_colors: 256,
            palette_hex: String::new(),
            palette_samples: 0,
            dither: Dither::None,
            dither_matrix: 8,
            dither_amount: 100.0,
            loop_count: 0,
            pixel_budget: 0,
            workers: 0,
            yolo: false,
        }
    }

    #[test]
    fn the_law_of_large_numbers_holds_for_the_lzw_width() {
        // A plane of one repeated index fills the dictionary and forces a
        // clear code; the file must still decode to the same indices.
        let indices = vec![7u8; 5000];
        let mut compressed = Vec::new();
        lzw_encode(&indices, 3, &mut compressed).unwrap();
        assert!(!compressed.is_empty());
        assert_eq!(*compressed.last().unwrap(), 0, "the sub-blocks close");
    }

    #[test]
    fn an_empty_plane_still_closes_its_sub_blocks() {
        let mut compressed = Vec::new();
        lzw_encode(&[], 3, &mut compressed).unwrap();
        // One sub-block holding the packed clear and end codes, closed by zero.
        assert_eq!(compressed, vec![1, 0x98, 0x00]);
    }

    #[test]
    fn a_probe_round_trips_planes_through_a_faithful_decoder() {
        fn strip_sub_blocks(data: &[u8]) -> Vec<u8> {
            let mut out = Vec::new();
            let mut cursor = 0usize;
            while cursor < data.len() {
                let len = usize::from(data[cursor]);
                cursor += 1;
                if len == 0 {
                    break;
                }
                out.extend_from_slice(&data[cursor..cursor + len]);
                cursor += len;
            }
            out
        }
        fn decode(min_code_size: usize, data: &[u8], expected: usize) -> Vec<u8> {
            let clear = 1usize << min_code_size;
            let end = clear + 1;
            let mut table: Vec<Vec<u8>> = Vec::new();
            let reset = |table: &mut Vec<Vec<u8>>| {
                table.clear();
                for index in 0..clear {
                    table.push(vec![index as u8]);
                }
                table.push(Vec::new());
                table.push(Vec::new());
            };
            reset(&mut table);
            let mut code_size = min_code_size + 1;
            let mut bit = 0usize;
            let mut out = Vec::new();
            let mut previous: Option<usize> = None;
            while bit + code_size <= data.len() * 8 && out.len() < expected {
                let mut code = 0usize;
                for offset in 0..code_size {
                    let place = bit + offset;
                    let value = (data[place / 8] >> (place % 8)) & 1;
                    code |= usize::from(value) << offset;
                }
                bit += code_size;
                if code == end {
                    break;
                }
                if code == clear {
                    reset(&mut table);
                    code_size = min_code_size + 1;
                    previous = None;
                    continue;
                }
                let entry = if code < table.len() {
                    table[code].clone()
                } else if code == table.len() {
                    let held = previous.expect("a repeated code follows a previous one");
                    let mut extended = table[held].clone();
                    extended.push(extended[0]);
                    extended
                } else {
                    panic!(
                        "code {code} is outside a table of {} at bit {bit}",
                        table.len()
                    );
                };
                out.extend_from_slice(&entry);
                if let Some(held) = previous {
                    if table.len() < 4096 {
                        let mut next = table[held].clone();
                        next.push(entry[0]);
                        table.push(next);
                        if table.len() == (1usize << code_size) && code_size < 12 {
                            code_size += 1;
                        }
                    }
                }
                previous = Some(code);
            }
            out
        }
        for &minimum in &[2usize, 3, 4, 8] {
            let span = 1usize << minimum;
            let cases: Vec<Vec<u8>> = vec![
                vec![((1 << minimum) - 1) as u8; 5000],
                (0..1024u32)
                    .map(|index| (index % span as u32) as u8)
                    .collect(),
                (0..1024u32)
                    .map(|index| (index / 7 % span as u32) as u8)
                    .collect(),
                {
                    let mut plane = Vec::new();
                    let mut state = 12345u32;
                    for _ in 0..2048 {
                        state = state.wrapping_mul(1103515245).wrapping_add(12345);
                        plane.push(((state >> 16) % span as u32) as u8);
                    }
                    plane
                },
            ];
            for (case, indices) in cases.iter().enumerate() {
                let mut compressed = Vec::new();
                lzw_encode(indices, minimum, &mut compressed).unwrap();
                let raw = strip_sub_blocks(&compressed);
                let decoded = decode(minimum, &raw, indices.len());
                assert_eq!(
                    decoded,
                    *indices,
                    "min={minimum} case={case} length={}",
                    indices.len()
                );
            }
        }
    }

    #[test]
    fn the_web_safe_and_greyscale_tables_fill_their_size() {
        assert_eq!(web_safe(256).len(), 256);
        assert_eq!(greyscale(64).len(), 64);
        assert_eq!(greyscale(2).len(), 2);
        assert!(web_safe(256).contains(&[0, 0, 0]));
        assert!(web_safe(256).contains(&[255, 255, 255]));
    }

    #[test]
    fn a_fixed_table_is_padded_and_truncated_to_the_table_size() {
        let padded = fixed_table("#FF0000,#00FF00", 4).expect("the table builds");
        assert_eq!(padded.len(), 4);
        assert_eq!(padded[0], [255, 0, 0]);
        assert_eq!(padded[1], [0, 255, 0]);
        let trimmed = fixed_table("#010203,#040506,#070809", 2).expect("the table builds");
        assert_eq!(trimmed, vec![[1, 2, 3], [4, 5, 6]]);
        assert!(fixed_table("", 4).is_err());
        assert!(fixed_table("nope", 4).is_err());
    }

    #[test]
    fn the_bayer_matrices_are_normalised_and_square() {
        for &size in DITHER_MATRICES {
            let thresholds = bayer_thresholds(size as usize);
            assert_eq!(thresholds.len(), (size * size) as usize);
            assert!(thresholds.iter().all(|value| (0.0..1.0).contains(value)));
            let distinct: std::collections::HashSet<u32> = thresholds
                .iter()
                .map(|value| (*value * 1e6) as u32)
                .collect();
            assert_eq!(distinct.len(), thresholds.len(), "every cell is distinct");
        }
    }

    #[test]
    fn dimensions_above_gif_16bit_limit_are_refused_explicitly_and_when_resolved() {
        let err = Settings::read(&json!({
            "action": "export",
            "output": "out.gif",
            "width": 65536,
            "height": 1
        }))
        .err()
        .expect("width > 65535 must be refused");
        assert!(err.contains("65535"), "{err}");

        let err = Settings::read(&json!({
            "action": "export",
            "output": "out.gif",
            "width": 1,
            "height": 65536
        }))
        .err()
        .expect("height > 65535 must be refused");
        assert!(err.contains("65535"), "{err}");

        // Aspect-ratio auto-resolution that overflows 65535 must also refuse.
        let mut s = test_settings();
        s.height = 1000;
        let err = output_geometry(1000, 10, &s, true)
            .err()
            .expect("auto-resolved width 100000 must be refused");
        assert!(err.contains("65535"), "{err}");

        // Source dimensions themselves above 65535 must refuse when width/height are 0.
        let s0 = test_settings();
        let err = output_geometry(70000, 10, &s0, true)
            .err()
            .expect("source width 70000 must be refused");
        assert!(err.contains("65535"), "{err}");
    }

    #[test]
    fn frame_timing_is_faithful_up_to_100_fps_and_refuses_unrepresentable_rates() {
        // Rates above 100 fps cannot be represented in GIF89a centisecond delays.
        for bad in [100.1, 120.0, 1000.0, 10_000.0] {
            let err = Settings::read(&json!({
                "action": "export",
                "output": "out.gif",
                "frame_rate": bad
            }))
            .err()
            .unwrap_or_else(|| panic!("rate {bad} fps must be refused"));
            assert!(err.contains("100"), "{err}");
        }

        // Rates too slow for u16 centiseconds are also refused.
        let too_slow = Settings::read(&json!({
            "action": "export",
            "output": "out.gif",
            "frame_rate": 0.001
        }))
        .err()
        .expect("rate slower than 65535 cs must be refused");
        assert!(too_slow.contains("65535"), "{too_slow}");

        // Telescoping cumulative centiseconds hold exact playback rate for 60, 30, 24, 8, and 100 fps.
        for &(fps, frames) in &[
            (100.0, 100usize),
            (60.0, 60),
            (30.0, 30),
            (24.0, 24),
            (8.0, 8),
        ] {
            let sum: u64 = (0..frames).map(|i| u64::from(frame_delay_cs(i, fps))).sum();
            assert_eq!(
                sum,
                total_delay_cs(frames, fps),
                "telescoping sum for {fps} fps"
            );
            assert_eq!(
                sum, 100,
                "{frames} frames at {fps} fps must span exactly 100 cs (1.0 s)"
            );
        }
    }

    #[test]
    fn frame_selection_has_no_64x_truncation_cap() {
        // 4 source frames at 1 fps (0, 1000, 2000, 3000 ms) exported at 100 fps
        // requires 301 output frames, exceeding 4 * 64 = 256.
        let timestamps = vec![0u64, 1000, 2000, 3000];
        let mut settings = test_settings();
        settings.frame_rate = 100.0;
        let selected = select_frames(&timestamps, &settings, false).expect("selection succeeds");
        assert_eq!(
            selected.len(),
            301,
            "all 301 frames across 3000 ms at 100 fps must be selected without 64x truncation"
        );
        assert_eq!(*selected.as_slice().last().unwrap(), 3);
    }

    #[test]
    fn per_operation_yolo_changes_worker_and_memory_policy() {
        let mut std_settings = test_settings();
        std_settings.yolo = false;
        let (std_topo, std_yolo) = build_topology(&std_settings, 256);

        let mut yolo_settings = test_settings();
        yolo_settings.yolo = true;
        let (yolo_topo, yolo_flag) = build_topology(&yolo_settings, 256);

        assert!(yolo_flag);
        assert_eq!(yolo_topo.memory.policy, MemoryPolicy::Yolo);
        assert_eq!(yolo_topo.memory.resident_ceiling_bytes, u64::MAX);
        if !std_yolo && std_topo.cpu_cores >= 4 {
            assert!(
                yolo_topo.default_workers > std_topo.default_workers,
                "YOLO must lift Standard half-core worker cap: yolo={} std={}",
                yolo_topo.default_workers,
                std_topo.default_workers
            );
            assert_eq!(yolo_topo.default_workers, yolo_topo.cpu_cores);
        }
        // Explicit worker count above cpu_cores is honored in YOLO and bounded in Standard.
        let over = yolo_topo.cpu_cores + 4;
        assert_eq!(yolo_topo.resolve_workers(over, 256), over);
        if !std_yolo {
            assert_eq!(std_topo.resolve_workers(over, 256), std_topo.cpu_cores);
        }
    }

    #[test]
    fn pixel_budget_and_palette_samples_are_runtime_configurable_and_lifted_by_yolo() {
        let mut s = test_settings();
        s.width = 64;
        s.height = 36;
        s.pixel_budget = 1000;
        let err = output_geometry(64, 36, &s, false)
            .err()
            .expect("explicit pixel_budget 1000 must refuse 64x36 = 2304 pixels in Standard mode");
        assert!(err.contains("pixel budget"), "{err}");

        // YOLO lifts the software pixel budget cap.
        let (w, h, applied) =
            output_geometry(64, 36, &s, true).expect("YOLO must lift software pixel budget cap");
        assert_eq!((w, h), (64, 36));
        assert!(applied.is_none());

        // Adaptive palette samples honour explicit setting and lift in YOLO.
        let mut ps = test_settings();
        ps.palette_samples = 1234;
        assert_eq!(resolve_palette_sample_budget(&ps, 50_000, false), 1234);
        ps.palette_samples = 0;
        assert_eq!(resolve_palette_sample_budget(&ps, 200_000, true), 200_000);
    }

    #[test]
    fn the_table_size_rounds_up_to_a_gif_colour_table() {
        let mut settings = test_settings();
        settings.palette_colors = 100;
        assert_eq!(settings.table_entries(), 128);
        settings.palette_colors = 300;
        assert_eq!(settings.table_entries(), 256);
    }

    #[test]
    fn area_averaging_downsamples_and_nearest_samples_upsamples() {
        let source: Vec<u8> = (0..4 * 4 * 3).map(|index| (index % 251) as u8).collect();
        let small = resample(&source, 4, 0, 0, 4, 4, 2, 2).unwrap();
        assert_eq!(small.len(), 2 * 2 * 3);
        let large = resample(&source, 2, 0, 0, 2, 2, 8, 8).unwrap();
        assert_eq!(large.len(), 8 * 8 * 3);
        // Every pixel of one enlarged source block carries that block's colour.
        assert_eq!(&large[0..3], &large[3..6]);
        assert_eq!(&large[0..3], &large[8 * 3..8 * 3 + 3]);
    }

    #[test]
    fn a_fill_crop_keeps_the_proportions_and_a_fit_letterboxes() {
        let (x0, y0, x1, y1, width, height) = placement(400, 100, 100, 100, Fit::Fill);
        assert_eq!((width, height), (100, 100));
        assert_eq!(x1 - x0, 100);
        assert_eq!(y1 - y0, 400.min(100));
        assert_eq!(letterboxed(400, 100, 100, 100), (100, 25));
        assert_eq!(letterboxed(100, 400, 100, 100), (25, 100));
    }

    #[test]
    fn the_frame_rate_becomes_a_reduced_rate_pair() {
        assert_eq!(frame_rate_pair(25.0), (25, 1));
        assert_eq!(frame_rate_pair(29.97), (2997, 100));
        assert_eq!(frame_rate_pair(12.5), (25, 2));
    }
}
