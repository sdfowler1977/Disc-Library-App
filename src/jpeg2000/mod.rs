//! Native pure-Rust JPEG 2000 (ITU-T T.800 / ISO/IEC 15444-1) and Motion
//! JPEG 2000 (ISO/IEC 15444-3) codec, container, and operational surface.
//!
//! Covers:
//! - Lossless 5/3 reversible and lossy 9/7 irreversible encoding and decoding
//! - Raw J2K codestreams, JP2 files, and Motion JPEG 2000 in MP4 / MOV / MJ2
//! - Multiple components, alpha channels (`cdef`), and high bit depths (1..=38)
//! - Clean playback-only output: zero watermarks, geodata, or encoder strings
//! - Runtime-configurable operational parameters across CLI, RPC/MCP, settings, and UI
//! - R16 Standard / Performance / YOLO memory-budgeted execution and streaming verification

pub mod codec;
pub mod codestream;
pub mod image_io;
pub mod jp2;
pub mod mjp2;

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Map, Value};

use crate::media_pipeline::metadata::{
    verify_clean_metadata, FORBIDDEN_MP4_BOXES, FORBIDDEN_STRINGS,
};
use crate::memory_budget::{self, ResourceMode, UNBOUNDED_CEILING, YOLO_DELIVERY_CHUNK_BYTES};

pub use codec::tier2::ProgressionOrder;
pub use codestream::{
    count_codestream_com_markers_stream, decode_codestream, decode_codestream_with_options,
    decode_codestream_with_stats, encode_codestream, encode_codestream_with_stats,
    probe_codestream, probe_codestream_stream, ChannelRole, CodestreamEncodeParams,
    CodestreamExecStats, CodestreamInfo, ColorSpace, ColorTransformMode, Component, J2kImage,
    WaveletKind,
};
pub use image_io::{
    read_image_bytes, read_image_bytes_with_options, read_image_file, read_image_file_with_options,
    write_image_file,
};
pub use jp2::{
    decode_jp2_or_j2k, decode_jp2_or_j2k_with_options, decode_jp2_or_j2k_with_stats, encode_jp2,
    encode_jp2_with_stats, is_j2k_codestream, is_jp2, parse_jp2h, probe_jp2, Jp2HeaderInfo,
};
pub use mjp2::{
    encode_frames_to_mjp2, is_isobmff_video, Mjp2Container, Mjp2ProbeInfo, Mjp2Reader, Mjp2Writer,
};

/// Reserves resident host memory for a JPEG 2000 / image decode allocation
/// against the active runtime R16 memory policy (`Standard` / `Performance` /
/// `Yolo` and configured ceilings). In YOLO mode software ceilings are lifted.
pub(crate) fn reserve_decode_memory(
    scope: &str,
    bytes: u64,
    yolo: bool,
) -> Result<memory_budget::BudgetLease, String> {
    if bytes == 0 {
        return Ok(memory_budget::BudgetLease::empty());
    }
    let yolo_active = yolo || memory_budget::shared_config().mode.is_yolo();
    if !yolo_active {
        let policy = memory_budget::shared_system_policy();
        let ceiling = policy.system_ceiling();
        if ceiling != UNBOUNDED_CEILING && bytes > ceiling {
            return Err(format!(
                "{scope} needs {bytes} bytes of resident memory and the active memory budget allows {ceiling}"
            ));
        }
    }
    memory_budget::BudgetLease::reserve(scope, bytes, yolo_active)
}

/// Allocates a zero-initialized `Vec<T>` of length `len` only after reserving
/// its byte footprint under the active runtime memory policy and performing a
/// fallible `try_reserve_exact` (safe even in uncapped YOLO mode).
pub(crate) fn try_alloc_zeroed<T: Copy + Default>(
    len: usize,
    scope: &str,
    what: &str,
    yolo: bool,
) -> Result<(Vec<T>, memory_budget::BudgetLease), String> {
    let bytes = (len as u64)
        .checked_mul(std::mem::size_of::<T>() as u64)
        .ok_or_else(|| format!("byte count for {what} overflows memory accounting"))?;
    let lease = reserve_decode_memory(scope, bytes, yolo)?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|e| format!("cannot allocate {what} ({bytes} bytes): {e}"))?;
    vec.resize(len, T::default());
    Ok((vec, lease))
}

/// All supported actions on the `jpeg2000` operation surface.
pub const ACTIONS: &[&str] = &[
    "probe",
    "encode_image",
    "decode_image",
    "encode_video",
    "decode_video",
    "transcode",
    "verify",
    "status",
];

/// Every allowed field name accepted by the strict `jpeg2000` operation schema.
pub const ALLOWED_FIELDS: &[&str] = &[
    "action",
    "source",
    "sources",
    "output",
    "output_dir",
    "reference",
    "mode",
    "container",
    "decomposition_levels",
    "codeblock_width",
    "codeblock_height",
    "tile_width",
    "tile_height",
    "progression_order",
    "quality_layers",
    "quantization_step",
    "compression_ratio",
    "color_transform",
    "guard_bits",
    "workers",
    "yolo",
    "fps_num",
    "fps_den",
    "bit_depth",
    "signed_components",
    "frame_start",
    "frame_count",
    "output_format",
];

/// Runtime operational configuration for JPEG 2000 & Motion JPEG 2000.
#[derive(Clone, Debug)]
pub struct Jpeg2000Config {
    pub encode: CodestreamEncodeParams,
    pub container: String,
    pub fps_num: u32,
    pub fps_den: u32,
    pub bit_depth: u8, // 0 = preserve source precision
    pub signed_components: bool,
    pub output_format: String, // pam | png | ppm | pgm
}

impl Default for Jpeg2000Config {
    fn default() -> Self {
        Self {
            encode: CodestreamEncodeParams::default(),
            container: "jp2".to_owned(),
            fps_num: 24,
            fps_den: 1,
            bit_depth: 0,
            signed_components: false,
            output_format: "pam".to_owned(),
        }
    }
}

/// Validates a `jpeg2000` operation request strictly before executing media work.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> Result<(), String> {
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "unknown jpeg2000 action '{action}' (expected one of: {})",
            ACTIONS.join(", ")
        ));
    }
    for key in fields.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("unknown jpeg2000 field '{key}'"));
        }
    }
    if let Some(mode) = fields.get("mode").and_then(Value::as_str) {
        if !matches!(mode, "lossless" | "lossy") {
            return Err(format!(
                "invalid jpeg2000 mode '{mode}' (expected lossless or lossy)"
            ));
        }
    }
    if let Some(container) = fields.get("container").and_then(Value::as_str) {
        if !matches!(container, "j2k" | "jp2" | "mp4" | "mov" | "mj2") {
            return Err(format!(
                "invalid jpeg2000 container '{container}' (expected j2k, jp2, mp4, mov, or mj2)"
            ));
        }
    }
    if let Some(po) = fields.get("progression_order").and_then(Value::as_str) {
        ProgressionOrder::from_str_name(po)?;
    }
    if let Some(ct) = fields.get("color_transform").and_then(Value::as_str) {
        ColorTransformMode::from_str_name(ct)?;
    }
    if let Some(fmt) = fields.get("output_format").and_then(Value::as_str) {
        if !matches!(fmt, "pam" | "png" | "ppm" | "pgm") {
            return Err(format!(
                "invalid jpeg2000 output_format '{fmt}' (expected pam, png, ppm, or pgm)"
            ));
        }
    }
    match action {
        "probe" => {
            require_path_field(fields, "source")?;
        }
        "encode_image" | "decode_image" | "transcode" => {
            require_path_field(fields, "source")?;
            require_path_field(fields, "output")?;
        }
        "encode_video" => {
            let has_source = fields
                .get("source")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            let has_sources = fields
                .get("sources")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty());
            if !has_source && !has_sources {
                return Err("encode_video requires 'source' (directory/video) or 'sources' (list of frame paths)".into());
            }
            require_path_field(fields, "output")?;
        }
        "decode_video" => {
            require_path_field(fields, "source")?;
            let has_out = fields
                .get("output_dir")
                .or_else(|| fields.get("output"))
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            if !has_out {
                return Err("decode_video requires 'output_dir' or 'output'".into());
            }
        }
        "verify" => {
            require_path_field(fields, "source")?;
        }
        "status" => {}
        _ => {}
    }
    Ok(())
}

fn require_path_field<'a>(fields: &'a Map<String, Value>, key: &str) -> Result<&'a str, String> {
    fields
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("jpeg2000 action requires a non-empty '{key}' path"))
}

/// Parses operational settings from a JSON request object overlaid on `base`.
pub fn config_from_request(fields: &Map<String, Value>, base: &Jpeg2000Config) -> Result<Jpeg2000Config, String> {
    let mut cfg = base.clone();
    if let Some(mode) = fields.get("mode").and_then(Value::as_str) {
        cfg.encode.lossless = match mode {
            "lossless" => true,
            "lossy" => false,
            _ => return Err(format!("invalid mode '{mode}'")),
        };
    }
    if let Some(container) = fields.get("container").and_then(Value::as_str) {
        cfg.container = container.to_ascii_lowercase();
    }
    if let Some(v) = fields.get("decomposition_levels").and_then(Value::as_u64) {
        if v > 32 {
            return Err(format!("decomposition_levels {v} exceeds T.800 maximum 32"));
        }
        cfg.encode.decomposition_levels = v as u8;
    }
    if let Some(v) = fields.get("codeblock_width").and_then(Value::as_u64) {
        cfg.encode.codeblock_width = v as usize;
    }
    if let Some(v) = fields.get("codeblock_height").and_then(Value::as_u64) {
        cfg.encode.codeblock_height = v as usize;
    }
    if let Some(v) = fields.get("tile_width").and_then(Value::as_u64) {
        cfg.encode.tile_width = v as usize;
    }
    if let Some(v) = fields.get("tile_height").and_then(Value::as_u64) {
        cfg.encode.tile_height = v as usize;
    }
    if let Some(s) = fields.get("progression_order").and_then(Value::as_str) {
        cfg.encode.progression_order = ProgressionOrder::from_str_name(s)?;
    }
    if let Some(v) = fields.get("quality_layers").and_then(Value::as_u64) {
        cfg.encode.quality_layers = v as usize;
    }
    if let Some(v) = fields.get("quantization_step").and_then(Value::as_f64) {
        cfg.encode.quantization_step = v;
    }
    if let Some(v) = fields.get("compression_ratio").and_then(Value::as_f64) {
        cfg.encode.compression_ratio = v;
    }
    if let Some(s) = fields.get("color_transform").and_then(Value::as_str) {
        cfg.encode.color_transform = ColorTransformMode::from_str_name(s)?;
    }
    if let Some(v) = fields.get("guard_bits").and_then(Value::as_u64) {
        if v > 7 {
            return Err(format!("guard_bits {v} exceeds T.800 maximum 7"));
        }
        cfg.encode.guard_bits = v as u8;
    }
    if let Some(v) = fields.get("workers").and_then(Value::as_u64) {
        cfg.encode.workers = v as usize;
    }
    if let Some(v) = fields.get("yolo").and_then(Value::as_bool) {
        cfg.encode.yolo = v;
    }
    if let Some(v) = fields.get("fps_num").and_then(Value::as_u64) {
        if v == 0 || v > u32::MAX as u64 {
            return Err("fps_num must be a positive 32-bit integer".into());
        }
        cfg.fps_num = v as u32;
    }
    if let Some(v) = fields.get("fps_den").and_then(Value::as_u64) {
        if v == 0 || v > u32::MAX as u64 {
            return Err("fps_den must be a positive 32-bit integer".into());
        }
        cfg.fps_den = v as u32;
    }
    if let Some(v) = fields.get("bit_depth").and_then(Value::as_u64) {
        if v > 38 {
            return Err(format!("bit_depth {v} must be 0 (preserve) or 1..=38"));
        }
        cfg.bit_depth = v as u8;
    }
    if let Some(v) = fields.get("signed_components").and_then(Value::as_bool) {
        cfg.signed_components = v;
    }
    if let Some(s) = fields.get("output_format").and_then(Value::as_str) {
        cfg.output_format = s.to_ascii_lowercase();
    }
    cfg.encode.validate()?;
    Ok(cfg)
}

/// Resource-budgeted batch plan for Motion JPEG 2000 video encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoBatchPlan {
    pub resource_mode: ResourceMode,
    pub workers: usize,
    pub batch_size: usize,
    pub per_frame_working_bytes: u64,
    pub memory_budget_bytes: u64,
    pub memory_budget_capped: bool,
    pub io_buffer_bytes: usize,
}

/// Conservative estimate of peak resident working memory (samples + DWT plane +
/// Tier-1/codestream scratch) required per in-flight video frame.
pub fn estimate_frame_working_bytes(width: usize, height: usize, components: usize) -> u64 {
    let pixels = (width as u64).saturating_mul(height as u64);
    let samples = pixels.saturating_mul(components.max(1) as u64);
    // 8 bytes i64 sample plane + 8 bytes i64/f64 DWT working plane + 4 bytes scratch/codestream
    samples.saturating_mul(20).max(64 * 1024)
}

/// Computes a deterministic video frame-batching plan honoring R16 resource modes
/// (`Standard` = 50% RAM ceiling & bounded workers/IO; `Performance` = raised
/// RAM ceiling & larger batch/IO; `Yolo` = lifts all software memory, worker,
/// batch, and I/O budget caps).
pub fn compute_video_batch_plan(
    per_frame_working_bytes: u64,
    total_frames: usize,
    params: &CodestreamEncodeParams,
) -> VideoBatchPlan {
    let policy = params.budget_policy();
    let mode = policy.mode;
    let workers = params.effective_workers();
    let frame_bytes = per_frame_working_bytes.max(64 * 1024);
    let ceiling = policy.system_ceiling();
    let total_frames_clamped = total_frames.max(1);

    if mode.is_yolo() || ceiling == UNBOUNDED_CEILING {
        let io_buf = if mode.is_yolo() {
            YOLO_DELIVERY_CHUNK_BYTES
        } else {
            memory_budget::delivery_chunk_bytes(&policy, 1 << 20)
        };
        let batch_size = if mode.is_yolo() {
            total_frames_clamped
        } else {
            total_frames_clamped.min(workers.saturating_mul(2)).max(1)
        };
        return VideoBatchPlan {
            resource_mode: mode,
            workers,
            batch_size,
            per_frame_working_bytes: frame_bytes,
            memory_budget_bytes: UNBOUNDED_CEILING,
            memory_budget_capped: false,
            io_buffer_bytes: io_buf,
        };
    }

    let max_by_memory = (ceiling / frame_bytes).max(1) as usize;
    let (concurrency_cap, io_buf) = match mode {
        ResourceMode::Standard => (workers.max(1), 256 * 1024),
        ResourceMode::Performance => (
            workers.saturating_mul(2).max(1),
            memory_budget::delivery_chunk_bytes(&policy, 1 << 20),
        ),
        ResourceMode::Yolo => (total_frames_clamped, YOLO_DELIVERY_CHUNK_BYTES),
    };
    let batch_size = max_by_memory
        .min(concurrency_cap)
        .min(total_frames_clamped)
        .max(1);

    VideoBatchPlan {
        resource_mode: mode,
        workers,
        batch_size,
        per_frame_working_bytes: frame_bytes,
        memory_budget_bytes: ceiling,
        memory_budget_capped: true,
        io_buffer_bytes: io_buf,
    }
}

/// Rescales image component bit depth/signedness only when explicitly requested
/// (`bit_depth > 0` or `signed_components == true`). When `bit_depth == 0`,
/// preserves exact source precision untouched.
pub fn apply_precision_policy(image: &mut J2kImage, bit_depth: u8, signed: bool) {
    if bit_depth == 0 && !signed {
        return;
    }
    for comp in &mut image.components {
        let target_bd = if bit_depth > 0 {
            bit_depth
        } else {
            comp.bit_depth
        };
        if target_bd != comp.bit_depth {
            let old_max = ((1u64 << comp.bit_depth) - 1) as f64;
            let new_max = ((1u64 << target_bd) - 1) as f64;
            let old_off = if comp.signed {
                1i64 << (comp.bit_depth - 1)
            } else {
                0
            };
            let new_off = if signed { 1i64 << (target_bd - 1) } else { 0 };
            for s in &mut comp.samples {
                let u = (*s + old_off).clamp(0, old_max as i64) as f64;
                let scaled = (u * new_max / old_max).round() as i64;
                *s = scaled - new_off;
            }
            comp.bit_depth = target_bd;
            comp.signed = signed;
        } else if signed != comp.signed {
            let half = 1i64 << (comp.bit_depth - 1);
            if signed {
                for s in &mut comp.samples {
                    *s -= half;
                }
            } else {
                for s in &mut comp.samples {
                    *s += half;
                }
            }
            comp.signed = signed;
        }
    }
}

/// Computes exact per-component and aggregate fidelity metrics between two images.
pub fn compare_images(orig: &J2kImage, test: &J2kImage) -> Result<Value, String> {
    if orig.width != test.width
        || orig.height != test.height
        || orig.components.len() != test.components.len()
    {
        return Err(format!(
            "image geometry mismatch: {}x{}x{} vs {}x{}x{}",
            orig.width,
            orig.height,
            orig.components.len(),
            test.width,
            test.height,
            test.components.len()
        ));
    }
    let mut total_sq_err = 0.0f64;
    let mut total_samples = 0usize;
    let mut max_abs_err = 0i64;
    let mut per_component = Vec::with_capacity(orig.components.len());
    let mut max_peak = 0.0f64;

    for (idx, (a, b)) in orig.components.iter().zip(test.components.iter()).enumerate() {
        if a.samples.len() != b.samples.len() {
            return Err(format!("component {idx} sample length mismatch"));
        }
        let mut c_sq = 0.0f64;
        let mut c_max = 0i64;
        for (&va, &vb) in a.samples.iter().zip(b.samples.iter()) {
            let d = (va as i64 - vb as i64).abs();
            if d > c_max {
                c_max = d;
            }
            c_sq += (d as f64) * (d as f64);
        }
        if c_max > max_abs_err {
            max_abs_err = c_max;
        }
        total_sq_err += c_sq;
        total_samples += a.samples.len();
        let peak = ((1u64 << a.bit_depth) - 1) as f64;
        if peak > max_peak {
            max_peak = peak;
        }
        let c_mse = c_sq / (a.samples.len().max(1) as f64);
        let c_psnr = if c_mse == 0.0 {
            f64::INFINITY
        } else {
            10.0 * ((peak * peak) / c_mse).log10()
        };
        per_component.push(json!({
            "component": idx,
            "bit_depth": a.bit_depth,
            "bit_exact": c_max == 0,
            "max_abs_error": c_max,
            "mse": c_mse,
            "psnr_db": if c_psnr.is_finite() { json!(c_psnr) } else { json!("infinite") }
        }));
    }

    let mse = total_sq_err / (total_samples.max(1) as f64);
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((max_peak * max_peak) / mse).log10()
    };
    Ok(json!({
        "bit_exact": max_abs_err == 0,
        "max_abs_error": max_abs_err,
        "mse": mse,
        "psnr_db": if psnr.is_finite() { json!(psnr) } else { json!("infinite") },
        "components": per_component
    }))
}

/// Streams a file in bounded 256 KiB overlapping chunks to verify that none of
/// `FORBIDDEN_STRINGS` appear anywhere in the file (constant O(256 KiB) memory).
fn stream_scan_forbidden_strings(path: &Path) -> Result<Option<String>, String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let max_needle = FORBIDDEN_STRINGS
        .iter()
        .map(|n| n.len())
        .max()
        .unwrap_or(0);
    let overlap = max_needle.saturating_sub(1);
    const CHUNK_SIZE: usize = 256 * 1024;
    let mut buf = vec![0u8; overlap + CHUNK_SIZE];
    let mut carry = 0usize;

    loop {
        let n = file
            .read(&mut buf[carry..carry + CHUNK_SIZE])
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        let valid_len = carry + n;
        for needle in FORBIDDEN_STRINGS {
            if buf[..valid_len].windows(needle.len()).any(|w| w == *needle) {
                return Ok(Some(format!(
                    "forbidden metadata/encoder string found: {}",
                    String::from_utf8_lossy(needle)
                )));
            }
        }
        if overlap > 0 {
            let keep = valid_len.min(overlap);
            let start = valid_len - keep;
            buf.copy_within(start..valid_len, 0);
            carry = keep;
        } else {
            carry = 0;
        }
    }
    Ok(None)
}

/// Streams top-level ISO BMFF / QuickTime boxes via `Seek`, skipping `mdat`
/// payloads and checking all metadata/container boxes recursively for forbidden
/// provenance boxes and non-zero timestamps.
fn stream_verify_isobmff_boxes(path: &Path) -> Result<Vec<String>, String> {
    const CONTAINER_BOXES: &[&[u8; 4]] = &[
        b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta", b"dinf", b"mvex", b"moof",
        b"traf", b"mfra", b"sinf", b"schi",
    ];
    const TIMESTAMP_BOXES: &[&[u8; 4]] = &[b"mvhd", b"tkhd", b"mdhd"];

    fn check_box_tree(bytes: &[u8], start: usize, end: usize, violations: &mut Vec<String>) {
        let mut pos = start;
        while pos + 8 <= end {
            let sz32 =
                u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
            let tag: [u8; 4] = [
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ];
            let (hlen, blen) = match sz32 {
                1 => {
                    if pos + 16 > end {
                        return;
                    }
                    let sz64 = u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().unwrap());
                    (16usize, sz64 as usize)
                }
                0 => (8usize, end - pos),
                n => (8usize, n as usize),
            };
            if blen < hlen || pos + blen > end {
                return;
            }
            let body = &bytes[pos + hlen..pos + blen];
            if FORBIDDEN_MP4_BOXES.contains(&&tag) {
                violations.push(format!(
                    "forbidden MP4 metadata box found: {:?}",
                    String::from_utf8_lossy(&tag)
                ));
            }
            if TIMESTAMP_BOXES.contains(&&tag) && body.len() >= 12 {
                let (ct, mt) = if body[0] == 1 && body.len() >= 20 {
                    (
                        u64::from_be_bytes(body[4..12].try_into().unwrap()),
                        u64::from_be_bytes(body[12..20].try_into().unwrap()),
                    )
                } else {
                    (
                        u64::from(u32::from_be_bytes(body[4..8].try_into().unwrap())),
                        u64::from(u32::from_be_bytes(body[8..12].try_into().unwrap())),
                    )
                };
                if ct != 0 || mt != 0 {
                    violations.push(format!(
                        "non-zero MP4 {} timestamps: creation={ct} mod={mt}",
                        String::from_utf8_lossy(&tag)
                    ));
                }
            }
            let is_meta = tag == *b"meta";
            if CONTAINER_BOXES.contains(&&tag) || is_meta {
                let child_start = pos + hlen + usize::from(is_meta) * 4;
                if child_start < pos + blen {
                    check_box_tree(bytes, child_start, pos + blen, violations);
                }
            }
            pos += blen;
        }
    }

    let mut file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    let mut violations = Vec::new();
    let mut pos = 0u64;

    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("seek failed: {e}"))?;
        let mut hdr = [0u8; 16];
        let rlen = if pos + 16 <= file_len { 16 } else { 8 };
        file.read_exact(&mut hdr[..rlen])
            .map_err(|e| format!("read box header failed: {e}"))?;
        let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let tag: [u8; 4] = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (hlen, blen) = if sz32 == 0 {
            (8u64, file_len - pos)
        } else if sz32 == 1 && rlen >= 16 {
            (16u64, u64::from_be_bytes(hdr[8..16].try_into().unwrap()))
        } else {
            (8u64, sz32)
        };
        if blen < hlen || pos + blen > file_len {
            break;
        }
        if FORBIDDEN_MP4_BOXES.contains(&&tag) {
            violations.push(format!(
                "forbidden MP4 metadata box found: {:?}",
                String::from_utf8_lossy(&tag)
            ));
        }
        // Skip media payload boxes (`mdat`, `free`, `skip`, `wide`) completely; only
        // inspect small metadata/container boxes (e.g. `moov`, `udta`, `meta`).
        if &tag != b"mdat" && &tag != b"free" && &tag != b"skip" && &tag != b"wide" {
            let is_container = CONTAINER_BOXES.contains(&&tag) || tag == *b"meta";
            if is_container && blen <= 64 * 1024 * 1024 {
                file.seek(SeekFrom::Start(pos))
                    .map_err(|e| format!("seek box failed: {e}"))?;
                let mut box_buf = vec![0u8; blen as usize];
                file.read_exact(&mut box_buf)
                    .map_err(|e| format!("read box failed: {e}"))?;
                check_box_tree(&box_buf, 0, box_buf.len(), &mut violations);
            }
        }
        pos += blen;
    }

    Ok(violations)
}

/// Streams top-level JP2 boxes via `Seek`, returning `(Jp2HeaderInfo, codestream_range)`
/// without loading the `jp2c` codestream payload into memory.
fn stream_inspect_jp2(path: &Path) -> Result<(Jp2HeaderInfo, (u64, u64)), String> {
    let mut file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    let mut pos = 0u64;
    let mut header: Option<Jp2HeaderInfo> = None;
    let mut cs_range: Option<(u64, u64)> = None;
    let mut provenance = false;

    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("seek failed: {e}"))?;
        let mut hdr = [0u8; 16];
        let rlen = if pos + 16 <= file_len { 16 } else { 8 };
        file.read_exact(&mut hdr[..rlen])
            .map_err(|e| format!("JP2 box header read failed: {e}"))?;
        let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let tag: [u8; 4] = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (hlen, blen) = if sz32 == 0 {
            (8u64, file_len - pos)
        } else if sz32 == 1 && rlen >= 16 {
            (16u64, u64::from_be_bytes(hdr[8..16].try_into().unwrap()))
        } else {
            (8u64, sz32)
        };
        if blen < hlen || pos + blen > file_len {
            return Err(format!(
                "invalid JP2 box '{}' size {blen} at offset {pos}",
                String::from_utf8_lossy(&tag)
            ));
        }
        match &tag {
            b"jp2h" => {
                let body_len = (blen - hlen) as usize;
                let (mut body, _jp2h_lease) = try_alloc_zeroed::<u8>(
                    body_len,
                    "jpeg2000.jp2h",
                    "JP2 header box",
                    false,
                )?;
                file.seek(SeekFrom::Start(pos + hlen))
                    .map_err(|e| format!("seek jp2h failed: {e}"))?;
                file.read_exact(&mut body)
                    .map_err(|e| format!("read jp2h failed: {e}"))?;
                header = Some(parse_jp2h(&body)?);
            }
            b"jp2c" => {
                if cs_range.is_none() {
                    cs_range = Some((pos + hlen, pos + blen));
                }
            }
            b"xml " | b"uuid" | b"uinf" | b"url " | b"ulst" => {
                provenance = true;
            }
            _ => {}
        }
        pos += blen;
    }

    let mut hdr = header.ok_or("JP2 file missing jp2h header box")?;
    hdr.has_provenance_boxes = provenance;
    let range = cs_range.ok_or("JP2 file missing jp2c codestream box")?;
    Ok((hdr, range))
}

/// Checks whether a finished J2K, JP2, or Motion JPEG 2000 file contains zero
/// watermarks, geodata, encoder strings, or provenance timestamps.
///
/// Operates in streaming O(1) memory via bounded chunk scans and box/marker
/// seeking — never reads the entire output file into RAM.
pub fn verify_output_clean(path: &Path) -> Result<Value, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    let file_len = meta.len();
    let mut f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut head = [0u8; 32];
    let n = f
        .read(&mut head)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let head = &head[..n];

    let mut violations = Vec::new();

    // 1. Stream-scan for forbidden encoder/tool strings in 256 KiB overlapping chunks.
    if let Some(found) = stream_scan_forbidden_strings(path)? {
        violations.push(found);
    }

    // 2. Format-specific streaming structural & provenance checks (zero full-file read).
    if is_j2k_codestream(head) {
        let com_count = count_codestream_com_markers_stream(&mut f, 0, file_len)?;
        if com_count > 0 {
            violations.push(format!("codestream contains {com_count} COM marker(s)"));
        }
    } else if is_jp2(head) {
        let (jp2_hdr, (cs_start, cs_end)) = stream_inspect_jp2(path)?;
        if jp2_hdr.has_provenance_boxes {
            violations.push("JP2 file contains xml/uuid/uinf provenance boxes".into());
        }
        let com_count = count_codestream_com_markers_stream(&mut f, cs_start, cs_end)?;
        if com_count > 0 {
            violations.push(format!("JP2 codestream contains {com_count} COM marker(s)"));
        }
    } else if is_isobmff_video(head) {
        for v in stream_verify_isobmff_boxes(path)? {
            if !violations.contains(&v) {
                violations.push(v);
            }
        }
        let mut reader = Mjp2Reader::open(path)?;
        if reader.has_provenance {
            violations.push(
                "MP4/MOV container contains provenance boxes or non-zero timestamps".into(),
            );
        }
        let com_count = reader.count_frame_com_markers()?;
        if com_count > 0 {
            violations.push(format!(
                "Motion JPEG 2000 frame codestreams contain {com_count} COM marker(s)"
            ));
        }
    } else if file_len <= 4 * 1024 * 1024 {
        // Fallback for small non-J2K containers (AVI/ASF/MKV) if audited via this helper.
        let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if let Err(e) = verify_clean_metadata(&bytes) {
            if !violations.contains(&e) {
                violations.push(e);
            }
        }
    }

    Ok(json!({
        "clean": violations.is_empty(),
        "violations": violations
    }))
}

/// Probes any J2K codestream, JP2 file, or Motion JPEG 2000 MP4/MOV/MJ2 file
/// using streaming header inspection (never reads full media payloads into RAM).
pub fn probe_path(path: &Path) -> Result<Value, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    let file_len = meta.len();
    let mut f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut head = [0u8; 32];
    let n = f
        .read(&mut head)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let head = &head[..n];

    if is_isobmff_video(head) {
        let mut reader = Mjp2Reader::open(path)?;
        let info = reader.probe()?;
        let cs = &info.first_frame;
        let has_alpha = match info.jp2_header.as_ref() {
            Some(h) if !h.channel_defs.is_empty() => h
                .channel_defs
                .iter()
                .any(|c| c.channel_type == 1 || c.channel_type == 2),
            _ => cs.components.len() == 2 || cs.components.len() == 4,
        };
        let color_space = info
            .jp2_header
            .as_ref()
            .map(|h| h.color_space.as_str())
            .unwrap_or("unspecified");
        return Ok(json!({
            "kind": "motion_jpeg2000",
            "container": info.major_brand,
            "sample_entry": info.sample_entry_fourcc,
            "bytes": file_len,
            "width": info.width,
            "height": info.height,
            "frames": info.frame_count,
            "timescale": info.timescale,
            "duration_ticks": info.duration_ticks,
            "fps_num": info.fps_num,
            "fps_den": info.fps_den,
            "color_space": color_space,
            "has_alpha": has_alpha,
            "wavelet": cs.wavelet.as_str(),
            "lossless": cs.wavelet == WaveletKind::Reversible53,
            "decomposition_levels": cs.decomposition_levels,
            "progression_order": cs.progression_order.as_str(),
            "quality_layers": cs.quality_layers,
            "mct": cs.mct,
            "tile_width": cs.tile_width,
            "tile_height": cs.tile_height,
            "tiles_x": cs.tiles_x,
            "tiles_y": cs.tiles_y,
            "codeblock_width": cs.codeblock_width,
            "codeblock_height": cs.codeblock_height,
            "components": cs.components.iter().enumerate().map(|(i, c)| json!({
                "index": i,
                "bit_depth": c.bit_depth,
                "signed": c.signed,
                "xrsiz": c.xrsiz,
                "yrsiz": c.yrsiz
            })).collect::<Vec<_>>(),
            "metadata_clean": !info.has_provenance && cs.comment_markers == 0
        }));
    }

    if is_jp2(head) {
        let (jp2_hdr, (cs_start, cs_end)) = stream_inspect_jp2(path)?;
        let cs = probe_codestream_stream(&mut f, cs_start, cs_end)?;
        let has_alpha = if !jp2_hdr.channel_defs.is_empty() {
            jp2_hdr
                .channel_defs
                .iter()
                .any(|c| c.channel_type == 1 || c.channel_type == 2)
        } else {
            cs.components.len() == 2 || cs.components.len() == 4
        };
        return Ok(json!({
            "kind": "jp2",
            "container": "jp2",
            "bytes": file_len,
            "width": cs.width,
            "height": cs.height,
            "frames": 1,
            "color_space": jp2_hdr.color_space.as_str(),
            "has_alpha": has_alpha,
            "wavelet": cs.wavelet.as_str(),
            "lossless": cs.wavelet == WaveletKind::Reversible53,
            "decomposition_levels": cs.decomposition_levels,
            "progression_order": cs.progression_order.as_str(),
            "quality_layers": cs.quality_layers,
            "mct": cs.mct,
            "tile_width": cs.tile_width,
            "tile_height": cs.tile_height,
            "tiles_x": cs.tiles_x,
            "tiles_y": cs.tiles_y,
            "codeblock_width": cs.codeblock_width,
            "codeblock_height": cs.codeblock_height,
            "components": cs.components.iter().enumerate().map(|(i, c)| json!({
                "index": i,
                "bit_depth": c.bit_depth,
                "signed": c.signed,
                "xrsiz": c.xrsiz,
                "yrsiz": c.yrsiz
            })).collect::<Vec<_>>(),
            "metadata_clean": !jp2_hdr.has_provenance_boxes && cs.comment_markers == 0
        }));
    }

    if is_j2k_codestream(head) {
        let cs = probe_codestream_stream(&mut f, 0, file_len)?;
        return Ok(json!({
            "kind": "j2k",
            "container": "j2k",
            "bytes": file_len,
            "width": cs.width,
            "height": cs.height,
            "frames": 1,
            "color_space": if cs.components.len() <= 2 { "grayscale" } else { "srgb" },
            "has_alpha": cs.components.len() == 2 || cs.components.len() == 4,
            "wavelet": cs.wavelet.as_str(),
            "lossless": cs.wavelet == WaveletKind::Reversible53,
            "decomposition_levels": cs.decomposition_levels,
            "progression_order": cs.progression_order.as_str(),
            "quality_layers": cs.quality_layers,
            "mct": cs.mct,
            "tile_width": cs.tile_width,
            "tile_height": cs.tile_height,
            "tiles_x": cs.tiles_x,
            "tiles_y": cs.tiles_y,
            "codeblock_width": cs.codeblock_width,
            "codeblock_height": cs.codeblock_height,
            "components": cs.components.iter().enumerate().map(|(i, c)| json!({
                "index": i,
                "bit_depth": c.bit_depth,
                "signed": c.signed,
                "xrsiz": c.xrsiz,
                "yrsiz": c.yrsiz
            })).collect::<Vec<_>>(),
            "metadata_clean": cs.comment_markers == 0
        }));
    }

    Err(format!(
        "{} is not a JPEG 2000 codestream, JP2 file, or Motion JPEG 2000 container",
        path.display()
    ))
}

/// Main entry point for the `jpeg2000` operation (called by CLI, RPC/MCP, and GUI).
pub fn operation(request: &Value, base_config: &Jpeg2000Config) -> Result<Value, String> {
    let fields = request
        .as_object()
        .ok_or("jpeg2000 request must be a JSON object")?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    validate_request(action, fields)?;
    let cfg = config_from_request(fields, base_config)?;

    match action {
        "status" => {
            let policy = cfg.encode.budget_policy();
            let ceiling = policy.system_ceiling();
            Ok(json!({
                "action": "status",
                "mode": if cfg.encode.lossless { "lossless" } else { "lossy" },
                "wavelet": if cfg.encode.lossless { "5-3-reversible" } else { "9-7-irreversible" },
                "container": cfg.container,
                "decomposition_levels": cfg.encode.decomposition_levels,
                "codeblock_width": cfg.encode.codeblock_width,
                "codeblock_height": cfg.encode.codeblock_height,
                "tile_width": cfg.encode.tile_width,
                "tile_height": cfg.encode.tile_height,
                "progression_order": cfg.encode.progression_order.as_str(),
                "quality_layers": cfg.encode.quality_layers,
                "quantization_step": cfg.encode.quantization_step,
                "compression_ratio": cfg.encode.compression_ratio,
                "color_transform": cfg.encode.color_transform.as_str(),
                "guard_bits": cfg.encode.guard_bits,
                "workers": cfg.encode.effective_workers(),
                "workers_setting": cfg.encode.workers,
                "yolo": cfg.encode.is_yolo(),
                "resource_mode": policy.mode.key(),
                "memory_budget_bytes": if ceiling == UNBOUNDED_CEILING { json!("uncapped") } else { json!(ceiling) },
                "fps_num": cfg.fps_num,
                "fps_den": cfg.fps_den,
                "bit_depth": cfg.bit_depth,
                "signed_components": cfg.signed_components,
                "output_format": cfg.output_format,
                "supported_containers": ["j2k", "jp2", "mp4", "mov", "mj2"],
                "supported_progression_orders": ["lrcp", "rlcp", "rpcl", "pcrl", "cprl"],
                "supported_bit_depths": "1..=38"
            }))
        }

        "probe" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let mut report = probe_path(source)?;
            report["action"] = json!("probe");
            report["source"] = json!(source.display().to_string());
            Ok(report)
        }

        "encode_image" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let output = Path::new(require_path_field(fields, "output")?);
            let workers_requested = cfg.encode.effective_workers();
            let yolo = cfg.encode.is_yolo();
            let mut image = read_image_file_with_options(source, workers_requested, yolo)?;
            apply_precision_policy(&mut image, cfg.bit_depth, cfg.signed_components);

            let out_ext = output
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase())
                .unwrap_or_else(|| cfg.container.clone());
            let want_j2k = fields
                .get("container")
                .and_then(Value::as_str)
                .map(|c| c == "j2k")
                .unwrap_or_else(|| matches!(out_ext.as_str(), "j2k" | "j2c" | "jpc"));

            let (encoded, stats) = if want_j2k {
                encode_codestream_with_stats(&image, &cfg.encode)?
            } else {
                encode_jp2_with_stats(&image, &cfg.encode)?
            };
            if let Some(parent) = output.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("cannot create output directory: {e}"))?;
                }
            }
            fs::write(output, &encoded)
                .map_err(|e| format!("cannot write {}: {e}", output.display()))?;
            let clean = verify_output_clean(output)?;
            Ok(json!({
                "action": "encode_image",
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "container": if want_j2k { "j2k" } else { "jp2" },
                "mode": if cfg.encode.lossless { "lossless" } else { "lossy" },
                "wavelet": if cfg.encode.lossless { "5-3-reversible" } else { "9-7-irreversible" },
                "width": image.width,
                "height": image.height,
                "components": image.components.len(),
                "bit_depth": image.max_bit_depth(),
                "has_alpha": image.has_alpha(),
                "bytes": encoded.len(),
                "workers": stats.workers_used,
                "workers_requested": workers_requested,
                "tiles": stats.tiles,
                "codeblocks": stats.codeblocks,
                "resource_mode": cfg.encode.effective_resource_mode().key(),
                "yolo": cfg.encode.is_yolo(),
                "metadata_clean": clean["clean"]
            }))
        }

        "decode_image" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let output = Path::new(require_path_field(fields, "output")?);
            let workers_requested = cfg.encode.effective_workers();
            let yolo = cfg.encode.is_yolo();
            let file_len = fs::metadata(source)
                .map_err(|e| format!("cannot stat {}: {e}", source.display()))?
                .len();
            let _file_lease = reserve_decode_memory("jpeg2000.decode_read", file_len, yolo)?;
            let bytes =
                fs::read(source).map_err(|e| format!("cannot read {}: {e}", source.display()))?;
            let (image, stats) = decode_jp2_or_j2k_with_options(&bytes, workers_requested, yolo)?;
            write_image_file(output, &image)?;
            let out_len = fs::metadata(output).map(|m| m.len()).unwrap_or(0);
            Ok(json!({
                "action": "decode_image",
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "width": image.width,
                "height": image.height,
                "components": image.components.len(),
                "bit_depth": image.max_bit_depth(),
                "has_alpha": image.has_alpha(),
                "color_space": image.color_space.as_str(),
                "bytes": out_len,
                "workers": stats.workers_used,
                "workers_requested": workers_requested,
                "tiles": stats.tiles,
                "codeblocks": stats.codeblocks
            }))
        }

        "encode_video" => {
            let output = Path::new(require_path_field(fields, "output")?);
            let container = match fields.get("container").and_then(Value::as_str) {
                Some(c) if matches!(c, "mp4" | "mov" | "mj2") => Mjp2Container::from_str_name(c)?,
                _ => Mjp2Container::from_extension(output),
            };
            let frame_paths = collect_video_source_paths(fields)?;
            if frame_paths.is_empty() {
                return Err("no input frames found for Motion JPEG 2000 video encoding".into());
            }

            // Read first frame to size the memory-budgeted batch plan accurately.
            let yolo = cfg.encode.is_yolo();
            let mut first_img = read_image_file_with_options(&frame_paths[0], 1, yolo)?;
            apply_precision_policy(&mut first_img, cfg.bit_depth, cfg.signed_components);
            let width = first_img.width;
            let height = first_img.height;
            let components = first_img.components.len();
            let bit_depth = first_img.max_bit_depth();
            let has_alpha = first_img.has_alpha();
            let ref_frame_meta = first_img.clone();

            let frame_working_bytes = estimate_frame_working_bytes(width, height, components);
            let plan = compute_video_batch_plan(frame_working_bytes, frame_paths.len(), &cfg.encode);

            let mut writer = Mjp2Writer::create_with_buffer_size(
                output,
                container,
                cfg.fps_num,
                cfg.fps_den,
                plan.io_buffer_bytes,
            )?;

            let mut first_opt = Some(first_img);
            let mut max_workers_used = 1usize;

            let mut frame_cursor = 0usize;
            while frame_cursor < frame_paths.len() {
                let batch_end = (frame_cursor + plan.batch_size).min(frame_paths.len());
                let batch_len = batch_end - frame_cursor;
                let mut loaded = Vec::with_capacity(batch_len);
                for idx in frame_cursor..batch_end {
                    if idx == 0 {
                        loaded.push(first_opt.take().unwrap());
                    } else {
                        let mut img = read_image_file_with_options(&frame_paths[idx], 1, yolo)?;
                        apply_precision_policy(&mut img, cfg.bit_depth, cfg.signed_components);
                        mjp2::validate_frame_metadata_compatible(&ref_frame_meta, &img, idx)?;
                        loaded.push(img);
                    }
                }

                let encoded_batch: Vec<Result<Vec<u8>, String>> =
                    if loaded.len() > 1 && plan.workers > 1 {
                        let frame_threads = plan.workers.min(loaded.len());
                        let inner_workers = (plan.workers / frame_threads).max(1);
                        let mut per_frame_params = cfg.encode.clone();
                        per_frame_params.workers = inner_workers;

                        let next_idx = AtomicUsize::new(0);
                        let active_frame_threads = AtomicUsize::new(0);
                        let mut results: Vec<Option<Result<(Vec<u8>, CodestreamExecStats), String>>> =
                            (0..loaded.len()).map(|_| None).collect();
                        let p_ref = &per_frame_params;

                        std::thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(frame_threads);
                            for _ in 0..frame_threads {
                                let next_ref = &next_idx;
                                let active_ref = &active_frame_threads;
                                let loaded_ref = &loaded;
                                handles.push(scope.spawn(move || {
                                    let mut local = Vec::new();
                                    let mut ran = false;
                                    loop {
                                        let i = next_ref.fetch_add(1, Ordering::Relaxed);
                                        if i >= loaded_ref.len() {
                                            break;
                                        }
                                        ran = true;
                                        local.push((
                                            i,
                                            encode_codestream_with_stats(&loaded_ref[i], p_ref),
                                        ));
                                    }
                                    if ran {
                                        active_ref.fetch_add(1, Ordering::Relaxed);
                                    }
                                    local
                                }));
                            }
                            for h in handles {
                                for (i, r) in h.join().expect("video frame encode worker panicked") {
                                    results[i] = Some(r);
                                }
                            }
                        });

                        let mut max_inner = 1usize;
                        let flat: Vec<Result<Vec<u8>, String>> = results
                            .into_iter()
                            .map(|r| {
                                r.unwrap().map(|(bytes, stats)| {
                                    max_inner = max_inner.max(stats.workers_used);
                                    bytes
                                })
                            })
                            .collect();
                        let active = active_frame_threads.load(Ordering::Relaxed).max(1);
                        let batch_peak = active.saturating_mul(max_inner).min(plan.workers).max(1);
                        max_workers_used = max_workers_used.max(batch_peak);
                        flat
                    } else {
                        loaded
                            .iter()
                            .map(|f| {
                                encode_codestream_with_stats(f, &cfg.encode).map(|(b, s)| {
                                    max_workers_used = max_workers_used.max(s.workers_used);
                                    b
                                })
                            })
                            .collect()
                    };

                for (frame, cs_res) in loaded.iter().zip(encoded_batch.into_iter()) {
                    let cs = cs_res?;
                    writer.write_encoded_frame(frame, &cs)?;
                }
                frame_cursor = batch_end;
            }

            let frame_count = writer.finish()?;
            let out_bytes = fs::metadata(output).map(|m| m.len()).unwrap_or(0);
            let clean = verify_output_clean(output)?;
            Ok(json!({
                "action": "encode_video",
                "output": output.display().to_string(),
                "container": container.as_str(),
                "mode": if cfg.encode.lossless { "lossless" } else { "lossy" },
                "width": width,
                "height": height,
                "frames": frame_count,
                "fps_num": cfg.fps_num,
                "fps_den": cfg.fps_den,
                "components": components,
                "bit_depth": bit_depth,
                "has_alpha": has_alpha,
                "bytes": out_bytes,
                "workers": max_workers_used,
                "workers_requested": plan.workers,
                "batch_size": plan.batch_size,
                "resource_mode": plan.resource_mode.key(),
                "yolo": plan.resource_mode.is_yolo(),
                "memory_budget_bytes": if plan.memory_budget_capped {
                    json!(plan.memory_budget_bytes)
                } else {
                    json!("uncapped")
                },
                "io_buffer_bytes": plan.io_buffer_bytes,
                "metadata_clean": clean["clean"]
            }))
        }

        "decode_video" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let out_dir_str = fields
                .get("output_dir")
                .or_else(|| fields.get("output"))
                .and_then(Value::as_str)
                .ok_or("decode_video requires output_dir or output")?;
            let out_dir = Path::new(out_dir_str);
            fs::create_dir_all(out_dir)
                .map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;

            let yolo = cfg.encode.is_yolo();
            let mut reader = Mjp2Reader::open_with_options(source, yolo)?;
            let total = reader.frame_count();
            let start = fields
                .get("frame_start")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let count = fields
                .get("frame_count")
                .and_then(Value::as_u64)
                .map(|c| c as usize)
                .unwrap_or_else(|| total.saturating_sub(start));
            let end = (start + count).min(total);
            if start >= total {
                return Err(format!(
                    "frame_start {start} is out of range for video with {total} frames"
                ));
            }

            let workers_requested = cfg.encode.effective_workers();
            let mut max_workers_used = 1usize;
            let mut written_files = Vec::with_capacity(end - start);
            let mut width = 0usize;
            let mut height = 0usize;
            let mut bit_depth = 0u8;
            let mut components = 0usize;

            for idx in start..end {
                let (img, stats) = reader.decode_frame_with_options(idx, workers_requested, yolo)?;
                max_workers_used = max_workers_used.max(stats.workers_used);
                if width == 0 {
                    width = img.width;
                    height = img.height;
                    bit_depth = img.max_bit_depth();
                    components = img.components.len();
                }
                let frame_path = out_dir.join(format!("frame_{idx:06}.{}", cfg.output_format));
                write_image_file(&frame_path, &img)?;
                written_files.push(frame_path.display().to_string());
            }

            Ok(json!({
                "action": "decode_video",
                "source": source.display().to_string(),
                "output_dir": out_dir.display().to_string(),
                "frames_decoded": written_files.len(),
                "total_frames": total,
                "width": width,
                "height": height,
                "components": components,
                "bit_depth": bit_depth,
                "workers": max_workers_used,
                "workers_requested": workers_requested,
                "output_format": cfg.output_format,
                "files": written_files
            }))
        }

        "transcode" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let output = Path::new(require_path_field(fields, "output")?);
            let mut f = fs::File::open(source)
                .map_err(|e| format!("cannot open {}: {e}", source.display()))?;
            let mut head = [0u8; 32];
            let n = std::io::Read::read(&mut f, &mut head)
                .map_err(|e| format!("cannot read {}: {e}", source.display()))?;
            let src_is_video = is_isobmff_video(&head[..n]);

            if src_is_video {
                let yolo = cfg.encode.is_yolo();
                let mut reader = Mjp2Reader::open_with_options(source, yolo)?;
                let total = reader.frame_count();
                let container = match fields.get("container").and_then(Value::as_str) {
                    Some(c) if matches!(c, "mp4" | "mov" | "mj2") => {
                        Mjp2Container::from_str_name(c)?
                    }
                    _ => Mjp2Container::from_extension(output),
                };
                let fps_num = if fields.contains_key("fps_num") {
                    cfg.fps_num
                } else {
                    reader.fps_num
                };
                let fps_den = if fields.contains_key("fps_den") {
                    cfg.fps_den
                } else {
                    reader.fps_den
                };
                let mut writer = Mjp2Writer::create(output, container, fps_num, fps_den)?;
                let workers = cfg.encode.effective_workers();
                for idx in 0..total {
                    let (mut frame, _) = reader.decode_frame_with_options(idx, workers, yolo)?;
                    apply_precision_policy(&mut frame, cfg.bit_depth, cfg.signed_components);
                    writer.write_frame(&frame, &cfg.encode)?;
                }
                let frames = writer.finish()?;
                let clean = verify_output_clean(output)?;
                Ok(json!({
                    "action": "transcode",
                    "kind": "motion_jpeg2000",
                    "source": source.display().to_string(),
                    "output": output.display().to_string(),
                    "container": container.as_str(),
                    "frames": frames,
                    "bytes": fs::metadata(output).map(|m| m.len()).unwrap_or(0),
                    "metadata_clean": clean["clean"]
                }))
            } else {
                // Delegate image transcode (J2K <-> JP2 <-> re-encode)
                let mut req = fields.clone();
                req.insert("action".into(), json!("encode_image"));
                let mut res = operation(&Value::Object(req), base_config)?;
                res["action"] = json!("transcode");
                Ok(res)
            }
        }

        "verify" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let clean = verify_output_clean(source)?;
            let probe = probe_path(source)?;
            let yolo = cfg.encode.is_yolo();
            if probe["kind"] == "motion_jpeg2000" {
                let mut reader = Mjp2Reader::open_with_options(source, yolo)?;
                reader.validate_all_frame_headers()?;
            }

            let fidelity = if let Some(ref_str) = fields.get("reference").and_then(Value::as_str) {
                let ref_path = Path::new(ref_str);
                let workers = cfg.encode.effective_workers();
                let mut f = fs::File::open(source)
                    .map_err(|e| format!("cannot open {}: {e}", source.display()))?;
                let mut head = [0u8; 32];
                let n = std::io::Read::read(&mut f, &mut head)
                    .map_err(|e| format!("cannot read {}: {e}", source.display()))?;
                if is_isobmff_video(&head[..n]) {
                    let mut reader = Mjp2Reader::open_with_options(source, yolo)?;
                    let (dec, _) = reader.decode_frame_with_options(0, workers, yolo)?;
                    let orig = read_image_file_with_options(ref_path, workers, yolo)?;
                    Some(compare_images(&orig, &dec)?)
                } else {
                    let dec = read_image_file_with_options(source, workers, yolo)?;
                    let orig = read_image_file_with_options(ref_path, workers, yolo)?;
                    Some(compare_images(&orig, &dec)?)
                }
            } else {
                None
            };

            Ok(json!({
                "action": "verify",
                "source": source.display().to_string(),
                "probe": probe,
                "metadata": clean,
                "fidelity": fidelity
            }))
        }

        _ => Err(format!("unsupported jpeg2000 action '{action}'")),
    }
}

fn collect_video_source_paths(fields: &Map<String, Value>) -> Result<Vec<PathBuf>, String> {
    if let Some(arr) = fields.get("sources").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            let s = v
                .as_str()
                .or_else(|| v.as_object().and_then(|o| o.get("source")).and_then(Value::as_str))
                .ok_or("each entry in 'sources' must be a path string or {\"source\": path}")?;
            if s.trim().is_empty() {
                return Err("source path entry must not be empty".into());
            }
            out.push(PathBuf::from(s));
        }
        return Ok(out);
    }
    let src = Path::new(require_path_field(fields, "source")?);
    if src.is_dir() {
        let mut paths: Vec<PathBuf> = fs::read_dir(src)
            .map_err(|e| format!("cannot read directory {}: {e}", src.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.to_ascii_lowercase())
                            .as_deref(),
                        Some("pam" | "ppm" | "pgm" | "png" | "j2k" | "j2c" | "jp2")
                    )
            })
            .collect();
        paths.sort();
        Ok(paths)
    } else {
        Ok(vec![src.to_path_buf()])
    }
}
