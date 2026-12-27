//! Native pure-Rust JPEG 2000 (ITU-T T.800 / ISO/IEC 15444-1) and Motion
//! JPEG 2000 (ISO/IEC 15444-3) codec, container, and operational surface.
//!
//! Covers:
//! - Lossless 5/3 reversible and lossy 9/7 irreversible encoding and decoding
//! - Raw J2K codestreams, JP2 files, and Motion JPEG 2000 in MP4 / MOV / MJ2
//! - Multiple components, alpha channels (`cdef`), and high bit depths (1..=16)
//! - Clean playback-only output: zero watermarks, geodata, or encoder strings
//! - Runtime-configurable operational parameters across CLI, RPC/MCP, settings, and UI

pub mod codec;
pub mod codestream;
pub mod image_io;
pub mod jp2;
pub mod mjp2;

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::media_pipeline::metadata::verify_clean_metadata;

pub use codec::tier2::ProgressionOrder;
pub use codestream::{
    decode_codestream, encode_codestream, probe_codestream, ChannelRole, CodestreamEncodeParams,
    CodestreamInfo, ColorSpace, ColorTransformMode, Component, J2kImage, WaveletKind,
};
pub use image_io::{read_image_bytes, read_image_file, write_image_file};
pub use jp2::{decode_jp2_or_j2k, encode_jp2, is_j2k_codestream, is_jp2, probe_jp2};
pub use mjp2::{
    encode_frames_to_mjp2, is_isobmff_video, Mjp2Container, Mjp2ProbeInfo, Mjp2Reader, Mjp2Writer,
};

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
        if v > 16 {
            return Err(format!("bit_depth {v} must be 0 (preserve) or 1..=16"));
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
                let u = ((*s as i64) + old_off).clamp(0, old_max as i64) as f64;
                let scaled = (u * new_max / old_max).round() as i64;
                *s = (scaled - new_off) as i32;
            }
            comp.bit_depth = target_bd;
            comp.signed = signed;
        } else if signed != comp.signed {
            let half = 1i32 << (comp.bit_depth - 1);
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

/// Checks whether a finished J2K, JP2, or Motion JPEG 2000 file contains zero
/// watermarks, geodata, encoder strings, or provenance timestamps.
pub fn verify_output_clean(path: &Path) -> Result<Value, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut violations = Vec::new();

    if let Err(e) = verify_clean_metadata(&bytes) {
        violations.push(e);
    }
    if is_j2k_codestream(&bytes) {
        let info = probe_codestream(&bytes)?;
        if info.comment_markers > 0 {
            violations.push(format!(
                "codestream contains {} COM marker(s)",
                info.comment_markers
            ));
        }
    } else if is_jp2(&bytes) {
        let info = probe_jp2(&bytes)?;
        if info.jp2_header.has_provenance_boxes {
            violations.push("JP2 file contains xml/uuid/uinf provenance boxes".into());
        }
        if info.codestream.comment_markers > 0 {
            violations.push(format!(
                "JP2 codestream contains {} COM marker(s)",
                info.codestream.comment_markers
            ));
        }
    } else if is_isobmff_video(&bytes) {
        let mut reader = Mjp2Reader::open(path)?;
        let info = reader.probe()?;
        if info.has_provenance {
            violations.push("MP4/MOV container contains provenance boxes or non-zero timestamps".into());
        }
        if info.first_frame.comment_markers > 0 {
            violations.push("Motion JPEG 2000 frame codestream contains COM markers".into());
        }
    }

    Ok(json!({
        "clean": violations.is_empty(),
        "violations": violations
    }))
}

/// Probes any J2K codestream, JP2 file, or Motion JPEG 2000 MP4/MOV/MJ2 file.
pub fn probe_path(path: &Path) -> Result<Value, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    let mut f = fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut head = [0u8; 32];
    let n = std::io::Read::read(&mut f, &mut head)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let head = &head[..n];

    if is_isobmff_video(head) {
        let mut reader = Mjp2Reader::open(path)?;
        let info = reader.probe()?;
        let cs = &info.first_frame;
        let has_alpha = info
            .jp2_header
            .as_ref()
            .is_some_and(|h| h.channel_defs.iter().any(|c| c.channel_type == 1 || c.channel_type == 2))
            || cs.components.len() == 2
            || cs.components.len() == 4;
        let color_space = info
            .jp2_header
            .as_ref()
            .map(|h| h.color_space.as_str())
            .unwrap_or("unspecified");
        return Ok(json!({
            "kind": "motion_jpeg2000",
            "container": info.major_brand,
            "sample_entry": info.sample_entry_fourcc,
            "bytes": meta.len(),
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

    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if is_jp2(&bytes) {
        let info = probe_jp2(&bytes)?;
        let cs = &info.codestream;
        let has_alpha = info
            .jp2_header
            .channel_defs
            .iter()
            .any(|c| c.channel_type == 1 || c.channel_type == 2)
            || cs.components.len() == 2
            || cs.components.len() == 4;
        return Ok(json!({
            "kind": "jp2",
            "container": "jp2",
            "bytes": bytes.len(),
            "width": cs.width,
            "height": cs.height,
            "frames": 1,
            "color_space": info.jp2_header.color_space.as_str(),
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
            "metadata_clean": !info.jp2_header.has_provenance_boxes && cs.comment_markers == 0
        }));
    }

    if is_j2k_codestream(&bytes) {
        let cs = probe_codestream(&bytes)?;
        return Ok(json!({
            "kind": "j2k",
            "container": "j2k",
            "bytes": bytes.len(),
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
        "status" => Ok(json!({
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
            "yolo": cfg.encode.yolo,
            "fps_num": cfg.fps_num,
            "fps_den": cfg.fps_den,
            "bit_depth": cfg.bit_depth,
            "signed_components": cfg.signed_components,
            "output_format": cfg.output_format,
            "supported_containers": ["j2k", "jp2", "mp4", "mov", "mj2"],
            "supported_progression_orders": ["lrcp", "rlcp", "rpcl", "pcrl", "cprl"],
            "supported_bit_depths": "1..=16"
        })),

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
            let mut image = read_image_file(source, cfg.encode.effective_workers())?;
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

            let encoded = if want_j2k {
                encode_codestream(&image, &cfg.encode)?
            } else {
                encode_jp2(&image, &cfg.encode)?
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
                "workers": cfg.encode.effective_workers(),
                "metadata_clean": clean["clean"]
            }))
        }

        "decode_image" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let output = Path::new(require_path_field(fields, "output")?);
            let bytes =
                fs::read(source).map_err(|e| format!("cannot read {}: {e}", source.display()))?;
            let image = decode_jp2_or_j2k(&bytes, cfg.encode.effective_workers())?;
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
                "bytes": out_len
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

            // Stream frames in bounded batches (preserving precision and avoiding full-video buffering!).
            let mut writer = Mjp2Writer::create(output, container, cfg.fps_num, cfg.fps_den)?;
            let workers = cfg.encode.effective_workers();
            let batch_size = if workers > 1 { workers * 2 } else { 1 };
            let mut per_frame_params = cfg.encode.clone();
            if workers > 1 && frame_paths.len() > 1 {
                per_frame_params.workers = 1;
            }
            let mut width = 0usize;
            let mut height = 0usize;
            let mut components = 0usize;
            let mut bit_depth = 0u8;
            let mut has_alpha = false;

            for batch in frame_paths.chunks(batch_size) {
                let mut loaded = Vec::with_capacity(batch.len());
                for p in batch {
                    let mut img = read_image_file(p, 1)?;
                    apply_precision_policy(&mut img, cfg.bit_depth, cfg.signed_components);
                    if width == 0 {
                        width = img.width;
                        height = img.height;
                        components = img.components.len();
                        bit_depth = img.max_bit_depth();
                        has_alpha = img.has_alpha();
                    }
                    loaded.push(img);
                }

                let encoded_batch: Vec<Result<Vec<u8>, String>> =
                    if loaded.len() > 1 && workers > 1 {
                        let mut results: Vec<Option<Result<Vec<u8>, String>>> =
                            (0..loaded.len()).map(|_| None).collect();
                        let p_ref = &per_frame_params;
                        std::thread::scope(|scope| {
                            let mut handles = Vec::with_capacity(loaded.len());
                            for (i, frame) in loaded.iter().enumerate() {
                                handles.push(scope.spawn(move || (i, encode_codestream(frame, p_ref))));
                            }
                            for h in handles {
                                let (i, r) = h.join().expect("video frame encode worker panicked");
                                results[i] = Some(r);
                            }
                        });
                        results.into_iter().map(|r| r.unwrap()).collect()
                    } else {
                        loaded
                            .iter()
                            .map(|f| encode_codestream(f, &cfg.encode))
                            .collect()
                    };

                for (frame, cs_res) in loaded.iter().zip(encoded_batch.into_iter()) {
                    let cs = cs_res?;
                    writer.write_encoded_frame(frame, &cs)?;
                }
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
                "workers": workers,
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

            let mut reader = Mjp2Reader::open(source)?;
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

            let workers = cfg.encode.effective_workers();
            let mut written_files = Vec::with_capacity(end - start);
            let mut width = 0usize;
            let mut height = 0usize;
            let mut bit_depth = 0u8;
            let mut components = 0usize;

            for idx in start..end {
                let img = reader.decode_frame(idx, workers)?;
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
                let mut reader = Mjp2Reader::open(source)?;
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
                    let mut frame = reader.decode_frame(idx, workers)?;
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

            let fidelity = if let Some(ref_str) = fields.get("reference").and_then(Value::as_str) {
                let ref_path = Path::new(ref_str);
                let workers = cfg.encode.effective_workers();
                let mut f = fs::File::open(source)
                    .map_err(|e| format!("cannot open {}: {e}", source.display()))?;
                let mut head = [0u8; 32];
                let n = std::io::Read::read(&mut f, &mut head)
                    .map_err(|e| format!("cannot read {}: {e}", source.display()))?;
                if is_isobmff_video(&head[..n]) {
                    let mut reader = Mjp2Reader::open(source)?;
                    let dec = reader.decode_frame(0, workers)?;
                    let orig = read_image_file(ref_path, workers)?;
                    Some(compare_images(&orig, &dec)?)
                } else {
                    let dec = read_image_file(source, workers)?;
                    let orig = read_image_file(ref_path, workers)?;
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
