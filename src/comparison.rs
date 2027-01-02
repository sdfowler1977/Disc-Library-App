//! The A/B comparison view: side-by-side, split, difference, and heatmap
//! comparison of two real media inputs with picture quality metrics, built
//! entirely on the product's own decoders and writers.
//!
//! Inputs are still images (PNG or BMP, decoded by the in-tree readers below)
//! or video streams decoded into a seekable, disk-backed picture sequence.
//! Still images contribute one frame. Clips can align by ordinal or presentation time.
//! The five comparison modes place the two pictures side by side, wipe between
//! them at a configurable split position, amplify their pixel difference, or
//! paint a false-colour error heatmap. Quality metrics are computed on the
//! exact decoded pixels before any container padding: MSE, RMSE, PSNR,
//! windowed SSIM, MAE, the maximum pixel delta, and per-channel statistics.
//!
//! Outputs are PNG or BMP still frames written by the in-tree encoders, or
//! comparison videos muxed by [`crate::container_recording`] into MP4, MKV,
//! MOV, TS, FLV, fMP4 or Hybrid MP4. An unsupported output extension is
//! refused before any file is written, so a comparison never lands MP4 bytes
//! under a Matroska name.

use std::borrow::Cow;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::Ordering;

use serde_json::{json, Value};

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingContainer, RecordingVideoCodec,
};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{ResourceMode, UNBOUNDED_CEILING};

type R<T> = Result<T, String>;

/// The comparison views the operation offers.
const MODES: [&str; 5] = [
    "side_by_side",
    "split_horizontal",
    "split_vertical",
    "difference",
    "heatmap",
];

/// The comparison output rate used when both inputs are still images and a
/// video container is asked for.
const STILL_VIDEO_FPS: (u32, u32) = (25, 1);

/// Default mux rate for comparison videos when no explicit bitrate is given.
const VIDEO_BITRATE_KBPS: u32 = 6000;

const VIDEO_CODEC_CHOICES: [&str; 8] = [
    "auto",
    "h264",
    "h264_intra",
    "hevc",
    "prores",
    "prores_hq",
    "prores_lt",
    "prores_proxy",
];
const RATE_CONTROL_CHOICES: [&str; 6] = ["vbr", "cbr", "crf", "cqp", "lossless", "abr"];
const MULTIPASS_CHOICES: [&str; 3] = ["single", "quarter_res", "full_res"];
const PRESET_CHOICES: [&str; 6] = [
    "ultrafast",
    "fast",
    "balanced",
    "quality",
    "max_quality",
    "low_latency",
];
const PROFILE_CHOICES: [&str; 3] = ["baseline", "main", "high"];

#[derive(Clone, Debug)]
struct VideoExportSettings {
    video_codec: RecordingVideoCodec,
    rate_control: String,
    multipass: String,
    video_bitrate_kbps: u32,
    max_bitrate_kbps: Option<u32>,
    qp_crf: u8,
    cfr: Option<bool>,
    output_fps: Option<(u32, u32)>,
    keyframe_interval: Option<u32>,
    preset: String,
    profile: String,
}

fn reduce_fps_ratio(mut num: u32, mut den: u32) -> (u32, u32) {
    let (mut a, mut b) = (num, den);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a > 1 {
        num /= a;
        den /= a;
    }
    (num, den)
}

fn rational_fps_from_f64(fps: f64) -> R<(u32, u32)> {
    if !fps.is_finite() || fps <= 0.0 || fps > f64::from(u32::MAX) {
        return Err("The ab_compare output_fps must be a positive finite frame rate".into());
    }
    for &(approx, num, den) in &[
        (23.976, 24_000u32, 1001u32),
        (29.97, 30_000u32, 1001u32),
        (47.952, 48_000u32, 1001u32),
        (59.94, 60_000u32, 1001u32),
        (119.88, 120_000u32, 1001u32),
    ] {
        if (fps - approx).abs() < 0.002 {
            return Ok((num, den));
        }
    }
    let rounded = fps.round();
    if (fps - rounded).abs() < 1e-6 && rounded >= 1.0 && rounded <= f64::from(u32::MAX) {
        return Ok((rounded as u32, 1));
    }
    let mut best: Option<(u32, u32)> = None;
    for scale in [10u32, 100, 1_000, 10_000, 100_000, 1_000_000] {
        let scaled = (fps * f64::from(scale)).round();
        if scaled.is_finite() && scaled >= 1.0 && scaled <= f64::from(u32::MAX) {
            let ratio = reduce_fps_ratio(scaled as u32, scale);
            let approx = f64::from(ratio.0) / f64::from(ratio.1);
            if (approx - fps).abs() <= 1e-9 * fps.max(1.0) {
                return Ok(ratio);
            }
            best = Some(ratio);
        }
    }
    best.ok_or_else(|| "The ab_compare output_fps exceeds 32-bit rational range".into())
}

/// Parse an optional rational output frame-rate value (`"30000/1001"`, `"60"`,
/// `"29.97"`, `60`, `[30000, 1001]`, or `""`/`"auto"`/`"source"`/`null` for default).
pub(crate) fn parse_output_fps(value: &Value) -> R<Option<(u32, u32)>> {
    match value {
        Value::Null => Ok(None),
        Value::String(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("auto")
                || trimmed.eq_ignore_ascii_case("source")
            {
                return Ok(None);
            }
            if let Some((n_str, d_str)) = trimmed.split_once('/') {
                if d_str.contains('/') {
                    return Err(format!(
                        "Invalid ab_compare output_fps {raw:?}; expected positive rational N/D"
                    ));
                }
                let n: u32 = n_str.trim().parse().map_err(|_| {
                    format!("Invalid ab_compare output_fps numerator in {raw:?}")
                })?;
                let d: u32 = d_str.trim().parse().map_err(|_| {
                    format!("Invalid ab_compare output_fps denominator in {raw:?}")
                })?;
                if n == 0 || d == 0 {
                    return Err(format!(
                        "Invalid ab_compare output_fps {raw:?}; numerator and denominator must be greater than zero"
                    ));
                }
                return Ok(Some(reduce_fps_ratio(n, d)));
            }
            let parsed: f64 = trimmed.parse().map_err(|_| {
                format!(
                    "Invalid ab_compare output_fps {raw:?}; expected positive number, N/D rational, or auto"
                )
            })?;
            rational_fps_from_f64(parsed).map(Some)
        }
        Value::Number(num) => {
            if let Some(u) = num.as_u64() {
                if u == 0 {
                    return Err(
                        "The ab_compare output_fps must be larger than zero".into(),
                    );
                }
                let n = u32::try_from(u).map_err(|_| {
                    "The ab_compare output_fps exceeds 32-bit rational range".to_owned()
                })?;
                return Ok(Some((n, 1)));
            }
            let f = num
                .as_f64()
                .ok_or("The ab_compare output_fps must be a positive finite number")?;
            rational_fps_from_f64(f).map(Some)
        }
        Value::Array(items) => {
            if items.len() != 2 {
                return Err(
                    "The ab_compare output_fps rational pair must have exactly two positive integers [num, den]"
                        .into(),
                );
            }
            let n = items[0]
                .as_u64()
                .and_then(|v| (v > 0).then(|| u32::try_from(v).ok()).flatten())
                .ok_or("The ab_compare output_fps rational numerator must be a positive 32-bit integer")?;
            let d = items[1]
                .as_u64()
                .and_then(|v| (v > 0).then(|| u32::try_from(v).ok()).flatten())
                .ok_or("The ab_compare output_fps rational denominator must be a positive 32-bit integer")?;
            Ok(Some(reduce_fps_ratio(n, d)))
        }
        other => Err(format!(
            "The ab_compare output_fps must be text, a positive number, or [num, den], got {other:?}"
        )),
    }
}

fn choice_of(x: &Value, key: &str, default: &str, allowed: &[&str]) -> R<String> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(raw)) => {
            let trimmed = raw.trim().to_ascii_lowercase();
            if allowed.contains(&trimmed.as_str()) {
                Ok(trimmed)
            } else {
                Err(format!(
                    "Unknown ab_compare {key} {raw:?}; expected one of {}",
                    allowed.join(", ")
                ))
            }
        }
        Some(other) => Err(format!("The ab_compare {key} must be text, got {other:?}")),
    }
}

fn optional_u32_of(x: &Value, key: &str) -> R<Option<u32>> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let n = value
                .as_u64()
                .ok_or_else(|| format!("The ab_compare {key} must be a non-negative integer"))?;
            u32::try_from(n)
                .map(Some)
                .map_err(|_| format!("The ab_compare {key} exceeds 32-bit range"))
        }
    }
}

fn optional_bool_of(x: &Value, key: &str) -> R<Option<bool>> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("The ab_compare {key} must be a switch")),
    }
}

fn video_export_settings_of(x: &Value) -> R<VideoExportSettings> {
    let codec_name = choice_of(x, "video_codec", "h264", &VIDEO_CODEC_CHOICES)?;
    let video_codec = RecordingVideoCodec::parse(&codec_name)?;
    let rate_control = choice_of(x, "rate_control", "vbr", &RATE_CONTROL_CHOICES)?;
    let multipass = choice_of(x, "multipass", "single", &MULTIPASS_CHOICES)?;
    let video_bitrate_kbps = match optional_u32_of(x, "video_bitrate_kbps")? {
        None => VIDEO_BITRATE_KBPS,
        Some(0) => return Err("The ab_compare video_bitrate_kbps must be greater than zero".into()),
        Some(v) => v,
    };
    let max_bitrate_kbps = match optional_u32_of(x, "max_bitrate_kbps")? {
        None | Some(0) => None,
        Some(max_br) => {
            if max_br < video_bitrate_kbps {
                return Err(format!(
                    "The ab_compare max_bitrate_kbps ({max_br}) must be at least video_bitrate_kbps ({video_bitrate_kbps})"
                ));
            }
            Some(max_br)
        }
    };
    let qp_crf = match optional_u32_of(x, "qp_crf")? {
        None => 18u8,
        Some(v) if v <= 51 => v as u8,
        Some(v) => return Err(format!("The ab_compare qp_crf {v} must sit between 0 and 51")),
    };
    let cfr = optional_bool_of(x, "cfr")?;
    let output_fps = x
        .get("output_fps")
        .map(parse_output_fps)
        .transpose()?
        .flatten();
    let keyframe_interval = match optional_u32_of(x, "keyframe_interval")? {
        None | Some(0) => None,
        Some(kf) => Some(kf),
    };
    let preset = choice_of(x, "preset", "balanced", &PRESET_CHOICES)?;
    let profile = choice_of(x, "profile", "high", &PROFILE_CHOICES)?;
    if rate_control == "lossless"
        && matches!(
            video_codec,
            RecordingVideoCodec::H264 | RecordingVideoCodec::H264Intra
        )
        && matches!(profile.as_str(), "baseline" | "main")
    {
        return Err(format!(
            "H.264 lossless (QP=0 transform bypass) requires High 4:4:4 Predictive (profile_idc=244) and cannot be combined with profile {profile:?}"
        ));
    }
    Ok(VideoExportSettings {
        video_codec,
        rate_control,
        multipass,
        video_bitrate_kbps,
        max_bitrate_kbps,
        qp_crf,
        cfr,
        output_fps,
        keyframe_interval,
        preset,
        profile,
    })
}

/// The smallest picture the container muxers accept.
const MIN_VIDEO_EDGE: usize = 16;

/// Minimum pixel count before fanning a single frame across row bands on the
/// multicore worker pool, avoiding wake-up overhead on tiny icons while
/// keeping full-resolution and 4K/8K stills parallelized.
const PARALLEL_ROW_PIXEL_THRESHOLD: usize = 4096;

/// Base frame batch size for bounded streaming comparisons in Standard and
/// Performance modes. High-core hosts scale above this bound to match their
/// worker count whenever RAM headroom permits, and R16 YOLO mode lifts the
/// batch cap completely.
const MAX_STREAM_BATCH_FRAMES: usize = 32;

/// Peak number of full-frame `f64` planes held simultaneously by windowed SSIM
/// (`ya`/`mean_square_x`, `yb`/`mean_square_y`, `horizontal`, `mu_x`, `mu_y`,
/// and `product`/`mean_product`).
const SSIM_PEAK_PLANES: u64 = 6;

// ---------------------------------------------------------------------------
// R16 memory budget & R20 compute topology
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct BudgetGuard {
    mode: ResourceMode,
    ceiling_bytes: u64,
    reserved_bytes: u64,
    disk_ceiling_bytes: u64,
    reserved_disk_bytes: u64,
}

fn default_disk_ceiling(mode: ResourceMode, ram_ceiling: u64) -> u64 {
    if mode.is_yolo() || ram_ceiling == UNBOUNDED_CEILING {
        return UNBOUNDED_CEILING;
    }
    let multiplier = match mode {
        ResourceMode::Standard => 4u64,
        ResourceMode::Performance => 8u64,
        ResourceMode::Yolo => return UNBOUNDED_CEILING,
    };
    ram_ceiling.saturating_mul(multiplier)
}

impl BudgetGuard {

    fn from_topology(topology: &ComputeTopology) -> Self {
        let mode = match topology.memory.policy {
            MemoryPolicy::Standard => ResourceMode::Standard,
            MemoryPolicy::Performance => ResourceMode::Performance,
            MemoryPolicy::Yolo => ResourceMode::Yolo,
        };
        let ceiling_bytes = topology.memory.resident_ceiling_bytes;
        Self {
            mode,
            ceiling_bytes,
            reserved_bytes: 0,
            disk_ceiling_bytes: default_disk_ceiling(mode, ceiling_bytes),
            reserved_disk_bytes: 0,
        }
    }

    fn with_reserved(&self, additional_bytes: u64, context: &str) -> R<Self> {
        self.check(additional_bytes, context)?;
        Ok(Self {
            mode: self.mode,
            ceiling_bytes: self.ceiling_bytes,
            reserved_bytes: self.reserved_bytes.saturating_add(additional_bytes),
            disk_ceiling_bytes: self.disk_ceiling_bytes,
            reserved_disk_bytes: self.reserved_disk_bytes,
        })
    }

    fn with_reserved_disk(&self, additional_disk_bytes: u64, context: &str) -> R<Self> {
        self.check_disk(additional_disk_bytes, context)?;
        Ok(Self {
            mode: self.mode,
            ceiling_bytes: self.ceiling_bytes,
            reserved_bytes: self.reserved_bytes,
            disk_ceiling_bytes: self.disk_ceiling_bytes,
            reserved_disk_bytes: self.reserved_disk_bytes.saturating_add(additional_disk_bytes),
        })
    }

    fn check(&self, required_bytes: u64, context: &str) -> R<()> {
        if self.mode.is_yolo() || self.ceiling_bytes == UNBOUNDED_CEILING {
            return Ok(());
        }
        let total_bytes = self.reserved_bytes.saturating_add(required_bytes);
        if total_bytes > self.ceiling_bytes {
            return Err(format!(
                "ab_compare {context} requires {total_bytes} bytes, exceeding active {} memory budget ceiling of {} bytes",
                self.mode.label(),
                self.ceiling_bytes
            ));
        }
        Ok(())
    }

    fn check_disk(&self, required_disk_bytes: u64, context: &str) -> R<()> {
        if self.mode.is_yolo() || self.disk_ceiling_bytes == UNBOUNDED_CEILING {
            return Ok(());
        }
        let total_bytes = self.reserved_disk_bytes.saturating_add(required_disk_bytes);
        if total_bytes > self.disk_ceiling_bytes {
            return Err(format!(
                "ab_compare {context} requires {total_bytes} bytes on disk, exceeding active {} disk staging budget ceiling of {} bytes",
                self.mode.label(),
                self.disk_ceiling_bytes
            ));
        }
        Ok(())
    }

    fn alloc_vec_u8(&self, capacity: usize, context: &str) -> R<Vec<u8>> {
        self.check(capacity as u64, context)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(capacity).map_err(|_| {
            format!("ab_compare allocation failure for {context} ({capacity} bytes)")
        })?;
        Ok(buf)
    }

    fn alloc_zeroed(&self, len: usize, context: &str) -> R<Vec<u8>> {
        let mut buf = self.alloc_vec_u8(len, context)?;
        buf.resize(len, 0);
        Ok(buf)
    }

    fn alloc_f64(&self, len: usize, context: &str) -> R<Vec<f64>> {
        let bytes = len
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| format!("ab_compare {context} buffer size overflows"))?;
        self.check(bytes as u64, context)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| format!("ab_compare allocation failure for {context} ({bytes} bytes)"))?;
        buf.resize(len, 0.0);
        Ok(buf)
    }
}

fn reserved_vec<T>(count: usize, label: &str) -> R<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| format!("Cannot allocate {label}"))?;
    Ok(values)
}
fn memory_policy_for(mode: ResourceMode) -> MemoryPolicy {
    match mode {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    }
}

/// R20 accelerator policy: discovered compatible accelerators are enabled by
/// default unless the user explicitly disables them by selecting `"cpu"`.
fn accelerators_enabled_by_policy() -> bool {
    if crate::accelerator::options()
        .accelerator
        .trim()
        .eq_ignore_ascii_case("cpu")
    {
        return false;
    }
    if let Ok((saved, _, _, _)) = crate::overrides::accelerator_options() {
        if saved.trim().eq_ignore_ascii_case("cpu") {
            return false;
        }
    }
    true
}

fn active_topology() -> ComputeTopology {
    let shared = crate::memory_budget::shared_policy();
    let policy = memory_policy_for(shared.mode);
    let mut topology = ComputeTopology::discover(policy, accelerators_enabled_by_policy());
    topology.memory.resident_ceiling_bytes = shared.system_ceiling();
    if shared.capacity.system_total > 0 {
        topology.memory.total_system_bytes = shared.capacity.system_total;
        topology.memory.unified_memory = shared.capacity.unified;
    }
    topology
}

fn should_parallelize_rows(
    topology: &ComputeTopology,
    width: usize,
    height: usize,
    inside_frame_parallel: bool,
) -> bool {
    !inside_frame_parallel
        && topology.cpu_cores > 1
        && height >= 8
        && width.saturating_mul(height) >= PARALLEL_ROW_PIXEL_THRESHOLD
}

include!("comparison/rows.rs");
include!("comparison/pictures.rs");
include!("comparison/stills.rs");
include!("comparison/resampling.rs");
include!("comparison/metrics.rs");
include!("comparison/simd.rs");
include!("comparison/views.rs");
include!("comparison/publication.rs");
include!("comparison/inspection.rs");
include!("comparison/export.rs");
include!("comparison/video.rs");
/// Compute the exact serialized byte size of a still output image.
fn still_encode_bytes_for(
    format: &OutputFormat,
    width: usize,
    height: usize,
    high_depth: bool,
    include_alpha: bool,
) -> R<u64> {
    match format {
        OutputFormat::Png => {
            let bytes_per_pixel = if high_depth {
                if include_alpha { 8 } else { 6 }
            } else {
                3
            };
            let row_bytes = width
                .checked_mul(bytes_per_pixel)
                .and_then(|n| n.checked_add(1))
                .ok_or_else(|| "PNG output row stride overflows".to_string())?;
            let raw_len = height
                .checked_mul(row_bytes)
                .ok_or_else(|| "PNG output raw size overflows".to_string())?;
            let num_blocks = if raw_len == 0 {
                1
            } else {
                raw_len.div_ceil(65_535)
            };
            let idat_len = raw_len
                .checked_add(2)
                .and_then(|n| n.checked_add(num_blocks.checked_mul(5)?))
                .and_then(|n| n.checked_add(4))
                .ok_or_else(|| "PNG IDAT size overflows".to_string())?;
            let _ = u32::try_from(idat_len)
                .map_err(|_| "PNG output exceeds 4 GiB chunk size limit".to_string())?;
            // 8-byte signature + 25-byte IHDR chunk + (12 + idat_len) IDAT + 12-byte IEND.
            let total = idat_len
                .checked_add(8 + 25 + 12 + 12)
                .ok_or_else(|| "PNG output file size overflows".to_string())?;
            Ok(total as u64)
        }
        OutputFormat::Bmp => {
            let row_bits = width
                .checked_mul(24)
                .and_then(|b| b.checked_add(31))
                .ok_or_else(|| "BMP output stride overflows".to_string())?;
            let stride = (row_bits / 32)
                .checked_mul(4)
                .ok_or_else(|| "BMP output stride overflows".to_string())?;
            let image_size = stride
                .checked_mul(height)
                .ok_or_else(|| "BMP output size overflows".to_string())?;
            let total = image_size
                .checked_add(54)
                .ok_or_else(|| "BMP output file size overflows".to_string())?;
            let _ = u32::try_from(total)
                .map_err(|_| "BMP output exceeds 4 GiB header size limit".to_string())?;
            Ok(total as u64)
        }
        OutputFormat::Video(_) => Ok(0),
    }
}


/// Write top-down 16-bit RGB48 or RGBA64 directly into a single budget-checked
/// PNG buffer without 8-bit quantization.
fn encode_png16_with_budget(
    width: usize,
    height: usize,
    rgba16: &[[u16; 4]],
    include_alpha: bool,
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let w32 = u32::try_from(width).map_err(|_| "PNG output width overflows u32".to_string())?;
    let h32 = u32::try_from(height).map_err(|_| "PNG output height overflows u32".to_string())?;
    let expected_px = width
        .checked_mul(height)
        .ok_or_else(|| "PNG output pixel count overflows".to_string())?;
    if rgba16.len() != expected_px {
        return Err("PNG 16-bit output buffer length mismatch".into());
    }
    let total_len =
        still_encode_bytes_for(&OutputFormat::Png, width, height, true, include_alpha)? as usize;
    let channels = if include_alpha { 4usize } else { 3usize };
    let row_bytes = width * channels * 2;
    let raw_len = height * (row_bytes + 1);
    let num_blocks = if raw_len == 0 {
        1
    } else {
        raw_len.div_ceil(65_535)
    };
    let idat_len = 2 + raw_len + num_blocks * 5 + 4;

    let mut out = budget.alloc_vec_u8(total_len, "PNG 16-bit output encode")?;
    let mut row_buf = budget
        .with_reserved(total_len as u64, "PNG 16-bit output encode")?
        .alloc_zeroed(row_bytes, "PNG 16-bit row scratch")?;
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    // IHDR: bit_depth = 16, color_type = 2 (RGB) or 6 (RGBA)
    out.extend_from_slice(&13u32.to_be_bytes());
    let ihdr_body_start = out.len();
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&w32.to_be_bytes());
    out.extend_from_slice(&h32.to_be_bytes());
    out.extend_from_slice(&[16, if include_alpha { 6 } else { 2 }, 0, 0, 0]);
    let ihdr_crc = crc32(&out[ihdr_body_start..]);
    out.extend_from_slice(&ihdr_crc.to_be_bytes());

    // IDAT
    out.extend_from_slice(&(idat_len as u32).to_be_bytes());
    let idat_body_start = out.len();
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&[0x78, 0x01]);

    const MAX_BLOCK: usize = 65_535;
    let mut remaining = raw_len;
    let mut block_left = 0usize;
    let mut adler_a = 1u32;
    let mut adler_b = 0u32;
    let mut adler_run = 0usize;

    let push_slice = |out: &mut Vec<u8>,
                      mut slice: &[u8],
                      remaining: &mut usize,
                      block_left: &mut usize,
                      adler_a: &mut u32,
                      adler_b: &mut u32,
                      adler_run: &mut usize| {
        while !slice.is_empty() {
            if *block_left == 0 {
                let take = (*remaining).min(MAX_BLOCK);
                let is_final = take == *remaining;
                out.push(if is_final { 1 } else { 0 });
                let len16 = take as u16;
                out.extend_from_slice(&len16.to_le_bytes());
                out.extend_from_slice(&(!len16).to_le_bytes());
                *block_left = take;
            }
            let take = slice.len().min(*block_left);
            let part = &slice[..take];
            out.extend_from_slice(part);
            for &byte in part {
                *adler_a += byte as u32;
                *adler_b += *adler_a;
                *adler_run += 1;
                if *adler_run == 5552 {
                    *adler_a %= 65521;
                    *adler_b %= 65521;
                    *adler_run = 0;
                }
            }
            slice = &slice[take..];
            *remaining -= take;
            *block_left -= take;
        }
    };

    if raw_len == 0 {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    } else {
        for y in 0..height {
            check_cancelled()?;
            push_slice(
                &mut out,
                &[0u8],
                &mut remaining,
                &mut block_left,
                &mut adler_a,
                &mut adler_b,
                &mut adler_run,
            );
            let row_px = &rgba16[y * width..(y + 1) * width];
            for (x, px) in row_px.iter().enumerate() {
                let off = x * channels * 2;
                row_buf[off..off + 2].copy_from_slice(&px[0].to_be_bytes());
                row_buf[off + 2..off + 4].copy_from_slice(&px[1].to_be_bytes());
                row_buf[off + 4..off + 6].copy_from_slice(&px[2].to_be_bytes());
                if include_alpha {
                    row_buf[off + 6..off + 8].copy_from_slice(&px[3].to_be_bytes());
                }
            }
            push_slice(
                &mut out,
                &row_buf,
                &mut remaining,
                &mut block_left,
                &mut adler_a,
                &mut adler_b,
                &mut adler_run,
            );
        }
    }
    adler_a %= 65521;
    adler_b %= 65521;
    let checksum = (adler_b << 16) | adler_a;
    out.extend_from_slice(&checksum.to_be_bytes());
    let idat_crc = crc32(&out[idat_body_start..]);
    out.extend_from_slice(&idat_crc.to_be_bytes());

    // IEND
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(b"IEND");
    out.extend_from_slice(&crc32(b"IEND").to_be_bytes());
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Write top-down 24-bit RGB directly into a single budget-checked PNG buffer
/// with stored RFC 1951 deflate blocks, Adler-32, and chunk CRC-32 checksums.
fn encode_png_with_budget(
    width: usize,
    height: usize,
    rgb: &[u8],
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let w32 = u32::try_from(width).map_err(|_| "PNG output width overflows u32".to_string())?;
    let h32 = u32::try_from(height).map_err(|_| "PNG output height overflows u32".to_string())?;
    let expected_rgb = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "PNG output pixel count overflows".to_string())?;
    if rgb.len() != expected_rgb {
        return Err("PNG output RGB buffer length mismatch".into());
    }
    let total_len = still_encode_bytes_for(&OutputFormat::Png, width, height, false, false)? as usize;
    let row_rgb_len = width * 3;
    let raw_len = height * (row_rgb_len + 1);
    let num_blocks = if raw_len == 0 {
        1
    } else {
        raw_len.div_ceil(65_535)
    };
    let idat_len = 2 + raw_len + num_blocks * 5 + 4;

    let mut out = budget.alloc_vec_u8(total_len, "PNG output encode")?;
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);

    // IHDR
    out.extend_from_slice(&13u32.to_be_bytes());
    let ihdr_body_start = out.len();
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&w32.to_be_bytes());
    out.extend_from_slice(&h32.to_be_bytes());
    out.extend_from_slice(&[8, 2, 0, 0, 0]);
    let ihdr_crc = crc32(&out[ihdr_body_start..]);
    out.extend_from_slice(&ihdr_crc.to_be_bytes());

    // IDAT
    out.extend_from_slice(&(idat_len as u32).to_be_bytes());
    let idat_body_start = out.len();
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&[0x78, 0x01]);

    const MAX_BLOCK: usize = 65_535;
    let mut remaining = raw_len;
    let mut block_left = 0usize;
    let mut adler_a = 1u32;
    let mut adler_b = 0u32;
    let mut adler_run = 0usize;

    let push_slice = |out: &mut Vec<u8>,
                      mut slice: &[u8],
                      remaining: &mut usize,
                      block_left: &mut usize,
                      adler_a: &mut u32,
                      adler_b: &mut u32,
                      adler_run: &mut usize| {
        while !slice.is_empty() {
            if *block_left == 0 {
                let take = (*remaining).min(MAX_BLOCK);
                let is_final = take == *remaining;
                out.push(if is_final { 1 } else { 0 });
                let len16 = take as u16;
                out.extend_from_slice(&len16.to_le_bytes());
                out.extend_from_slice(&(!len16).to_le_bytes());
                *block_left = take;
            }
            let take = slice.len().min(*block_left);
            let part = &slice[..take];
            out.extend_from_slice(part);
            for &byte in part {
                *adler_a += byte as u32;
                *adler_b += *adler_a;
                *adler_run += 1;
                if *adler_run == 5552 {
                    *adler_a %= 65521;
                    *adler_b %= 65521;
                    *adler_run = 0;
                }
            }
            slice = &slice[take..];
            *remaining -= take;
            *block_left -= take;
        }
    };

    if raw_len == 0 {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    } else {
        for y in 0..height {
            check_cancelled()?;
            push_slice(
                &mut out,
                &[0u8],
                &mut remaining,
                &mut block_left,
                &mut adler_a,
                &mut adler_b,
                &mut adler_run,
            );
            let row = &rgb[y * row_rgb_len..(y + 1) * row_rgb_len];
            push_slice(
                &mut out,
                row,
                &mut remaining,
                &mut block_left,
                &mut adler_a,
                &mut adler_b,
                &mut adler_run,
            );
        }
    }
    adler_a %= 65521;
    adler_b %= 65521;
    let checksum = (adler_b << 16) | adler_a;
    out.extend_from_slice(&checksum.to_be_bytes());
    let idat_crc = crc32(&out[idat_body_start..]);
    out.extend_from_slice(&idat_crc.to_be_bytes());

    // IEND
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(b"IEND");
    out.extend_from_slice(&crc32(b"IEND").to_be_bytes());
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Write top-down 24-bit RGB as an uncompressed bottom-up BMP inside a single
/// budget-checked allocation.
fn encode_bmp_with_budget(
    width: usize,
    height: usize,
    rgb: &[u8],
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let w32 = i32::try_from(width).map_err(|_| "BMP output width overflows i32".to_string())?;
    let h32 = i32::try_from(height).map_err(|_| "BMP output height overflows i32".to_string())?;
    let total_size = still_encode_bytes_for(&OutputFormat::Bmp, width, height, false, false)? as usize;
    let image_size = total_size - 54;
    let stride = if height == 0 { 0 } else { image_size / height };
    let mut out = budget.alloc_zeroed(total_size, "BMP output encode")?;
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(total_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&w32.to_le_bytes());
    out[22..26].copy_from_slice(&h32.to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(image_size as u32).to_le_bytes());
    out[38..42].copy_from_slice(&2835i32.to_le_bytes());
    out[42..46].copy_from_slice(&2835i32.to_le_bytes());
    for y in 0..height {
        check_cancelled()?;
        let src_row = &rgb[y * width * 3..(y + 1) * width * 3];
        let dst_row_idx = height - 1 - y;
        let dst_row = &mut out[54 + dst_row_idx * stride..54 + (dst_row_idx + 1) * stride];
        for x in 0..width {
            dst_row[x * 3] = src_row[x * 3 + 2];
            dst_row[x * 3 + 1] = src_row[x * 3 + 1];
            dst_row[x * 3 + 2] = src_row[x * 3];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Input loading
// ---------------------------------------------------------------------------

/// Peek at the leading bytes and size of a regular input file so we can verify
/// its declared extension against its magic bytes and enforce R16 budgets
/// before reading the full file into memory.
fn peek_head(path: &Path) -> R<([u8; 576], usize, u64)> {
    use std::io::Read;
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: expected a regular media file", path.display()));
    }
    let file_len = meta.len();
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut head = [0u8; 576];
    let mut filled = 0usize;
    while filled < head.len() {
        check_cancelled()?;
        let count = file
            .read(&mut head[filled..])
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if count == 0 {
            break;
        }
        filled += count;
    }
    Ok((head, filled, file_len))
}

/// Read an entire file under the active R16 memory budget using checked
/// reservation before and during the read.
fn read_file_with_budget(path: &Path, expected_len: u64, budget: &BudgetGuard) -> R<Vec<u8>> {
    use std::io::Read;
    budget.check(expected_len, "input file read")?;
    let initial_cap = usize::try_from(expected_len)
        .map_err(|_| format!("{}: file size exceeds addressable memory", path.display()))?;
    let mut buf = budget.alloc_zeroed(initial_cap, "input file read")?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    for chunk in buf.chunks_mut(65_536) {
        check_cancelled()?;
        file.read_exact(chunk)
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if file.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
        return Err(format!("{}: file grew during comparison", path.display()));
    }
    Ok(buf)
}

/// Read one comparison input: a PNG or BMP still image, or a video stream
/// through the product's own picture-only footage decoder. Inputs whose file
/// extension contradicts their magic bytes are refused. Exact source
/// dimensions are preserved without padding.
fn load_input(path: &Path, budget: &BudgetGuard) -> R<LoadedInput> {
    let (header, n, file_len) = peek_head(path)?;
    let head = &header[..n];
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    let has_png_magic = head.starts_with(&[0x89, b'P', b'N', b'G']);
    let has_bmp_magic = head.starts_with(b"BM");

    if has_png_magic {
        if ext.as_deref() != Some("png") {
            return Err(format!(
                "{}: input carries PNG image data, which contradicts its file extension",
                path.display()
            ));
        }
        let bytes = read_file_with_budget(path, file_len, budget)?;
        let frame = decode_png_with_budget(&bytes, budget)?;
        let meta = InputMeta {
            path: path.to_path_buf(),
            width: frame.width,
            height: frame.height,
            frames: 1,
            fps: None,
            presentation_end_ns: None,
            bit_depth: frame.bit_depth,
            color_primaries: None,
            transfer_characteristics: None,
            matrix_coefficients: None,
            color_matrix: None,
            full_range: Some(true),
        };
        return Ok(LoadedInput {
            meta,
            pictures: Pictures::Still(frame),
        });
    }
    if has_bmp_magic {
        if ext.as_deref() != Some("bmp") {
            return Err(format!(
                "{}: input carries BMP image data, which contradicts its file extension",
                path.display()
            ));
        }
        let bytes = read_file_with_budget(path, file_len, budget)?;
        let frame = decode_bmp_with_budget(&bytes, budget)?;
        let meta = InputMeta {
            path: path.to_path_buf(),
            width: frame.width,
            height: frame.height,
            frames: 1,
            fps: None,
            presentation_end_ns: None,
            bit_depth: frame.bit_depth,
            color_primaries: None,
            transfer_characteristics: None,
            matrix_coefficients: None,
            color_matrix: None,
            full_range: Some(true),
        };
        return Ok(LoadedInput {
            meta,
            pictures: Pictures::Still(frame),
        });
    }
    if ext.as_deref() == Some("png") {
        return Err(format!(
            "{}: file carries a .png extension without PNG image magic bytes",
            path.display()
        ));
    }
    if ext.as_deref() == Some("bmp") {
        return Err(format!(
            "{}: file carries a .bmp extension without BMP image magic bytes",
            path.display()
        ));
    }
    if let Some(ext_str) = ext.as_deref() {
        if matches!(
            ext_str,
            "txt"
                | "json"
                | "md"
                | "csv"
                | "xml"
                | "html"
                | "htm"
                | "yaml"
                | "yml"
                | "toml"
                | "log"
                | "ini"
                | "cfg"
                | "pdf"
                | "rs"
                | "py"
                | "js"
                | "sh"
        ) {
            return Err(format!(
                "{}: unsupported non-media input extension {ext_str:?}",
                path.display()
            ));
        }
    }

    let is_ts = crate::media_pipeline::transport::packet_layout(&head).is_some();
    let is_ebml = head.len() >= 4 && head[..4] == [0x1A, 0x45, 0xDF, 0xA3];
    let is_isobmff = !is_ts
        && head.len() >= 8
        && (&head[4..8] == b"ftyp"
            || (matches!(
                &head[4..8],
                b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
            ) && {
                let first_size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
                first_size == 1 || first_size >= 8 || (&head[4..8] == b"mdat" && first_size == 0)
            }));
    let is_avi = head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"AVI ";
    let is_flv = head.len() >= 4 && &head[..4] == b"FLV\x01";
    let has_flv_sig = head.len() >= 3 && &head[..3] == b"FLV";
    let is_ivf = head.len() >= 12 && &head[..4] == b"DKIF";

    if is_ts && !matches!(ext.as_deref(), Some("ts" | "m2ts" | "mts" | "m2t")) {
        return Err(format!(
            "{}: input carries MPEG-TS data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_isobmff
        && !matches!(
            ext.as_deref(),
            Some("mp4" | "m4v" | "mov" | "fmp4" | "hybrid_mp4")
        )
    {
        return Err(format!(
            "{}: input carries ISO BMFF data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_ebml && !matches!(ext.as_deref(), Some("mkv" | "webm")) {
        return Err(format!(
            "{}: input carries Matroska/EBML data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_avi && !matches!(ext.as_deref(), Some("avi")) {
        return Err(format!(
            "{}: input carries AVI data, which contradicts its file extension",
            path.display()
        ));
    }
    if has_flv_sig && !matches!(ext.as_deref(), Some("flv")) {
        return Err(format!(
            "{}: input carries FLV data, which contradicts its file extension",
            path.display()
        ));
    }
    if is_ivf && !matches!(ext.as_deref(), Some("ivf")) {
        return Err(format!(
            "{}: input carries IVF video data, which contradicts its file extension",
            path.display()
        ));
    }

    match ext.as_deref() {
        Some("ts" | "m2ts" | "mts" | "m2t") if !is_ts => {
            return Err(format!(
                "{}: file carries an MPEG-TS extension without transport stream sync headers",
                path.display()
            ));
        }
        Some("mp4" | "m4v" | "mov" | "fmp4" | "hybrid_mp4") if !is_isobmff => {
            return Err(format!(
                "{}: file carries an ISO BMFF extension without ISO BMFF container headers",
                path.display()
            ));
        }
        Some("mkv" | "webm") if !is_ebml => {
            return Err(format!(
                "{}: file carries a Matroska/WebM extension without EBML container headers",
                path.display()
            ));
        }
        Some("avi") if !is_avi => {
            return Err(format!(
                "{}: file carries an .avi extension without RIFF AVI container headers",
                path.display()
            ));
        }
        Some("flv") if !is_flv => {
            return Err(format!(
                "{}: file carries an .flv extension without FLV container headers",
                path.display()
            ));
        }
        Some("ivf") if !is_ivf => {
            return Err(format!(
                "{}: file carries an .ivf extension without IVF container headers",
                path.display()
            ));
        }
        _ => {}
    }

    load_video(path, budget)
}
/// The output shape the comparison lands in, resolved from the file name
/// before anything is written.
enum OutputFormat {
    Png,
    Bmp,
    Video(RecordingContainer),
}

fn parse_output_format(path: &Path) -> R<OutputFormat> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .ok_or_else(|| {
            format!(
                "The comparison output {} carries no extension",
                path.display()
            )
        })?;
    match extension.as_str() {
        "png" => Ok(OutputFormat::Png),
        "bmp" => Ok(OutputFormat::Bmp),
        other => RecordingContainer::parse(other)
            .map(OutputFormat::Video)
            .ok_or_else(|| {
                format!(
                    "Unsupported comparison output extension {other:?}; expected png, bmp, mp4, mkv, mov, ts, flv, fmp4 or hybrid_mp4"
                )
            }),
    }
}

fn metrics_sidecar_path(output: &Path) -> PathBuf {
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("comparison");
    let mut path = output.to_path_buf();
    path.set_file_name(format!("{stem}.metrics.json"));
    path
}

fn input_json(meta: &InputMeta) -> Value {
    json!({
        "path": meta.path.display().to_string(),
        "width": meta.width,
        "height": meta.height,
        "frames": meta.frames,
        "bit_depth": meta.bit_depth,
        "color_matrix": meta.color_matrix,
        "full_range": meta.full_range,
        "fps": match meta.fps {
            Some((num, den)) => json!([num, den]),
            None => Value::Null,
        },
    })
}

/// Choose a frame batch size that saturates available CPU cores while honoring
/// R16 memory budgets:
/// - In YOLO mode, software batch caps (`MAX_STREAM_BATCH_FRAMES`) are lifted
///   completely so every available core runs without artificial throttling.
/// - In Standard and Performance modes, the batch bound scales with
///   `topology.default_workers` (never capping >32-core hosts below their core
///   count when RAM headroom permits) while staying within `budget.ceiling_bytes`.
fn choose_stream_batch_size(
    topology: &ComputeTopology,
    budget: &BudgetGuard,
    common_frames: usize,
    resident_input_bytes: u64,
    per_frame_working_bytes: u64,
) -> R<usize> {
    let frames = common_frames.max(1);
    let workers = topology.default_workers.max(1);
    if budget.mode.is_yolo() {
        return Ok(frames);
    }
    let single_total = resident_input_bytes.saturating_add(per_frame_working_bytes);
    budget.check(single_total, "comparison working set")?;
    let worker_bound = workers
        .saturating_mul(2)
        .min(MAX_STREAM_BATCH_FRAMES.max(workers));
    let max_batch = worker_bound.min(frames);
    if budget.ceiling_bytes == UNBOUNDED_CEILING {
        return Ok(max_batch);
    }
    let headroom = budget.ceiling_bytes.saturating_sub(resident_input_bytes);
    let fit = if per_frame_working_bytes == 0 {
        max_batch
    } else {
        (headroom / per_frame_working_bytes).max(1) as usize
    };
    Ok(fit.min(max_batch).max(1))
}

/// Measure the perceptual quality of a saved `second` against its `source` at
/// up to `samples` evenly spread frames, running the existing decoders. This
/// powers the post-save verification quality check: neither file is written,
/// moved or deleted, and a codec the decoders cannot handle is reported rather
/// than guessed.
///
/// `workers` is the runtime worker count: `0` selects the automatic multicore
/// default for the active resource policy, and an explicit count is honoured
/// (capped at the detected CPU count unless the policy is uncapped). Frame
/// decoding reads the shared picture spool sequentially, then the pixel
/// metrics of every sampled pair are computed across the worker pool, so the
/// result is deterministic in input order. The returned JSON carries the
/// per-sample and aggregate PSNR / SSIM / MSE together with the execution
/// receipt, and reports when the two pictures could not be aligned.
pub(crate) fn quality_report(
    source: &Path,
    second: &Path,
    samples: usize,
    workers: usize,
) -> R<Value> {
    let topology = active_topology();
    let budget = BudgetGuard::from_topology(&topology);
    let input = json!({
        "source": source,
        "second": second,
        "alignment": "time",
    });
    let sources = Sources::open(&input, &budget)?;
    let total = sources.count.max(1);
    let samples = if samples == 0 { 1 } else { samples.min(total) };
    let mut indices: Vec<usize> = (0..samples)
        .map(|k| {
            if samples == 1 {
                total / 2
            } else {
                ((k as u128 * (total - 1) as u128) / (samples - 1) as u128) as usize
            }
        })
        .collect();
    indices.sort_unstable();
    indices.dedup();
    // Decode each sampled pair sequentially (the picture spool is a single
    // shared file handle), then measure the pairs across the worker pool.
    let mut pairs: Vec<(Frame, Frame)> = Vec::with_capacity(indices.len());
    let mut pair_frames: Vec<usize> = Vec::with_capacity(indices.len());
    for &index in &indices {
        let extracted = sources.pair(index, &budget, false, |first, aligned, pair_index, _| {
            Ok((first.to_owned(), aligned.to_owned(), pair_index))
        })?;
        pair_frames.push(extracted.2);
        pairs.push((extracted.0, extracted.1));
    }
    let parallel_rows = topology.resolve_workers(workers, pairs.len()) <= 1;
    let measurement_budget = budget;
    let (metrics, receipt) = crate::media_pipeline::compute::parallel_map_scheduled(
        &topology,
        "post_save_quality",
        workers,
        &pairs,
        |(first, second)| {
            compare_frames_with_delta(first, second, &measurement_budget, parallel_rows, None)
        },
    );
    let mut aggregate = Aggregate::default();
    let mut per_sample = Vec::with_capacity(metrics.len());
    for (index, result) in pair_frames.iter().zip(metrics.iter()) {
        match result {
            Ok(frame_metrics) => {
                aggregate.add(frame_metrics);
                per_sample.push(json!({
                    "frame": index,
                    "psnr_db": frame_metrics.psnr_db,
                    "ssim": frame_metrics.ssim,
                    "mse": frame_metrics.mse,
                    "rmse": frame_metrics.rmse,
                    "max_delta": frame_metrics.max_delta,
                    "identical": frame_metrics.identical,
                }));
            }
            Err(error) => per_sample.push(json!({
                "frame": index,
                "error": error,
            })),
        }
    }
    let dimensions_matched = !sources.dimension_mismatch;
    let resampled = if sources.dimension_mismatch {
        Some("second")
    } else {
        None
    };
    let mut report = aggregate.json_with_context(
        "post_save_verification",
        dimensions_matched,
        resampled,
    );
    report["samples_detail"] = Value::Array(per_sample);
    report["requested_workers"] = json!(workers);
    report["threads"] = json!(receipt.threads);
    report["engine"] = json!(receipt.engine);
    report["timing_aligned"] = json!(sources.timed);
    Ok(report)
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

fn mode_of(x: &Value) -> R<String> {
    match x.get("mode") {
        None | Some(Value::Null) => Ok("side_by_side".to_owned()),
        Some(Value::String(mode)) => {
            let mode = mode.trim();
            if MODES.contains(&mode) {
                Ok(mode.to_owned())
            } else {
                Err(format!(
                    "Unknown ab_compare mode {mode:?}; expected one of {}",
                    MODES.join(", ")
                ))
            }
        }
        Some(other) => Err(format!("The ab_compare mode must be text, got {other:?}")),
    }
}

fn number_of(x: &Value, key: &str, default: f64) -> R<f64> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("The ab_compare {key} must be a finite number")),
    }
}

fn bool_of(x: &Value, key: &str, default: bool) -> R<bool> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| format!("The ab_compare {key} must be a switch")),
    }
}

fn path_of(x: &Value, key: &str) -> R<PathBuf> {
    x.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| format!("The A/B comparison needs {key}"))
}

pub fn operation(input: &Value) -> R<Value> {
    const ALLOWED: [&str; 20] = [
        "reference",
        "alignment",
        "source",
        "second",
        "output",
        "mode",
        "split_ratio",
        "difference_gain",
        "metrics",
        "video_codec",
        "rate_control",
        "multipass",
        "video_bitrate_kbps",
        "max_bitrate_kbps",
        "qp_crf",
        "cfr",
        "output_fps",
        "keyframe_interval",
        "preset",
        "profile",
    ];
    if let Some(object) = input.as_object() {
        for key in object.keys() {
            if !ALLOWED.contains(&key.as_str()) {
                return Err(format!("Unknown ab_compare field {key:?}"));
            }
        }
    }
    let source = path_of(input, "source")?;
    let second = path_of(input, "second")?;
    let output = path_of(input, "output")?;
    reject_parent_dir(&source, "source")?;
    reject_parent_dir(&second, "second")?;
    reject_parent_dir(&output, "output")?;
    let mode = mode_of(input)?;
    let split_ratio = number_of(input, "split_ratio", 0.5)?;
    if !(0.0..=1.0).contains(&split_ratio) {
        return Err(format!(
            "The ab_compare split_ratio {split_ratio} must sit between 0 and 1"
        ));
    }
    let gain = number_of(input, "difference_gain", 1.0)?;
    if gain <= 0.0 {
        return Err("The ab_compare difference_gain must be larger than zero".into());
    }
    let want_metrics = bool_of(input, "metrics", false)?;
    let video_encode = video_export_settings_of(input)?;
    let format = parse_output_format(&output)?;
    let sidecar_path = want_metrics.then(|| metrics_sidecar_path(&output));

    if same_file_target(&output, &source) || same_file_target(&output, &second) {
        return Err(format!(
            "Refusing to overwrite input file with comparison output {}",
            output.display()
        ));
    }
    ensure_output_absent(&output, "comparison output")?;
    if let Some(ref sidecar) = sidecar_path {
        if same_file_target(sidecar, &source)
            || same_file_target(sidecar, &second)
            || same_file_target(sidecar, &output)
        {
            return Err(format!(
                "Refusing to overwrite input or output file with metrics sidecar {}",
                sidecar.display()
            ));
        }
        ensure_output_absent(sidecar, "metrics sidecar")?;
    }

    check_cancelled()?;
    export(
        input,
        output,
        format,
        sidecar_path,
        mode,
        split_ratio,
        gain,
        video_encode,
    )
}

