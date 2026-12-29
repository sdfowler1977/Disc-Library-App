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
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use serde_json::{json, Value};

use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingContainer, RecordingVideoCodec,
};
#[cfg(test)]
use crate::media_pipeline::compute::parallel_map;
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
    #[cfg(test)]
    fn active() -> Self {
        let shared = crate::memory_budget::shared_policy();
        let ceiling_bytes = shared.system_ceiling();
        Self {
            mode: shared.mode,
            ceiling_bytes,
            reserved_bytes: 0,
            disk_ceiling_bytes: default_disk_ceiling(shared.mode, ceiling_bytes),
            reserved_disk_bytes: 0,
        }
    }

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

    #[cfg(test)]
    fn with_ceiling(mode: ResourceMode, ceiling_bytes: u64) -> Self {
        Self {
            mode,
            ceiling_bytes,
            reserved_bytes: 0,
            disk_ceiling_bytes: default_disk_ceiling(mode, ceiling_bytes),
            reserved_disk_bytes: 0,
        }
    }

    #[cfg(test)]
    fn with_disk_ceiling(mut self, disk_ceiling_bytes: u64) -> Self {
        self.disk_ceiling_bytes = disk_ceiling_bytes;
        self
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

#[cfg(test)]
fn still_encode_bytes(format: &OutputFormat, width: usize, height: usize) -> R<u64> {
    still_encode_bytes_for(format, width, height, false, false)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn push_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut covered = Vec::with_capacity(kind.len() + data.len());
        covered.extend_from_slice(kind);
        covered.extend_from_slice(data);
        out.extend_from_slice(&covered);
        out.extend_from_slice(&crc32(&covered).to_be_bytes());
    }

    fn zlib_stored_bytes(payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        if payload.is_empty() {
            out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
        } else {
            let chunks: Vec<&[u8]> = payload.chunks(0xFFFF).collect();
            for (idx, chunk) in chunks.iter().enumerate() {
                out.push(if idx + 1 == chunks.len() { 1 } else { 0 });
                let len = chunk.len() as u16;
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&(!len).to_le_bytes());
                out.extend_from_slice(chunk);
            }
        }
        out.extend_from_slice(&adler32(payload).to_be_bytes());
        out
    }

    fn build_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        interlace: u8,
        palette: Option<&[u8]>,
        raw_scanlines: &[u8],
    ) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, interlace]);
        push_png_chunk(&mut out, b"IHDR", &ihdr);
        if let Some(pal) = palette {
            push_png_chunk(&mut out, b"PLTE", pal);
        }
        push_png_chunk(&mut out, b"IDAT", &zlib_stored_bytes(raw_scanlines));
        push_png_chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn commit_pair_rolls_back_main_output_when_sidecar_commit_fails() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-compare-rollback");
        let output = dir.path.join("cmp.png");
        let sidecar = dir.path.join("cmp.metrics.json");

        let staged_out = write_bytes_staged(&output, b"main-output-bytes").unwrap();
        let staged_sc = write_bytes_staged(&sidecar, b"{\"ok\":true}").unwrap();
        // Simulate a concurrent writer creating the sidecar between staging and commit.
        std::fs::write(&sidecar, b"SENTINEL_SIDECAR").unwrap();

        let err = commit_pair(staged_out, &output, Some((sidecar.clone(), staged_sc)))
            .expect_err("sidecar collision must fail commit_pair");
        assert!(err.contains("Refusing to overwrite"), "{err}");
        assert!(
            !output.exists(),
            "main output must be rolled back when metrics sidecar commit fails"
        );
        assert_eq!(
            std::fs::read(&sidecar).unwrap(),
            b"SENTINEL_SIDECAR",
            "existing sidecar must remain untouched"
        );
        for entry in std::fs::read_dir(&dir.path).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".ab_compare."),
                "staged temp file left behind after rollback: {name}"
            );
        }
    }

    #[test]
    fn decode_png_handles_multi_block_stored_deflate_and_snapshot_output() {
        for (width, height) in [(256usize, 256usize), (320usize, 120usize)] {
            let mut pixels = Vec::with_capacity(width * height);
            let mut expected_rgb = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                for x in 0..width {
                    let r = ((x * 5 + y * 3) & 0xFF) as u8;
                    let g = ((y * 7 + x) & 0xFF) as u8;
                    let b = ((x ^ (y * 2)) & 0xFF) as u8;
                    pixels.push(((r as u32) << 16) | ((g as u32) << 8) | b as u32);
                    expected_rgb.extend_from_slice(&[r, g, b]);
                }
            }
            let encoded = crate::snapshot_png::encode(width, height, &pixels, &[]);
            assert!(
                encoded.len() > 65_535,
                "{width}x{height} stored PNG must span multiple deflate blocks"
            );
            let decoded = decode_png(&encoded).expect("multi-block stored PNG must decode");
            assert_eq!(decoded.width, width);
            assert_eq!(decoded.height, height);
            assert_eq!(decoded.rgb, expected_rgb);
        }
    }

    #[test]
    fn inflate_raw_handles_multiple_consecutive_stored_blocks() {
        let block_a = vec![0xA5u8; 70];
        let block_b = vec![0x3Cu8; 50];
        let block_c = vec![0x7Eu8; 19];
        let mut stream = Vec::new();
        for (index, block) in [&block_a, &block_b, &block_c].iter().enumerate() {
            let is_final = index == 2;
            stream.push(if is_final { 0x01 } else { 0x00 });
            let len = block.len() as u16;
            stream.extend_from_slice(&len.to_le_bytes());
            stream.extend_from_slice(&(!len).to_le_bytes());
            stream.extend_from_slice(block);
        }
        let inflated =
            inflate_raw(&stream).expect("multi-block stored deflate stream must inflate");
        let mut expected = Vec::new();
        expected.extend_from_slice(&block_a);
        expected.extend_from_slice(&block_b);
        expected.extend_from_slice(&block_c);
        assert_eq!(inflated, expected);
    }

    #[test]
    fn inflate_rejects_truncated_dynamic_huffman_and_bad_adler32_and_bombs() {
        // Truncated dynamic Huffman block (bfinal=1, btype=2, followed by zero bytes)
        // must fail with EOF rather than looping infinitely on synthetic zeros.
        let truncated_dynamic = [0x05u8, 0x00];
        let err = inflate_raw_bounded(&truncated_dynamic, 1024)
            .expect_err("truncated dynamic Huffman must return EOF error");
        assert!(
            err.contains("Truncated") || err.contains("Huffman") || err.contains("Deflate"),
            "{err}"
        );

        // Corrupt Adler-32 trailer must be rejected by inflate_zlib.
        let mut z = zlib_stored_bytes(b"hello world");
        let last = z.len() - 1;
        z[last] ^= 0xFF;
        let err = inflate_zlib(&z, 64).expect_err("bad Adler-32 must fail");
        assert!(err.contains("Adler-32"), "{err}");

        // Output exceeding max_out cap must be rejected immediately.
        let z_ok = zlib_stored_bytes(&[0x42u8; 512]);
        let err = inflate_zlib(&z_ok, 128).expect_err("exceeding max_out must fail");
        assert!(err.contains("exceeds expected size limit"), "{err}");
    }

    #[test]
    fn decode_png_supports_16bit_palette_gray_alpha_and_adam7() {
        // 1. 16-bit RGB PNG (2x2).
        let mut raw_16 = Vec::new();
        let samples_16: [[[u16; 3]; 2]; 2] = [
            [[0xFFFF, 0x0000, 0x8080], [0x1010, 0x4040, 0xC0C0]],
            [[0x0101, 0xFEFE, 0x7F7F], [0xAAAA, 0x5555, 0x0000]],
        ];
        for row in &samples_16 {
            raw_16.push(0);
            for px in row {
                for &c in px {
                    raw_16.extend_from_slice(&c.to_be_bytes());
                }
            }
        }
        let png16 = build_png(2, 2, 16, 2, 0, None, &raw_16);
        let decoded16 = decode_png(&png16).expect("16-bit RGB PNG decodes");
        assert_eq!(decoded16.width, 2);
        assert_eq!(decoded16.height, 2);
        assert_eq!(
            decoded16.rgb,
            vec![255, 0, 128, 16, 64, 192, 1, 254, 127, 170, 85, 0]
        );

        // 2. Indexed palette PNG (4-bit, 3x2) with odd width.
        let palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let raw_pal = vec![
            0, 0x01, 0x20, // row 0: indices 0, 1, 2
            0, 0x32, 0x10, // row 1: indices 3, 2, 1
        ];
        let png_pal = build_png(3, 2, 4, 3, 0, Some(&palette), &raw_pal);
        let decoded_pal = decode_png(&png_pal).expect("4-bit indexed PNG decodes");
        assert_eq!(decoded_pal.width, 3);
        assert_eq!(decoded_pal.height, 2);
        assert_eq!(
            decoded_pal.rgb,
            vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 0, 255, 0,]
        );

        // 3. Greyscale + Alpha PNG (8-bit, 2x1).
        let raw_ga = vec![0, 42, 255, 200, 128];
        let png_ga = build_png(2, 1, 8, 4, 0, None, &raw_ga);
        let decoded_ga = decode_png(&png_ga).expect("greyscale+alpha PNG decodes");
        assert_eq!(decoded_ga.rgb, vec![42, 42, 42, 200, 200, 200]);

        // 4. Adam7 interlaced 8-bit RGB PNG (5x3 odd dimensions).
        let mut expected = vec![0u8; 5 * 3 * 3];
        for y in 0..3usize {
            for x in 0..5usize {
                let p = (y * 5 + x) * 3;
                expected[p] = (x * 40 + 10) as u8;
                expected[p + 1] = (y * 70 + 20) as u8;
                expected[p + 2] = ((x + y) * 30) as u8;
            }
        }
        const ADAM7: [(usize, usize, usize, usize); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        let mut raw_adam7 = Vec::new();
        for (xs, ys, xstep, ystep) in ADAM7 {
            let pw = if 5 > xs { (5 - xs).div_ceil(xstep) } else { 0 };
            let ph = if 3 > ys { (3 - ys).div_ceil(ystep) } else { 0 };
            if pw == 0 || ph == 0 {
                continue;
            }
            for py in 0..ph {
                raw_adam7.push(0);
                let y = ys + py * ystep;
                for px in 0..pw {
                    let x = xs + px * xstep;
                    let p = (y * 5 + x) * 3;
                    raw_adam7.extend_from_slice(&expected[p..p + 3]);
                }
            }
        }
        let png_adam7 = build_png(5, 3, 8, 2, 1, None, &raw_adam7);
        let decoded_adam7 = decode_png(&png_adam7).expect("Adam7 interlaced PNG decodes");
        assert_eq!(decoded_adam7.width, 5);
        assert_eq!(decoded_adam7.height, 3);
        assert_eq!(decoded_adam7.rgb, expected);
    }

    #[test]
    fn decode_bmp_rejects_overflow_and_supports_bi_bitfields() {
        // Extreme width/height overflow (2^31-1 x -2^31) must return Err, never panic/wrap.
        let mut malicious = vec![0u8; 64];
        malicious[0..2].copy_from_slice(b"BM");
        malicious[10..14].copy_from_slice(&54u32.to_le_bytes());
        malicious[14..18].copy_from_slice(&40u32.to_le_bytes());
        malicious[18..22].copy_from_slice(&i32::MAX.to_le_bytes());
        malicious[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
        malicious[26..28].copy_from_slice(&1u16.to_le_bytes());
        malicious[28..30].copy_from_slice(&32u16.to_le_bytes());
        malicious[30..34].copy_from_slice(&0u32.to_le_bytes());
        let err = decode_bmp(&malicious).expect_err("overflow BMP dimensions must be refused");
        assert!(
            err.contains("overflow") || err.contains("Truncated"),
            "{err}"
        );

        // Valid 32-bit BITMAPV4HEADER (108 bytes) BI_BITFIELDS BMP (2x1, top-down).
        let mut bmp = vec![0u8; 14 + 108 + 8];
        let bmp_len = bmp.len() as u32;
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&bmp_len.to_le_bytes());
        bmp[10..14].copy_from_slice(&((14 + 108) as u32).to_le_bytes());
        bmp[14..18].copy_from_slice(&108u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&(-1i32).to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&32u16.to_le_bytes());
        bmp[30..34].copy_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
                                                          // RGBA channel masks: R=0x000000FF, G=0x0000FF00, B=0x00FF0000
        bmp[54..58].copy_from_slice(&0x0000_00FFu32.to_le_bytes());
        bmp[58..62].copy_from_slice(&0x0000_FF00u32.to_le_bytes());
        bmp[62..66].copy_from_slice(&0x00FF_0000u32.to_le_bytes());
        // Pixel 0: R=12, G=34, B=56; Pixel 1: R=200, G=150, B=100
        let px0 = 12u32 | (34u32 << 8) | (56u32 << 16) | (255u32 << 24);
        let px1 = 200u32 | (150u32 << 8) | (100u32 << 16) | (255u32 << 24);
        bmp[122..126].copy_from_slice(&px0.to_le_bytes());
        bmp[126..130].copy_from_slice(&px1.to_le_bytes());
        let decoded = decode_bmp(&bmp).expect("v4 BI_BITFIELDS BMP decodes");
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 1);
        assert_eq!(decoded.rgb, vec![12, 34, 56, 200, 150, 100]);
    }

    #[test]
    fn picture_spool_preserves_exact_odd_dimensions() {
        let budget = BudgetGuard::active();
        let mut loaded = LoadedInput::video(Path::new("odd.m2v"), 17, 13, (25, 1)).unwrap();
        let raw = vec![128; 17 * 13 * 3];
        loaded.push_picture(&raw, &budget).unwrap();
        let picture = loaded.picture(0, &budget).unwrap();
        assert_eq!((picture.width, picture.height), (17, 13));
        assert_eq!(picture.rgb, raw);
    }

    #[test]
    fn odd_dimension_metrics_are_exact_without_padding_distortion() {
        let mut red = Vec::with_capacity(17 * 13 * 3);
        let mut green = Vec::with_capacity(17 * 13 * 3);
        for _ in 0..(17 * 13) {
            red.extend_from_slice(&[255, 0, 0]);
            green.extend_from_slice(&[0, 255, 0]);
        }
        let fa = Frame::new(17, 13, red);
        let fb = Frame::new(17, 13, green);
        let m = compare_frames(&fa, &fb, &BudgetGuard::active(), false).unwrap();
        // True MSE = (255^2 + 255^2 + 0^2) / 3 = 43350.0 exactly.
        assert!(
            (m.mse - 43350.0).abs() < 1e-9,
            "expected 43350.0, got {}",
            m.mse
        );
        assert_eq!(m.max_delta, 255);
    }

    #[test]
    fn rgb_lanczos3_scaling_preserves_full_range_colors_without_yuv_loss() {
        // Pure full-range RGB colour [255, 0, 128] scaled from 17x13 -> 31x23
        // must remain bit-exact [255, 0, 128] with zero BT.601 [16..235] clipping
        // or 4:2:0 chroma subsampling blur.
        let mut src_rgb = Vec::with_capacity(17 * 13 * 3);
        for _ in 0..(17 * 13) {
            src_rgb.extend_from_slice(&[255, 0, 128]);
        }
        let src = Frame::new(17, 13, src_rgb);
        let scaled = scale_frame(&src, 31, 23, &BudgetGuard::active(), true)
            .expect("full-range RGB Lanczos-3 scaling succeeds");
        assert_eq!(scaled.width, 31);
        assert_eq!(scaled.height, 23);
        for px in scaled.rgb.chunks_exact(3) {
            assert_eq!(px, &[255, 0, 128]);
        }
    }

    #[test]
    fn r16_budget_guard_enforces_standard_and_lifts_caps_in_yolo() {
        let standard = BudgetGuard::with_ceiling(ResourceMode::Standard, 1024);
        let err = standard
            .check(2048, "PNG decode")
            .expect_err("Standard mode must refuse allocations above ceiling");
        assert!(err.contains("Standard") && err.contains("1024"), "{err}");

        let yolo = BudgetGuard::with_ceiling(ResourceMode::Yolo, 1024);
        yolo.check(16 * 1024 * 1024, "PNG decode")
            .expect("YOLO mode lifts software memory budget caps");
    }

    #[test]
    fn memory_policy_mapping_and_default_r20_accelerator_discovery() {
        assert_eq!(
            memory_policy_for(ResourceMode::Standard),
            MemoryPolicy::Standard
        );
        assert_eq!(
            memory_policy_for(ResourceMode::Performance),
            MemoryPolicy::Performance
        );
        assert_eq!(memory_policy_for(ResourceMode::Yolo), MemoryPolicy::Yolo);

        // Under a clean data dir, default accelerator policy is "auto" so
        // R20 accelerator discovery must NOT be hardcoded to false.
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("ab-compare-r20-topo");
        let topo = active_topology();
        assert!(
            topo.accelerators_enabled,
            "active_topology must enable accelerator discovery by default under R20"
        );
    }

    #[test]
    fn multicore_row_still_metrics_and_render_match_single_core_exactly() {
        let (w, h) = (96usize, 72usize);
        let mut rgb_a = vec![0u8; w * h * 3];
        let mut rgb_b = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                rgb_a[p] = ((x * 3 + y * 5) & 0x7F) as u8;
                rgb_a[p + 1] = ((y * 7 + x) & 0x7F) as u8;
                rgb_a[p + 2] = ((x ^ (y * 2)) & 0x7F) as u8;
                rgb_b[p] = rgb_a[p] + ((x % 19) as u8);
                rgb_b[p + 1] = rgb_a[p + 1] + ((y % 11) as u8);
                rgb_b[p + 2] = rgb_a[p + 2];
            }
        }
        let fa = Frame::new(w, h, rgb_a);
        let fb = Frame::new(w, h, rgb_b);
        let budget = BudgetGuard::active();

        let seq_m = compare_frames(&fa, &fb, &budget, false).unwrap();
        let par_m = compare_frames(&fa, &fb, &budget, true).unwrap();
        assert_eq!(seq_m.max_delta, par_m.max_delta);
        assert_eq!(seq_m.mse.to_bits(), par_m.mse.to_bits());
        assert_eq!(seq_m.mae.to_bits(), par_m.mae.to_bits());
        assert_eq!(seq_m.ssim.to_bits(), par_m.ssim.to_bits());

        for mode in MODES {
            let seq_f = render_comparison(mode, &fa, &fb, 0.37, 2.5, &budget, false).unwrap();
            let par_f = render_comparison(mode, &fa, &fb, 0.37, 2.5, &budget, true).unwrap();
            assert_eq!(seq_f.width, par_f.width);
            assert_eq!(seq_f.height, par_f.height);
            assert_eq!(
                seq_f.rgb, par_f.rgb,
                "mode {mode} diverged under row parallelism"
            );
        }

        let seq_scaled = scale_frame(&fb, 73, 55, &budget, false).unwrap();
        let par_scaled = scale_frame(&fb, 73, 55, &budget, true).unwrap();
        assert_eq!(seq_scaled.rgb, par_scaled.rgb);
    }

    #[test]
    fn parallel_frame_evaluation_is_deterministic_across_frames() {
        let mut frames_a = Vec::new();
        let mut frames_b = Vec::new();
        for f in 0..8usize {
            let mut rgb_a = vec![0u8; 32 * 32 * 3];
            let mut rgb_b = vec![0u8; 32 * 32 * 3];
            for p in 0..32 * 32 {
                let base = ((p + f * 17) & 0x7F) as u8;
                rgb_a[p * 3] = base;
                rgb_a[p * 3 + 1] = base.wrapping_add(10);
                rgb_a[p * 3 + 2] = base.wrapping_add(20);
                rgb_b[p * 3] = base + (f as u8 + 1) * 4;
                rgb_b[p * 3 + 1] = base.wrapping_add(10);
                rgb_b[p * 3 + 2] = base.wrapping_add(20);
            }
            frames_a.push(Frame::new(32, 32, rgb_a));
            frames_b.push(Frame::new(32, 32, rgb_b));
        }

        let topology = active_topology();
        let budget = BudgetGuard::from_topology(&topology);
        let indices: Vec<usize> = (0..frames_a.len()).collect();
        let (parallel, _) = parallel_map(&topology, "ab_compare_frames", &indices, |&i| {
            (
                compare_frames(&frames_a[i], &frames_b[i], &budget, false).unwrap(),
                render_comparison(
                    "heatmap",
                    &frames_a[i],
                    &frames_b[i],
                    0.5,
                    3.0,
                    &budget,
                    false,
                )
                .unwrap(),
            )
        });
        for (i, (par_m, par_f)) in parallel.iter().enumerate() {
            let seq_m = compare_frames(&frames_a[i], &frames_b[i], &budget, false).unwrap();
            let seq_f = render_comparison(
                "heatmap",
                &frames_a[i],
                &frames_b[i],
                0.5,
                3.0,
                &budget,
                false,
            )
            .unwrap();
            assert_eq!(par_m.max_delta, seq_m.max_delta);
            assert_eq!(par_m.mse.to_bits(), seq_m.mse.to_bits());
            assert_eq!(par_m.ssim.to_bits(), seq_m.ssim.to_bits());
            assert_eq!(par_f.rgb, seq_f.rgb);
        }
    }

    #[test]
    fn ssim_render_bgra_stage_still_and_load_input_enforce_r16_budget_guard() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-compare-r16-guards");

        // 1. SSIM exact 6-plane peak enforcement (32x32 -> 6 * 32 * 32 * 8 = 49,152 B).
        let (w, h) = (32usize, 32usize);
        let mut rgb_a = vec![0u8; w * h * 3];
        let mut rgb_b = vec![0u8; w * h * 3];
        for i in 0..w * h {
            rgb_a[i * 3] = (i % 200) as u8;
            rgb_a[i * 3 + 1] = ((i * 3) % 200) as u8;
            rgb_a[i * 3 + 2] = ((i * 7) % 200) as u8;
            rgb_b[i * 3] = rgb_a[i * 3].saturating_add(15);
            rgb_b[i * 3 + 1] = rgb_a[i * 3 + 1];
            rgb_b[i * 3 + 2] = rgb_a[i * 3 + 2];
        }
        let fa = Frame::new(w, h, rgb_a);
        let fb = Frame::new(w, h, rgb_b);

        let exact_ssim_bytes = ssim_working_bytes(w, h).unwrap();
        assert_eq!(exact_ssim_bytes, 6 * (w * h * 8) as u64);

        let tight_ssim = BudgetGuard::with_ceiling(ResourceMode::Standard, exact_ssim_bytes - 1);
        let err = ssim(&fa, &fb, &tight_ssim, false)
            .expect_err("SSIM must refuse when ceiling is 1 byte below exact 6-plane peak");
        assert!(err.contains("memory budget ceiling"), "{err}");

        let exact_budget = BudgetGuard::with_ceiling(ResourceMode::Standard, exact_ssim_bytes);
        let score_seq = ssim(&fa, &fb, &exact_budget, false)
            .expect("SSIM must succeed at exact 6-plane peak (scalar)");
        let score_par = ssim(&fa, &fb, &exact_budget, true)
            .expect("SSIM must succeed at exact 6-plane peak (parallel)");
        assert_eq!(score_seq.to_bits(), score_par.to_bits());
        assert!(score_seq > 0.0 && score_seq < 1.0);

        // 2. render_comparison enforces BudgetGuard across all 5 modes.
        for mode in MODES {
            let expected_out = if mode == "side_by_side" {
                (w * 2 * h * 3) as u64
            } else {
                (w * h * 3) as u64
            };
            let too_small = BudgetGuard::with_ceiling(ResourceMode::Standard, expected_out - 1);
            let err = render_comparison(mode, &fa, &fb, 0.5, 2.0, &too_small, false)
                .expect_err("render_comparison must enforce R16 ceiling");
            assert!(err.contains("memory budget ceiling"), "{mode}: {err}");

            let exact = BudgetGuard::with_ceiling(ResourceMode::Standard, expected_out);
            let rendered = render_comparison(mode, &fa, &fb, 0.5, 2.0, &exact, false)
                .expect("render_comparison must succeed at exact output size");
            assert_eq!(rendered.rgb.len() as u64, expected_out);
        }

        // 3. frame_to_even_bgra enforces BudgetGuard.
        let bgra_bytes = (w * h * 4) as u64;
        let bgra_too_small = BudgetGuard::with_ceiling(ResourceMode::Standard, bgra_bytes - 1);
        let err = frame_to_even_bgra(&fa, w, h, &bgra_too_small)
            .expect_err("frame_to_even_bgra must enforce R16 ceiling");
        assert!(err.contains("memory budget ceiling"), "{err}");
        let bgra_ok = frame_to_even_bgra(
            &fa,
            w,
            h,
            &BudgetGuard::with_ceiling(ResourceMode::Standard, bgra_bytes),
        )
        .expect("frame_to_even_bgra must succeed at exact BGRA size");
        assert_eq!(bgra_ok.len() as u64, bgra_bytes);

        // 4. stage_still enforces BudgetGuard for both PNG and BMP and round-trips bit-exact
        //    (including multi-block >65535 B PNGs).
        for (ext, format) in [("png", OutputFormat::Png), ("bmp", OutputFormat::Bmp)] {
            let encoded_bytes = still_encode_bytes(&format, w, h).unwrap();
            let exact_stage = fa.rgb.len() as u64 + encoded_bytes;
            let out_path = dir.path.join(format!("stage_test.{ext}"));
            let too_small = BudgetGuard::with_ceiling(ResourceMode::Standard, exact_stage - 1);
            let err = stage_still(&out_path, &format, &fa, &too_small)
                .err()
                .expect("stage_still must enforce R16 ceiling");
            assert!(err.contains("memory budget ceiling"), "{ext}: {err}");

            let guard = stage_still(
                &out_path,
                &format,
                &fa,
                &BudgetGuard::with_ceiling(ResourceMode::Standard, exact_stage),
            )
            .expect("stage_still must succeed at exact frame+encoded ceiling");
            let staged_bytes = std::fs::read(guard.path()).unwrap();
            assert_eq!(staged_bytes.len() as u64, encoded_bytes);
            let decoded = match format {
                OutputFormat::Png => decode_png(&staged_bytes).unwrap(),
                OutputFormat::Bmp => decode_bmp(&staged_bytes).unwrap(),
                OutputFormat::Video(_) => unreachable!(),
            };
            assert_eq!(decoded.rgb, fa.rgb);
        }

        // Verify multi-block (>65535 B) encode_png_with_budget round-trips bit-exact.
        let (mw, mh) = (256usize, 256usize);
        let mut big_rgb = vec![0u8; mw * mh * 3];
        for (i, byte) in big_rgb.iter_mut().enumerate() {
            *byte = ((i * 13 + 7) & 0xFF) as u8;
        }
        let big_png = encode_png_with_budget(mw, mh, &big_rgb, &BudgetGuard::active())
            .expect("multi-block PNG encodes");
        assert!(big_png.len() > 65_535);
        let big_dec = decode_png(&big_png).expect("multi-block PNG decodes");
        assert_eq!(big_dec.width, mw);
        assert_eq!(big_dec.height, mh);
        assert_eq!(big_dec.rgb, big_rgb);

        // 5. load_input enforces meta.len() before reading AND accounts for cumulative
        //    first + second residency via reserved_bytes.
        let png_path = dir.path.join("input_32.png");
        let png_bytes = encode_png_with_budget(w, h, &fa.rgb, &BudgetGuard::active()).unwrap();
        std::fs::write(&png_path, &png_bytes).unwrap();

        let tiny_file_budget =
            BudgetGuard::with_ceiling(ResourceMode::Standard, (png_bytes.len() - 1) as u64);
        let err = load_input(&png_path, &tiny_file_budget)
            .err()
            .expect("load_input must refuse before reading when file size exceeds ceiling");
        assert!(err.contains("memory budget ceiling"), "{err}");

        // Single PNG decode fits in 4 * rgb_len + file_len, but reserving first input pushes
        // combined residency over a tight ceiling.
        let single_peak =
            png_bytes.len() as u64 + (h * (w * 3 + 1)) as u64 + (w * h * 3) as u64 * 2;
        let combined_ceiling = single_peak + 1024;
        let base_budget = BudgetGuard::with_ceiling(ResourceMode::Standard, combined_ceiling);
        let loaded_first =
            load_input(&png_path, &base_budget).expect("first input fits within ceiling");
        let first_bytes = loaded_first.resident();
        let budget_with_first = base_budget
            .with_reserved(first_bytes, "first comparison input")
            .unwrap();
        let err = load_input(&png_path, &budget_with_first)
            .err()
            .expect("second input must be refused when first + second decode exceeds ceiling");
        assert!(err.contains("memory budget ceiling"), "{err}");
    }

    #[test]
    fn r16_yolo_lifts_max_stream_batch_frames_and_high_core_scales_with_workers() {
        let mut high_core = active_topology();
        high_core.cpu_cores = 64;
        high_core.default_workers = 64;

        // YOLO mode lifts MAX_STREAM_BATCH_FRAMES (32) completely and ignores tight ceiling.
        let yolo_budget = BudgetGuard::with_ceiling(ResourceMode::Yolo, 1024);
        let yolo_batch =
            choose_stream_batch_size(&high_core, &yolo_budget, 128, 1_000_000, 500_000)
                .expect("YOLO mode lifts all software memory and batch caps");
        assert_eq!(yolo_batch, 128);
        assert!(yolo_batch > MAX_STREAM_BATCH_FRAMES);

        // Standard mode on a 64-core host scales batch size up to worker count (64 > 32)
        // when RAM headroom permits.
        let generous_std =
            BudgetGuard::with_ceiling(ResourceMode::Standard, 16 * 1024 * 1024 * 1024);
        let std_high_core =
            choose_stream_batch_size(&high_core, &generous_std, 128, 10_000_000, 1_000_000)
                .expect("Standard mode scales batch to high-core worker count");
        assert_eq!(std_high_core, 64);

        // Standard mode still clamps batch size strictly when RAM headroom is tight.
        let tight_std = BudgetGuard::with_ceiling(ResourceMode::Standard, 22_000_000);
        let std_clamped =
            choose_stream_batch_size(&high_core, &tight_std, 128, 10_000_000, 1_000_000)
                .expect("Standard mode clamps batch to available RAM headroom");
        assert_eq!(std_clamped, 12);

        // Smaller hosts (8 cores) keep bounded streaming batches (workers * 2 = 16).
        let mut small_host = high_core;
        small_host.cpu_cores = 8;
        small_host.default_workers = 8;
        let std_small =
            choose_stream_batch_size(&small_host, &generous_std, 128, 10_000_000, 1_000_000)
                .expect("Standard mode bounds batch for smaller hosts");
        assert_eq!(std_small, 16);
    }

    #[test]
    fn inflate_zlib_and_decode_png_reject_fdict_preset_dictionary() {
        // Construct a valid RFC 1950 header with FDICT=1 (CMF=0x78, FLG=0xBB:
        // (0x78 * 256 + 0xBB) = 30907, 30907 % 31 == 0, FLG & 0x20 == 0x20),
        // followed by a 4-byte DICTID and a valid stored deflate block + Adler-32.
        let raw_scanlines = [0u8, 10, 20, 30]; // 1x1 RGB PNG scanline
        let mut fdict_zlib = vec![0x78, 0xBB, 0x01, 0x02, 0x03, 0x04];
        fdict_zlib.push(1); // final stored block
        let len = raw_scanlines.len() as u16;
        fdict_zlib.extend_from_slice(&len.to_le_bytes());
        fdict_zlib.extend_from_slice(&(!len).to_le_bytes());
        fdict_zlib.extend_from_slice(&raw_scanlines);
        fdict_zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

        let err = inflate_zlib(&fdict_zlib, raw_scanlines.len())
            .expect_err("ISO/IEC 15948 forbids PNG zlib preset dictionaries (FDICT=1)");
        assert!(
            err.contains("FDICT") || err.contains("preset dictionary"),
            "{err}"
        );

        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_png_chunk(&mut png, b"IHDR", &ihdr);
        push_png_chunk(&mut png, b"IDAT", &fdict_zlib);
        push_png_chunk(&mut png, b"IEND", &[]);

        let err = decode_png(&png)
            .expect_err("decode_png must reject valid-CRC PNG carrying FDICT=1 zlib stream");
        assert!(
            err.contains("FDICT") || err.contains("preset dictionary"),
            "{err}"
        );
    }

    fn test_mp4_box(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }

    fn build_av1_mp4(
        width: u16,
        height: u16,
        av1c: &[u8],
        samples: &[Vec<u8>],
        color_nclx: Option<(u16, u16, u16, bool)>,
    ) -> Vec<u8> {
        let mut ftyp_body = Vec::new();
        ftyp_body.extend_from_slice(b"isom");
        ftyp_body.extend_from_slice(&0x200u32.to_be_bytes());
        ftyp_body.extend_from_slice(b"isomav01mp41");
        let ftyp = test_mp4_box(b"ftyp", &ftyp_body);

        let mut mdat_body = Vec::new();
        let mut sizes = Vec::with_capacity(samples.len());
        for s in samples {
            sizes.push(s.len() as u32);
            mdat_body.extend_from_slice(s);
        }
        let mdat = test_mp4_box(b"mdat", &mdat_body);

        // Build av01 sample entry (78 bytes header + av1C + optional colr)
        let mut entry = vec![0u8; 78];
        entry[6..8].copy_from_slice(&1u16.to_be_bytes()); // data_ref_idx
        entry[24..26].copy_from_slice(&width.to_be_bytes());
        entry[26..28].copy_from_slice(&height.to_be_bytes());
        entry[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        entry[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        entry[40..42].copy_from_slice(&1u16.to_be_bytes());
        entry[74..76].copy_from_slice(&24u16.to_be_bytes());
        entry[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
        entry.extend_from_slice(&test_mp4_box(b"av1C", av1c));
        if let Some((prim, trc, mat, full)) = color_nclx {
            let mut colr = Vec::with_capacity(11);
            colr.extend_from_slice(b"nclx");
            colr.extend_from_slice(&prim.to_be_bytes());
            colr.extend_from_slice(&trc.to_be_bytes());
            colr.extend_from_slice(&mat.to_be_bytes());
            colr.push(if full { 0x80 } else { 0x00 });
            entry.extend_from_slice(&test_mp4_box(b"colr", &colr));
        }
        let av01_box = test_mp4_box(b"av01", &entry);
        let mut stsd_body = vec![0u8; 8];
        stsd_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&av01_box);
        let stsd = test_mp4_box(b"stsd", &stsd_body);

        let mut stts_body = vec![0u8; 8];
        stts_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        stts_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        stts_body.extend_from_slice(&1000u32.to_be_bytes());
        let stts = test_mp4_box(b"stts", &stts_body);

        let mut stsc_body = vec![0u8; 8];
        stsc_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        let stsc = test_mp4_box(b"stsc", &stsc_body);

        let mut stsz_body = vec![0u8; 12];
        stsz_body[8..12].copy_from_slice(&(samples.len() as u32).to_be_bytes());
        for sz in &sizes {
            stsz_body.extend_from_slice(&sz.to_be_bytes());
        }
        let stsz = test_mp4_box(b"stsz", &stsz_body);

        let mdat_data_offset = (ftyp.len() + 8) as u32;
        let mut stco_body = vec![0u8; 8];
        stco_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        stco_body.extend_from_slice(&mdat_data_offset.to_be_bytes());
        let stco = test_mp4_box(b"stco", &stco_body);

        let stbl = test_mp4_box(b"stbl", &[stsd, stts, stsc, stsz, stco].concat());
        let minf = test_mp4_box(b"minf", &stbl);
        let mut mdhd_body = vec![0u8; 24];
        mdhd_body[12..16].copy_from_slice(&25_000u32.to_be_bytes());
        mdhd_body[16..20].copy_from_slice(&((samples.len() as u32) * 1000).to_be_bytes());
        let mdhd = test_mp4_box(b"mdhd", &mdhd_body);
        let mut hdlr_body = vec![0u8; 24];
        hdlr_body[8..12].copy_from_slice(b"vide");
        let hdlr = test_mp4_box(b"hdlr", &hdlr_body);
        let mdia = test_mp4_box(b"mdia", &[mdhd, hdlr, minf].concat());
        let mut tkhd_body = vec![0u8; 84];
        tkhd_body[3] = 3;
        tkhd_body[12..16].copy_from_slice(&1u32.to_be_bytes());
        let tkhd = test_mp4_box(b"tkhd", &tkhd_body);
        let trak = test_mp4_box(b"trak", &[tkhd, mdia].concat());
        let mut mvhd_body = vec![0u8; 100];
        mvhd_body[12..16].copy_from_slice(&25_000u32.to_be_bytes());
        let mvhd = test_mp4_box(b"mvhd", &mvhd_body);
        let moov = test_mp4_box(b"moov", &[mvhd, trak].concat());
        [ftyp, mdat, moov].concat()
    }

    fn ebml_vint_size(val: usize) -> Vec<u8> {
        if val < 127 {
            vec![(val as u8) | 0x80]
        } else if val < 16383 {
            let v = (val as u16) | 0x4000;
            v.to_be_bytes().to_vec()
        } else {
            let v = (val as u32) | 0x1000_0000;
            v.to_be_bytes().to_vec()
        }
    }

    fn ebml_el(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&ebml_vint_size(body.len()));
        out.extend_from_slice(body);
        out
    }

    fn build_av1_mkv(
        width: u16,
        height: u16,
        av1c: &[u8],
        samples: &[Vec<u8>],
        colour_matrix: Option<u8>,
    ) -> Vec<u8> {
        let ebml_hdr = ebml_el(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &ebml_el(&[0x42, 0x82], b"matroska"),
        );
        let info = ebml_el(
            &[0x15, 0x49, 0xA9, 0x66],
            &ebml_el(&[0x2A, 0xD7, 0xB1], &1_000_000u32.to_be_bytes()),
        );
        let mut video_body = Vec::new();
        video_body.extend_from_slice(&ebml_el(&[0xB0], &width.to_be_bytes()));
        video_body.extend_from_slice(&ebml_el(&[0xBA], &height.to_be_bytes()));
        if let Some(m) = colour_matrix {
            let colour = ebml_el(&[0x55, 0xB0], &ebml_el(&[0x55, 0xB1], &[m]));
            video_body.extend_from_slice(&colour);
        }
        let mut entry = Vec::new();
        entry.extend_from_slice(&ebml_el(&[0xD7], &[1])); // TrackNumber = 1
        entry.extend_from_slice(&ebml_el(&[0x83], &[1])); // TrackType = video
        entry.extend_from_slice(&ebml_el(&[0x86], b"V_AV1")); // CodecID
        entry.extend_from_slice(&ebml_el(&[0x63, 0xA2], av1c)); // CodecPrivate
        entry.extend_from_slice(&ebml_el(&[0x23, 0xE3, 0x83], &40_000_000u32.to_be_bytes()));
        entry.extend_from_slice(&ebml_el(&[0xE0], &video_body));
        let tracks = ebml_el(&[0x16, 0x54, 0xAE, 0x6B], &ebml_el(&[0xAE], &entry));

        let mut cluster_body = ebml_el(&[0xE7], &[0]);
        for (i, sample) in samples.iter().enumerate() {
            let mut sb = Vec::with_capacity(4 + sample.len());
            sb.push(0x81); // track 1
            sb.extend_from_slice(&((i as i16) * 40).to_be_bytes());
            sb.push(0x80); // keyframe
            sb.extend_from_slice(sample);
            cluster_body.extend_from_slice(&ebml_el(&[0xA3], &sb));
        }
        let cluster = ebml_el(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body);
        let segment = ebml_el(
            &[0x18, 0x53, 0x80, 0x67],
            &[info, tracks, cluster].concat(),
        );
        [ebml_hdr, segment].concat()
    }

    #[test]
    fn dimension_mismatch_is_explicitly_surfaced_in_response_sidecar_and_preview() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-dim-mismatch");
        let a = dir.path.join("a_24x16.png");
        let b = dir.path.join("b_36x24.png");
        let out = dir.path.join("diff.png");
        std::fs::write(
            &a,
            encode_png_with_budget(24, 16, &vec![100u8; 24 * 16 * 3], &BudgetGuard::active())
                .unwrap(),
        )
        .unwrap();
        std::fs::write(
            &b,
            encode_png_with_budget(36, 24, &vec![100u8; 36 * 24 * 3], &BudgetGuard::active())
                .unwrap(),
        )
        .unwrap();

        let req = json!({
            "source": a,
            "second": b,
            "output": out,
            "mode": "difference",
            "metrics": true,
        });
        let resp = operation(&req).expect("cross-resolution compare succeeds");
        assert_eq!(resp["mismatch"], true);
        assert_eq!(resp["dimension_mismatch"], true);
        assert_eq!(resp["timing_mismatch"], false);
        assert_eq!(resp["dimension_alignment"]["matched"], false);
        assert_eq!(resp["dimension_alignment"]["reference"], "first");
        assert_eq!(resp["dimension_alignment"]["reference_dimensions"], json!([24, 16]));
        assert_eq!(resp["dimension_alignment"]["first_dimensions"], json!([24, 16]));
        assert_eq!(resp["dimension_alignment"]["second_dimensions"], json!([36, 24]));
        assert_eq!(resp["dimension_alignment"]["resampled_input"], "second");
        assert_eq!(resp["dimension_alignment"]["resampler"], "lanczos3");
        assert_eq!(resp["metrics"]["dimensions_matched"], false);
        assert_eq!(resp["metrics"]["resampled_input"], "second");

        // Sidecar metrics.json must carry the exact same dimension mismatch disclosure.
        let sidecar: Value = serde_json::from_slice(
            &std::fs::read(resp["metrics_path"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(sidecar["mismatch"], true);
        assert_eq!(sidecar["dimension_mismatch"], true);
        assert_eq!(sidecar["timing_mismatch"], false);
        assert_eq!(sidecar["dimension_alignment"]["matched"], false);
        assert_eq!(sidecar["dimension_alignment"]["resampled_input"], "second");

        // PreviewPair must also surface dimension mismatch explicitly.
        let pair = preview(&req, 0).expect("preview succeeds");
        assert!(pair.mismatch);
        assert!(pair.dimension_mismatch);
        assert!(!pair.timing_mismatch);
        assert_eq!(pair.first_dimensions, (24, 16));
        assert_eq!(pair.second_dimensions, (36, 24));

        // Switching reference to "second" flips resampled_input to "first".
        let out_rev = dir.path.join("diff_rev.png");
        let resp_rev = operation(&json!({
            "source": a,
            "second": b,
            "output": out_rev,
            "mode": "difference",
            "reference": "second",
        }))
        .expect("reversed reference succeeds");
        assert_eq!(resp_rev["dimension_mismatch"], true);
        assert_eq!(resp_rev["dimension_alignment"]["reference_dimensions"], json!([36, 24]));
        assert_eq!(resp_rev["dimension_alignment"]["resampled_input"], "first");

        // Matching dimensions report clean matched alignment.
        let out_same = dir.path.join("diff_same.png");
        let resp_same = operation(&json!({
            "source": a,
            "second": a,
            "output": out_same,
            "mode": "difference",
        }))
        .expect("same-dimension compare succeeds");
        assert_eq!(resp_same["mismatch"], false);
        assert_eq!(resp_same["dimension_mismatch"], false);
        assert_eq!(resp_same["dimension_alignment"]["matched"], true);
        assert!(resp_same["dimension_alignment"]["resampled_input"].is_null());
    }

    #[test]
    fn yuv_color_matrix_metadata_drives_bt601_bt709_and_bt2020_decoding() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 16 << 20);
        let (w, h) = (16usize, 16usize);
        let y = vec![145u16; w * h];
        let u = vec![54u16; (w / 2) * (h / 2)];
        let v = vec![34u16; (w / 2) * (h / 2)];

        let mut samples_by_matrix = Vec::new();
        for (prim, trc, mat, expected_name) in [
            (6u8, 6u8, 6u8, "bt601"),
            (1u8, 1u8, 1u8, "bt709"),
            (9u8, 14u8, 9u8, "bt2020_ncl"),
        ] {
            let cfg = crate::media_pipeline::av1_comparison_codec::Av1EncodeConfig {
                width: w,
                height: h,
                bit_depth: 8,
                subsampling_x: true,
                subsampling_y: true,
                monochrome: false,
                color_primaries: prim,
                transfer_characteristics: trc,
                matrix_coefficients: mat,
                full_range: false,
                base_q_idx: 0,
                frame_rate: Some((25, 1)),
            };
            let (av1c, samples) =
                crate::media_pipeline::av1_comparison_codec::encode_av1_stream(&cfg, &[(y.clone(), u.clone(), v.clone())])
                    .unwrap();
            let mut dec = VideoDecoder::av1(&av1c, VideoColorSpec::default(), &budget).unwrap();
            let mut rgb = None;
            dec.push(&samples[0], &budget, |pic, _| {
                assert_eq!(pic.color.matrix, mat);
                assert_eq!(pic.color.matrix_name(), expected_name);
                rgb = Some([pic.rgb24[0], pic.rgb24[1], pic.rgb24[2]]);
                Ok(())
            })
            .unwrap();
            samples_by_matrix.push((mat, rgb.unwrap()));
        }
        // Same coded YUV under BT.601 vs BT.709 vs BT.2020 must produce distinct green channels.
        assert_ne!(
            samples_by_matrix[0].1[1], samples_by_matrix[1].1[1],
            "BT.601 vs BT.709 must not use a hardcoded matrix: {samples_by_matrix:?}"
        );
        assert_ne!(
            samples_by_matrix[1].1[1], samples_by_matrix[2].1[1],
            "BT.709 vs BT.2020 must not use a hardcoded matrix: {samples_by_matrix:?}"
        );

        // Container colr fallback must override unspecified (2) bitstream matrix.
        let cfg_unspec = crate::media_pipeline::av1_comparison_codec::Av1EncodeConfig {
            width: w,
            height: h,
            bit_depth: 8,
            subsampling_x: true,
            subsampling_y: true,
            monochrome: false,
            color_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            full_range: false,
            base_q_idx: 0,
            frame_rate: Some((25, 1)),
        };
        let (av1c_u, samples_u) = crate::media_pipeline::av1_comparison_codec::encode_av1_stream(
            &cfg_unspec,
            &[(y, u, v)],
        )
        .unwrap();
        let mut dec_fb = VideoDecoder::av1(
            &av1c_u,
            VideoColorSpec {
                primaries: Some(9),
                transfer: Some(14),
                matrix: Some(9),
                full_range: Some(false),
            },
            &budget,
        )
        .unwrap();
        let mut fb_rgb = None;
        dec_fb
            .push(&samples_u[0], &budget, |pic, _| {
                assert_eq!(pic.color.matrix, 9);
                fb_rgb = Some([pic.rgb24[0], pic.rgb24[1], pic.rgb24[2]]);
                Ok(())
            })
            .unwrap();
        assert_eq!(fb_rgb.unwrap(), samples_by_matrix[2].1);
    }

    #[test]
    fn high_depth_16bit_png_and_12bit_av1_output_16bit_png_without_8bit_cap() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-high-depth-png16");
        let budget = BudgetGuard::active();

        // Both 32770 and 33020 quantize to 8-bit 128!
        let px_a = vec![[32770u16, 32770, 32770, u16::MAX]; 16 * 16];
        let px_b = vec![[33020u16, 33020, 33020, u16::MAX]; 16 * 16];
        let path_a = dir.path.join("a16.png");
        let path_b = dir.path.join("b16.png");
        std::fs::write(&path_a, encode_png16_with_budget(16, 16, &px_a, false, &budget).unwrap())
            .unwrap();
        std::fs::write(&path_b, encode_png16_with_budget(16, 16, &px_b, false, &budget).unwrap())
            .unwrap();

        let out_sbs = dir.path.join("sbs16.png");
        let resp = operation(&json!({
            "source": path_a,
            "second": path_b,
            "output": out_sbs,
            "mode": "side_by_side",
        }))
        .expect("16-bit PNG side_by_side succeeds");
        assert_eq!(resp["output_bit_depth"], 16);
        assert_eq!(resp["first"]["bit_depth"], 16);
        assert_eq!(resp["metrics"]["display"], "16-bit RGB");
        assert_eq!(resp["metrics"]["max_delta_u16"], 250);

        // Read back the output PNG and confirm its IHDR is genuinely 16-bit AND exact u16 samples survived!
        let out_bytes = std::fs::read(&out_sbs).unwrap();
        assert_eq!(out_bytes[24], 16, "output PNG IHDR bit_depth must be 16 (no 8-bit cap)");
        let readback = decode_png(&out_bytes).expect("16-bit output PNG decodes");
        assert_eq!(readback.bit_depth, 16);
        let exact = readback.precise.as_ref().expect("16-bit readback has precise plane");
        assert_eq!(exact[0][0], 32770, "left half preserved exact u16 sample 32770");
        assert_eq!(exact[16][0], 33020, "right half preserved exact u16 sample 33020");

        let out_diff = dir.path.join("diff16.png");
        operation(&json!({
            "source": path_a,
            "second": path_b,
            "output": out_diff,
            "mode": "difference",
        }))
        .expect("16-bit PNG difference succeeds");
        let diff_rb = decode_png(&std::fs::read(&out_diff).unwrap()).unwrap();
        assert_eq!(diff_rb.bit_depth, 16);
        assert_eq!(diff_rb.precise.as_ref().unwrap()[0][0], 250);
    }

    #[test]
    fn av1_decodes_and_compares_across_ivf_raw_obu_mp4_and_mkv() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-av1-containers");
        let (w, h) = (16usize, 16usize);
        // 12-bit BT.2020 AV1 with sub-8-bit luminance difference (2048 vs 2056 in 12-bit!)
        let cfg = crate::media_pipeline::av1_comparison_codec::Av1EncodeConfig {
            width: w,
            height: h,
            bit_depth: 12,
            subsampling_x: true,
            subsampling_y: true,
            monochrome: false,
            color_primaries: 9,
            transfer_characteristics: 14,
            matrix_coefficients: 9,
            full_range: false,
            base_q_idx: 0,
            frame_rate: Some((25, 1)),
        };
        let frame_a = (vec![2048u16; w * h], vec![2048u16; 64], vec![2048u16; 64]);
        let frame_b = (vec![2056u16; w * h], vec![2048u16; 64], vec![2048u16; 64]);
        let (av1c_a, samples_a) =
            crate::media_pipeline::av1_comparison_codec::encode_av1_stream(&cfg, &[frame_a]).unwrap();
        let (av1c_b, samples_b) =
            crate::media_pipeline::av1_comparison_codec::encode_av1_stream(&cfg, &[frame_b]).unwrap();

        let ivf_a = dir.path.join("a12.ivf");
        let ivf_b = dir.path.join("b12.ivf");
        let obu_a = dir.path.join("a12.av1");
        let mp4_a = dir.path.join("a12.mp4");
        let mkv_a = dir.path.join("a12.mkv");
        let mkv_b = dir.path.join("b12.mkv");

        std::fs::write(
            &ivf_a,
            crate::media_pipeline::av1_comparison_codec::write_ivf(w, h, 25, 1, &samples_a).unwrap(),
        )
        .unwrap();
        std::fs::write(
            &ivf_b,
            crate::media_pipeline::av1_comparison_codec::write_ivf(w, h, 25, 1, &samples_b).unwrap(),
        )
        .unwrap();
        std::fs::write(&obu_a, &samples_a[0]).unwrap();
        std::fs::write(
            &mp4_a,
            build_av1_mp4(w as u16, h as u16, &av1c_a, &samples_a, Some((9, 14, 9, false))),
        )
        .unwrap();
        std::fs::write(
            &mkv_a,
            build_av1_mkv(w as u16, h as u16, &av1c_a, &samples_a, Some(9)),
        )
        .unwrap();
        std::fs::write(
            &mkv_b,
            build_av1_mkv(w as u16, h as u16, &av1c_b, &samples_b, Some(9)),
        )
        .unwrap();

        // Cross-container identical compare: MP4 AV1 vs MKV AV1 vs IVF AV1 vs raw .av1 OBU!
        for (tag, left, right) in [
            ("mp4_vs_mkv", &mp4_a, &mkv_a),
            ("ivf_vs_obu", &ivf_a, &obu_a),
            ("mp4_vs_ivf", &mp4_a, &ivf_a),
        ] {
            let out = dir.path.join(format!("{tag}.png"));
            let resp = operation(&json!({
                "source": left,
                "second": right,
                "output": out,
                "mode": "difference",
            }))
            .unwrap_or_else(|e| panic!("AV1 {tag} compare failed: {e}"));
            assert_eq!(resp["first"]["bit_depth"], 12, "{tag}: {resp}");
            assert_eq!(resp["second"]["bit_depth"], 12, "{tag}: {resp}");
            assert_eq!(resp["first"]["color_matrix"], "bt2020_ncl", "{tag}: {resp}");
            assert_eq!(resp["output_bit_depth"], 16, "{tag}: {resp}");
            assert_eq!(resp["metrics"]["identical_frames"], 1, "{tag}: {resp}");
            assert_eq!(resp["metrics"]["max_delta_u16"], 0, "{tag}: {resp}");
        }

        // Sub-8-bit difference in 12-bit AV1 (IVF A vs MKV B) MUST survive without 8-bit cap!
        let diff_out = dir.path.join("av1_12bit_diff.png");
        let diff_resp = operation(&json!({
            "source": ivf_a,
            "second": mkv_b,
            "output": diff_out,
            "mode": "difference",
        }))
        .expect("12-bit AV1 cross-container diff succeeds");
        assert_eq!(diff_resp["metrics"]["identical_frames"], 0);
        assert!(
            diff_resp["metrics"]["max_delta_u16"].as_u64().unwrap() > 0,
            "12-bit AV1 sub-8-bit difference must survive: {diff_resp}"
        );

        // Spoofed IVF magic under .mp4 extension must be refused.
        let spoof = dir.path.join("spoof.mp4");
        std::fs::copy(&ivf_a, &spoof).unwrap();
        let err = operation(&json!({
            "source": spoof,
            "second": ivf_a,
            "output": dir.path.join("spoof_out.png"),
        }))
        .expect_err("IVF bytes under .mp4 extension must be refused");
        assert!(err.contains("IVF") && err.contains("contradicts"), "{err}");
    }

    #[test]
    fn prores_staging_enforces_both_memory_and_disk_budgets_and_yolo_lifts_caps() {
        let (w, h) = (64usize, 64usize);
        let mut enc = crate::media_pipeline::prores::ProResEncoder::new(
            w,
            h,
            crate::media_pipeline::prores::ProResProfile::Hq,
        );
        let rgba16 = vec![[32768u16, 20000, 40000, u16::MAX]; w * h];
        let packet = enc.encode_rgba16(&rgba16).expect("encode ProRes HQ frame");
        let hdr = crate::media_pipeline::prores::inspect_prores_header(&packet).unwrap();
        let work_bytes = crate::media_pipeline::prores::prores_decode_working_bytes(&hdr).unwrap();

        // 1. Pre-decode memory budget check refuses BEFORE decoding when RAM ceiling is below work_bytes.
        let tight_ram = BudgetGuard::with_ceiling(ResourceMode::Standard, work_bytes - 1);
        let mut dec = VideoDecoder::prores(VideoColorSpec::default());
        let err = dec
            .push(&packet, &tight_ram, |_, _| Ok(()))
            .expect_err("ProRes decode must be refused before allocation when RAM ceiling is too small");
        assert!(
            err.contains("ProRes frame decode") && err.contains("memory budget ceiling"),
            "{err}"
        );

        // 2. Disk staging budget check enforces ProRes spool size (8 + 3*px + 8*px per frame).
        let one_record = 8u64 + (w * h * 11) as u64;
        let disk_budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 16 << 20)
            .with_disk_ceiling(one_record + 64);
        let mut spool = LoadedInput::video_precise(Path::new("prores.mov"), w, h, (25, 1)).unwrap();
        let mut decoded_rgb = Vec::new();
        let mut decoded_rgba16 = Vec::new();
        dec.push(&packet, &disk_budget, |pic, b| {
            decoded_rgb = pic.rgb24.clone();
            decoded_rgba16 = pic.rgba16.clone().unwrap();
            spool.push_timed_picture_precise(&pic.rgb24, pic.rgba16.as_ref().unwrap(), 0, b)
        })
        .expect("first ProRes frame fits inside disk staging budget");
        assert_eq!(spool.meta.frames, 1);
        assert_eq!(spool.staged_bytes(), one_record);

        // Second ProRes frame must be refused BEFORE writing to disk!
        let err = spool
            .push_timed_picture_precise(&decoded_rgb, &decoded_rgba16, 40_000_000, &disk_budget)
            .expect_err("second ProRes frame must exceed disk staging budget ceiling");
        assert!(err.contains("disk staging budget ceiling"), "{err}");
        assert_eq!(spool.meta.frames, 1, "refused frame must not increment frame count");
        assert_eq!(spool.staged_bytes(), one_record);

        // 3. Staging chunk scratch buffer is RAM-budget-checked too (no unchecked Vec::with_capacity).
        let tiny_chunk_ram = BudgetGuard::with_ceiling(ResourceMode::Standard, 1024)
            .with_disk_ceiling(one_record * 4);
        let err = spool
            .push_timed_picture_precise(&decoded_rgb, &decoded_rgba16, 40_000_000, &tiny_chunk_ram)
            .expect_err("precise staging scratch buffer must obey RAM budget");
        assert!(err.contains("memory budget ceiling"), "{err}");

        // 4. YOLO mode lifts both RAM and disk staging caps cleanly.
        let yolo = BudgetGuard::with_ceiling(ResourceMode::Yolo, 128).with_disk_ceiling(128);
        dec.push(&packet, &yolo, |pic, b| {
            spool.push_timed_picture_precise(&pic.rgb24, pic.rgba16.as_ref().unwrap(), 40_000_000, b)
        })
        .expect("YOLO mode lifts ProRes memory and disk staging caps");
        assert_eq!(spool.meta.frames, 2);
    }

    fn build_prores_mov(
        fourcc: [u8; 4],
        width: u16,
        height: u16,
        samples: &[Vec<u8>],
        colr_nclx: Option<(u16, u16, u16, bool)>,
    ) -> Vec<u8> {
        let mp4_box = |tag: &[u8; 4], body: &[u8]| -> Vec<u8> {
            let mut out = Vec::with_capacity(8 + body.len());
            out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(body);
            out
        };
        let mut ftyp = Vec::new();
        ftyp.extend_from_slice(b"qt  ");
        ftyp.extend_from_slice(&0u32.to_be_bytes());
        ftyp.extend_from_slice(b"qt  ");
        let ftyp_box = mp4_box(b"ftyp", &ftyp);

        let mut mdat_body = Vec::new();
        let mut sizes = Vec::with_capacity(samples.len());
        let mut offsets = Vec::with_capacity(samples.len());
        let mut base_offset = ftyp_box.len() + 8;
        for s in samples {
            offsets.push(base_offset as u32);
            sizes.push(s.len() as u32);
            mdat_body.extend_from_slice(s);
            base_offset += s.len();
        }
        let mdat_box = mp4_box(b"mdat", &mdat_body);

        let mut entry = vec![0u8; 78];
        entry[6..8].copy_from_slice(&1u16.to_be_bytes());
        entry[24..26].copy_from_slice(&width.to_be_bytes());
        entry[26..28].copy_from_slice(&height.to_be_bytes());
        entry[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        entry[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        entry[40..42].copy_from_slice(&1u16.to_be_bytes());
        entry[74..76].copy_from_slice(&0x0018u16.to_be_bytes());
        entry[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
        if let Some((p, t, m, fr)) = colr_nclx {
            let mut colr = Vec::with_capacity(11);
            colr.extend_from_slice(b"nclx");
            colr.extend_from_slice(&p.to_be_bytes());
            colr.extend_from_slice(&t.to_be_bytes());
            colr.extend_from_slice(&m.to_be_bytes());
            colr.push(if fr { 0x80 } else { 0x00 });
            entry.extend_from_slice(&mp4_box(b"colr", &colr));
        }
        let mut stsd = Vec::new();
        stsd.extend_from_slice(&0u32.to_be_bytes());
        stsd.extend_from_slice(&1u32.to_be_bytes());
        stsd.extend_from_slice(&mp4_box(&fourcc, &entry));
        let stsd_box = mp4_box(b"stsd", &stsd);

        let mut stts = Vec::new();
        stts.extend_from_slice(&0u32.to_be_bytes());
        stts.extend_from_slice(&1u32.to_be_bytes());
        stts.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        stts.extend_from_slice(&1000u32.to_be_bytes());
        let stts_box = mp4_box(b"stts", &stts);

        let mut stsc = Vec::new();
        stsc.extend_from_slice(&0u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        stsc.extend_from_slice(&1u32.to_be_bytes());
        let stsc_box = mp4_box(b"stsc", &stsc);

        let mut stsz = Vec::new();
        stsz.extend_from_slice(&0u32.to_be_bytes());
        stsz.extend_from_slice(&0u32.to_be_bytes());
        stsz.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
        for sz in &sizes {
            stsz.extend_from_slice(&sz.to_be_bytes());
        }
        let stsz_box = mp4_box(b"stsz", &stsz);

        let mut stco = Vec::new();
        stco.extend_from_slice(&0u32.to_be_bytes());
        stco.extend_from_slice(&(offsets.len() as u32).to_be_bytes());
        for off in &offsets {
            stco.extend_from_slice(&off.to_be_bytes());
        }
        let stco_box = mp4_box(b"stco", &stco);

        let mut stbl = Vec::new();
        stbl.extend_from_slice(&stsd_box);
        stbl.extend_from_slice(&stts_box);
        stbl.extend_from_slice(&stsc_box);
        stbl.extend_from_slice(&stsz_box);
        stbl.extend_from_slice(&stco_box);
        let minf_box = mp4_box(b"minf", &mp4_box(b"stbl", &stbl));

        let mut mdhd = vec![0u8; 24];
        mdhd[12..16].copy_from_slice(&24_000u32.to_be_bytes());
        mdhd[16..20].copy_from_slice(&((samples.len() as u32) * 1000).to_be_bytes());
        let mut hdlr = vec![0u8; 25];
        hdlr[8..12].copy_from_slice(b"vide");
        let mut mdia = Vec::new();
        mdia.extend_from_slice(&mp4_box(b"mdhd", &mdhd));
        mdia.extend_from_slice(&mp4_box(b"hdlr", &hdlr));
        mdia.extend_from_slice(&minf_box);
        let mdia_box = mp4_box(b"mdia", &mdia);

        let mut tkhd = vec![0u8; 84];
        tkhd[3] = 3;
        tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
        tkhd[76..80].copy_from_slice(&(u32::from(width) << 16).to_be_bytes());
        tkhd[80..84].copy_from_slice(&(u32::from(height) << 16).to_be_bytes());
        let mut trak = Vec::new();
        trak.extend_from_slice(&mp4_box(b"tkhd", &tkhd));
        trak.extend_from_slice(&mdia_box);

        let mut mvhd = vec![0u8; 100];
        mvhd[12..16].copy_from_slice(&24_000u32.to_be_bytes());
        mvhd[16..20].copy_from_slice(&((samples.len() as u32) * 1000).to_be_bytes());
        mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());
        let mut moov = Vec::new();
        moov.extend_from_slice(&mp4_box(b"mvhd", &mvhd));
        moov.extend_from_slice(&mp4_box(b"trak", &trak));

        let mut out = Vec::new();
        out.extend_from_slice(&ftyp_box);
        out.extend_from_slice(&mdat_box);
        out.extend_from_slice(&mp4_box(b"moov", &moov));
        out
    }

    #[test]
    fn ab_compare_prores_4444_mov_preserves_12bit_and_alpha() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("prores-4444-ab");
        let (w, h) = (32usize, 32usize);

        // Two ap4h MOVs with IDENTICAL 12-bit YCbCr planes but DIFFERENT 16-bit alpha!
        let y12 = vec![2048u16; w * h];
        let cb12 = vec![2048u16; w * h];
        let cr12 = vec![2048u16; w * h];
        let alpha_a = vec![u16::MAX; w * h];
        let mut alpha_b = vec![u16::MAX; w * h];
        for row in 0..16 {
            for col in 0..16 {
                alpha_b[row * w + col] = 0x4000;
            }
        }
        let mut enc_4444 = crate::media_pipeline::prores::ProResEncoder::new(
            w,
            h,
            crate::media_pipeline::prores::ProResProfile::ProRes4444,
        );
        enc_4444.qscale = 1;
        let sample_a = enc_4444
            .encode_yuv444p12_alpha(&y12, &cb12, &cr12, Some(&alpha_a), 2)
            .unwrap();
        let sample_b = enc_4444
            .encode_yuv444p12_alpha(&y12, &cb12, &cr12, Some(&alpha_b), 2)
            .unwrap();

        let mov_a = dir.path.join("a_ap4h.mov");
        let mov_b = dir.path.join("b_ap4h.mov");
        std::fs::write(
            &mov_a,
            build_prores_mov(*b"ap4h", w as u16, h as u16, &[sample_a], Some((1, 1, 1, false))),
        )
        .unwrap();
        std::fs::write(
            &mov_b,
            build_prores_mov(*b"ap4h", w as u16, h as u16, &[sample_b], Some((1, 1, 1, false))),
        )
        .unwrap();

        let out_alpha = dir.path.join("alpha_diff.png");
        let resp = operation(&json!({
            "source": mov_a,
            "second": mov_b,
            "output": out_alpha,
            "mode": "difference",
            "metrics": true,
        }))
        .expect("ProRes 4444 ap4h compare must succeed without rejecting format");
        assert_eq!(resp["first"]["bit_depth"], 12, "{resp}");
        assert_eq!(resp["second"]["bit_depth"], 12, "{resp}");
        assert_eq!(resp["output_bit_depth"], 16, "{resp}");
        assert_eq!(resp["metrics"]["alpha_included"], true, "{resp}");
        assert_eq!(resp["metrics"]["identical_frames"], 0, "alpha difference must be detected: {resp}");
        assert_eq!(
            resp["metrics"]["max_delta_u16"],
            u64::from(u16::MAX - 0x4000),
            "exact 16-bit alpha peak delta must survive: {resp}"
        );
        let sidecar: Value = serde_json::from_str(
            &std::fs::read_to_string(resp["metrics_path"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        let ch = &sidecar["frames"][0]["channels"];
        assert!(
            ch["alpha"]["mean_delta"].as_f64().unwrap() > 10.0,
            "alpha channel mean_delta must reflect preserved 16-bit alpha: {sidecar}"
        );
        assert_eq!(
            ch["red"]["mean_delta"].as_f64().unwrap(),
            0.0,
            "RGB channels are identical: {sidecar}"
        );

        // Two ap4x MOVs differing ONLY by a sub-10-bit 12-bit luma LSB (2048 vs 2049)!
        let mut y12_step = y12.clone();
        for row in 0..8 {
            for col in 0..8 {
                y12_step[row * w + col] = 2049;
            }
        }
        let mut enc_xq = crate::media_pipeline::prores::ProResEncoder::new(
            w,
            h,
            crate::media_pipeline::prores::ProResProfile::ProRes4444Xq,
        );
        enc_xq.qscale = 1;
        let xq_a = enc_xq
            .encode_yuv444p12_alpha(&y12, &cb12, &cr12, None, 0)
            .unwrap();
        let xq_b = enc_xq
            .encode_yuv444p12_alpha(&y12_step, &cb12, &cr12, None, 0)
            .unwrap();
        let mov_xq_a = dir.path.join("a_ap4x.mov");
        let mov_xq_b = dir.path.join("b_ap4x.mov");
        std::fs::write(
            &mov_xq_a,
            build_prores_mov(*b"ap4x", w as u16, h as u16, &[xq_a], Some((1, 1, 1, false))),
        )
        .unwrap();
        std::fs::write(
            &mov_xq_b,
            build_prores_mov(*b"ap4x", w as u16, h as u16, &[xq_b], Some((1, 1, 1, false))),
        )
        .unwrap();
        let resp_xq = operation(&json!({
            "source": mov_xq_a,
            "second": mov_xq_b,
            "output": dir.path.join("xq_12bit_diff.png"),
            "mode": "difference",
        }))
        .expect("ProRes 4444 XQ ap4x compare must succeed");
        assert_eq!(resp_xq["first"]["bit_depth"], 12);
        assert_eq!(resp_xq["metrics"]["identical_frames"], 0);
        assert!(
            resp_xq["metrics"]["max_delta_u16"].as_u64().unwrap() > 0,
            "12-bit 1-LSB luma step must survive through ProRes 4444 XQ decode: {resp_xq}"
        );
    }

    #[test]
    fn av1_matrix_transforms_bt2020_cl_smpte2085_chromaticity_ictcp_and_reject_reserved() {
        use crate::media_pipeline::av1_comparison_codec::{encode_av1_stream, write_ivf, Av1EncodeConfig};
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("av1-matrices");
        let (w, h) = (16usize, 16usize);
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 64 << 20);

        // 1. BT.2020 Constant Luminance (matrix=10) vs BT.2020 NCL (matrix=9) on real 10-bit AV1!
        //    Saturated blue-ish chroma (Y=500, Cb=820, Cr=300) diverges substantially in G between CL and NCL.
        let y10 = vec![500u16; w * h];
        let u10 = vec![820u16; w * h];
        let v10 = vec![300u16; w * h];
        let make_av1_ivf = |name: &str, matrix: u8, primaries: u8, transfer: u8, full_range: bool, y: &[u16], u: &[u16], v: &[u16]| -> PathBuf {
            let cfg = Av1EncodeConfig {
                width: w,
                height: h,
                bit_depth: 10,
                subsampling_x: false,
                subsampling_y: false,
                monochrome: false,
                color_primaries: primaries,
                transfer_characteristics: transfer,
                matrix_coefficients: matrix,
                full_range,
                base_q_idx: 0,
                frame_rate: Some((24, 1)),
            };
            let (_av1c, samples) =
                encode_av1_stream(&cfg, &[(y.to_vec(), u.to_vec(), v.to_vec())]).unwrap();
            let p = dir.path.join(name);
            std::fs::write(&p, write_ivf(w, h, 24, 1, &samples).unwrap()).unwrap();
            p
        };

        let ivf_ncl = make_av1_ivf("bt2020_ncl.ivf", 9, 9, 14, false, &y10, &u10, &v10);
        let ivf_cl = make_av1_ivf("bt2020_cl.ivf", 10, 9, 14, false, &y10, &u10, &v10);
        let resp = operation(&json!({
            "source": ivf_ncl,
            "second": ivf_cl,
            "output": dir.path.join("cl_vs_ncl.png"),
            "mode": "difference",
            "metrics": true,
        }))
        .expect("BT.2020 NCL vs BT.2020 CL comparison succeeds");
        assert_eq!(resp["first"]["color_matrix"], "bt2020_ncl", "{resp}");
        assert_eq!(resp["second"]["color_matrix"], "bt2020_cl", "{resp}");
        assert_eq!(
            resp["metrics"]["identical_frames"], 0,
            "BT.2020 CL must NOT produce identical pixels to BT.2020 NCL: {resp}"
        );
        let sidecar: Value = serde_json::from_str(
            &std::fs::read_to_string(resp["metrics_path"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        assert!(
            sidecar["frames"][0]["channels"]["green"]["mean_delta"].as_f64().unwrap() > 5.0,
            "BT.2020 CL linear-light green must differ materially from NCL: {sidecar}"
        );

        // Verify BT.2020 CL matches exact ITU-R BT.2020 Table 4 analytic inverse!
        let cl_pic = yuv_u16_to_decoded_picture(
            w,
            h,
            &y10,
            &u10,
            &v10,
            10,
            false,
            false,
            false,
            ResolvedVideoColor {
                primaries: Some(9),
                transfer: Some(14),
                matrix: 10,
                full_range: false,
            },
            &budget,
        )
        .unwrap();
        let yn = (500.0 - 64.0) / 876.0;
        let cb = (820.0 - 512.0) / 896.0;
        let cr = (300.0 - 512.0) / 896.0;
        let expected_r = yn + cr * 1.7184;
        let expected_b = yn + cb * 1.5816;
        let expected_g_lin = (h273_transfer_decode(yn, 14)
            - 0.2627 * h273_transfer_decode(expected_r, 14)
            - 0.0593 * h273_transfer_decode(expected_b, 14))
            / (1.0 - 0.2627 - 0.0593);
        let expected_g16 = (h273_transfer_encode(expected_g_lin, 14).clamp(0.0, 1.0) * 65535.0).round() as u16;
        assert!(
            cl_pic.rgba16.as_ref().unwrap()[0][1].abs_diff(expected_g16) <= 1,
            "BT.2020 CL green {} must match analytic {expected_g16}",
            cl_pic.rgba16.as_ref().unwrap()[0][1]
        );

        // 2. SMPTE ST 2085 (matrix=11): exact forward -> inverse round-trip on real 10-bit AV1!
        let (r_t, g_t, b_t) = (0.72f64, 0.55f64, 0.31f64);
        let y_2085 = (g_t * 1023.0).round() as u16;
        let dz = -0.5 * g_t + (0.986566 / 2.0) * b_t;
        let dx = 0.5 * r_t - (0.991902 / 2.0) * g_t;
        let u_2085 = (512.0 + dz * 1023.0).round().clamp(0.0, 1023.0) as u16;
        let v_2085 = (512.0 + dx * 1023.0).round().clamp(0.0, 1023.0) as u16;
        let ivf_2085 = make_av1_ivf(
            "smpte2085.ivf",
            11,
            10,
            16,
            true,
            &vec![y_2085; w * h],
            &vec![u_2085; w * h],
            &vec![v_2085; w * h],
        );
        let resp_2085 = operation(&json!({
            "source": ivf_2085,
            "second": ivf_2085,
            "output": dir.path.join("smpte2085_self.png"),
            "mode": "difference",
        }))
        .expect("SMPTE ST 2085 AV1 self-compare succeeds");
        assert_eq!(resp_2085["first"]["color_matrix"], "smpte2085");
        assert_eq!(resp_2085["metrics"]["identical_frames"], 1);
        let pic_2085 = yuv_u16_to_decoded_picture(
            w, h, &vec![y_2085; w * h], &vec![u_2085; w * h], &vec![v_2085; w * h],
            10, false, false, false,
            ResolvedVideoColor { primaries: Some(10), transfer: Some(16), matrix: 11, full_range: true },
            &budget,
        ).unwrap();
        let px_2085 = pic_2085.rgba16.unwrap()[0];
        assert!(px_2085[0].abs_diff((r_t * 65535.0).round() as u16) <= 150, "SMPTE 2085 R={}", px_2085[0]);
        assert!(px_2085[1].abs_diff((g_t * 65535.0).round() as u16) <= 150, "SMPTE 2085 G={}", px_2085[1]);
        assert!(px_2085[2].abs_diff((b_t * 65535.0).round() as u16) <= 150, "SMPTE 2085 B={}", px_2085[2]);

        // 3. Chromaticity-derived NCL (matrix=12) and CL (matrix=13) with BT.2020 primaries (9)
        //    must agree closely with BT.2020 NCL (9) and BT.2020 CL (10) respectively!
        let c_ncl = yuv_u16_to_decoded_picture(
            w, h, &y10, &u10, &v10, 10, false, false, false,
            ResolvedVideoColor { primaries: Some(9), transfer: Some(14), matrix: 12, full_range: false },
            &budget,
        ).unwrap();
        let b_ncl = yuv_u16_to_decoded_picture(
            w, h, &y10, &u10, &v10, 10, false, false, false,
            ResolvedVideoColor { primaries: Some(9), transfer: Some(14), matrix: 9, full_range: false },
            &budget,
        ).unwrap();
        for ch in 0..3 {
            assert!(
                c_ncl.rgba16.as_ref().unwrap()[0][ch].abs_diff(b_ncl.rgba16.as_ref().unwrap()[0][ch]) <= 4,
                "chromaticity_ncl(BT.2020) must match bt2020_ncl on ch {ch}"
            );
        }
        let c_cl = yuv_u16_to_decoded_picture(
            w, h, &y10, &u10, &v10, 10, false, false, false,
            ResolvedVideoColor { primaries: Some(9), transfer: Some(14), matrix: 13, full_range: false },
            &budget,
        ).unwrap();
        for ch in 0..3 {
            assert!(
                c_cl.rgba16.as_ref().unwrap()[0][ch].abs_diff(cl_pic.rgba16.as_ref().unwrap()[0][ch]) <= 16,
                "chromaticity_cl(BT.2020) must match bt2020_cl on ch {ch}"
            );
        }

        // 4. ITU-R BT.2100 ICtCp (matrix=14) round-trip for BOTH PQ (16) and HLG (18) on real 10-bit AV1!
        for transfer in [16u8, 18u8] {
            let (r_nl, g_nl, b_nl) = (0.65f64, 0.48f64, 0.32f64);
            let r_l = h273_transfer_decode(r_nl, transfer);
            let g_l = h273_transfer_decode(g_nl, transfer);
            let b_l = h273_transfer_decode(b_nl, transfer);
            let l = (1688.0 * r_l + 2146.0 * g_l + 262.0 * b_l) / 4096.0;
            let m = (683.0 * r_l + 2951.0 * g_l + 462.0 * b_l) / 4096.0;
            let s = (99.0 * r_l + 309.0 * g_l + 3688.0 * b_l) / 4096.0;
            let lp = h273_transfer_encode(l, transfer);
            let mp = h273_transfer_encode(m, transfer);
            let sp = h273_transfer_encode(s, transfer);
            let (i_v, ct_v, cp_v) = if transfer == 18 {
                (
                    (2048.0 * lp + 2048.0 * mp) / 4096.0,
                    (3625.0 * lp - 7465.0 * mp + 3840.0 * sp) / 4096.0,
                    (9500.0 * lp - 9212.0 * mp - 288.0 * sp) / 4096.0,
                )
            } else {
                (
                    (2048.0 * lp + 2048.0 * mp) / 4096.0,
                    (6610.0 * lp - 13613.0 * mp + 7003.0 * sp) / 4096.0,
                    (17933.0 * lp - 17390.0 * mp - 543.0 * sp) / 4096.0,
                )
            };
            let yi = (i_v * 1023.0).round().clamp(0.0, 1023.0) as u16;
            let uct = (512.0 + ct_v * 1023.0).round().clamp(0.0, 1023.0) as u16;
            let vcp = (512.0 + cp_v * 1023.0).round().clamp(0.0, 1023.0) as u16;
            let ivf_ic = make_av1_ivf(
                &format!("ictcp_t{transfer}.ivf"),
                14,
                9,
                transfer,
                true,
                &vec![yi; w * h],
                &vec![uct; w * h],
                &vec![vcp; w * h],
            );
            let resp_ic = operation(&json!({
                "source": ivf_ic,
                "second": ivf_ic,
                "output": dir.path.join(format!("ictcp_t{transfer}_self.png")),
                "mode": "difference",
            }))
            .expect("ICtCp AV1 self-compare succeeds");
            assert_eq!(resp_ic["first"]["color_matrix"], "ictcp");
            assert_eq!(resp_ic["metrics"]["identical_frames"], 1);
            let pic_ic = yuv_u16_to_decoded_picture(
                w, h, &vec![yi; w * h], &vec![uct; w * h], &vec![vcp; w * h],
                10, false, false, false,
                ResolvedVideoColor { primaries: Some(9), transfer: Some(transfer), matrix: 14, full_range: true },
                &budget,
            ).unwrap();
            let px = pic_ic.rgba16.unwrap()[0];
            assert!(px[0].abs_diff((r_nl * 65535.0).round() as u16) <= 250, "ICtCp(t={transfer}) R={}", px[0]);
            assert!(px[1].abs_diff((g_nl * 65535.0).round() as u16) <= 250, "ICtCp(t={transfer}) G={}", px[1]);
            assert!(px[2].abs_diff((b_nl * 65535.0).round() as u16) <= 250, "ICtCp(t={transfer}) B={}", px[2]);
        }

        // 5. Reserved / unsupported matrix code (e.g. 3) must be explicitly rejected, NEVER silently BT.601!
        let ivf_reserved = make_av1_ivf("reserved_m3.ivf", 3, 1, 1, false, &y10, &u10, &v10);
        let err = operation(&json!({
            "source": ivf_reserved,
            "second": ivf_ncl,
            "output": dir.path.join("reserved_out.png"),
        }))
        .expect_err("reserved matrix_coefficients=3 must be rejected instead of falling back to BT.601");
        assert!(
            err.contains("Unsupported ITU-T H.273 matrix_coefficients 3"),
            "unexpected error for reserved matrix: {err}"
        );
    }

    #[test]
    fn parse_output_fps_accepts_rationals_numbers_arrays_and_rejects_invalid() {
        assert_eq!(parse_output_fps(&Value::Null).unwrap(), None);
        assert_eq!(parse_output_fps(&json!("")).unwrap(), None);
        assert_eq!(parse_output_fps(&json!("   ")).unwrap(), None);
        assert_eq!(parse_output_fps(&json!("auto")).unwrap(), None);
        assert_eq!(parse_output_fps(&json!("SOURCE")).unwrap(), None);

        assert_eq!(parse_output_fps(&json!("30000/1001")).unwrap(), Some((30_000, 1001)));
        assert_eq!(parse_output_fps(&json!("24000 / 1001")).unwrap(), Some((24_000, 1001)));
        assert_eq!(parse_output_fps(&json!("60/2")).unwrap(), Some((30, 1)));
        assert_eq!(parse_output_fps(&json!("1/2")).unwrap(), Some((1, 2)));
        assert_eq!(parse_output_fps(&json!("60")).unwrap(), Some((60, 1)));
        assert_eq!(parse_output_fps(&json!("29.97")).unwrap(), Some((30_000, 1001)));
        assert_eq!(parse_output_fps(&json!("23.976")).unwrap(), Some((24_000, 1001)));
        assert_eq!(parse_output_fps(&json!("59.94")).unwrap(), Some((60_000, 1001)));
        assert_eq!(parse_output_fps(&json!("12.5")).unwrap(), Some((25, 2)));
        assert_eq!(parse_output_fps(&json!(48)).unwrap(), Some((48, 1)));
        assert_eq!(parse_output_fps(&json!(29.97)).unwrap(), Some((30_000, 1001)));
        assert_eq!(parse_output_fps(&json!([30_000, 1001])).unwrap(), Some((30_000, 1001)));
        assert_eq!(parse_output_fps(&json!([120, 2])).unwrap(), Some((60, 1)));

        for bad in [
            json!("0"),
            json!("0/1"),
            json!("30/0"),
            json!("-25"),
            json!("30/1/2"),
            json!("abc"),
            json!(0),
            json!(-24),
            json!(0.0),
            json!([0, 1]),
            json!([30, 0]),
            json!([30]),
            json!([30, 1, 1]),
            json!(true),
            json!({}),
        ] {
            assert!(
                parse_output_fps(&bad).is_err(),
                "parse_output_fps must refuse {bad}"
            );
        }
    }

    #[test]
    fn output_fps_overrides_still_default_and_video_source_cadence_on_real_mp4() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("ab-output-fps-core");
        let budget = BudgetGuard::active();

        // Real 32x32 PNG stills.
        let still_a = dir.path.join("a.png");
        let still_b = dir.path.join("b.png");
        let mut rgb_a = vec![0u8; 32 * 32 * 3];
        let mut rgb_b = vec![0u8; 32 * 32 * 3];
        for i in 0..(32 * 32) {
            rgb_a[i * 3] = ((i * 5) & 0xFF) as u8;
            rgb_a[i * 3 + 1] = 80;
            rgb_a[i * 3 + 2] = 160;
            rgb_b[i * 3] = rgb_a[i * 3].saturating_add(12);
            rgb_b[i * 3 + 1] = 80;
            rgb_b[i * 3 + 2] = 160;
        }
        std::fs::write(&still_a, encode_png_with_budget(32, 32, &rgb_a, &budget).unwrap()).unwrap();
        std::fs::write(&still_b, encode_png_with_budget(32, 32, &rgb_b, &budget).unwrap()).unwrap();

        // 1. Default still -> video keeps 25/1 fps.
        let still_def = dir.path.join("still_default.mp4");
        let res_def = operation(&json!({
            "source": still_a,
            "second": still_b,
            "output": still_def,
            "mode": "split_vertical",
        }))
        .expect("default still MP4 succeeds");
        assert_eq!(res_def["encode"]["fps"], json!([25, 1]));
        let tracks_def = crate::media_pipeline::mp4::read_tracks(&still_def).unwrap();
        let vt_def = tracks_def.iter().find(|t| t.is_video()).unwrap();
        assert_eq!((vt_def.timescale, vt_def.sample_delta), (25, 1));

        // 2. Explicit rational output_fps on stills overrides 25/1 to exact 30000/1001.
        let still_ntsc = dir.path.join("still_ntsc.mp4");
        let res_ntsc = operation(&json!({
            "source": still_a,
            "second": still_b,
            "output": still_ntsc,
            "mode": "split_vertical",
            "output_fps": "30000/1001",
        }))
        .expect("rational still MP4 succeeds");
        assert_eq!(res_ntsc["encode"]["fps"], json!([30_000, 1001]));
        let tracks_ntsc = crate::media_pipeline::mp4::read_tracks(&still_ntsc).unwrap();
        let vt_ntsc = tracks_ntsc.iter().find(|t| t.is_video()).unwrap();
        assert_eq!((vt_ntsc.timescale, vt_ntsc.sample_delta), (30_000, 1001));

        // 3. Real 24fps MP4 video inputs preserve 24/1 source cadence by default,
        //    and honor explicit rational override [60000, 1001].
        let vid_a = dir.path.join("vid24_a.mp4");
        let vid_b = dir.path.join("vid24_b.mp4");
        let write_cfr_mp4 = |path: &Path, shade: u8| {
            let opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4,
                32,
                32,
                (24, 1),
                1200,
                None,
            );
            let mut sink = ContainerMediaSink::create(path, opts).unwrap();
            let mut frame = vec![0u8; 32 * 32 * 4];
            for idx in 0..3u8 {
                for px in frame.chunks_exact_mut(4) {
                    px[0] = shade.wrapping_add(idx * 15);
                    px[1] = 100;
                    px[2] = 180;
                    px[3] = 255;
                }
                sink.push_bgra(&frame).unwrap();
            }
            sink.finish().unwrap();
        };
        write_cfr_mp4(&vid_a, 40);
        write_cfr_mp4(&vid_b, 90);

        let vid_def = dir.path.join("vid_default.mp4");
        let res_vdef = operation(&json!({
            "source": vid_a,
            "second": vid_b,
            "output": vid_def,
            "mode": "side_by_side",
        }))
        .expect("default video MP4 preserves source cadence");
        assert_eq!(res_vdef["encode"]["fps"], json!([24, 1]));
        let tracks_vdef = crate::media_pipeline::mp4::read_tracks(&vid_def).unwrap();
        let vt_vdef = tracks_vdef.iter().find(|t| t.is_video()).unwrap();
        assert_eq!((vt_vdef.timescale, vt_vdef.sample_delta), (24, 1));

        let vid_override = dir.path.join("vid_override.mp4");
        let res_vov = operation(&json!({
            "source": vid_a,
            "second": vid_b,
            "output": vid_override,
            "mode": "side_by_side",
            "output_fps": [60_000, 1001],
        }))
        .expect("explicit rational output_fps overrides video cadence");
        assert_eq!(res_vov["encode"]["fps"], json!([60_000, 1001]));
        let tracks_vov = crate::media_pipeline::mp4::read_tracks(&vid_override).unwrap();
        let vt_vov = tracks_vov.iter().find(|t| t.is_video()).unwrap();
        assert_eq!((vt_vov.timescale, vt_vov.sample_delta), (60_000, 1001));
    }
}
