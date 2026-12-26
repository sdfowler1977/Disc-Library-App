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
    keyframe_interval: Option<u32>,
    preset: String,
    profile: String,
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
}

impl BudgetGuard {
    #[cfg(test)]
    fn active() -> Self {
        let shared = crate::memory_budget::shared_policy();
        Self {
            mode: shared.mode,
            ceiling_bytes: shared.system_ceiling(),
            reserved_bytes: 0,
        }
    }

    fn from_topology(topology: &ComputeTopology) -> Self {
        let mode = match topology.memory.policy {
            MemoryPolicy::Standard => ResourceMode::Standard,
            MemoryPolicy::Performance => ResourceMode::Performance,
            MemoryPolicy::Yolo => ResourceMode::Yolo,
        };
        Self {
            mode,
            ceiling_bytes: topology.memory.resident_ceiling_bytes,
            reserved_bytes: 0,
        }
    }

    #[cfg(test)]
    fn with_ceiling(mode: ResourceMode, ceiling_bytes: u64) -> Self {
        Self {
            mode,
            ceiling_bytes,
            reserved_bytes: 0,
        }
    }

    fn with_reserved(&self, additional_bytes: u64, context: &str) -> R<Self> {
        self.check(additional_bytes, context)?;
        Ok(Self {
            mode: self.mode,
            ceiling_bytes: self.ceiling_bytes,
            reserved_bytes: self.reserved_bytes.saturating_add(additional_bytes),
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
fn still_encode_bytes(format: &OutputFormat, width: usize, height: usize) -> R<u64> {
    match format {
        OutputFormat::Png => {
            let row_bytes = width
                .checked_mul(3)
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
    let total_len = still_encode_bytes(&OutputFormat::Png, width, height)? as usize;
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
    let total_size = still_encode_bytes(&OutputFormat::Bmp, width, height)? as usize;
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
    const ALLOWED: [&str; 19] = [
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
}
