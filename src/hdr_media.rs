//! Pure-Rust high-bit-depth HDR/SDR media I/O, strict extension & path guards,
//! multi-frame video/image decoding (HEVC Main & Main 10, H.264 & High 10,
//! MP4/MOV/M4V, Matroska MKV, Annex-B, MPEG-2, Y4M, 8/16-bit PNG, 8/16-bit PPM),
//! and truthful colour-metadata container/image writers.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::hdr_color::{
    Chromaticity, ColorMatrix, ColourSpace, ContentLightLevel, HdrMetadata, MasteringDisplay,
    SignalRange,
};
use crate::hdr_hevc_enc::HevcMain10Encoder;
use crate::hevc_av1::{
    build_hvcc, parse_hvcc, parse_nal_header, HevcConfiguration, NalArray, ProfileTierLevel,
    PICTURE_PARAMETER_SET, SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};
use crate::legacy_footage::hevc::{self, dec::DecodedHevcFrame};
use crate::media_pipeline::h264::{
    BaselineH264Decoder, DecodedYuvFrame, H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use crate::media_pipeline::metadata::verify_clean_metadata;
use crate::media_pipeline::mp4::{self, AudioCodec, AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::types::MediaTags;

type R<T> = Result<T, String>;

static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);
static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// R20 Default-On Accelerator Discovery & Deterministic Execution Receipt
// ---------------------------------------------------------------------------

/// Discover the active compute topology honoring R20 (accelerators enabled by
/// default unless explicitly disabled via `--accelerator cpu` / `adv.accelerator`).
pub fn hdr_active_topology() -> crate::media_pipeline::compute::ComputeTopology {
    crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled())
}

/// Deterministic R20 compute execution receipt reporting the discovered
/// topology, live/cached accelerator inventory, active SIMD ISA, multicore
/// worker count, and truthful fallback status for an HDR operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputeExecutionReceipt {
    pub accelerator_policy: &'static str,
    pub accelerators_enabled: bool,
    pub executed_backend: &'static str,
    pub simd_isa: &'static str,
    pub worker_threads: usize,
    pub cpu_cores: usize,
    pub accelerator_probe: &'static str,
    pub discovered_accelerators: usize,
    pub discovered_accelerator_summary: Vec<String>,
    pub fallback_reason: Option<&'static str>,
    pub pixels_processed: usize,
}

impl ComputeExecutionReceipt {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "accelerator_policy": self.accelerator_policy,
            "accelerators_enabled": self.accelerators_enabled,
            "executed_backend": self.executed_backend,
            "simd_isa": self.simd_isa,
            "worker_threads": self.worker_threads,
            "cpu_cores": self.cpu_cores,
            "accelerator_probe": self.accelerator_probe,
            "discovered_accelerators": self.discovered_accelerators,
            "discovered_accelerator_summary": self.discovered_accelerator_summary,
            "fallback_reason": self.fallback_reason,
            "pixels_processed": self.pixels_processed,
        })
    }
}

pub fn compute_execution_receipt(
    topo: &crate::media_pipeline::compute::ComputeTopology,
    work_items: usize,
    pixels_processed: usize,
) -> ComputeExecutionReceipt {
    let report = if topo.accelerators_enabled {
        Some(
            disc_os_ffi::compute::cached_probe()
                .unwrap_or_else(disc_os_ffi::compute::probe),
        )
    } else {
        None
    };
    compute_execution_receipt_for_probe(topo, work_items, pixels_processed, report.as_ref())
}

pub fn compute_execution_receipt_for_probe(
    topo: &crate::media_pipeline::compute::ComputeTopology,
    work_items: usize,
    pixels_processed: usize,
    report: Option<&disc_os_ffi::compute::Report>,
) -> ComputeExecutionReceipt {
    let simd_isa = crate::hdr_color::active_simd_isa();
    let workers = topo.active_workers(work_items.max(1));
    let executed_backend = match (simd_isa != "scalar", workers > 1) {
        (true, true) => "cpu_simd_multicore",
        (true, false) => "cpu_simd",
        (false, true) => "cpu_multicore",
        (false, false) => "cpu_scalar",
    };

    let mut summary = Vec::new();
    let mut ready_accelerators = 0usize;
    let mut saw_gpu_entry = false;
    let mut saw_npu_entry = false;

    if let Some(rep) = report {
        for dev in &rep.devices {
            if !matches!(dev.backend.as_str(), "gpu" | "npu") {
                continue;
            }
            let ready = match dev.backend.as_str() {
                "gpu" => {
                    saw_gpu_entry = true;
                    rep.gpu.is_ok()
                }
                "npu" => {
                    saw_npu_entry = true;
                    rep.npu.is_ok()
                }
                _ => false,
            };
            if ready {
                ready_accelerators += 1;
            }
            let status = if ready { "ready" } else { "unavailable" };
            summary.push(format!("{}:{} ({status})", dev.backend, dev.name));
        }
        if !saw_gpu_entry {
            if let Ok(name) = &rep.gpu {
                ready_accelerators += 1;
                summary.push(format!("gpu:{name} (ready)"));
            }
        }
        if !saw_npu_entry {
            if let Ok(name) = &rep.npu {
                ready_accelerators += 1;
                summary.push(format!("npu:{name} (ready)"));
            }
        }
    }

    let discovered_accelerators = summary.len();
    let accelerator_probe = if topo.accelerators_enabled {
        "probed"
    } else {
        "skipped_cpu_only"
    };
    let (accelerator_policy, fallback_reason) = if !topo.accelerators_enabled {
        ("cpu_only", Some("accelerators_disabled_by_user_policy"))
    } else if ready_accelerators > 0 {
        (
            "auto",
            Some("gpu_npu_hdr_kernel_not_available_cpu_simd_multicore_fallback"),
        )
    } else if discovered_accelerators > 0 {
        (
            "auto",
            Some("discovered_gpu_npu_accelerator_unavailable_cpu_simd_multicore_fallback"),
        )
    } else {
        (
            "auto",
            Some("no_gpu_npu_accelerator_detected_cpu_simd_multicore_fallback"),
        )
    };

    ComputeExecutionReceipt {
        accelerator_policy,
        accelerators_enabled: topo.accelerators_enabled,
        executed_backend,
        simd_isa,
        worker_threads: workers,
        cpu_cores: topo.cpu_cores,
        accelerator_probe,
        discovered_accelerators,
        discovered_accelerator_summary: summary,
        fallback_reason,
        pixels_processed,
    }
}

// ---------------------------------------------------------------------------
// R16 Memory Budget Lease (Unique Key Per Operation Instance)
// ---------------------------------------------------------------------------

pub struct HdrBudgetLease {
    key: String,
    active: bool,
}

impl HdrBudgetLease {
    pub fn acquire(working_set_bytes: u64) -> R<Self> {
        let bytes = working_set_bytes.max(4096);
        let seq = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
        let key = format!("hdr_pipeline_working_set_{seq}");
        crate::memory_budget::load_shared(&key, bytes, 0).map_err(|failure| {
            format!(
                "HDR pipeline working set ({bytes} bytes) exceeds active memory budget ({} bytes ceiling)",
                failure.ceiling
            )
        })?;
        Ok(Self { key, active: true })
    }
}

impl Drop for HdrBudgetLease {
    fn drop(&mut self) {
        if self.active {
            let _ = crate::memory_budget::unload_shared(&self.key);
            self.active = false;
        }
    }
}

// ---------------------------------------------------------------------------
// R5 Strict Path & Extension Validation + Atomic Staging (Refuses Symlinks)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrOutputRole {
    ToneMap,
    GainMap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrOutputFormat {
    Mp4,
    M4v,
    Mov,
    Mkv,
    Png,
    Ppm,
    RawGainMap,
}

impl HdrOutputFormat {
    pub fn is_single_image(self) -> bool {
        matches!(self, HdrOutputFormat::Png | HdrOutputFormat::Ppm)
    }

    pub fn label(self) -> &'static str {
        match self {
            HdrOutputFormat::Mp4 => "mp4",
            HdrOutputFormat::M4v => "m4v",
            HdrOutputFormat::Mov => "mov",
            HdrOutputFormat::Mkv => "mkv",
            HdrOutputFormat::Png => "png",
            HdrOutputFormat::Ppm => "ppm",
            HdrOutputFormat::RawGainMap => "gainmap",
        }
    }
}

fn reject_traversal_or_invalid(raw: &str, role_label: &str) -> R<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("Provide a {role_label} path"));
    }
    if raw.contains('\0') {
        return Err(format!("The {role_label} path contains an invalid NUL byte"));
    }
    if raw
        .split(['/', '\\'])
        .any(|segment| segment == "..")
        || Path::new(raw)
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(format!(
            "Refusing {role_label} path with parent-directory traversal ('..')"
        ));
    }
    Ok(())
}

pub fn validate_source_path(source_raw: &str) -> R<PathBuf> {
    reject_traversal_or_invalid(source_raw, "source")?;
    let path = PathBuf::from(source_raw);
    let meta = fs::symlink_metadata(&path)
        .map_err(|e| format!("Cannot inspect source {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err("Refusing symbolic link as source input".into());
    }
    if !meta.file_type().is_file() {
        return Err("Source path must name a regular file".into());
    }
    Ok(path)
}

fn classify_output_extension(path: &Path, role: HdrOutputRole) -> R<HdrOutputFormat> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .trim();
    if stem.is_empty() {
        return Err("Output path must include a filename and supported extension".into());
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .ok_or_else(|| match role {
            HdrOutputRole::ToneMap => {
                "Refusing output path without a valid media extension (expected .mp4, .m4v, .mov, .mkv, .png, or .ppm)".to_string()
            }
            HdrOutputRole::GainMap => {
                "Refusing output path without a valid media extension (expected .mp4, .m4v, .mov, .mkv, .png, .ppm, .map, or .gainmap)".to_string()
            }
        })?;
    match (role, ext.as_str()) {
        (_, "mp4") => Ok(HdrOutputFormat::Mp4),
        (_, "m4v") => Ok(HdrOutputFormat::M4v),
        (_, "mov") => Ok(HdrOutputFormat::Mov),
        (_, "mkv") => Ok(HdrOutputFormat::Mkv),
        (_, "png") => Ok(HdrOutputFormat::Png),
        (_, "ppm") => Ok(HdrOutputFormat::Ppm),
        (HdrOutputRole::GainMap, "map" | "gainmap") => Ok(HdrOutputFormat::RawGainMap),
        (HdrOutputRole::ToneMap, _) => Err(format!(
            "Refusing unsupported hdr_tone_map output extension '.{ext}' (expected .mp4, .m4v, .mov, .mkv, .png, or .ppm)"
        )),
        (HdrOutputRole::GainMap, _) => Err(format!(
            "Refusing unsupported hdr_gainmap output extension '.{ext}' (expected .mp4, .m4v, .mov, .mkv, .png, .ppm, .map, or .gainmap)"
        )),
    }
}

pub struct StagedOutput {
    temp_path: PathBuf,
    final_path: PathBuf,
    committed: bool,
}

impl StagedOutput {
    pub fn temp_path(&self) -> &Path {
        &self.temp_path
    }

    pub fn write_bytes_and_commit(self, bytes: &[u8]) -> R<()> {
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&self.temp_path)
                .map_err(|e| format!("Cannot stage output {}: {e}", self.final_path.display()))?;
            file.write_all(bytes)
                .and_then(|_| file.flush())
                .map_err(|e| format!("Cannot write staged output {}: {e}", self.final_path.display()))?;
        }
        self.commit()
    }

    pub fn commit(mut self) -> R<()> {
        let meta = fs::symlink_metadata(&self.temp_path).map_err(|e| {
            format!(
                "Staged output for {} was not produced: {e}",
                self.final_path.display()
            )
        })?;
        if !meta.file_type().is_file() || meta.len() == 0 {
            return Err(format!(
                "Staged output for {} is empty",
                self.final_path.display()
            ));
        }
        if let Ok(dest_meta) = fs::symlink_metadata(&self.final_path) {
            if dest_meta.file_type().is_symlink() {
                return Err(format!(
                    "Refusing symbolic link as output path {}",
                    self.final_path.display()
                ));
            }
            if dest_meta.is_dir() {
                return Err(format!(
                    "Output path is a directory {}",
                    self.final_path.display()
                ));
            }
            if !dest_meta.file_type().is_file() {
                return Err(format!(
                    "Refusing non-regular file as output path {}",
                    self.final_path.display()
                ));
            }
        }
        // The staged file sits in the output's own directory, so a rename
        // atomically replaces any existing regular output file.
        fs::rename(&self.temp_path, &self.final_path).map_err(|e| {
            format!(
                "Cannot place staged output at {}: {e}",
                self.final_path.display()
            )
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.temp_path);
            let stem = self
                .temp_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("stage");
            if let Some(parent) = self.temp_path.parent() {
                let _ = fs::remove_file(parent.join(format!("{stem}.video.part")));
                for idx in 0..8 {
                    let _ = fs::remove_file(parent.join(format!("{stem}.audio{idx}.part")));
                }
            }
        }
    }
}

pub fn validate_and_stage_output(
    source_raw: &str,
    source_path: &Path,
    output_raw: &str,
    role: HdrOutputRole,
) -> R<(HdrOutputFormat, StagedOutput)> {
    reject_traversal_or_invalid(output_raw, "output")?;
    let out_path = PathBuf::from(output_raw);
    if source_raw.trim() == output_raw.trim() || out_path == source_path {
        return Err("Output path must differ from the source path".into());
    }
    if let Ok(meta) = fs::symlink_metadata(&out_path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Refusing symbolic link as output path {}",
                out_path.display()
            ));
        }
        if meta.is_dir() {
            return Err(format!(
                "Output path is a directory {}",
                out_path.display()
            ));
        }
        if !meta.file_type().is_file() {
            return Err(format!(
                "Refusing non-regular file as output path {}",
                out_path.display()
            ));
        }
        // An existing regular file is atomically replaced when the staged output commits.
    }
    let format = classify_output_extension(&out_path, role)?;

    let parent = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let parent_meta = fs::symlink_metadata(parent).map_err(|e| {
        format!(
            "Output directory {} does not exist: {e}",
            parent.display()
        )
    })?;
    if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
        return Err(format!(
            "Output parent {} must be a real directory (not a symlink)",
            parent.display()
        ));
    }

    let file_name = out_path
        .file_name()
        .ok_or("Output path must include a filename")?;
    let canon_source = fs::canonicalize(source_path)
        .map_err(|e| format!("Cannot resolve source {}: {e}", source_path.display()))?;
    let canon_parent = fs::canonicalize(parent)
        .map_err(|e| format!("Cannot resolve output directory {}: {e}", parent.display()))?;
    if canon_parent.join(file_name) == canon_source {
        return Err("Output path resolves to the same file as the source path".into());
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let temp_name = format!(".hdr_stage_{pid}_{nanos}_{seq}.tmp");
    let temp_path = parent.join(temp_name);
    if fs::symlink_metadata(&temp_path).is_ok() {
        return Err("Temporary staging path collision".into());
    }

    Ok((
        format,
        StagedOutput {
            temp_path,
            final_path: out_path,
            committed: false,
        },
    ))
}

// ---------------------------------------------------------------------------
// Decoded Media Representation (All Frames + Colour & Audio Passthrough)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PassthroughAudioTrack {
    pub spec: AudioTrackSpec,
    pub packets: Vec<(Vec<u8>, u32)>,
}

/// Incoming HDR static and dynamic metadata parsed from container boxes,
/// Matroska Colour elements, PNG HDR chunks, and HEVC SEI / Dolby Vision RPU
/// NAL units so outputs preserve source mastering and dynamic metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IncomingHdrMetadata {
    pub mastering: Option<MasteringDisplay>,
    pub content_light: Option<ContentLightLevel>,
    /// Per-frame ITU-T T.35 SMPTE ST 2094-40 (HDR10+) payloads (`0xB5 0x003C 0x0001`).
    pub hdr10_plus_t35: Vec<Vec<u8>>,
    /// ISO BMFF Dolby Vision configuration box (`*b"dvcC"` or `*b"dvvC"`, payload bytes).
    pub dovi_config: Option<([u8; 4], Vec<u8>)>,
    /// Per-frame Dolby Vision UNSPEC62 RPU NAL units.
    pub dovi_rpu_nals: Vec<Vec<u8>>,
}

impl IncomingHdrMetadata {
    pub fn is_present(&self) -> bool {
        self.mastering.is_some()
            || self.content_light.is_some()
            || !self.hdr10_plus_t35.is_empty()
            || self.dovi_config.is_some()
            || !self.dovi_rpu_nals.is_empty()
    }

    /// Wrap preserved ITU-T T.35 ST 2094-40 payloads as spec-compliant HEVC
    /// `PREFIX_SEI_NUT` NAL units for bitstream injection.
    pub fn st2094_40_prefix_sei_nals(&self) -> Vec<Vec<u8>> {
        self.hdr10_plus_t35
            .iter()
            .map(|payload| crate::hdr_dynamic_meta::wrap_t35_prefix_sei_nal(payload))
            .collect()
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "present": self.is_present(),
            "mastering_display": self.mastering.map(|m| serde_json::json!({
                "red": [m.red.x, m.red.y],
                "green": [m.green.x, m.green.y],
                "blue": [m.blue.x, m.blue.y],
                "white": [m.white.x, m.white.y],
                "max_luminance": m.max_luminance,
                "min_luminance": m.min_luminance,
            })),
            "content_light_level": self.content_light.map(|c| serde_json::json!({
                "max_content": c.max_content,
                "max_frame_average": c.max_frame_average,
            })),
            "hdr10_plus_frames": self.hdr10_plus_t35.len(),
            "dolby_vision_config": self.dovi_config.as_ref().map(|(tag, bytes)| serde_json::json!({
                "box": String::from_utf8_lossy(tag).into_owned(),
                "bytes": bytes.len(),
            })),
            "dolby_vision_rpu_frames": self.dovi_rpu_nals.len(),
        })
    }
}

pub struct DecodedHdrSource {
    pub width: usize,
    pub height: usize,
    pub fps_num: u32,
    pub fps_den: u32,
    pub bit_depth: u8,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full_range: bool,
    pub incoming_hdr_meta: IncomingHdrMetadata,
    /// Normalized `[0.0..=1.0]` encoded `[R', G', B']` samples for every frame in display order.
    pub frames: Vec<Vec<f32>>,
    pub audio_tracks: Vec<PassthroughAudioTrack>,
    pub _budget_lease: HdrBudgetLease,
}

impl DecodedHdrSource {
    /// The gamut the source's own primaries and matrix codes describe.
    pub fn gamut(&self) -> crate::hdr_gainmap::Gamut {
        match colour_space_for_codes(self.primaries, self.matrix) {
            ColourSpace::WideGamut => crate::hdr_gainmap::Gamut::WideGamut,
            _ => crate::hdr_gainmap::Gamut::StandardDefinition,
        }
    }

    /// Convert every decoded frame at full precision into 16-bit SMPTE ST 2084
    /// PQ luminance code values (`0..=65535`) and linear BT.2020 wide-gamut RGB
    /// samples normalized to the 10,000 cd/m^2 PQ reference ceiling, suitable
    /// for [`crate::hdr_dynamic_meta::analyse_scene`].
    pub fn to_dynamic_meta_buffers(&self) -> R<(Vec<Vec<u16>>, Vec<Vec<f32>>)> {
        const PQ_PEAK_NITS: f64 = 10_000.0;
        const SDR_WHITE_NITS: f64 = 100.0;
        const HLG_NOMINAL_PEAK_NITS: f64 = 1_000.0;

        let src_space = colour_space_for_codes(self.primaries, self.matrix);
        let src_to_wide = crate::hdr_color::gamut_transform(src_space, ColourSpace::WideGamut)?;
        let src_luma_weights = src_space.luma_weights();
        let wide_luma_weights = ColourSpace::WideGamut.luma_weights();
        let hlg_gamma = crate::hdr_color::display_gamma(HLG_NOMINAL_PEAK_NITS);

        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("Picture dimensions overflow")?;
        for frame in &self.frames {
            if frame.len() != pixels * 3 {
                return Err("Decoded frame buffer does not match picture dimensions".into());
            }
        }

        let transfer = self.transfer;
        let convert_slice = |slice: &[f32]| -> (Vec<u16>, Vec<f32>) {
            let count = slice.len() / 3;
            let mut pq = Vec::with_capacity(count);
            let mut colour = Vec::with_capacity(count * 3);
            for rgb in slice.chunks_exact(3) {
                let r_sig = f64::from(rgb[0]).clamp(0.0, 1.0);
                let g_sig = f64::from(rgb[1]).clamp(0.0, 1.0);
                let b_sig = f64::from(rgb[2]).clamp(0.0, 1.0);

                let linear_nits = match transfer {
                    // SMPTE ST 2084 PQ (absolute 0..10,000 cd/m^2)
                    16 => [
                        crate::hdr_gainmap::pq_to_light(r_sig),
                        crate::hdr_gainmap::pq_to_light(g_sig),
                        crate::hdr_gainmap::pq_to_light(b_sig),
                    ],
                    // ARIB STD-B67 / BT.2100 HLG (scene-referred with 1000-nit reference OOTF)
                    18 => {
                        let tf = crate::hdr_color::TransferFunction::HybridLogarithmic;
                        let sr = tf.to_linear(r_sig);
                        let sg = tf.to_linear(g_sig);
                        let sb = tf.to_linear(b_sig);
                        let y_scene = src_luma_weights[0] * sr
                            + src_luma_weights[1] * sg
                            + src_luma_weights[2] * sb;
                        let scale = if y_scene > 0.0 {
                            HLG_NOMINAL_PEAK_NITS * y_scene.powf(hlg_gamma - 1.0)
                        } else {
                            0.0
                        };
                        [sr * scale, sg * scale, sb * scale]
                    }
                    // IEC 61966-2-1 sRGB (100-nit SDR reference display)
                    13 => {
                        let tf = crate::hdr_color::TransferFunction::Srgb;
                        [
                            tf.to_linear(r_sig) * SDR_WHITE_NITS,
                            tf.to_linear(g_sig) * SDR_WHITE_NITS,
                            tf.to_linear(b_sig) * SDR_WHITE_NITS,
                        ]
                    }
                    // ITU-R BT.1886 / BT.709 / BT.601 SDR display EOTF (gamma 2.4, 100-nit white)
                    _ => {
                        let tf = crate::hdr_color::TransferFunction::StandardDefinition;
                        [
                            tf.to_linear(r_sig) * SDR_WHITE_NITS,
                            tf.to_linear(g_sig) * SDR_WHITE_NITS,
                            tf.to_linear(b_sig) * SDR_WHITE_NITS,
                        ]
                    }
                };

                let wr = (src_to_wide[0][0] * linear_nits[0]
                    + src_to_wide[0][1] * linear_nits[1]
                    + src_to_wide[0][2] * linear_nits[2])
                    .max(0.0);
                let wg = (src_to_wide[1][0] * linear_nits[0]
                    + src_to_wide[1][1] * linear_nits[1]
                    + src_to_wide[1][2] * linear_nits[2])
                    .max(0.0);
                let wb = (src_to_wide[2][0] * linear_nits[0]
                    + src_to_wide[2][1] * linear_nits[1]
                    + src_to_wide[2][2] * linear_nits[2])
                    .max(0.0);

                let y_nits = wide_luma_weights[0] * wr
                    + wide_luma_weights[1] * wg
                    + wide_luma_weights[2] * wb;
                let pq_norm = crate::hdr_gainmap::light_to_pq(y_nits);
                let pq_code = (pq_norm * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
                pq.push(pq_code);

                colour.push((wr / PQ_PEAK_NITS) as f32);
                colour.push((wg / PQ_PEAK_NITS) as f32);
                colour.push((wb / PQ_PEAK_NITS) as f32);
            }
            (pq, colour)
        };

        let topo = hdr_active_topology();
        let mut pq_frames = Vec::with_capacity(self.frames.len());
        let mut colour_frames = Vec::with_capacity(self.frames.len());

        if self.frames.len() > 1 {
            let (mapped, _) = crate::media_pipeline::compute::parallel_map(
                &topo,
                "hdr_dynamic_meta.buffers",
                &self.frames,
                |frame| convert_slice(frame),
            );
            for (pq, colour) in mapped {
                pq_frames.push(pq);
                colour_frames.push(colour);
            }
        } else if let Some(frame) = self.frames.first() {
            let workers = topo.active_workers(pixels);
            if workers > 1 && pixels >= 4096 {
                let strip_pixels = pixels.div_ceil(workers);
                let strips: Vec<&[f32]> = frame.chunks(strip_pixels * 3).collect();
                let (mapped, _) = crate::media_pipeline::compute::parallel_map(
                    &topo,
                    "hdr_dynamic_meta.pixels",
                    &strips,
                    |strip| convert_slice(strip),
                );
                let mut pq = Vec::with_capacity(pixels);
                let mut colour = Vec::with_capacity(pixels * 3);
                for (pq_part, col_part) in mapped {
                    pq.extend_from_slice(&pq_part);
                    colour.extend_from_slice(&col_part);
                }
                pq_frames.push(pq);
                colour_frames.push(colour);
            } else {
                let (pq, colour) = convert_slice(frame);
                pq_frames.push(pq);
                colour_frames.push(colour);
            }
        }

        Ok((pq_frames, colour_frames))
    }
}

fn colour_space_for_codes(primaries: u8, matrix: u8) -> ColourSpace {
    if primaries == 9 || matches!(matrix, 9 | 10) {
        ColourSpace::WideGamut
    } else if matches!(primaries, 5 | 6) || matches!(matrix, 5 | 6) {
        ColourSpace::StandardDefinition
    } else {
        ColourSpace::HighDefinition
    }
}

fn yuv420p16_to_encoded_rgb(
    y_plane: &[u16],
    u_plane: &[u16],
    v_plane: &[u16],
    width: usize,
    height: usize,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
    primaries: u8,
    matrix_code: u8,
    full_range: bool,
) -> R<Vec<f32>> {
    let pixels = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow")?;
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    if y_plane.len() < pixels || u_plane.len() < cw * ch || v_plane.len() < cw * ch {
        return Err("Decoded YUV plane is smaller than picture dimensions".into());
    }
    let space = colour_space_for_codes(primaries, matrix_code);
    let range = if full_range {
        SignalRange::Full
    } else {
        SignalRange::Studio
    };
    let cm = ColorMatrix::for_space(space, range)?;
    let bd_y = bit_depth_luma.clamp(8, 16);
    let bd_c = bit_depth_chroma.clamp(8, 16);
    // ITU-R BT.709 / BT.2020 / BT.2100 studio levels scale 8-bit 16..235 and 128+-112 by `1 << (bd - 8)`.
    let norm_y = if full_range {
        ((1u32 << bd_y) - 1) as f64
    } else {
        (255u32 << (bd_y - 8)) as f64
    };
    let norm_c = if full_range {
        ((1u32 << bd_c) - 1) as f64
    } else {
        (255u32 << (bd_c - 8)) as f64
    };
    let convert_rows = |row_start: usize, row_end: usize| -> Vec<f32> {
        let mut out_rgb = Vec::with_capacity((row_end - row_start) * width * 3);
        for row in row_start..row_end {
            let crow = (row / 2).min(ch - 1);
            for col in 0..width {
                let ccol = (col / 2).min(cw - 1);
                let y_val = f64::from(y_plane[row * width + col]) / norm_y;
                let u_val = f64::from(u_plane[crow * cw + ccol]) / norm_c;
                let v_val = f64::from(v_plane[crow * cw + ccol]) / norm_c;
                let out = cm.luma_chroma_to_rgb([y_val, u_val, v_val]);
                out_rgb.push(out[0].clamp(0.0, 1.0) as f32);
                out_rgb.push(out[1].clamp(0.0, 1.0) as f32);
                out_rgb.push(out[2].clamp(0.0, 1.0) as f32);
            }
        }
        out_rgb
    };
    let topo = hdr_active_topology();
    let workers = topo.active_workers(height);
    if workers > 1 && pixels >= 4096 {
        let rows_per_band = height.div_ceil(workers);
        let mut bands = Vec::new();
        let mut y0 = 0usize;
        while y0 < height {
            let y1 = (y0 + rows_per_band).min(height);
            bands.push((y0, y1));
            y0 = y1;
        }
        let (parts, _) = crate::media_pipeline::compute::parallel_map(
            &topo,
            "hdr_media.yuv_to_rgb_rows",
            &bands,
            |&(y0, y1)| convert_rows(y0, y1),
        );
        let mut rgb = Vec::with_capacity(pixels * 3);
        for part in parts {
            rgb.extend_from_slice(&part);
        }
        Ok(rgb)
    } else {
        Ok(convert_rows(0, height))
    }
}

fn merge_colour_hints(
    container: Option<(u16, u16, u16, bool)>,
    bitstream: Option<(u8, u8, u8, bool)>,
    bit_depth: u8,
) -> (u8, u8, u8, bool) {
    let pick = |c_opt: Option<u16>, b_opt: Option<u8>, fallback: u8| -> u8 {
        if let Some(c) = c_opt {
            if c != 0 && c != 2 && c <= 255 {
                return c as u8;
            }
        }
        if let Some(b) = b_opt {
            if b != 0 && b != 2 {
                return b;
            }
        }
        fallback
    };
    let default_primaries = if bit_depth >= 10 { 9 } else { 1 };
    let default_transfer = if bit_depth >= 10 { 16 } else { 1 };
    let default_matrix = if bit_depth >= 10 { 9 } else { 1 };
    let p = pick(
        container.map(|v| v.0),
        bitstream.map(|v| v.0),
        default_primaries,
    );
    let t = pick(
        container.map(|v| v.1),
        bitstream.map(|v| v.1),
        default_transfer,
    );
    let m = pick(
        container.map(|v| v.2),
        bitstream.map(|v| v.2),
        default_matrix,
    );
    let fr = container
        .map(|v| v.3)
        .or_else(|| bitstream.map(|v| v.3))
        .unwrap_or(false);
    (p, t, m, fr)
}

pub fn decode_hdr_source(path: &Path) -> R<DecodedHdrSource> {
    let file_meta = fs::metadata(path)
        .map_err(|e| format!("Cannot read source metadata {}: {e}", path.display()))?;
    let file_len = file_meta.len();
    if file_len == 0 {
        return Err("Source file is empty".into());
    }
    let initial_lease = HdrBudgetLease::acquire(file_len.saturating_mul(2))?;
    let bytes = fs::read(path).map_err(|e| format!("Cannot read source {}: {e}", path.display()))?;

    // 1. PNG signature: 89 50 4E 47 0D 0A 1A 0A
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        drop(initial_lease);
        return decode_png_source(&bytes);
    }

    // 2. Binary PPM signature: P6
    if bytes.starts_with(b"P6")
        && bytes
            .get(2)
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b'#')
    {
        drop(initial_lease);
        return decode_ppm_source(&bytes);
    }

    // 3. YUV4MPEG2 signature
    if bytes.starts_with(b"YUV4MPEG2 ") {
        drop(initial_lease);
        return decode_y4m_source(&bytes);
    }

    // 4. Matroska / WebM EBML signature: 1A 45 DF A3
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        drop(initial_lease);
        return decode_mkv_source(&bytes);
    }

    // 5. ISO BMFF MP4 / MOV / M4V (box header with ftyp/moov/mdat/wide/free)
    if bytes.len() >= 8
        && matches!(
            &bytes[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide"
        )
    {
        drop(initial_lease);
        return decode_mp4_source(path, file_len);
    }

    // 6. Annex-B HEVC / H.264 / MPEG-2 elementary or program stream
    drop(initial_lease);
    decode_annexb_or_mpeg2_source(&bytes, path)
}

// ---------------------------------------------------------------------------
// ISO BMFF MP4 / MOV / M4V Decoder (8/10-bit H.264 & HEVC, All Frames)
// ---------------------------------------------------------------------------

fn synthesize_hvcc_from_first_sample(existing_hvcc: &[u8], first_sample: &[u8]) -> R<Vec<u8>> {
    if let Ok(cfg) = parse_hvcc(existing_hvcc) {
        let has_sps = cfg
            .arrays
            .iter()
            .any(|a| a.unit_type == SEQUENCE_PARAMETER_SET && !a.units.is_empty());
        if has_sps {
            return Ok(existing_hvcc.to_vec());
        }
        let nls = usize::from(cfg.nal_length_size);
        let nals = split_length_or_annexb(first_sample, nls);
        let mut merged = cfg;
        for (ut, nal) in nals {
            if matches!(
                ut,
                VIDEO_PARAMETER_SET | SEQUENCE_PARAMETER_SET | PICTURE_PARAMETER_SET
            ) {
                merged.arrays.push(NalArray {
                    unit_type: ut,
                    complete: true,
                    units: vec![nal.to_vec()],
                });
            }
        }
        return Ok(build_hvcc(&merged));
    }

    let nals = split_length_or_annexb(first_sample, 4);
    let mut vps = Vec::new();
    let mut sps = Vec::new();
    let mut pps = Vec::new();
    for (ut, nal) in nals {
        match ut {
            VIDEO_PARAMETER_SET => vps.push(nal.to_vec()),
            SEQUENCE_PARAMETER_SET => sps.push(nal.to_vec()),
            PICTURE_PARAMETER_SET => pps.push(nal.to_vec()),
            _ => {}
        }
    }
    if sps.is_empty() {
        return Err("HEVC track contains no hvcC or in-band SPS".into());
    }
    Ok(build_hvcc(&HevcConfiguration {
        profile_tier_level: ProfileTierLevel {
            profile_idc: 2,
            level_idc: 120,
            ..ProfileTierLevel::default()
        },
        min_spatial_segmentation_idc: 0,
        parallelism_type: 0,
        chroma_format: 1,
        bit_depth_luma: 10,
        bit_depth_chroma: 10,
        average_frame_rate: 0,
        constant_frame_rate: 0,
        temporal_layers: 1,
        temporal_id_nested: true,
        nal_length_size: 4,
        arrays: vec![
            NalArray {
                unit_type: VIDEO_PARAMETER_SET,
                complete: true,
                units: vps,
            },
            NalArray {
                unit_type: SEQUENCE_PARAMETER_SET,
                complete: true,
                units: sps,
            },
            NalArray {
                unit_type: PICTURE_PARAMETER_SET,
                complete: true,
                units: pps,
            },
        ],
    }))
}

fn split_length_or_annexb(sample: &[u8], nls: usize) -> Vec<(u8, &[u8])> {
    let mut out = Vec::new();
    if (1..=4).contains(&nls) && sample.len() > nls {
        let mut pos = 0usize;
        let mut ok = true;
        while pos < sample.len() {
            if pos + nls > sample.len() {
                ok = false;
                break;
            }
            let mut len = 0usize;
            for k in 0..nls {
                len = (len << 8) | usize::from(sample[pos + k]);
            }
            if len == 0 || pos + nls + len > sample.len() {
                ok = false;
                break;
            }
            let nal = &sample[pos + nls..pos + nls + len];
            if let Ok(h) = parse_nal_header(nal) {
                out.push((h.unit_type, nal));
            }
            pos += nls + len;
        }
        if ok && !out.is_empty() {
            return out;
        }
        out.clear();
    }
    for nal in split_annexb_units(sample) {
        if let Ok(h) = parse_nal_header(nal) {
            out.push((h.unit_type, nal));
        }
    }
    out
}

fn split_annexb_units(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 3 < data.len() {
        let sc = if data[i..].starts_with(&[0, 0, 0, 1]) {
            4
        } else if data[i..].starts_with(&[0, 0, 1]) {
            3
        } else {
            i += 1;
            continue;
        };
        let start = i + sc;
        let mut j = start;
        let mut end = data.len();
        while j + 3 <= data.len() {
            if data[j..].starts_with(&[0, 0, 0, 1]) || data[j..].starts_with(&[0, 0, 1]) {
                end = j;
                break;
            }
            j += 1;
        }
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        if end > start {
            out.push(&data[start..end]);
        }
        i = end;
    }
    out
}

fn read_mp4_audio_passthrough(
    file: &mut File,
    tracks: &[mp4::Mp4Track],
) -> R<Vec<PassthroughAudioTrack>> {
    let mut audio_tracks: Vec<&mp4::Mp4Track> = tracks
        .iter()
        .filter(|t| t.is_audio() && !t.is_subtitle())
        .collect();
    // Preserve enabled tracks ahead of disabled alternates within the same alternate group.
    audio_tracks.sort_by_key(|t| (t.alternate_group, !t.enabled));

    let mut out = Vec::new();
    for track in audio_tracks {
        let spec = if track.is_ac3 || track.codec == "ac-3" {
            AudioTrackSpec::ac3(
                track.name.clone(),
                track.language,
                track.sample_rate.max(48_000),
                track.channels.max(2),
            )
        } else if track.codec == "mp4a" {
            AudioTrackSpec::aac(
                track.name.clone(),
                track.language,
                track.sample_rate.max(48_000),
                track.channels.max(2),
                track.audio_specific_config,
            )
        } else {
            continue;
        };
        let mut packets = Vec::with_capacity(track.sizes.len());
        let default_dur = track.sample_delta.max(1024);
        for idx in 0..track.sizes.len() {
            let pkt = mp4::read_sample(file, track, idx)?;
            let dur = track
                .sample_durations
                .get(idx)
                .copied()
                .filter(|&d| d > 0)
                .unwrap_or(default_dur);
            packets.push((pkt, dur));
        }
        if !packets.is_empty() {
            out.push(PassthroughAudioTrack { spec, packets });
        }
    }
    Ok(out)
}

fn decode_mp4_source(path: &Path, file_len: u64) -> R<DecodedHdrSource> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Container has no video track")?;
    if video.sizes.is_empty() {
        return Err("Container video track contains zero frames".into());
    }
    let fps_num = video.timescale.max(1);
    let fps_den = video.sample_delta.max(1);
    let est_pixels = u64::from(video.width.max(16)) * u64::from(video.height.max(16));
    let est_bytes = (video.sizes.len() as u64)
        .saturating_mul(est_pixels.saturating_mul(12))
        .max(file_len.saturating_mul(2));
    let lease = HdrBudgetLease::acquire(est_bytes)?;

    let mut file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let audio_tracks = read_mp4_audio_passthrough(&mut file, &tracks)?;

    match video.codec.as_str() {
        "avc1" | "avc3" => {
            let first_sample = mp4::read_sample(&mut file, video, 0)?;
            let mut decoder = match BaselineH264Decoder::from_avcc(&video.avcc_record) {
                Ok(d) => d,
                Err(_) => {
                    // `avc3` may carry SPS/PPS in-band inside sample 0 length-prefixed NALs.
                    let nls = video
                        .avcc_record
                        .get(4)
                        .map_or(4, |b| usize::from(b & 0x03) + 1);
                    let mut annexb = Vec::new();
                    for (_, nal) in split_length_or_annexb(&first_sample, nls) {
                        annexb.extend_from_slice(&[0, 0, 0, 1]);
                        annexb.extend_from_slice(nal);
                    }
                    BaselineH264Decoder::from_annexb(&annexb)?
                }
            };
            let mut ordered: Vec<(i128, usize, DecodedYuvFrame)> =
                Vec::with_capacity(video.sizes.len());
            let mut dts: i128 = 0;
            for idx in 0..video.sizes.len() {
                let sample = if idx == 0 {
                    first_sample.clone()
                } else {
                    mp4::read_sample(&mut file, video, idx)?
                };
                let frame = decoder.decode_avcc_sample(&sample)?;
                let cts = i128::from(video.composition_offsets.get(idx).copied().unwrap_or(0));
                ordered.push((dts + cts, idx, frame));
                let dur = video
                    .sample_durations
                    .get(idx)
                    .copied()
                    .unwrap_or(video.sample_delta.max(1));
                dts += i128::from(dur);
            }
            ordered.sort_by_key(|(pts, idx, _)| (*pts, *idx));
            let first = &ordered[0].2;
            let width = first.width;
            let height = first.height;
            let bit_depth = first.bit_depth_luma;
            let (primaries, transfer, matrix, full_range) =
                merge_colour_hints(video.nclx_colour, first.colour, bit_depth);
            let container_hdr_meta = IncomingHdrMetadata {
                mastering: video
                    .mdcv
                    .as_deref()
                    .and_then(|b| MasteringDisplay::from_itu_h265_payload(b).ok()),
                content_light: video
                    .clli
                    .as_deref()
                    .and_then(|b| ContentLightLevel::from_itu_h265_payload(b).ok()),
                hdr10_plus_t35: Vec::new(),
                dovi_config: video.dovi_config.clone(),
                dovi_rpu_nals: Vec::new(),
            };
            let topo = hdr_active_topology();
            let (mapped, _) = crate::media_pipeline::compute::parallel_map(
                &topo,
                "hdr_media.mp4_avc_rgb",
                &ordered,
                |(_, _, f)| {
                    yuv420p16_to_encoded_rgb(
                        &f.y16,
                        &f.u16,
                        &f.v16,
                        f.width,
                        f.height,
                        f.bit_depth_luma,
                        f.bit_depth_chroma,
                        primaries,
                        matrix,
                        full_range,
                    )
                },
            );
            let frames = mapped.into_iter().collect::<R<Vec<_>>>()?;
            Ok(DecodedHdrSource {
                width,
                height,
                fps_num,
                fps_den,
                bit_depth,
                primaries,
                transfer,
                matrix,
                full_range,
                incoming_hdr_meta: container_hdr_meta,
                frames,
                audio_tracks,
                _budget_lease: lease,
            })
        }
        "hvc1" | "hev1" => {
            let mut samples = Vec::with_capacity(video.sizes.len());
            for idx in 0..video.sizes.len() {
                samples.push(mp4::read_sample(&mut file, video, idx)?);
            }
            let hvcc = synthesize_hvcc_from_first_sample(&video.avcc_record, &samples[0])?;
            let (width, height, hevc_frames) = hevc::decode_hvcc_samples_yuv420p(&hvcc, &samples)?;
            if hevc_frames.is_empty() {
                return Err("HEVC video track decoded zero frames".into());
            }
            let container_hdr_meta = IncomingHdrMetadata {
                mastering: video
                    .mdcv
                    .as_deref()
                    .and_then(|b| MasteringDisplay::from_itu_h265_payload(b).ok()),
                content_light: video
                    .clli
                    .as_deref()
                    .and_then(|b| ContentLightLevel::from_itu_h265_payload(b).ok()),
                hdr10_plus_t35: Vec::new(),
                dovi_config: video.dovi_config.clone(),
                dovi_rpu_nals: Vec::new(),
            };
            hevc_frames_to_hdr_source(
                width,
                height,
                fps_num,
                fps_den,
                video.nclx_colour,
                container_hdr_meta,
                hevc_frames,
                audio_tracks,
                lease,
            )
        }
        other => Err(format!("Unsupported MP4/MOV video codec {other:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn hevc_frames_to_hdr_source(
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    container_colour: Option<(u16, u16, u16, bool)>,
    mut incoming_hdr_meta: IncomingHdrMetadata,
    hevc_frames: Vec<DecodedHevcFrame>,
    audio_tracks: Vec<PassthroughAudioTrack>,
    lease: HdrBudgetLease,
) -> R<DecodedHdrSource> {
    let first = &hevc_frames[0];
    let bit_depth = first.bit_depth_luma;
    let bs_colour = first.colour.map(|c| {
        (
            c.primaries,
            c.transfer_characteristics,
            c.matrix_coefficients,
            c.full_range,
        )
    });
    let (primaries, transfer, matrix, full_range) =
        merge_colour_hints(container_colour, bs_colour, bit_depth);
    // Merge bitstream-level SEI / Dolby Vision RPU metadata from decoded HEVC frames.
    for frame in &hevc_frames {
        if incoming_hdr_meta.mastering.is_none() {
            if let Some(mdcv) = frame.hdr_meta.mdcv {
                if let Ok(md) = MasteringDisplay::from_itu_h265_payload(&mdcv) {
                    incoming_hdr_meta.mastering = Some(md);
                }
            }
        }
        if incoming_hdr_meta.content_light.is_none() {
            if let Some(clli) = frame.hdr_meta.clli {
                if let Ok(cl) = ContentLightLevel::from_itu_h265_payload(&clli) {
                    incoming_hdr_meta.content_light = Some(cl);
                }
            }
        }
        for t35 in &frame.hdr_meta.hdr10_plus_t35 {
            incoming_hdr_meta.hdr10_plus_t35.push(t35.clone());
        }
        for rpu in &frame.hdr_meta.dovi_rpu_nals {
            incoming_hdr_meta.dovi_rpu_nals.push(rpu.clone());
        }
    }
    let topo = hdr_active_topology();
    let (mapped, _) = crate::media_pipeline::compute::parallel_map(
        &topo,
        "hdr_media.hevc_rgb",
        &hevc_frames,
        |f| {
            yuv420p16_to_encoded_rgb(
                &f.y,
                &f.u,
                &f.v,
                f.width,
                f.height,
                f.bit_depth_luma,
                f.bit_depth_chroma,
                primaries,
                matrix,
                full_range,
            )
        },
    );
    let frames = mapped.into_iter().collect::<R<Vec<_>>>()?;
    Ok(DecodedHdrSource {
        width,
        height,
        fps_num,
        fps_den,
        bit_depth,
        primaries,
        transfer,
        matrix,
        full_range,
        incoming_hdr_meta,
        frames,
        audio_tracks,
        _budget_lease: lease,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Matroska (.mkv) Demuxer (8/10-bit HEVC & H.264 + Colour + Audio)
// ---------------------------------------------------------------------------

fn read_ebml_id(data: &[u8], pos: usize) -> Option<(u32, usize)> {
    let b0 = *data.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 4 || pos + len > data.len() {
        return None;
    }
    let mut id = 0u32;
    for k in 0..len {
        id = (id << 8) | u32::from(data[pos + k]);
    }
    Some((id, len))
}

fn read_ebml_size(data: &[u8], pos: usize) -> Option<(Option<usize>, usize)> {
    let b0 = *data.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 8 || pos + len > data.len() {
        return None;
    }
    let mask = 1u8 << (8 - len);
    let mut val = u64::from(b0 & (mask - 1));
    let mut all_ones = (b0 & (mask - 1)) == (mask - 1);
    for k in 1..len {
        let b = data[pos + k];
        if b != 0xFF {
            all_ones = false;
        }
        val = (val << 8) | u64::from(b);
    }
    if all_ones {
        Some((None, len))
    } else {
        usize::try_from(val).ok().map(|v| (Some(v), len))
    }
}

fn read_ebml_vint_signed(data: &[u8], pos: usize) -> Option<(isize, usize)> {
    let (opt_u, len) = read_ebml_size(data, pos)?;
    let u = opt_u? as isize;
    let bias = (1isize << (7 * len - 1)) - 1;
    Some((u - bias, len))
}

fn ebml_uint_val(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes.iter().take(8) {
        v = (v << 8) | u64::from(b);
    }
    v
}

fn ebml_float_val(bytes: &[u8]) -> f64 {
    match bytes.len() {
        4 => f64::from(f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        8 => f64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        _ => 0.0,
    }
}

#[derive(Default)]
struct MkvTrackMeta {
    number: u64,
    track_type: u64,
    codec_id: String,
    codec_private: Vec<u8>,
    default_duration_ns: u64,
    width: usize,
    height: usize,
    matrix: Option<u16>,
    transfer: Option<u16>,
    primaries: Option<u16>,
    full_range: Option<bool>,
    max_cll: Option<f64>,
    max_fall: Option<f64>,
    mastering: Option<MasteringDisplay>,
    sample_rate: u32,
    channels: u16,
}

fn parse_mkv_mastering_metadata(buf: &[u8]) -> Option<MasteringDisplay> {
    let mut rx = None;
    let mut ry = None;
    let mut gx = None;
    let mut gy = None;
    let mut bx = None;
    let mut by = None;
    let mut wx = None;
    let mut wy = None;
    let mut lum_max = None;
    let mut lum_min = None;
    let mut pos = 0usize;
    while pos < buf.len() {
        let Some((id, il)) = read_ebml_id(buf, pos) else {
            break;
        };
        let Some((so, sl)) = read_ebml_size(buf, pos + il) else {
            break;
        };
        let s = pos + il + sl;
        let e = so.map(|n| s.saturating_add(n).min(buf.len())).unwrap_or(buf.len());
        let v = &buf[s..e];
        match id {
            0x55D1 => rx = Some(ebml_float_val(v)),
            0x55D2 => ry = Some(ebml_float_val(v)),
            0x55D3 => gx = Some(ebml_float_val(v)),
            0x55D4 => gy = Some(ebml_float_val(v)),
            0x55D5 => bx = Some(ebml_float_val(v)),
            0x55D6 => by = Some(ebml_float_val(v)),
            0x55D7 => wx = Some(ebml_float_val(v)),
            0x55D8 => wy = Some(ebml_float_val(v)),
            0x55D9 => lum_max = Some(ebml_float_val(v)),
            0x55DA => lum_min = Some(ebml_float_val(v)),
            _ => {}
        }
        pos = e;
    }
    let max_luminance = lum_max.filter(|v| v.is_finite() && *v > 0.0)?;
    let default_p = ColourSpace::WideGamut.primaries();
    Some(MasteringDisplay {
        red: Chromaticity::new(rx.unwrap_or(default_p.red.x), ry.unwrap_or(default_p.red.y)),
        green: Chromaticity::new(
            gx.unwrap_or(default_p.green.x),
            gy.unwrap_or(default_p.green.y),
        ),
        blue: Chromaticity::new(
            bx.unwrap_or(default_p.blue.x),
            by.unwrap_or(default_p.blue.y),
        ),
        white: Chromaticity::new(
            wx.unwrap_or(default_p.white.x),
            wy.unwrap_or(default_p.white.y),
        ),
        max_luminance,
        min_luminance: lum_min.filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.005),
    })
}

fn parse_mkv_track_entry(body: &[u8]) -> MkvTrackMeta {
    let mut t = MkvTrackMeta::default();
    let mut pos = 0usize;
    while pos < body.len() {
        let Some((id, id_len)) = read_ebml_id(body, pos) else {
            break;
        };
        let Some((sz_opt, sz_len)) = read_ebml_size(body, pos + id_len) else {
            break;
        };
        let start = pos + id_len + sz_len;
        let end = sz_opt
            .map(|s| start.saturating_add(s).min(body.len()))
            .unwrap_or(body.len());
        let val = &body[start..end];
        match id {
            0xD7 => t.number = ebml_uint_val(val),
            0x83 => t.track_type = ebml_uint_val(val),
            0x86 => t.codec_id = String::from_utf8_lossy(val).trim_end_matches('\0').into(),
            0x63A2 => t.codec_private = val.to_vec(),
            0x23E383 => t.default_duration_ns = ebml_uint_val(val),
            0xE0 => {
                // Video settings
                let mut vp = 0usize;
                while vp < val.len() {
                    let Some((vid, vil)) = read_ebml_id(val, vp) else {
                        break;
                    };
                    let Some((vso, vsl)) = read_ebml_size(val, vp + vil) else {
                        break;
                    };
                    let vs = vp + vil + vsl;
                    let ve = vso
                        .map(|s| vs.saturating_add(s).min(val.len()))
                        .unwrap_or(val.len());
                    let vv = &val[vs..ve];
                    match vid {
                        0xB0 => t.width = ebml_uint_val(vv) as usize,
                        0xBA => t.height = ebml_uint_val(vv) as usize,
                        0x55B0 => {
                            let mut cp = 0usize;
                            while cp < vv.len() {
                                let Some((cid, cil)) = read_ebml_id(vv, cp) else {
                                    break;
                                };
                                let Some((cso, csl)) = read_ebml_size(vv, cp + cil) else {
                                    break;
                                };
                                let cs = cp + cil + csl;
                                let ce = cso
                                    .map(|s| cs.saturating_add(s).min(vv.len()))
                                    .unwrap_or(vv.len());
                                let cv = &vv[cs..ce];
                                match cid {
                                    0x55B1 => t.matrix = Some(ebml_uint_val(cv) as u16),
                                    0x55B9 => {
                                        let r = ebml_uint_val(cv);
                                        if r == 1 {
                                            t.full_range = Some(false);
                                        } else if r == 2 {
                                            t.full_range = Some(true);
                                        }
                                    }
                                    0x55BA => t.transfer = Some(ebml_uint_val(cv) as u16),
                                    0x55BB => t.primaries = Some(ebml_uint_val(cv) as u16),
                                    0x55BC => t.max_cll = Some(ebml_uint_val(cv) as f64),
                                    0x55BD => t.max_fall = Some(ebml_uint_val(cv) as f64),
                                    0x55D0 => t.mastering = parse_mkv_mastering_metadata(cv),
                                    _ => {}
                                }
                                cp = ce;
                            }
                        }
                        _ => {}
                    }
                    vp = ve;
                }
            }
            0xE1 => {
                // Audio settings
                let mut ap = 0usize;
                while ap < val.len() {
                    let Some((aid, ail)) = read_ebml_id(val, ap) else {
                        break;
                    };
                    let Some((aso, asl)) = read_ebml_size(val, ap + ail) else {
                        break;
                    };
                    let as_ = ap + ail + asl;
                    let ae = aso
                        .map(|s| as_.saturating_add(s).min(val.len()))
                        .unwrap_or(val.len());
                    let av = &val[as_..ae];
                    match aid {
                        0xB5 => t.sample_rate = ebml_float_val(av).round() as u32,
                        0x9F => t.channels = ebml_uint_val(av) as u16,
                        _ => {}
                    }
                    ap = ae;
                }
            }
            _ => {}
        }
        pos = end;
    }
    t
}

fn split_mkv_block_frames(block: &[u8]) -> Option<(u64, i16, Vec<Vec<u8>>)> {
    let (track_opt, vint_len) = read_ebml_size(block, 0)?;
    let track_num = track_opt? as u64;
    if block.len() < vint_len + 3 {
        return None;
    }
    let rel_ts = i16::from_be_bytes([block[vint_len], block[vint_len + 1]]);
    let flags = block[vint_len + 2];
    let lacing = (flags >> 1) & 0x03;
    let payload = &block[vint_len + 3..];
    if lacing == 0 {
        return Some((track_num, rel_ts, vec![payload.to_vec()]));
    }
    let num_frames = usize::from(*payload.first()?) + 1;
    let mut pos = 1usize;
    let mut sizes = Vec::with_capacity(num_frames);
    match lacing {
        1 => {
            // Xiph lacing
            let mut sum = 0usize;
            for _ in 0..num_frames - 1 {
                let mut sz = 0usize;
                loop {
                    let b = *payload.get(pos)?;
                    pos += 1;
                    sz += usize::from(b);
                    if b != 255 {
                        break;
                    }
                }
                sizes.push(sz);
                sum += sz;
            }
            if pos + sum > payload.len() {
                return None;
            }
            sizes.push(payload.len() - pos - sum);
        }
        2 => {
            // Fixed-size lacing
            let rem = payload.len().checked_sub(pos)?;
            if rem % num_frames != 0 {
                return None;
            }
            sizes.resize(num_frames, rem / num_frames);
        }
        3 => {
            // EBML lacing
            let (first_opt, flen) = read_ebml_size(payload, pos)?;
            let mut prev = first_opt?;
            pos += flen;
            sizes.push(prev);
            let mut sum = prev;
            for _ in 1..num_frames - 1 {
                let (diff, dlen) = read_ebml_vint_signed(payload, pos)?;
                pos += dlen;
                let next = (prev as isize + diff) as usize;
                sizes.push(next);
                sum += next;
                prev = next;
            }
            if pos + sum > payload.len() {
                return None;
            }
            sizes.push(payload.len() - pos - sum);
        }
        _ => return None,
    }
    let mut frames = Vec::with_capacity(num_frames);
    for sz in sizes {
        let end = pos.checked_add(sz)?;
        frames.push(payload.get(pos..end)?.to_vec());
        pos = end;
    }
    Some((track_num, rel_ts, frames))
}

fn decode_mkv_source(data: &[u8]) -> R<DecodedHdrSource> {
    let mut pos = 0usize;
    let mut seg_start = None;
    let mut seg_end = data.len();
    while pos < data.len() {
        let Some((id, id_len)) = read_ebml_id(data, pos) else {
            break;
        };
        let Some((sz_opt, sz_len)) = read_ebml_size(data, pos + id_len) else {
            break;
        };
        let start = pos + id_len + sz_len;
        let end = sz_opt
            .map(|s| start.saturating_add(s).min(data.len()))
            .unwrap_or(data.len());
        if id == 0x1853_8067 {
            seg_start = Some(start);
            seg_end = end;
            break;
        }
        pos = end;
    }
    let mut pos = seg_start.ok_or("Matroska Segment element not found")?;
    let mut ts_scale_ns = 1_000_000u64;
    let mut tracks = Vec::new();
    let mut raw_blocks: Vec<(u64, i64, Vec<u8>)> = Vec::new();

    while pos < seg_end {
        let Some((id, id_len)) = read_ebml_id(data, pos) else {
            break;
        };
        let Some((sz_opt, sz_len)) = read_ebml_size(data, pos + id_len) else {
            break;
        };
        let start = pos + id_len + sz_len;
        let end = match sz_opt {
            Some(s) => start.saturating_add(s).min(seg_end),
            None => seg_end,
        };
        let val = &data[start..end];
        match id {
            0x1549_A966 => {
                let mut ip = 0usize;
                while ip < val.len() {
                    let Some((iid, iil)) = read_ebml_id(val, ip) else {
                        break;
                    };
                    let Some((iso, isl)) = read_ebml_size(val, ip + iil) else {
                        break;
                    };
                    let is_ = ip + iil + isl;
                    let ie = iso
                        .map(|s| is_.saturating_add(s).min(val.len()))
                        .unwrap_or(val.len());
                    if iid == 0x2AD7B1 {
                        ts_scale_ns = ebml_uint_val(&val[is_..ie]).max(1);
                    }
                    ip = ie;
                }
            }
            0x1654_AE6B => {
                let mut tp = 0usize;
                while tp < val.len() {
                    let Some((tid, til)) = read_ebml_id(val, tp) else {
                        break;
                    };
                    let Some((tso, tsl)) = read_ebml_size(val, tp + til) else {
                        break;
                    };
                    let ts_ = tp + til + tsl;
                    let te = tso
                        .map(|s| ts_.saturating_add(s).min(val.len()))
                        .unwrap_or(val.len());
                    if tid == 0xAE {
                        tracks.push(parse_mkv_track_entry(&val[ts_..te]));
                    }
                    tp = te;
                }
            }
            0x1F43_B675 => {
                // Cluster: unknown-size clusters end at any next top-level Matroska Segment element.
                let mut cp = start;
                let mut cluster_ts = 0i64;
                let mut broke_at_sibling = false;
                while cp < end {
                    let Some((cid, cil)) = read_ebml_id(data, cp) else {
                        break;
                    };
                    let is_segment_top_level = matches!(
                        cid,
                        0x1F43_B675 // Cluster
                            | 0x1C53_BB6B // Cues
                            | 0x1254_C367 // Tags
                            | 0x1043_A770 // Chapters
                            | 0x1941_A469 // Attachments
                            | 0x114D_9B74 // SeekHead
                            | 0x1549_A966 // Info
                            | 0x1654_AE6B // Tracks
                    );
                    if sz_opt.is_none() && is_segment_top_level && cp > start {
                        pos = cp;
                        broke_at_sibling = true;
                        break;
                    }
                    let Some((cso, csl)) = read_ebml_size(data, cp + cil) else {
                        break;
                    };
                    let cs = cp + cil + csl;
                    let ce = cso
                        .map(|s| cs.saturating_add(s).min(end))
                        .unwrap_or(end);
                    let cv = &data[cs..ce];
                    match cid {
                        0xE7 => cluster_ts = ebml_uint_val(cv) as i64,
                        0xA3 => {
                            if let Some((tn, rel, frames)) = split_mkv_block_frames(cv) {
                                for f in frames {
                                    raw_blocks.push((tn, cluster_ts + i64::from(rel), f));
                                }
                            }
                        }
                        0xA0 => {
                            let mut gp = 0usize;
                            while gp < cv.len() {
                                let Some((gid, gil)) = read_ebml_id(cv, gp) else {
                                    break;
                                };
                                let Some((gso, gsl)) = read_ebml_size(cv, gp + gil) else {
                                    break;
                                };
                                let gs = gp + gil + gsl;
                                let ge = gso
                                    .map(|s| gs.saturating_add(s).min(cv.len()))
                                    .unwrap_or(cv.len());
                                if gid == 0xA1 {
                                    if let Some((tn, rel, frames)) =
                                        split_mkv_block_frames(&cv[gs..ge])
                                    {
                                        for f in frames {
                                            raw_blocks.push((tn, cluster_ts + i64::from(rel), f));
                                        }
                                    }
                                }
                                gp = ge;
                            }
                        }
                        _ => {}
                    }
                    cp = ce;
                }
                if broke_at_sibling {
                    continue;
                }
            }
            _ => {}
        }
        pos = end;
    }

    let vtrack = tracks
        .iter()
        .find(|t| t.track_type == 1)
        .ok_or("Matroska file has no video track")?;
    let v_packets: Vec<(i64, Vec<u8>)> = raw_blocks
        .iter()
        .filter(|(tn, _, _)| *tn == vtrack.number)
        .map(|(_, ts, p)| (*ts, p.clone()))
        .collect();
    if v_packets.is_empty() {
        return Err("Matroska video track contains zero packets".into());
    }

    let (fps_num, fps_den) = if vtrack.default_duration_ns > 0 {
        let num = 1_000_000_000u64;
        let den = vtrack.default_duration_ns;
        let g = gcd_u64(num, den).max(1);
        let rn = (num / g).min(u64::from(u32::MAX)) as u32;
        let rd = (den / g).min(u64::from(u32::MAX)) as u32;
        (rn.max(1), rd.max(1))
    } else if v_packets.len() >= 2 {
        let span_ns = ((v_packets.last().unwrap().0 - v_packets[0].0).max(1) as u64)
            .saturating_mul(ts_scale_ns);
        let avg_ns = (span_ns / (v_packets.len() as u64 - 1)).max(1);
        let fps = ((1_000_000_000u64 + avg_ns / 2) / avg_ns).clamp(1, 240) as u32;
        (fps, 1)
    } else {
        (24, 1)
    };

    let mut audio_tracks = Vec::new();
    for at in tracks.iter().filter(|t| t.track_type == 2) {
        let spec = if at.codec_id.starts_with("A_AC3") {
            AudioTrackSpec::ac3(
                String::new(),
                *b"und",
                at.sample_rate.max(48_000),
                at.channels.max(2),
            )
        } else if at.codec_id.starts_with("A_AAC") && at.codec_private.len() >= 2 {
            AudioTrackSpec::aac(
                String::new(),
                *b"und",
                at.sample_rate.max(48_000),
                at.channels.max(2),
                [at.codec_private[0], at.codec_private[1]],
            )
        } else {
            continue;
        };
        let default_spf = if matches!(spec.codec, AudioCodec::Ac3) {
            1536
        } else {
            1024
        };
        let packets: Vec<(Vec<u8>, u32)> = raw_blocks
            .iter()
            .filter(|(tn, _, _)| *tn == at.number)
            .map(|(_, _, p)| (p.clone(), default_spf))
            .collect();
        if !packets.is_empty() {
            audio_tracks.push(PassthroughAudioTrack { spec, packets });
        }
    }

    let container_colour = if vtrack.primaries.is_some()
        || vtrack.transfer.is_some()
        || vtrack.matrix.is_some()
        || vtrack.full_range.is_some()
    {
        Some((
            vtrack.primaries.unwrap_or(2),
            vtrack.transfer.unwrap_or(2),
            vtrack.matrix.unwrap_or(2),
            vtrack.full_range.unwrap_or(false),
        ))
    } else {
        None
    };

    let mkv_hdr_meta = IncomingHdrMetadata {
        mastering: vtrack.mastering,
        content_light: if vtrack.max_cll.is_some() || vtrack.max_fall.is_some() {
            Some(ContentLightLevel {
                max_content: vtrack.max_cll.unwrap_or(0.0),
                max_frame_average: vtrack.max_fall.unwrap_or(0.0),
            })
        } else {
            None
        },
        hdr10_plus_t35: Vec::new(),
        dovi_config: None,
        dovi_rpu_nals: Vec::new(),
    };

    let est_pixels = (vtrack.width.max(16) as u64) * (vtrack.height.max(16) as u64);
    let est_bytes = (v_packets.len() as u64)
        .saturating_mul(est_pixels.saturating_mul(12))
        .max((data.len() as u64).saturating_mul(2));
    let lease = HdrBudgetLease::acquire(est_bytes)?;

    match vtrack.codec_id.as_str() {
        "V_MPEGH/ISO/HEVC" => {
            let samples: Vec<Vec<u8>> = v_packets.into_iter().map(|(_, p)| p).collect();
            let (width, height, hevc_frames) = if !vtrack.codec_private.is_empty()
                && !vtrack.codec_private.starts_with(&[0, 0, 0, 1])
                && !vtrack.codec_private.starts_with(&[0, 0, 1])
            {
                let hvcc = synthesize_hvcc_from_first_sample(&vtrack.codec_private, &samples[0])?;
                hevc::decode_hvcc_samples_yuv420p(&hvcc, &samples)?
            } else {
                let mut stream = Vec::new();
                if !vtrack.codec_private.is_empty() {
                    stream.extend_from_slice(&vtrack.codec_private);
                }
                for s in &samples {
                    if s.starts_with(&[0, 0, 0, 1]) || s.starts_with(&[0, 0, 1]) {
                        stream.extend_from_slice(s);
                    } else {
                        for (_, nal) in split_length_or_annexb(s, 4) {
                            stream.extend_from_slice(&[0, 0, 0, 1]);
                            stream.extend_from_slice(nal);
                        }
                    }
                }
                let (w, h, _, frames) = hevc::decode_annexb_yuv420p(&stream)?;
                (w, h, frames)
            };
            if hevc_frames.is_empty() {
                return Err("Matroska HEVC video track decoded zero frames".into());
            }
            hevc_frames_to_hdr_source(
                width,
                height,
                fps_num,
                fps_den,
                container_colour,
                mkv_hdr_meta,
                hevc_frames,
                audio_tracks,
                lease,
            )
        }
        "V_MPEG4/ISO/AVC" => {
            let mut decoder = if !vtrack.codec_private.is_empty() {
                BaselineH264Decoder::from_avcc(&vtrack.codec_private)?
            } else {
                BaselineH264Decoder::from_annexb(&v_packets[0].1)?
            };
            let mut ordered: Vec<(i64, usize, DecodedYuvFrame)> =
                Vec::with_capacity(v_packets.len());
            for (idx, (pts, pkt)) in v_packets.into_iter().enumerate() {
                let frame = decoder.decode_avcc_sample(&pkt)?;
                ordered.push((pts, idx, frame));
            }
            ordered.sort_by_key(|(pts, idx, _)| (*pts, *idx));
            let first = &ordered[0].2;
            let width = first.width;
            let height = first.height;
            let bit_depth = first.bit_depth_luma;
            let (primaries, transfer, matrix, full_range) =
                merge_colour_hints(container_colour, first.colour, bit_depth);
            let topo = hdr_active_topology();
            let (mapped, _) = crate::media_pipeline::compute::parallel_map(
                &topo,
                "hdr_media.mkv_avc_rgb",
                &ordered,
                |(_, _, f)| {
                    yuv420p16_to_encoded_rgb(
                        &f.y16,
                        &f.u16,
                        &f.v16,
                        f.width,
                        f.height,
                        f.bit_depth_luma,
                        f.bit_depth_chroma,
                        primaries,
                        matrix,
                        full_range,
                    )
                },
            );
            let frames = mapped.into_iter().collect::<R<Vec<_>>>()?;
            Ok(DecodedHdrSource {
                width,
                height,
                fps_num,
                fps_den,
                bit_depth,
                primaries,
                transfer,
                matrix,
                full_range,
                incoming_hdr_meta: mkv_hdr_meta,
                frames,
                audio_tracks,
                _budget_lease: lease,
            })
        }
        other => Err(format!("Unsupported Matroska video codec {other:?}")),
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// ---------------------------------------------------------------------------
// Annex-B HEVC / H.264 & MPEG-2 Elementary/Program Stream Decoder
// ---------------------------------------------------------------------------

fn decode_annexb_or_mpeg2_source(bytes: &[u8], source: &Path) -> R<DecodedHdrSource> {
    let nals = split_annexb_units(bytes);
    let looks_hevc = nals.iter().any(|nal| {
        nal.len() >= 2
            && (nal[0] & 0x80) == 0
            && (nal[1] & 0x07) != 0
            && matches!((nal[0] >> 1) & 0x3F, 32..=34)
    });
    if looks_hevc {
        let lease = HdrBudgetLease::acquire((bytes.len() as u64).saturating_mul(16).max(65_536))?;
        let (width, height, fps_opt, hevc_frames) = hevc::decode_annexb_yuv420p(bytes)?;
        if hevc_frames.is_empty() {
            return Err("Annex-B HEVC stream decoded zero frames".into());
        }
        let (fps_num, fps_den) = fps_opt
            .map(|(num_tick, time_scale)| (time_scale.max(1), num_tick.max(1)))
            .unwrap_or((24, 1));
        return hevc_frames_to_hdr_source(
            width,
            height,
            fps_num,
            fps_den,
            None,
            IncomingHdrMetadata::default(),
            hevc_frames,
            Vec::new(),
            lease,
        );
    }

    let looks_h264 = nals
        .iter()
        .any(|nal| !nal.is_empty() && (nal[0] & 0x80) == 0 && matches!(nal[0] & 0x1F, 7 | 8));
    if looks_h264 {
        let lease = HdrBudgetLease::acquire((bytes.len() as u64).saturating_mul(16).max(65_536))?;
        let mut decoder = BaselineH264Decoder::from_annexb(bytes)?;
        let h264_frames = decoder.decode_annexb_stream(bytes)?;
        if h264_frames.is_empty() {
            return Err("Annex-B H.264 stream decoded zero frames".into());
        }
        let first = &h264_frames[0];
        let width = first.width;
        let height = first.height;
        let bit_depth = first.bit_depth_luma;
        let (primaries, transfer, matrix, full_range) =
            merge_colour_hints(None, first.colour, bit_depth);
        let topo = hdr_active_topology();
        let (mapped, _) = crate::media_pipeline::compute::parallel_map(
            &topo,
            "hdr_media.annexb_avc_rgb",
            &h264_frames,
            |f| {
                yuv420p16_to_encoded_rgb(
                    &f.y16,
                    &f.u16,
                    &f.v16,
                    f.width,
                    f.height,
                    f.bit_depth_luma,
                    f.bit_depth_chroma,
                    primaries,
                    matrix,
                    full_range,
                )
            },
        );
        let frames = mapped.into_iter().collect::<R<Vec<_>>>()?;
        return Ok(DecodedHdrSource {
            width,
            height,
            fps_num: 24,
            fps_den: 1,
            bit_depth,
            primaries,
            transfer,
            matrix,
            full_range,
            incoming_hdr_meta: IncomingHdrMetadata::default(),
            frames,
            audio_tracks: Vec::new(),
            _budget_lease: lease,
        });
    }

    // MPEG-2 PS or ES fallback via owned MPEG-2 decoder
    let es = if bytes.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xBA]) {
        crate::media_pipeline::ps::extract_video_stream(source, 0)?
    } else {
        bytes.to_vec()
    };
    if es.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0xB3]) {
        let lease = HdrBudgetLease::acquire((es.len() as u64).saturating_mul(12).max(65_536))?;
        let mut reader = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
        reader.push(&es);
        reader.finish();
        let mut m2_frames = Vec::new();
        loop {
            let batch = reader.next_pictures()?;
            if batch.is_empty() {
                break;
            }
            m2_frames.extend(batch);
        }
        if m2_frames.is_empty() {
            return Err("MPEG-2 stream decoded zero frames".into());
        }
        let width = m2_frames[0].width;
        let height = m2_frames[0].height;
        let topo = hdr_active_topology();
        let (mapped, _) = crate::media_pipeline::compute::parallel_map(
            &topo,
            "hdr_media.mpeg2_rgb",
            &m2_frames,
            |f| {
                let y16: Vec<u16> = f.y.iter().map(|&b| u16::from(b)).collect();
                let u16p: Vec<u16> = f.cb.iter().map(|&b| u16::from(b)).collect();
                let v16p: Vec<u16> = f.cr.iter().map(|&b| u16::from(b)).collect();
                yuv420p16_to_encoded_rgb(
                    &y16, &u16p, &v16p, f.width, f.height, 8, 8, 6, 6, false,
                )
            },
        );
        let frames = mapped.into_iter().collect::<R<Vec<_>>>()?;
        return Ok(DecodedHdrSource {
            width,
            height,
            fps_num: 30000,
            fps_den: 1001,
            bit_depth: 8,
            primaries: 6,
            transfer: 6,
            matrix: 6,
            full_range: false,
            incoming_hdr_meta: IncomingHdrMetadata::default(),
            frames,
            audio_tracks: Vec::new(),
            _budget_lease: lease,
        });
    }

    Err("Unrecognized or unsupported media container/bitstream".into())
}

// ---------------------------------------------------------------------------
// YUV4MPEG2 (.y4m) 8/10/12/16-bit Multi-Frame Decoder
// ---------------------------------------------------------------------------

fn decode_y4m_source(bytes: &[u8]) -> R<DecodedHdrSource> {
    let nl = bytes
        .iter()
        .position(|&b| b == b'\n')
        .ok_or("Truncated Y4M header")?;
    let hdr = std::str::from_utf8(&bytes[..nl]).map_err(|_| "Invalid UTF-8 in Y4M header")?;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut fps_num = 24u32;
    let mut fps_den = 1u32;
    let mut bit_depth = 8u8;
    let mut full_range = false;
    for tok in hdr.split_whitespace().skip(1) {
        if let Some(w) = tok.strip_prefix('W') {
            width = w.parse().map_err(|_| "Invalid Y4M width")?;
        } else if let Some(h) = tok.strip_prefix('H') {
            height = h.parse().map_err(|_| "Invalid Y4M height")?;
        } else if let Some(f) = tok.strip_prefix('F') {
            if let Some((n, d)) = f.split_once(':') {
                fps_num = n.parse::<u32>().unwrap_or(24).max(1);
                fps_den = d.parse::<u32>().unwrap_or(1).max(1);
            }
        } else if let Some(c) = tok.strip_prefix('C') {
            if c.starts_with("420p10") {
                bit_depth = 10;
            } else if c.starts_with("420p12") {
                bit_depth = 12;
            } else if c.starts_with("420p16") {
                bit_depth = 16;
            } else if c.starts_with("420") {
                bit_depth = 8;
                if c == "420jpeg" {
                    full_range = true;
                }
            } else {
                return Err(format!("Unsupported Y4M chroma format C{c}"));
            }
        } else if tok == "XCOLORRANGE=FULL" {
            full_range = true;
        }
    }
    if width == 0 || height == 0 {
        return Err("Y4M header is missing positive width/height".into());
    }
    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let y_samples = width.checked_mul(height).ok_or("Y4M dimensions overflow")?;
    let c_samples = cw.checked_mul(ch).ok_or("Y4M dimensions overflow")?;
    let bps = if bit_depth > 8 { 2usize } else { 1usize };
    let frame_bytes = (y_samples + 2 * c_samples)
        .checked_mul(bps)
        .ok_or("Y4M frame size overflow")?;
    let lease = HdrBudgetLease::acquire((bytes.len() as u64).saturating_mul(6).max(65_536))?;

    let (primaries, transfer, matrix) = if bit_depth >= 10 {
        (9, 16, 9)
    } else {
        (1, 1, 1)
    };
    let mut pos = nl + 1;
    let mut raw_slices: Vec<&[u8]> = Vec::new();
    while pos < bytes.len() {
        if !bytes[pos..].starts_with(b"FRAME") {
            return Err("Invalid Y4M FRAME marker".into());
        }
        let fnl = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("Truncated Y4M FRAME line")?;
        pos += fnl + 1;
        if pos + frame_bytes > bytes.len() {
            return Err("Truncated Y4M frame payload".into());
        }
        raw_slices.push(&bytes[pos..pos + frame_bytes]);
        pos += frame_bytes;
    }
    if raw_slices.is_empty() {
        return Err("Y4M file contains zero frames".into());
    }
    let y_end = y_samples * bps;
    let u_end = y_end + c_samples * bps;
    let topo = hdr_active_topology();
    let (mapped, _) = crate::media_pipeline::compute::parallel_map(
        &topo,
        "hdr_media.y4m_rgb",
        &raw_slices,
        |&raw| {
            let read_plane = |slice: &[u8]| -> Vec<u16> {
                if bps == 1 {
                    slice.iter().map(|&b| u16::from(b)).collect()
                } else {
                    slice
                        .chunks_exact(2)
                        .map(|p| u16::from_le_bytes([p[0], p[1]]))
                        .collect()
                }
            };
            let y16 = read_plane(&raw[..y_end]);
            let u16p = read_plane(&raw[y_end..u_end]);
            let v16p = read_plane(&raw[u_end..]);
            yuv420p16_to_encoded_rgb(
                &y16,
                &u16p,
                &v16p,
                width,
                height,
                bit_depth,
                bit_depth,
                primaries,
                matrix,
                full_range,
            )
        },
    );
    let frames = mapped.into_iter().collect::<R<Vec<_>>>()?;
    Ok(DecodedHdrSource {
        width,
        height,
        fps_num,
        fps_den,
        bit_depth,
        primaries,
        transfer,
        matrix,
        full_range,
        incoming_hdr_meta: IncomingHdrMetadata::default(),
        frames,
        audio_tracks: Vec::new(),
        _budget_lease: lease,
    })
}

// ---------------------------------------------------------------------------
// Binary PPM (P6, 8-bit and 16-bit) Decoder & Writers
// ---------------------------------------------------------------------------

fn decode_ppm_source(bytes: &[u8]) -> R<DecodedHdrSource> {
    let mut pos = 2usize;
    let next_token = |pos: &mut usize| -> R<usize> {
        while *pos < bytes.len() {
            if bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            } else if bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
            *pos += 1;
        }
        if start == *pos {
            return Err("Truncated PPM header".into());
        }
        std::str::from_utf8(&bytes[start..*pos])
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(|| "Invalid number in PPM header".into())
    };
    let width = next_token(&mut pos)?;
    let height = next_token(&mut pos)?;
    let maxval = next_token(&mut pos)?;
    if width == 0 || height == 0 || maxval == 0 || maxval > 65_535 {
        return Err("Invalid PPM dimensions or maxval".into());
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err("Malformed PPM header separator".into());
    }
    pos += 1; // single whitespace delimiter before binary raster
    let channels = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or("PPM dimensions overflow")?;
    let bps = if maxval > 255 { 2usize } else { 1usize };
    let need = channels.checked_mul(bps).ok_or("PPM byte size overflow")?;
    if pos + need > bytes.len() {
        return Err("Truncated PPM pixel payload".into());
    }
    let lease = HdrBudgetLease::acquire((channels as u64).saturating_mul(8))?;
    let scale = 1.0 / (maxval as f32);
    let mut rgb = Vec::with_capacity(channels);
    if bps == 1 {
        for &b in &bytes[pos..pos + need] {
            rgb.push((f32::from(b) * scale).clamp(0.0, 1.0));
        }
    } else {
        for pair in bytes[pos..pos + need].chunks_exact(2) {
            let v = u16::from_be_bytes([pair[0], pair[1]]);
            rgb.push((f32::from(v) * scale).clamp(0.0, 1.0));
        }
    }
    let (bit_depth, primaries, transfer) = if maxval > 255 {
        (16, 9, 16)
    } else {
        (8, 1, 13)
    };
    Ok(DecodedHdrSource {
        width,
        height,
        fps_num: 1,
        fps_den: 1,
        bit_depth,
        primaries,
        transfer,
        matrix: 0,
        full_range: true,
        incoming_hdr_meta: IncomingHdrMetadata::default(),
        frames: vec![rgb],
        audio_tracks: Vec::new(),
        _budget_lease: lease,
    })
}

fn encode_ppm8_bytes(width: usize, height: usize, rgb: &[f32]) -> R<Vec<u8>> {
    let header = format!("P6\n{width} {height}\n255\n");
    let mut out = Vec::with_capacity(header.len() + rgb.len());
    out.extend_from_slice(header.as_bytes());
    for &sample in rgb {
        out.push((sample.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    verify_clean_metadata(&out)?;
    Ok(out)
}

fn encode_ppm16_bytes(width: usize, height: usize, rgb: &[f32]) -> R<Vec<u8>> {
    let header = format!("P6\n{width} {height}\n65535\n");
    let mut out = Vec::with_capacity(header.len() + rgb.len() * 2);
    out.extend_from_slice(header.as_bytes());
    for &sample in rgb {
        let code = (sample.clamp(0.0, 1.0) * 65_535.0).round() as u16;
        out.extend_from_slice(&code.to_be_bytes());
    }
    verify_clean_metadata(&out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Pure-Rust PNG (8/16-bit + RFC 1950/1951 DEFLATE + cICP/sRGB/mDCV/cLLI)
// ---------------------------------------------------------------------------

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn zlib_adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= 65_521;
        b %= 65_521;
    }
    (b << 16) | a
}

struct LsbBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bits_in_buf: u8,
}

impl<'a> LsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bits_in_buf: 0,
        }
    }

    fn refill(&mut self) {
        while self.bits_in_buf <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bits_in_buf;
            self.byte_pos += 1;
            self.bits_in_buf += 8;
        }
    }

    fn read_bits(&mut self, count: u8) -> R<u32> {
        if count == 0 {
            return Ok(0);
        }
        self.refill();
        if self.bits_in_buf < count {
            return Err("Truncated DEFLATE bitstream".into());
        }
        let mask = (1u64 << count) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= count;
        self.bits_in_buf -= count;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let drop_bits = self.bits_in_buf & 7;
        self.bit_buf >>= drop_bits;
        self.bits_in_buf -= drop_bits;
    }

    fn read_aligned_byte(&mut self) -> R<u8> {
        self.read_bits(8).map(|v| v as u8)
    }
}

struct HuffTable {
    max_bits: u8,
    counts: [u16; 16],
    offsets: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> R<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u8;
        for &len in lengths {
            if len > 15 {
                return Err("Invalid Huffman code length > 15".into());
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
                max_bits = max_bits.max(len);
            }
        }
        if max_bits == 0 {
            return Ok(Self {
                max_bits: 0,
                counts,
                offsets: [0; 16],
                symbols: Vec::new(),
            });
        }
        let mut left = 1i32;
        for bits in 1..=15usize {
            left <<= 1;
            left -= i32::from(counts[bits]);
            if left < 0 {
                return Err("Over-subscribed DEFLATE Huffman tree".into());
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15usize {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; usize::from(total)];
        let mut next = offsets;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(next[usize::from(len)]);
                symbols[idx] = sym as u16;
                next[usize::from(len)] += 1;
            }
        }
        Ok(Self {
            max_bits,
            counts,
            offsets,
            symbols,
        })
    }

    fn decode(&self, br: &mut LsbBitReader<'_>) -> R<u16> {
        if self.max_bits == 0 {
            return Err("Empty Huffman tree cannot decode symbol".into());
        }
        let mut code = 0i32;
        let mut first = 0i32;
        for len in 1..=usize::from(self.max_bits) {
            code = (code << 1) | (br.read_bits(1)? as i32);
            let count = i32::from(self.counts[len]);
            if code - first < count {
                let idx = usize::from(self.offsets[len]) + (code - first) as usize;
                return Ok(self.symbols[idx]);
            }
            first = (first + count) << 1;
        }
        Err("Invalid Huffman code in DEFLATE stream".into())
    }
}

fn inflate_zlib_bounded(zlib: &[u8], max_output: usize) -> R<Vec<u8>> {
    if zlib.len() < 6 {
        return Err("Truncated zlib stream in PNG IDAT".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 || ((cmf >> 4) > 7) {
        return Err("Unsupported PNG zlib compression method".into());
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("Corrupt PNG zlib header check bits".into());
    }
    if (flg & 0x20) != 0 {
        return Err("PNG zlib preset dictionary is forbidden".into());
    }

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = LsbBitReader::new(&zlib[2..]);
    let mut out = Vec::with_capacity(max_output.min(1 << 20));

    loop {
        let bfinal = br.read_bits(1)? != 0;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_to_byte();
                let lo = u16::from(br.read_aligned_byte()?);
                let hi = u16::from(br.read_aligned_byte()?);
                let len = lo | (hi << 8);
                let nlo = u16::from(br.read_aligned_byte()?);
                let nhi = u16::from(br.read_aligned_byte()?);
                let nlen = nlo | (nhi << 8);
                if len != !nlen {
                    return Err("Corrupt DEFLATE stored block length".into());
                }
                let blk_len = usize::from(len);
                if out.len().saturating_add(blk_len) > max_output {
                    return Err("PNG IDAT exceeds declared IHDR image size".into());
                }
                for _ in 0..blk_len {
                    out.push(br.read_aligned_byte()?);
                }
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    let mut ll = [0u8; 288];
                    ll[..144].fill(8);
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    ll[280..288].fill(8);
                    let dl = [5u8; 32];
                    (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
                } else {
                    let hlit = (br.read_bits(5)? as usize) + 257;
                    let hdist = (br.read_bits(5)? as usize) + 1;
                    let hclen = (br.read_bits(4)? as usize) + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err("Invalid DEFLATE dynamic Huffman counts".into());
                    }
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_table = HuffTable::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = vec![0u8; total];
                    let mut idx = 0usize;
                    while idx < total {
                        let sym = cl_table.decode(&mut br)?;
                        match sym {
                            0..=15 => {
                                lens[idx] = sym as u8;
                                idx += 1;
                            }
                            16 => {
                                if idx == 0 {
                                    return Err("Invalid repeat-previous in DEFLATE tree".into());
                                }
                                let prev = lens[idx - 1];
                                let rep = (br.read_bits(2)? as usize) + 3;
                                if idx + rep > total {
                                    return Err("DEFLATE code length repeat overflow".into());
                                }
                                lens[idx..idx + rep].fill(prev);
                                idx += rep;
                            }
                            17 => {
                                let rep = (br.read_bits(3)? as usize) + 3;
                                if idx + rep > total {
                                    return Err("DEFLATE zero repeat overflow".into());
                                }
                                idx += rep;
                            }
                            18 => {
                                let rep = (br.read_bits(7)? as usize) + 11;
                                if idx + rep > total {
                                    return Err("DEFLATE long zero repeat overflow".into());
                                }
                                idx += rep;
                            }
                            _ => return Err("Invalid code-length symbol".into()),
                        }
                    }
                    (
                        HuffTable::build(&lens[..hlit])?,
                        HuffTable::build(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_table.decode(&mut br)?;
                    if sym < 256 {
                        if out.len() >= max_output {
                            return Err("PNG IDAT exceeds declared IHDR image size".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let l_idx = usize::from(sym - 257);
                        if l_idx >= LEN_BASE.len() {
                            return Err("Invalid DEFLATE match length symbol".into());
                        }
                        let length = usize::from(LEN_BASE[l_idx])
                            + (br.read_bits(LEN_EXTRA[l_idx])? as usize);
                        let d_sym = usize::from(dist_table.decode(&mut br)?);
                        if d_sym >= DIST_BASE.len() {
                            return Err("Invalid DEFLATE distance symbol".into());
                        }
                        let dist = usize::from(DIST_BASE[d_sym])
                            + (br.read_bits(DIST_EXTRA[d_sym])? as usize);
                        if dist == 0 || dist > out.len() {
                            return Err("DEFLATE distance back-reference exceeds output window".into());
                        }
                        if out.len().saturating_add(length) > max_output {
                            return Err("PNG IDAT exceeds declared IHDR image size".into());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("Invalid DEFLATE block type 3".into()),
        }
        if bfinal {
            break;
        }
    }

    br.align_to_byte();
    let a0 = br.read_aligned_byte()?;
    let a1 = br.read_aligned_byte()?;
    let a2 = br.read_aligned_byte()?;
    let a3 = br.read_aligned_byte()?;
    let expected_adler = u32::from_be_bytes([a0, a1, a2, a3]);
    if zlib_adler32(&out) != expected_adler {
        return Err("Corrupt PNG IDAT zlib Adler-32 checksum".into());
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ia = i32::from(a);
    let ib = i32::from(b);
    let ic = i32::from(c);
    let p = ia + ib - ic;
    let pa = (p - ia).abs();
    let pb = (p - ib).abs();
    let pc = (p - ic).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn unfilter_png_pass(
    raw: &[u8],
    pos: &mut usize,
    pass_w: usize,
    pass_h: usize,
    bits_per_pixel: usize,
) -> R<Vec<u8>> {
    if pass_w == 0 || pass_h == 0 {
        return Ok(Vec::new());
    }
    let row_bytes = (pass_w * bits_per_pixel).div_ceil(8);
    let bpp = bits_per_pixel.div_ceil(8).max(1);
    let mut recon = vec![0u8; pass_h * row_bytes];
    for r in 0..pass_h {
        let ftype = *raw.get(*pos).ok_or("Truncated PNG scanline filter byte")?;
        *pos += 1;
        let src = raw
            .get(*pos..*pos + row_bytes)
            .ok_or("Truncated PNG scanline bytes")?;
        *pos += row_bytes;
        let dst_off = r * row_bytes;
        for i in 0..row_bytes {
            let a = if i >= bpp { recon[dst_off + i - bpp] } else { 0 };
            let b = if r > 0 { recon[dst_off - row_bytes + i] } else { 0 };
            let c = if r > 0 && i >= bpp {
                recon[dst_off - row_bytes + i - bpp]
            } else {
                0
            };
            let v = match ftype {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((u16::from(a) + u16::from(b)) >> 1) as u8),
                4 => src[i].wrapping_add(paeth_predictor(a, b, c)),
                other => return Err(format!("Invalid PNG scanline filter type {other}")),
            };
            recon[dst_off + i] = v;
        }
    }
    Ok(recon)
}

fn decode_png_source(bytes: &[u8]) -> R<DecodedHdrSource> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err("Not a PNG file".into());
    }
    let mut pos = 8usize;
    let mut ihdr: Option<(usize, usize, u8, u8, u8)> = None;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut idat = Vec::new();
    let mut cicp: Option<(u8, u8, u8, bool)> = None;
    let mut has_srgb = false;
    let mut chrm_bt2020 = false;
    let mut mdcv_meta: Option<MasteringDisplay> = None;
    let mut clli_meta: Option<ContentLightLevel> = None;
    let mut saw_iend = false;

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype: [u8; 4] = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or("PNG chunk length overflow")?;
        if data_end + 4 > bytes.len() {
            return Err("Truncated PNG chunk".into());
        }
        let cdata = &bytes[data_start..data_end];
        let crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        let is_critical = (ctype[0] & 0x20) == 0;
        if (is_critical || matches!(&ctype, b"cICP" | b"sRGB" | b"gAMA" | b"cHRM" | b"mDCV" | b"cLLI"))
            && png_crc32(&ctype, cdata) != crc
        {
            return Err(format!(
                "PNG chunk {} failed CRC-32 check",
                String::from_utf8_lossy(&ctype)
            ));
        }
        match &ctype {
            b"IHDR" => {
                if len != 13 || ihdr.is_some() {
                    return Err("Invalid PNG IHDR chunk".into());
                }
                let w = u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]) as usize;
                let h = u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]) as usize;
                let bd = cdata[8];
                let ct = cdata[9];
                let comp = cdata[10];
                let filt = cdata[11];
                let interlace = cdata[12];
                if w == 0 || h == 0 || comp != 0 || filt != 0 || interlace > 1 {
                    return Err("Unsupported or invalid PNG IHDR parameters".into());
                }
                let valid = matches!(
                    (ct, bd),
                    (0, 1 | 2 | 4 | 8 | 16)
                        | (2, 8 | 16)
                        | (3, 1 | 2 | 4 | 8)
                        | (4, 8 | 16)
                        | (6, 8 | 16)
                );
                if !valid {
                    return Err(format!(
                        "Invalid PNG color_type={ct} bit_depth={bd} combination"
                    ));
                }
                ihdr = Some((w, h, bd, ct, interlace));
            }
            b"PLTE" => {
                if len == 0 || len % 3 != 0 || len > 768 {
                    return Err("Invalid PNG PLTE chunk".into());
                }
                palette = Some(cdata.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
            }
            b"IDAT" => idat.extend_from_slice(cdata),
            b"cICP" if len == 4 => {
                cicp = Some((cdata[0], cdata[1], cdata[2], cdata[3] != 0));
            }
            b"sRGB" if len == 1 => {
                has_srgb = true;
            }
            b"cHRM" if len == 32 => {
                let rx = u32::from_be_bytes([cdata[8], cdata[9], cdata[10], cdata[11]]);
                let gy = u32::from_be_bytes([cdata[20], cdata[21], cdata[22], cdata[23]]);
                if rx > 68_000 && gy > 75_000 {
                    chrm_bt2020 = true;
                }
            }
            b"mDCV" if len == 24 => {
                if let Ok(md) = MasteringDisplay::from_payload(cdata) {
                    mdcv_meta = Some(md);
                }
            }
            b"cLLI" if len == 8 => {
                let max_cll = f64::from(u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]))
                    / 10_000.0;
                let max_fall = f64::from(u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]))
                    / 10_000.0;
                if max_cll.is_finite() && max_fall.is_finite() {
                    clli_meta = Some(ContentLightLevel {
                        max_content: max_cll,
                        max_frame_average: max_fall,
                    });
                }
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
        pos = data_end + 4;
    }

    let (width, height, bit_depth, color_type, interlace) =
        ihdr.ok_or("PNG is missing IHDR chunk")?;
    if !saw_iend || idat.is_empty() {
        return Err("PNG is missing IDAT or IEND chunk".into());
    }
    let channels_per_px: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err("Unsupported PNG color type".into()),
    };
    let bits_per_pixel = channels_per_px * usize::from(bit_depth);

    const ADAM7: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];

    let expected_raw = if interlace == 0 {
        let rb = width
            .checked_mul(bits_per_pixel)
            .ok_or("PNG row width overflow")?
            .div_ceil(8);
        height
            .checked_mul(rb.saturating_add(1))
            .ok_or("PNG image size overflow")?
    } else {
        let mut total = 0usize;
        for &(x0, y0, dx, dy) in &ADAM7 {
            if x0 < width && y0 < height {
                let pw = (width - x0).div_ceil(dx);
                let ph = (height - y0).div_ceil(dy);
                let rb = (pw * bits_per_pixel).div_ceil(8);
                total = total
                    .checked_add(ph * (rb + 1))
                    .ok_or("PNG interlaced size overflow")?;
            }
        }
        total
    };

    let pixel_count = width
        .checked_mul(height)
        .ok_or("PNG pixel count overflow")?;
    let lease_bytes = (expected_raw as u64)
        .saturating_add((pixel_count as u64).saturating_mul(16))
        .max(65_536);
    let lease = HdrBudgetLease::acquire(lease_bytes)?;

    let raw = inflate_zlib_bounded(&idat, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(format!(
            "PNG decompressed byte count {} does not match expected {}",
            raw.len(),
            expected_raw
        ));
    }

    let mut rgb = vec![0.0f32; pixel_count * 3];
    let decode_pass_into_rgb = |pass_buf: &[u8],
                                pass_w: usize,
                                pass_h: usize,
                                x0: usize,
                                y0: usize,
                                dx: usize,
                                dy: usize,
                                rgb: &mut [f32]|
     -> R<()> {
        let row_bytes = (pass_w * bits_per_pixel).div_ceil(8);
        for py in 0..pass_h {
            let row = &pass_buf[py * row_bytes..(py + 1) * row_bytes];
            let dst_y = y0 + py * dy;
            for px in 0..pass_w {
                let dst_x = x0 + px * dx;
                let out_idx = (dst_y * width + dst_x) * 3;
                match (color_type, bit_depth) {
                    (2, 8) => {
                        let o = px * 3;
                        rgb[out_idx] = f32::from(row[o]) / 255.0;
                        rgb[out_idx + 1] = f32::from(row[o + 1]) / 255.0;
                        rgb[out_idx + 2] = f32::from(row[o + 2]) / 255.0;
                    }
                    (6, 8) => {
                        let o = px * 4;
                        rgb[out_idx] = f32::from(row[o]) / 255.0;
                        rgb[out_idx + 1] = f32::from(row[o + 1]) / 255.0;
                        rgb[out_idx + 2] = f32::from(row[o + 2]) / 255.0;
                    }
                    (2, 16) => {
                        let o = px * 6;
                        rgb[out_idx] = f32::from(u16::from_be_bytes([row[o], row[o + 1]])) / 65535.0;
                        rgb[out_idx + 1] =
                            f32::from(u16::from_be_bytes([row[o + 2], row[o + 3]])) / 65535.0;
                        rgb[out_idx + 2] =
                            f32::from(u16::from_be_bytes([row[o + 4], row[o + 5]])) / 65535.0;
                    }
                    (6, 16) => {
                        let o = px * 8;
                        rgb[out_idx] = f32::from(u16::from_be_bytes([row[o], row[o + 1]])) / 65535.0;
                        rgb[out_idx + 1] =
                            f32::from(u16::from_be_bytes([row[o + 2], row[o + 3]])) / 65535.0;
                        rgb[out_idx + 2] =
                            f32::from(u16::from_be_bytes([row[o + 4], row[o + 5]])) / 65535.0;
                    }
                    (0, 8) => {
                        let g = f32::from(row[px]) / 255.0;
                        rgb[out_idx..out_idx + 3].fill(g);
                    }
                    (4, 8) => {
                        let g = f32::from(row[px * 2]) / 255.0;
                        rgb[out_idx..out_idx + 3].fill(g);
                    }
                    (0, 16) => {
                        let o = px * 2;
                        let g = f32::from(u16::from_be_bytes([row[o], row[o + 1]])) / 65535.0;
                        rgb[out_idx..out_idx + 3].fill(g);
                    }
                    (4, 16) => {
                        let o = px * 4;
                        let g = f32::from(u16::from_be_bytes([row[o], row[o + 1]])) / 65535.0;
                        rgb[out_idx..out_idx + 3].fill(g);
                    }
                    (0, bd @ (1 | 2 | 4)) => {
                        let bit_off = px * usize::from(bd);
                        let byte = row[bit_off / 8];
                        let shift = 8 - usize::from(bd) - (bit_off % 8);
                        let mask = (1u8 << bd) - 1;
                        let val = (byte >> shift) & mask;
                        let g = f32::from(val) / f32::from(mask);
                        rgb[out_idx..out_idx + 3].fill(g);
                    }
                    (3, bd @ (1 | 2 | 4 | 8)) => {
                        let pal = palette
                            .as_ref()
                            .ok_or("Indexed-colour PNG is missing PLTE chunk")?;
                        let idx = if bd == 8 {
                            usize::from(row[px])
                        } else {
                            let bit_off = px * usize::from(bd);
                            let byte = row[bit_off / 8];
                            let shift = 8 - usize::from(bd) - (bit_off % 8);
                            usize::from((byte >> shift) & ((1u8 << bd) - 1))
                        };
                        let entry = *pal
                            .get(idx)
                            .ok_or("PNG palette index exceeds PLTE table")?;
                        rgb[out_idx] = f32::from(entry[0]) / 255.0;
                        rgb[out_idx + 1] = f32::from(entry[1]) / 255.0;
                        rgb[out_idx + 2] = f32::from(entry[2]) / 255.0;
                    }
                    _ => return Err("Unsupported PNG sample layout".into()),
                }
            }
        }
        Ok(())
    };

    let mut cursor = 0usize;
    if interlace == 0 {
        let pass = unfilter_png_pass(&raw, &mut cursor, width, height, bits_per_pixel)?;
        decode_pass_into_rgb(&pass, width, height, 0, 0, 1, 1, &mut rgb)?;
    } else {
        for &(x0, y0, dx, dy) in &ADAM7 {
            if x0 < width && y0 < height {
                let pw = (width - x0).div_ceil(dx);
                let ph = (height - y0).div_ceil(dy);
                let pass = unfilter_png_pass(&raw, &mut cursor, pw, ph, bits_per_pixel)?;
                decode_pass_into_rgb(&pass, pw, ph, x0, y0, dx, dy, &mut rgb)?;
            }
        }
    }

    // W3C PNG 3rd Edition colour precedence: explicit `cICP` first, then `sRGB`,
    // then explicit HDR chunks (`mDCV`/`cLLI`) or BT.2020 `cHRM`. Untagged 16-bit
    // PNGs without HDR chunks default truthfully to SDR sRGB (1, 13).
    let (primaries, transfer) = if let Some((p, t, _, _)) = cicp {
        (p, t)
    } else if has_srgb {
        (1, 13)
    } else if chrm_bt2020 || mdcv_meta.is_some() || clli_meta.is_some() {
        (9, if bit_depth == 16 { 16 } else { 13 })
    } else {
        (1, 13)
    };

    Ok(DecodedHdrSource {
        width,
        height,
        fps_num: 1,
        fps_den: 1,
        bit_depth: bit_depth.max(8),
        primaries,
        transfer,
        matrix: 0,
        full_range: true,
        incoming_hdr_meta: IncomingHdrMetadata {
            mastering: mdcv_meta,
            content_light: clli_meta,
            hdr10_plus_t35: Vec::new(),
            dovi_config: None,
            dovi_rpu_nals: Vec::new(),
        },
        frames: vec![rgb],
        audio_tracks: Vec::new(),
        _budget_lease: lease,
    })
}

struct LsbBitWriter {
    bytes: Vec<u8>,
    bit_buf: u64,
    bits_in_buf: u8,
}

impl LsbBitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            bit_buf: 0,
            bits_in_buf: 0,
        }
    }

    fn push_lsb(&mut self, val: u32, bits: u8) {
        self.bit_buf |= u64::from(val) << self.bits_in_buf;
        self.bits_in_buf += bits;
        while self.bits_in_buf >= 8 {
            self.bytes.push(self.bit_buf as u8);
            self.bit_buf >>= 8;
            self.bits_in_buf -= 8;
        }
    }

    fn push_huff_msb(&mut self, code: u16, len: u8) {
        let mut rev = 0u32;
        for i in 0..len {
            if (code >> (len - 1 - i)) & 1 != 0 {
                rev |= 1 << i;
            }
        }
        self.push_lsb(rev, len);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits_in_buf > 0 {
            self.bytes.push(self.bit_buf as u8);
        }
        self.bytes
    }
}

fn deflate_zlib_fixed_lz77(data: &[u8]) -> Vec<u8> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let emit_fixed_litlen = |bw: &mut LsbBitWriter, sym: usize| {
        match sym {
            0..=143 => bw.push_huff_msb((0x30 + sym) as u16, 8),
            144..=255 => bw.push_huff_msb((0x190 + (sym - 144)) as u16, 9),
            256..=279 => bw.push_huff_msb((sym - 256) as u16, 7),
            _ => bw.push_huff_msb((0xC0 + (sym - 280)) as u16, 8),
        }
    };

    let mut bw = LsbBitWriter::with_capacity(data.len() / 2 + 16);
    bw.bytes.extend_from_slice(&[0x78, 0x9C]);
    bw.push_lsb(1, 1); // BFINAL = 1
    bw.push_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    let mut head = vec![usize::MAX; 32_768];
    let mut prev = vec![usize::MAX; 32_768];
    let hash3 = |p: usize| -> usize {
        ((usize::from(data[p]) << 10) ^ (usize::from(data[p + 1]) << 5) ^ usize::from(data[p + 2]))
            & 0x7FFF
    };

    let mut pos = 0usize;
    while pos < data.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if pos + 3 <= data.len() {
            let h = hash3(pos);
            let mut cand = head[h];
            prev[pos & 0x7FFF] = cand;
            head[h] = pos;
            let mut chain = 0usize;
            while cand != usize::MAX && pos - cand <= 32_768 && chain < 24 {
                let max_l = (data.len() - pos).min(258);
                if data[cand + best_len.min(max_l - 1)] == data[pos + best_len.min(max_l - 1)] {
                    let mut l = 0usize;
                    while l < max_l && data[cand + l] == data[pos + l] {
                        l += 1;
                    }
                    if l >= 3 && l > best_len {
                        best_len = l;
                        best_dist = pos - cand;
                        if l == 258 {
                            break;
                        }
                    }
                }
                let next = prev[cand & 0x7FFF];
                if next >= cand {
                    break;
                }
                cand = next;
                chain += 1;
            }
        }
        if best_len >= 3 {
            let l_idx = LEN_BASE.partition_point(|&b| b <= best_len) - 1;
            emit_fixed_litlen(&mut bw, 257 + l_idx);
            if LEN_EXTRA[l_idx] > 0 {
                bw.push_lsb((best_len - LEN_BASE[l_idx]) as u32, LEN_EXTRA[l_idx]);
            }
            let d_idx = DIST_BASE.partition_point(|&b| b <= best_dist) - 1;
            bw.push_huff_msb(d_idx as u16, 5);
            if DIST_EXTRA[d_idx] > 0 {
                bw.push_lsb((best_dist - DIST_BASE[d_idx]) as u32, DIST_EXTRA[d_idx]);
            }
            for step in 1..best_len {
                if pos + step + 3 <= data.len() {
                    let h = hash3(pos + step);
                    prev[(pos + step) & 0x7FFF] = head[h];
                    head[h] = pos + step;
                }
            }
            pos += best_len;
        } else {
            emit_fixed_litlen(&mut bw, usize::from(data[pos]));
            pos += 1;
        }
    }
    emit_fixed_litlen(&mut bw, 256); // end-of-block
    let mut out = bw.finish();
    out.extend_from_slice(&zlib_adler32(data).to_be_bytes());
    out
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(payload);
    out.extend_from_slice(&png_crc32(chunk_type, payload).to_be_bytes());
}

fn sub_filter_scanlines(raw_rows: &[u8], row_bytes: usize, bpp: usize, height: usize) -> Vec<u8> {
    let mut filtered = Vec::with_capacity(height * (1 + row_bytes));
    for r in 0..height {
        filtered.push(1); // Sub filter
        let row = &raw_rows[r * row_bytes..(r + 1) * row_bytes];
        for i in 0..row_bytes {
            let left = if i >= bpp { row[i - bpp] } else { 0 };
            filtered.push(row[i].wrapping_sub(left));
        }
    }
    filtered
}

fn encode_sdr_srgb_png_bytes(width: usize, height: usize, rgb: &[f32]) -> R<Vec<u8>> {
    let row_bytes = width * 3;
    let mut raster = Vec::with_capacity(height * row_bytes);
    for &sample in rgb {
        raster.push((sample.clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let filtered = sub_filter_scanlines(&raster, row_bytes, 3, height);
    let idat = deflate_zlib_fixed_lz77(&filtered);

    let mut png = Vec::with_capacity(128 + idat.len());
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8; // 8-bit
    ihdr[9] = 2; // RGB
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    // W3C PNG 3rd Ed cICP: BT.709/sRGB primaries (1), IEC 61966-2-1 sRGB transfer (13), RGB identity (0), full-range (1).
    push_png_chunk(&mut png, b"cICP", &[1, 13, 0, 1]);
    push_png_chunk(&mut png, b"sRGB", &[0]);
    push_png_chunk(&mut png, b"gAMA", &45_455u32.to_be_bytes());
    let mut chrm = Vec::with_capacity(32);
    for v in [
        31_270u32, 32_900, 64_000, 33_000, 30_000, 60_000, 15_000, 6_000,
    ] {
        chrm.extend_from_slice(&v.to_be_bytes());
    }
    push_png_chunk(&mut png, b"cHRM", &chrm);
    push_png_chunk(&mut png, b"IDAT", &idat);
    push_png_chunk(&mut png, b"IEND", &[]);
    verify_clean_metadata(&png)?;
    Ok(png)
}

#[allow(clippy::too_many_arguments)]
fn encode_hdr16_png_bytes(
    width: usize,
    height: usize,
    rgb: &[f32],
    transfer_code: u8,
    mastering: MasteringDisplay,
    max_cll: f64,
    max_fall: f64,
) -> R<Vec<u8>> {
    let row_bytes = width * 6;
    let mut raster = Vec::with_capacity(height * row_bytes);
    for &sample in rgb {
        let code = (sample.clamp(0.0, 1.0) * 65_535.0).round() as u16;
        raster.extend_from_slice(&code.to_be_bytes());
    }
    let filtered = sub_filter_scanlines(&raster, row_bytes, 6, height);
    let idat = deflate_zlib_fixed_lz77(&filtered);

    let mut png = Vec::with_capacity(160 + idat.len());
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 16; // 16-bit per channel
    ihdr[9] = 2; // RGB
    push_png_chunk(&mut png, b"IHDR", &ihdr);
    // W3C PNG 3rd Ed cICP: BT.2020 primaries (9), PQ (16) or HLG (18), RGB identity (0), full-range (1).
    push_png_chunk(&mut png, b"cICP", &[9, transfer_code, 0, 1]);
    let mut chrm = Vec::with_capacity(32);
    for v in [
        31_270u32, 32_900, 70_800, 29_200, 17_000, 79_700, 13_100, 4_600,
    ] {
        chrm.extend_from_slice(&v.to_be_bytes());
    }
    push_png_chunk(&mut png, b"cHRM", &chrm);
    push_png_chunk(&mut png, b"mDCV", &mastering.to_payload());
    let mut clli = Vec::with_capacity(8);
    clli.extend_from_slice(&((max_cll * 10_000.0).round().clamp(0.0, u32::MAX as f64) as u32).to_be_bytes());
    clli.extend_from_slice(&((max_fall * 10_000.0).round().clamp(0.0, u32::MAX as f64) as u32).to_be_bytes());
    push_png_chunk(&mut png, b"cLLI", &clli);
    push_png_chunk(&mut png, b"IDAT", &idat);
    push_png_chunk(&mut png, b"IEND", &[]);
    verify_clean_metadata(&png)?;
    Ok(png)
}

// ---------------------------------------------------------------------------
// RGB -> YUV420p8 (SDR BT.709) and RGB -> YUV420p10 (HDR BT.2020) Converters
// ---------------------------------------------------------------------------

fn rgb_to_bt709_yuv420p8_padded(
    rgb: &[f32],
    src_w: usize,
    src_h: usize,
    enc_w: usize,
    enc_h: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let cm = ColorMatrix::for_space(ColourSpace::HighDefinition, SignalRange::Studio)?;
    let cw = enc_w / 2;
    let ch = enc_h / 2;
    let convert_band = |by_start: usize, by_end: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let band_ch = by_end - by_start;
        let mut by_y = vec![16u8; band_ch * 2 * enc_w];
        let mut by_u = vec![128u8; band_ch * cw];
        let mut by_v = vec![128u8; band_ch * cw];
        for (local_by, by) in (by_start..by_end).enumerate() {
            for bx in 0..cw {
                let mut u_sum = 0.0;
                let mut v_sum = 0.0;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = bx * 2 + dx;
                        let py = by * 2 + dy;
                        let sx = px.min(src_w - 1);
                        let sy = py.min(src_h - 1);
                        let idx = (sy * src_w + sx) * 3;
                        let sample = [
                            f64::from(rgb[idx].clamp(0.0, 1.0)),
                            f64::from(rgb[idx + 1].clamp(0.0, 1.0)),
                            f64::from(rgb[idx + 2].clamp(0.0, 1.0)),
                        ];
                        let ycbcr = cm.rgb_to_luma_chroma(sample);
                        by_y[(local_by * 2 + dy) * enc_w + px] =
                            (ycbcr[0] * 255.0).round().clamp(16.0, 235.0) as u8;
                        u_sum += ycbcr[1];
                        v_sum += ycbcr[2];
                    }
                }
                by_u[local_by * cw + bx] = ((u_sum * 0.25) * 255.0).round().clamp(16.0, 240.0) as u8;
                by_v[local_by * cw + bx] = ((v_sum * 0.25) * 255.0).round().clamp(16.0, 240.0) as u8;
            }
        }
        (by_y, by_u, by_v)
    };
    let topo = hdr_active_topology();
    let workers = topo.active_workers(ch);
    if workers > 1 && enc_w * enc_h >= 4096 {
        let rows_per_band = ch.div_ceil(workers);
        let mut bands = Vec::new();
        let mut b0 = 0usize;
        while b0 < ch {
            let b1 = (b0 + rows_per_band).min(ch);
            bands.push((b0, b1));
            b0 = b1;
        }
        let (parts, _) = crate::media_pipeline::compute::parallel_map(
            &topo,
            "hdr_media.rgb_to_yuv8_rows",
            &bands,
            |&(b0, b1)| convert_band(b0, b1),
        );
        let mut y = Vec::with_capacity(enc_w * enc_h);
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for (py, pu, pv) in parts {
            y.extend_from_slice(&py);
            u.extend_from_slice(&pu);
            v.extend_from_slice(&pv);
        }
        Ok((y, u, v))
    } else {
        Ok(convert_band(0, ch))
    }
}

fn rgb_to_bt2020_yuv420p10_even(
    rgb: &[f32],
    src_w: usize,
    src_h: usize,
    even_w: usize,
    even_h: usize,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    let cm = ColorMatrix::for_space(ColourSpace::WideGamut, SignalRange::Studio)?;
    let cw = even_w / 2;
    let ch = even_h / 2;
    // Exact ITU-R BT.2100 10-bit studio scale (`255 << 2 = 1020`, mapping 16/255..235/255 -> 64..940, 128/255 -> 512).
    const SCALE_10: f64 = 1020.0;
    let convert_band = |by_start: usize, by_end: usize| -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let band_ch = by_end - by_start;
        let mut by_y = vec![64u16; band_ch * 2 * even_w];
        let mut by_u = vec![512u16; band_ch * cw];
        let mut by_v = vec![512u16; band_ch * cw];
        for (local_by, by) in (by_start..by_end).enumerate() {
            for bx in 0..cw {
                let mut u_sum = 0.0;
                let mut v_sum = 0.0;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = bx * 2 + dx;
                        let py = by * 2 + dy;
                        let sx = px.min(src_w - 1);
                        let sy = py.min(src_h - 1);
                        let idx = (sy * src_w + sx) * 3;
                        let sample = [
                            f64::from(rgb[idx].clamp(0.0, 1.0)),
                            f64::from(rgb[idx + 1].clamp(0.0, 1.0)),
                            f64::from(rgb[idx + 2].clamp(0.0, 1.0)),
                        ];
                        let ycbcr = cm.rgb_to_luma_chroma(sample);
                        by_y[(local_by * 2 + dy) * even_w + px] =
                            (ycbcr[0] * SCALE_10).round().clamp(64.0, 940.0) as u16;
                        u_sum += ycbcr[1];
                        v_sum += ycbcr[2];
                    }
                }
                by_u[local_by * cw + bx] =
                    ((u_sum * 0.25) * SCALE_10).round().clamp(64.0, 960.0) as u16;
                by_v[local_by * cw + bx] =
                    ((v_sum * 0.25) * SCALE_10).round().clamp(64.0, 960.0) as u16;
            }
        }
        (by_y, by_u, by_v)
    };
    let topo = hdr_active_topology();
    let workers = topo.active_workers(ch);
    if workers > 1 && even_w * even_h >= 4096 {
        let rows_per_band = ch.div_ceil(workers);
        let mut bands = Vec::new();
        let mut b0 = 0usize;
        while b0 < ch {
            let b1 = (b0 + rows_per_band).min(ch);
            bands.push((b0, b1));
            b0 = b1;
        }
        let (parts, _) = crate::media_pipeline::compute::parallel_map(
            &topo,
            "hdr_media.rgb_to_yuv10_rows",
            &bands,
            |&(b0, b1)| convert_band(b0, b1),
        );
        let mut y = Vec::with_capacity(even_w * even_h);
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for (py, pu, pv) in parts {
            y.extend_from_slice(&py);
            u.extend_from_slice(&pu);
            v.extend_from_slice(&pv);
        }
        Ok((y, u, v))
    } else {
        Ok(convert_band(0, ch))
    }
}

// ---------------------------------------------------------------------------
// Matroska (.mkv) EBML Writer (8-bit H.264 SDR & 10-bit HEVC HDR + Colour)
// ---------------------------------------------------------------------------

fn ebml_vint_size(len: usize) -> Vec<u8> {
    let val = len as u64;
    for width in 1..=8usize {
        let limit = (1u64 << (7 * width)) - 1;
        if val < limit {
            let marker = 1u64 << (7 * width);
            let encoded = marker | val;
            let bytes = encoded.to_be_bytes();
            return bytes[8 - width..].to_vec();
        }
    }
    vec![0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
}

fn ebml_push_id(out: &mut Vec<u8>, id: u32) {
    if id > 0xFF_FFFF {
        out.extend_from_slice(&id.to_be_bytes());
    } else if id > 0xFFFF {
        out.extend_from_slice(&id.to_be_bytes()[1..]);
    } else if id > 0xFF {
        out.extend_from_slice(&id.to_be_bytes()[2..]);
    } else {
        out.push(id as u8);
    }
}

fn ebml_elem(id: u32, payload: &[u8]) -> Vec<u8> {
    let sz = ebml_vint_size(payload.len());
    let mut out = Vec::with_capacity(4 + sz.len() + payload.len());
    ebml_push_id(&mut out, id);
    out.extend_from_slice(&sz);
    out.extend_from_slice(payload);
    out
}

fn ebml_push_uint(out: &mut Vec<u8>, id: u32, value: u64) {
    let be = value.to_be_bytes();
    let first_nz = be.iter().position(|&b| b != 0).unwrap_or(7);
    out.extend_from_slice(&ebml_elem(id, &be[first_nz..]));
}

fn ebml_push_float(out: &mut Vec<u8>, id: u32, value: f64) {
    out.extend_from_slice(&ebml_elem(id, &value.to_be_bytes()));
}

fn ebml_push_bytes(out: &mut Vec<u8>, id: u32, bytes: &[u8]) {
    out.extend_from_slice(&ebml_elem(id, bytes));
}

struct MkvMuxParams<'a> {
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    codec_id: &'a [u8],
    codec_private: &'a [u8],
    bit_depth: u8,
    primaries: u8,
    transfer: u8,
    matrix: u8,
    hdr_meta: Option<HdrMetadata>,
    video_packets: &'a [(Vec<u8>, bool, i64)],
    audio_tracks: &'a [PassthroughAudioTrack],
}

fn build_mkv_bytes(params: &MkvMuxParams<'_>) -> R<Vec<u8>> {
    let mut ebml_hdr = Vec::new();
    ebml_push_uint(&mut ebml_hdr, 0x4286, 1);
    ebml_push_uint(&mut ebml_hdr, 0x42F7, 1);
    ebml_push_uint(&mut ebml_hdr, 0x42F2, 4);
    ebml_push_uint(&mut ebml_hdr, 0x42F3, 8);
    ebml_push_bytes(&mut ebml_hdr, 0x4282, b"matroska");
    ebml_push_uint(&mut ebml_hdr, 0x4287, 4);
    ebml_push_uint(&mut ebml_hdr, 0x4285, 2);

    let frame_dur_ms =
        1000.0 * f64::from(params.fps_den.max(1)) / f64::from(params.fps_num.max(1));
    let total_dur_ms = (params.video_packets.len() as f64 * frame_dur_ms).max(frame_dur_ms);

    let mut info = Vec::new();
    ebml_push_uint(&mut info, 0x2AD7B1, 1_000_000);
    ebml_push_float(&mut info, 0x4489, total_dur_ms);

    let mut tracks = Vec::new();
    let mut v_track = Vec::new();
    ebml_push_uint(&mut v_track, 0xD7, 1);
    ebml_push_uint(&mut v_track, 0x73C5, 1);
    ebml_push_uint(&mut v_track, 0x83, 1);
    let default_dur_ns =
        (1_000_000_000u64 * u64::from(params.fps_den.max(1))) / u64::from(params.fps_num.max(1));
    ebml_push_uint(&mut v_track, 0x23E383, default_dur_ns);
    ebml_push_bytes(&mut v_track, 0x86, params.codec_id);
    ebml_push_bytes(&mut v_track, 0x63A2, params.codec_private);

    let mut v_settings = Vec::new();
    ebml_push_uint(&mut v_settings, 0xB0, params.width as u64);
    ebml_push_uint(&mut v_settings, 0xBA, params.height as u64);

    let mut colour = Vec::new();
    ebml_push_uint(&mut colour, 0x55B1, u64::from(params.matrix));
    ebml_push_uint(&mut colour, 0x55B2, u64::from(params.bit_depth));
    ebml_push_uint(&mut colour, 0x55B9, 1); // studio/broadcast range
    ebml_push_uint(&mut colour, 0x55BA, u64::from(params.transfer));
    ebml_push_uint(&mut colour, 0x55BB, u64::from(params.primaries));
    if let Some(meta) = params.hdr_meta {
        ebml_push_uint(&mut colour, 0x55BC, meta.light.max_content.round().max(1.0) as u64);
        ebml_push_uint(
            &mut colour,
            0x55BD,
            meta.light.max_frame_average.round().max(1.0) as u64,
        );
        let mut md = Vec::new();
        ebml_push_float(&mut md, 0x55D1, meta.mastering.red.x);
        ebml_push_float(&mut md, 0x55D2, meta.mastering.red.y);
        ebml_push_float(&mut md, 0x55D3, meta.mastering.green.x);
        ebml_push_float(&mut md, 0x55D4, meta.mastering.green.y);
        ebml_push_float(&mut md, 0x55D5, meta.mastering.blue.x);
        ebml_push_float(&mut md, 0x55D6, meta.mastering.blue.y);
        ebml_push_float(&mut md, 0x55D7, meta.mastering.white.x);
        ebml_push_float(&mut md, 0x55D8, meta.mastering.white.y);
        ebml_push_float(&mut md, 0x55D9, meta.mastering.max_luminance);
        ebml_push_float(&mut md, 0x55DA, meta.mastering.min_luminance);
        colour.extend_from_slice(&ebml_elem(0x55D0, &md));
    }
    v_settings.extend_from_slice(&ebml_elem(0x55B0, &colour));
    v_track.extend_from_slice(&ebml_elem(0xE0, &v_settings));
    tracks.extend_from_slice(&ebml_elem(0xAE, &v_track));

    for (a_idx, at) in params.audio_tracks.iter().enumerate() {
        let tn = (a_idx + 2) as u64;
        let mut a_track = Vec::new();
        ebml_push_uint(&mut a_track, 0xD7, tn);
        ebml_push_uint(&mut a_track, 0x73C5, tn);
        ebml_push_uint(&mut a_track, 0x83, 2);
        match &at.spec.codec {
            AudioCodec::Aac {
                audio_specific_config,
            } => {
                ebml_push_bytes(&mut a_track, 0x86, b"A_AAC");
                ebml_push_bytes(&mut a_track, 0x63A2, audio_specific_config);
            }
            AudioCodec::Ac3 => {
                ebml_push_bytes(&mut a_track, 0x86, b"A_AC3");
            }
            AudioCodec::Alac { magic_cookie } => {
                ebml_push_bytes(&mut a_track, 0x86, b"A_ALAC");
                ebml_push_bytes(&mut a_track, 0x63A2, magic_cookie);
            }
        }
        let mut a_settings = Vec::new();
        ebml_push_float(&mut a_settings, 0xB5, f64::from(at.spec.sample_rate.max(1)));
        ebml_push_uint(&mut a_settings, 0x9F, u64::from(at.spec.channels.max(1)));
        a_track.extend_from_slice(&ebml_elem(0xE1, &a_settings));
        tracks.extend_from_slice(&ebml_elem(0xAE, &a_track));
    }

    // Interleave video and audio blocks sorted by millisecond timestamp across <=5s Clusters.
    let mut events: Vec<(i64, u8, bool, &[u8])> = Vec::new();
    for (pkt, kf, pts_ms) in params.video_packets {
        events.push((*pts_ms, 1, *kf, pkt.as_slice()));
    }
    for (a_idx, at) in params.audio_tracks.iter().enumerate() {
        let tn = (a_idx + 2) as u8;
        let sr = u64::from(at.spec.sample_rate.max(1));
        let mut sample_cursor = 0u64;
        for (pkt, dur) in &at.packets {
            let pts_ms = ((sample_cursor * 1000) / sr) as i64;
            events.push((pts_ms, tn, true, pkt.as_slice()));
            sample_cursor += u64::from(*dur);
        }
    }
    events.sort_by_key(|(ts, tn, _, _)| (*ts, *tn));

    let mut segment = Vec::new();
    segment.extend_from_slice(&ebml_elem(0x1549_A966, &info));
    segment.extend_from_slice(&ebml_elem(0x1654_AE6B, &tracks));

    let mut cluster_body = Vec::new();
    let mut cluster_base: Option<i64> = None;
    for (pts_ms, tn, kf, payload) in events {
        let need_new = match cluster_base {
            None => true,
            Some(base) => (pts_ms - base) > 5_000 || (pts_ms - base) < -1_000,
        };
        if need_new {
            if !cluster_body.is_empty() {
                segment.extend_from_slice(&ebml_elem(0x1F43_B675, &cluster_body));
                cluster_body.clear();
            }
            let base = pts_ms.max(0);
            cluster_base = Some(base);
            ebml_push_uint(&mut cluster_body, 0xE7, base as u64);
        }
        let rel = (pts_ms - cluster_base.unwrap_or(0)).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        let mut sb = Vec::with_capacity(4 + payload.len());
        sb.push(0x80 | tn);
        sb.extend_from_slice(&rel.to_be_bytes());
        sb.push(if kf { 0x80 } else { 0x00 });
        sb.extend_from_slice(payload);
        cluster_body.extend_from_slice(&ebml_elem(0xA3, &sb));
    }
    if !cluster_body.is_empty() {
        segment.extend_from_slice(&ebml_elem(0x1F43_B675, &cluster_body));
    }

    let mut file_bytes = ebml_elem(0x1A45_DFA3, &ebml_hdr);
    file_bytes.extend_from_slice(&ebml_elem(0x1853_8067, &segment));
    verify_clean_metadata(&file_bytes)?;
    Ok(file_bytes)
}

// ---------------------------------------------------------------------------
// Public Output Writers (All Frames, Truthful Metadata, Atomic Commit)
// ---------------------------------------------------------------------------

pub fn write_sdr_tone_mapped_output(
    format: HdrOutputFormat,
    staged: StagedOutput,
    src: &DecodedHdrSource,
    sdr_frames: &[Vec<f32>],
) -> R<(usize, usize)> {
    if sdr_frames.is_empty() {
        return Err("No tone-mapped frames to write".into());
    }
    if format.is_single_image() && sdr_frames.len() > 1 {
        return Err(format!(
            "Refusing to write {}-frame video source into single-image .{} output (would drop frames after frame 0); use .mp4, .mov, or .mkv",
            sdr_frames.len(),
            format.label()
        ));
    }

    match format {
        HdrOutputFormat::Png => {
            let bytes = encode_sdr_srgb_png_bytes(src.width, src.height, &sdr_frames[0])?;
            staged.write_bytes_and_commit(&bytes)?;
            Ok((src.width, src.height))
        }
        HdrOutputFormat::Ppm => {
            let bytes = encode_ppm8_bytes(src.width, src.height, &sdr_frames[0])?;
            staged.write_bytes_and_commit(&bytes)?;
            Ok((src.width, src.height))
        }
        HdrOutputFormat::Mp4 | HdrOutputFormat::M4v | HdrOutputFormat::Mov | HdrOutputFormat::Mkv => {
            let out_w = (src.width + 1) & !1;
            let out_h = (src.height + 1) & !1;
            let enc_w = out_w.max(16);
            let enc_h = out_h.max(16);
            let fps_int = ((u64::from(src.fps_num) + u64::from(src.fps_den) / 2)
                / u64::from(src.fps_den.max(1)))
            .clamp(1, 240) as u32;

            let mut cfg = H264EncoderConfig::new(enc_w, enc_h, fps_int, 25_000);
            cfg.rate_control = RateControlMode::Cqp { qp: 2 };
            cfg.qp_min = 2;
            cfg.qp_max = 6;
            cfg.use_cabac = true;
            cfg.b_frames = 0;
            let mut enc = RealH264Encoder::with_config(cfg);
            // Truthful SDR sRGB / BT.709 VUI: primaries=1 (BT.709/sRGB), transfer=13 (IEC 61966-2-1 sRGB), matrix=1 (BT.709), studio range.
            enc.set_vui_colour_and_crop(out_w, out_h, 1, 13, 1, false);
            let avcc = enc.avcc_record();
            let topo = hdr_active_topology();

            let mut packets: Vec<(Vec<u8>, bool, i64)> = Vec::with_capacity(sdr_frames.len());
            let batch_size = topo.active_workers(sdr_frames.len()).max(1);
            let mut frame_idx = 0usize;
            for batch in sdr_frames.chunks(batch_size) {
                let (yuv_batch, _) = crate::media_pipeline::compute::parallel_map(
                    &topo,
                    "hdr_tone_map.yuv_convert",
                    batch,
                    |rgb| rgb_to_bt709_yuv420p8_padded(rgb, src.width, src.height, enc_w, enc_h),
                );
                for yuv in yuv_batch {
                    let (y, u, v) = yuv?;
                    let pts_us = (u128::from(frame_idx as u64)
                        * 1_000_000
                        * u128::from(src.fps_den.max(1))
                        / u128::from(src.fps_num.max(1))) as u64;
                    for (cf, _) in enc.encode_picture(&topo, &y, &u, &v, pts_us, frame_idx == 0) {
                        packets.push((cf.avcc_sample, cf.keyframe, (cf.pts_us / 1000) as i64));
                    }
                    frame_idx += 1;
                }
            }
            for (cf, _) in enc.flush_pictures(&topo) {
                packets.push((cf.avcc_sample, cf.keyframe, (cf.pts_us / 1000) as i64));
            }

            if format == HdrOutputFormat::Mkv {
                let mkv = build_mkv_bytes(&MkvMuxParams {
                    width: out_w,
                    height: out_h,
                    fps_num: src.fps_num.max(1),
                    fps_den: src.fps_den.max(1),
                    codec_id: b"V_MPEG4/ISO/AVC",
                    codec_private: &avcc,
                    bit_depth: 8,
                    primaries: 1,
                    transfer: 13,
                    matrix: 1,
                    hdr_meta: None,
                    video_packets: &packets,
                    audio_tracks: &src.audio_tracks,
                })?;
                staged.write_bytes_and_commit(&mkv)?;
            } else {
                let mut writer = Mp4Writer::create(
                    staged.temp_path(),
                    out_w as u32,
                    out_h as u32,
                    fps_int,
                    &MediaTags::default(),
                    &[],
                )?;
                writer.set_quicktime_mov(format == HdrOutputFormat::Mov);
                writer.set_picture_rate(src.fps_num.max(1), src.fps_den.max(1))?;
                writer.set_video_config(avcc);
                writer.set_nclx_colour(1, 13, 1, false);
                let mut audio_ids = Vec::with_capacity(src.audio_tracks.len());
                for at in &src.audio_tracks {
                    audio_ids.push(writer.add_audio(at.spec.clone()));
                }
                for (sample, kf, _) in &packets {
                    writer.write_video_sample_at(sample, *kf, 0)?;
                }
                for (slot, at) in audio_ids.into_iter().zip(&src.audio_tracks) {
                    for (pkt, dur) in &at.packets {
                        writer.write_audio_sample_with_duration(slot, pkt, *dur)?;
                    }
                }
                writer.finish()?;
                staged.commit()?;
            }
            Ok((out_w, out_h))
        }
        HdrOutputFormat::RawGainMap => {
            Err("hdr_tone_map does not write raw gainmap outputs".into())
        }
    }
}

fn build_iso_bmff_mdcv_clli(
    mastering: MasteringDisplay,
    max_cll: f64,
    max_fall: f64,
) -> (Vec<u8>, Vec<u8>) {
    // ISO/IEC 14496-12 §12.1.5.2 MasteringDisplayColourVolumeBox (GBR primary order in 0.00002 units + luminances in 0.0001 cd/m^2).
    let mdcv = mastering.to_itu_h265_payload().to_vec();
    // ISO/IEC 14496-12 §12.1.5.3 ContentLightLevelBox (4 bytes: u16 max_cll, u16 max_fall in cd/m^2).
    let clli = ContentLightLevel {
        max_content: max_cll.max(1.0),
        max_frame_average: max_fall.max(1.0),
    }
    .to_itu_h265_payload()
    .to_vec();
    (mdcv, clli)
}

#[allow(clippy::too_many_arguments)]
pub fn write_hdr_gainmap_output(
    format: HdrOutputFormat,
    staged: StagedOutput,
    src: &DecodedHdrSource,
    hdr_frames: &[Vec<f32>],
    raw_map_bytes: &[u8],
    transfer_code: u8,
    hdr_peak: f64,
    max_cll: f64,
    max_fall: f64,
    extra_prefix_sei_nals: &[Vec<u8>],
) -> R<(usize, usize, u8)> {
    if format.is_single_image() && hdr_frames.len() > 1 {
        return Err(format!(
            "Refusing to write {}-frame video source into single-image .{} output (would drop frames after frame 0); use .mp4, .mov, .mkv, or .map",
            hdr_frames.len(),
            format.label()
        ));
    }

    // Preserve incoming mastering primaries & black floor when present while
    // updating peak luminance to the authored HDR target display peak.
    let mastering = match src.incoming_hdr_meta.mastering {
        Some(mut incoming) => {
            incoming.max_luminance = hdr_peak;
            incoming
        }
        None => MasteringDisplay::for_space(ColourSpace::WideGamut, hdr_peak, 0.005),
    };

    match format {
        HdrOutputFormat::RawGainMap => {
            staged.write_bytes_and_commit(raw_map_bytes)?;
            Ok((src.width, src.height, 16))
        }
        HdrOutputFormat::Png => {
            let bytes = encode_hdr16_png_bytes(
                src.width,
                src.height,
                &hdr_frames[0],
                transfer_code,
                mastering,
                max_cll,
                max_fall,
            )?;
            staged.write_bytes_and_commit(&bytes)?;
            Ok((src.width, src.height, 16))
        }
        HdrOutputFormat::Ppm => {
            let bytes = encode_ppm16_bytes(src.width, src.height, &hdr_frames[0])?;
            staged.write_bytes_and_commit(&bytes)?;
            Ok((src.width, src.height, 16))
        }
        HdrOutputFormat::Mp4 | HdrOutputFormat::M4v | HdrOutputFormat::Mov | HdrOutputFormat::Mkv => {
            let out_w = (src.width + 1) & !1;
            let out_h = (src.height + 1) & !1;
            let hdr_meta = HdrMetadata {
                mastering,
                light: ContentLightLevel {
                    max_content: max_cll.max(1.0),
                    max_frame_average: max_fall.max(1.0),
                },
            };
            let mut enc = HevcMain10Encoder::new(
                out_w,
                out_h,
                (src.fps_num.max(1), src.fps_den.max(1)),
                9,
                transfer_code,
                9,
                hdr_meta,
            );
            let preserved_st2094 = src.incoming_hdr_meta.st2094_40_prefix_sei_nals();
            if !preserved_st2094.is_empty() {
                enc.set_extra_prefix_sei_nals(preserved_st2094);
            } else if !extra_prefix_sei_nals.is_empty() {
                enc.set_extra_prefix_sei_nals(extra_prefix_sei_nals.to_vec());
            }
            if !src.incoming_hdr_meta.dovi_rpu_nals.is_empty() {
                enc.set_dovi_rpu_nals(src.incoming_hdr_meta.dovi_rpu_nals.clone());
            }
            let topo = hdr_active_topology();
            let fps_num = u128::from(src.fps_num.max(1));
            let fps_den = u128::from(src.fps_den.max(1));
            let indexed_frames: Vec<(usize, &[f32])> = hdr_frames
                .iter()
                .enumerate()
                .map(|(idx, rgb)| (idx, rgb.as_slice()))
                .collect();
            let (encoded_packets, _) = crate::media_pipeline::compute::parallel_map(
                &topo,
                "hdr_gainmap.hevc_encode",
                &indexed_frames,
                |&(idx, rgb)| -> R<(Vec<u8>, bool, i64)> {
                    let (y, u, v) =
                        rgb_to_bt2020_yuv420p10_even(rgb, src.width, src.height, out_w, out_h)?;
                    let sample = enc.encode_idr_hvcc(&y, &u, &v, idx, idx == 0);
                    let pts_ms = ((u128::from(idx as u64) * 1000 * fps_den) / fps_num) as i64;
                    Ok((sample, true, pts_ms))
                },
            );
            let packets: Vec<(Vec<u8>, bool, i64)> =
                encoded_packets.into_iter().collect::<R<Vec<_>>>()?;

            if format == HdrOutputFormat::Mkv {
                let mkv = build_mkv_bytes(&MkvMuxParams {
                    width: out_w,
                    height: out_h,
                    fps_num: src.fps_num.max(1),
                    fps_den: src.fps_den.max(1),
                    codec_id: b"V_MPEGH/ISO/HEVC",
                    codec_private: &enc.hvcc,
                    bit_depth: 10,
                    primaries: 9,
                    transfer: transfer_code,
                    matrix: 9,
                    hdr_meta: Some(hdr_meta),
                    video_packets: &packets,
                    audio_tracks: &src.audio_tracks,
                })?;
                staged.write_bytes_and_commit(&mkv)?;
            } else {
                let fps_int = ((u64::from(src.fps_num) + u64::from(src.fps_den) / 2)
                    / u64::from(src.fps_den.max(1)))
                .clamp(1, 240) as u32;
                let (mdcv, clli) = build_iso_bmff_mdcv_clli(mastering, max_cll, max_fall);
                let mut writer = Mp4Writer::create(
                    staged.temp_path(),
                    out_w as u32,
                    out_h as u32,
                    fps_int,
                    &MediaTags::default(),
                    &[],
                )?;
                writer.set_quicktime_mov(format == HdrOutputFormat::Mov);
                writer.set_picture_rate(src.fps_num.max(1), src.fps_den.max(1))?;
                writer.set_hevc_config(enc.hvcc);
                writer.set_nclx_colour(9, u16::from(transfer_code), 9, false);
                writer.set_hdr_boxes(mdcv, clli);
                if let Some((box_type, ref payload)) = src.incoming_hdr_meta.dovi_config {
                    writer.set_dovi_config(box_type, payload.clone());
                }
                let mut audio_ids = Vec::with_capacity(src.audio_tracks.len());
                for at in &src.audio_tracks {
                    audio_ids.push(writer.add_audio(at.spec.clone()));
                }
                for (sample, kf, _) in &packets {
                    writer.write_hevc_sample(sample, *kf)?;
                }
                for (slot, at) in audio_ids.into_iter().zip(&src.audio_tracks) {
                    for (pkt, dur) in &at.packets {
                        writer.write_audio_sample_with_duration(slot, pkt, *dur)?;
                    }
                }
                writer.finish()?;
                staged.commit()?;
            }
            Ok((out_w, out_h, 10))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_scratch_dir(tag: &str) -> PathBuf {
        let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "disc-library-hdr-media-test-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test scratch dir");
        dir
    }

    fn synthetic_source(width: usize, height: usize, frames: usize, transfer: u8, bit_depth: u8) -> DecodedHdrSource {
        let mut frame_bufs = Vec::with_capacity(frames);
        for f in 0..frames {
            let mut rgb = Vec::with_capacity(width * height * 3);
            for y in 0..height {
                for x in 0..width {
                    let bright = (y >= height / 4 && y < (3 * height) / 4)
                        && (x >= width / 4 && x < (3 * width) / 4);
                    let boost = if f % 2 == 1 { 0.85f32 } else { 0.65f32 };
                    if bright {
                        rgb.extend_from_slice(&[boost, boost * 0.9, boost * 0.75]);
                    } else {
                        rgb.extend_from_slice(&[0.2, 0.3, 0.45]);
                    }
                }
            }
            frame_bufs.push(rgb);
        }
        DecodedHdrSource {
            width,
            height,
            fps_num: 24,
            fps_den: 1,
            bit_depth,
            primaries: if transfer == 16 { 9 } else { 1 },
            transfer,
            matrix: if transfer == 16 { 9 } else { 1 },
            full_range: false,
            incoming_hdr_meta: IncomingHdrMetadata::default(),
            frames: frame_bufs,
            audio_tracks: Vec::new(),
            _budget_lease: HdrBudgetLease::acquire(65_536).expect("budget lease"),
        }
    }

    #[test]
    fn hdr_media_mkv_round_trip_sdr_and_hdr_gainmap_clean_metadata() {
        let dir = test_scratch_dir("mkv-roundtrip");
        let dummy_src = dir.join("source.ppm");
        fs::write(&dummy_src, b"P6\n2 2\n255\n000000000000").unwrap();

        // 1. SDR tone-mapped 2-frame MKV write -> verify_clean_metadata -> decode_hdr_source
        let sdr_src = synthetic_source(32, 32, 2, 13, 8);
        let sdr_mkv = dir.join("tone_mapped.mkv");
        let (fmt, staged) = validate_and_stage_output(
            dummy_src.to_str().unwrap(),
            &dummy_src,
            sdr_mkv.to_str().unwrap(),
            HdrOutputRole::ToneMap,
        )
        .unwrap();
        assert_eq!(fmt, HdrOutputFormat::Mkv);
        let (ow, oh) =
            write_sdr_tone_mapped_output(fmt, staged, &sdr_src, &sdr_src.frames).unwrap();
        assert_eq!((ow, oh), (32, 32));
        let sdr_bytes = fs::read(&sdr_mkv).unwrap();
        verify_clean_metadata(&sdr_bytes).expect("SDR tone-mapped MKV must pass clean metadata");
        let sdr_back = decode_hdr_source(&sdr_mkv).expect("decode_hdr_source on SDR MKV");
        assert_eq!(sdr_back.width, 32);
        assert_eq!(sdr_back.height, 32);
        assert_eq!(sdr_back.frames.len(), 2);
        assert_eq!(sdr_back.bit_depth, 8);
        assert_eq!(sdr_back.primaries, 1);
        assert_eq!(sdr_back.transfer, 13);
        assert_eq!(sdr_back.matrix, 1);

        // 2. HDR10 10-bit compressed HEVC gainmap 2-frame MKV write -> verify_clean_metadata -> decode_hdr_source
        let hdr_src = synthetic_source(32, 32, 2, 16, 10);
        let hdr_mkv = dir.join("gainmap_hdr10.mkv");
        let (fmt, staged) = validate_and_stage_output(
            dummy_src.to_str().unwrap(),
            &dummy_src,
            hdr_mkv.to_str().unwrap(),
            HdrOutputRole::GainMap,
        )
        .unwrap();
        assert_eq!(fmt, HdrOutputFormat::Mkv);
        let (hw, hh, bd) = write_hdr_gainmap_output(
            fmt,
            staged,
            &hdr_src,
            &hdr_src.frames,
            &[0u8; 4],
            16,
            1000.0,
            850.0,
            320.0,
            &[],
        )
        .unwrap();
        assert_eq!((hw, hh, bd), (32, 32, 10));
        let hdr_bytes = fs::read(&hdr_mkv).unwrap();
        verify_clean_metadata(&hdr_bytes).expect("HDR10 gainmap MKV must pass clean metadata");
        let hdr_back = decode_hdr_source(&hdr_mkv).expect("decode_hdr_source on HDR10 MKV");
        assert_eq!(hdr_back.width, 32);
        assert_eq!(hdr_back.height, 32);
        assert_eq!(hdr_back.frames.len(), 2);
        assert_eq!(hdr_back.bit_depth, 10);
        assert_eq!(hdr_back.primaries, 9);
        assert_eq!(hdr_back.transfer, 16);
        assert_eq!(hdr_back.matrix, 9);
        let md = hdr_back
            .incoming_hdr_meta
            .mastering
            .expect("MKV mastering display must round-trip");
        assert!((md.max_luminance - 1000.0).abs() < 1e-3);
        let cll = hdr_back
            .incoming_hdr_meta
            .content_light
            .expect("MKV MaxCLL/MaxFALL must round-trip");
        assert_eq!(cll.max_content, 850.0);
        assert_eq!(cll.max_frame_average, 320.0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hdr_media_hevc_encoder_emits_compressed_bitstream_and_strict_itu_h265_prefix_sei_nal() {
        let meta = HdrMetadata {
            mastering: MasteringDisplay::for_space(ColourSpace::WideGamut, 1000.0, 0.005),
            light: ContentLightLevel {
                max_content: 777.0,
                max_frame_average: 234.0,
            },
        };
        let enc = HevcMain10Encoder::new(64, 64, (24, 1), 9, 16, 9, meta);
        let y = vec![512u16; 64 * 64];
        let u = vec![512u16; 32 * 32];
        let v = vec![512u16; 32 * 32];
        let sample = enc.encode_idr_hvcc(&y, &u, &v, 0, true);
        let raw_pcm_bytes = (64 / 16) * (64 / 16) * 480;
        assert!(
            sample.len() < raw_pcm_bytes / 4,
            "compressed HEVC Main 10 sample ({} B) must be far smaller than uncompressed PCM ({raw_pcm_bytes} B)",
            sample.len()
        );

        let nal_len = u32::from_be_bytes([sample[0], sample[1], sample[2], sample[3]]) as usize;
        let sei_nal = &sample[4..4 + nal_len];
        let parsed = HdrMetadata::parse_itu_h265_prefix_sei_nal(sei_nal)
            .expect("HevcMain10Encoder must emit spec-compliant ITU-T H.265 PREFIX_SEI_NUT");
        assert!((parsed.mastering.green.x - 0.170).abs() < 1e-4);
        assert!((parsed.mastering.green.y - 0.797).abs() < 1e-4);
        assert!((parsed.mastering.blue.x - 0.131).abs() < 1e-4);
        assert!((parsed.mastering.blue.y - 0.046).abs() < 1e-4);
        assert!((parsed.mastering.red.x - 0.708).abs() < 1e-4);
        assert!((parsed.mastering.red.y - 0.292).abs() < 1e-4);
        assert!((parsed.mastering.max_luminance - 1000.0).abs() < 1e-3);
        assert!((parsed.mastering.min_luminance - 0.005).abs() < 1e-4);
        assert_eq!(parsed.light.max_content, 777.0);
        assert_eq!(parsed.light.max_frame_average, 234.0);

        let (mdcv_box, clli_box) = build_iso_bmff_mdcv_clli(meta.mastering, 777.0, 234.0);
        assert_eq!(meta.mastering.to_itu_h265_payload().as_slice(), mdcv_box.as_slice());
        assert_eq!(meta.light.to_itu_h265_payload().as_slice(), clli_box.as_slice());
    }

    #[test]
    fn hdr_media_untagged_16bit_png_defaults_to_sdr_srgb_and_preserves_mdcv_clli() {
        // Build an untagged 16-bit RGB PNG (IHDR + IDAT + IEND only).
        let width = 4usize;
        let height = 4usize;
        let raster = vec![0x80u8; width * height * 6];
        let filtered = sub_filter_scanlines(&raster, width * 6, 6, height);
        let idat = deflate_zlib_fixed_lz77(&filtered);
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
        ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
        ihdr[8] = 16;
        ihdr[9] = 2;
        push_png_chunk(&mut png, b"IHDR", &ihdr);
        push_png_chunk(&mut png, b"IDAT", &idat);
        push_png_chunk(&mut png, b"IEND", &[]);
        let decoded = decode_png_source(&png).expect("untagged 16-bit PNG must decode");
        assert_eq!(decoded.primaries, 1, "untagged 16-bit PNG must default to sRGB/BT.709 primaries");
        assert_eq!(decoded.transfer, 13, "untagged 16-bit PNG must default to sRGB transfer");
        assert!(!decoded.incoming_hdr_meta.is_present());

        // Tagged HDR16 PNG preserves mDCV & cLLI.
        let rgb = vec![0.5f32; width * height * 3];
        let custom_md = MasteringDisplay::for_space(ColourSpace::WideGamut, 4000.0, 0.001);
        let hdr_png = encode_hdr16_png_bytes(width, height, &rgb, 16, custom_md, 1500.0, 420.0)
            .expect("encode HDR16 PNG");
        let hdr_dec = decode_png_source(&hdr_png).expect("decode HDR16 PNG");
        assert_eq!(hdr_dec.primaries, 9);
        assert_eq!(hdr_dec.transfer, 16);
        let md = hdr_dec.incoming_hdr_meta.mastering.expect("PNG mDCV parsed");
        assert!((md.max_luminance - 4000.0).abs() < 1e-3);
        let cl = hdr_dec.incoming_hdr_meta.content_light.expect("PNG cLLI parsed");
        assert!((cl.max_content - 1500.0).abs() < 1e-3);
        assert!((cl.max_frame_average - 420.0).abs() < 1e-3);
    }

    #[test]
    fn hdr_media_mkv_unknown_size_cluster_stops_at_cues_and_tags() {
        let dir = test_scratch_dir("mkv-unknown-cluster");
        let dummy_src = dir.join("src.ppm");
        fs::write(&dummy_src, b"P6\n2 2\n255\n000000000000").unwrap();
        let hdr_src = synthetic_source(16, 16, 1, 16, 10);
        let mkv_path = dir.join("base.mkv");
        let (fmt, staged) = validate_and_stage_output(
            dummy_src.to_str().unwrap(),
            &dummy_src,
            mkv_path.to_str().unwrap(),
            HdrOutputRole::GainMap,
        )
        .unwrap();
        write_hdr_gainmap_output(
            fmt,
            staged,
            &hdr_src,
            &hdr_src.frames,
            &[0u8; 4],
            16,
            1000.0,
            600.0,
            200.0,
            &[],
        )
        .unwrap();
        let mut bytes = fs::read(&mkv_path).unwrap();
        // Rewrite Segment size and Cluster size to EBML unknown-size sentinel (0xFF)
        // and append trailing Cues (0x1C53BB6B) + Tags (0x1254C367) elements.
        let seg_pos = bytes.windows(4).position(|w| w == [0x18, 0x53, 0x80, 0x67]).unwrap();
        let (_, seg_sz_len) = read_ebml_size(&bytes, seg_pos + 4).unwrap();
        for b in &mut bytes[seg_pos + 4..seg_pos + 4 + seg_sz_len] {
            *b = 0xFF;
        }
        bytes[seg_pos + 4] = 0xFF >> (seg_sz_len - 1);
        let cl_pos = bytes.windows(4).position(|w| w == [0x1F, 0x43, 0xB6, 0x75]).unwrap();
        let (_, cl_sz_len) = read_ebml_size(&bytes, cl_pos + 4).unwrap();
        for b in &mut bytes[cl_pos + 4..cl_pos + 4 + cl_sz_len] {
            *b = 0xFF;
        }
        bytes[cl_pos + 4] = 0xFF >> (cl_sz_len - 1);
        bytes.extend_from_slice(&ebml_elem(0x1C53_BB6B, &[0xBB, 0x82, 0xB3, 0x81, 0x00]));
        bytes.extend_from_slice(&ebml_elem(0x1254_C367, &[0x73, 0x73, 0x80]));
        let decoded = decode_mkv_source(&bytes).expect("unknown-size cluster followed by Cues/Tags must decode");
        assert_eq!(decoded.frames.len(), 1);
        assert_eq!(decoded.bit_depth, 10);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hdr_media_concurrent_budget_leases_do_not_collide() {
        let a = HdrBudgetLease::acquire(16_384).expect("lease a");
        let b = HdrBudgetLease::acquire(16_384).expect("lease b");
        assert_ne!(a.key, b.key);
        drop(a);
        assert!(b.active);
        drop(b);
    }

    #[test]
    fn hdr_media_compute_execution_receipt_reports_discovered_accelerators_truthfully() {
        let auto_topo = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            true,
        );
        let cpu_topo = crate::media_pipeline::compute::ComputeTopology::discover(
            crate::media_pipeline::types::MemoryPolicy::Standard,
            false,
        );

        // 1. Explicitly disabled accelerators skip hardware probing.
        let disabled = compute_execution_receipt(&cpu_topo, 8, 1024);
        assert_eq!(disabled.accelerator_policy, "cpu_only");
        assert!(!disabled.accelerators_enabled);
        assert_eq!(disabled.accelerator_probe, "skipped_cpu_only");
        assert_eq!(disabled.discovered_accelerators, 0);
        assert!(disabled.discovered_accelerator_summary.is_empty());
        assert_eq!(
            disabled.fallback_reason,
            Some("accelerators_disabled_by_user_policy")
        );

        // 2. Empty probe reports zero accelerators and honest absence fallback.
        let empty_report = disc_os_ffi::compute::Report {
            adapters: Vec::new(),
            devices: Vec::new(),
            npu: Err("no NPU detected".into()),
            gpu: Err("no GPU detected".into()),
            direct_ml: Err("unavailable".into()),
        };
        let none_detected = compute_execution_receipt_for_probe(
            &auto_topo,
            8,
            2048,
            Some(&empty_report),
        );
        assert_eq!(none_detected.accelerator_policy, "auto");
        assert_eq!(none_detected.accelerator_probe, "probed");
        assert_eq!(none_detected.discovered_accelerators, 0);
        assert!(none_detected.discovered_accelerator_summary.is_empty());
        assert_eq!(
            none_detected.fallback_reason,
            Some("no_gpu_npu_accelerator_detected_cpu_simd_multicore_fallback")
        );

        // 3. Discovered ready GPU + NPU reports inventory truthfully instead of claiming absence.
        let present_report = disc_os_ffi::compute::Report {
            adapters: vec![
                "Discrete Graphics Adapter".into(),
                "Neural Compute Engine".into(),
            ],
            devices: vec![
                disc_os_ffi::compute::DeviceInfo {
                    id: "gpu0".into(),
                    name: "Discrete Graphics Adapter".into(),
                    backend: "gpu".into(),
                    dedicated_bytes: Some(24u64 << 30),
                    shared_bytes: None,
                },
                disc_os_ffi::compute::DeviceInfo {
                    id: "npu0".into(),
                    name: "Neural Compute Engine".into(),
                    backend: "npu".into(),
                    dedicated_bytes: None,
                    shared_bytes: Some(16u64 << 30),
                },
            ],
            npu: Ok("Neural Compute Engine".into()),
            gpu: Ok("Discrete Graphics Adapter".into()),
            direct_ml: Ok("verified".into()),
        };
        let present = compute_execution_receipt_for_probe(
            &auto_topo,
            8,
            4096,
            Some(&present_report),
        );
        assert_eq!(present.discovered_accelerators, 2);
        assert_eq!(
            present.discovered_accelerator_summary,
            vec![
                "gpu:Discrete Graphics Adapter (ready)".to_owned(),
                "npu:Neural Compute Engine (ready)".to_owned(),
            ]
        );
        assert_eq!(
            present.fallback_reason,
            Some("gpu_npu_hdr_kernel_not_available_cpu_simd_multicore_fallback")
        );
        let json = present.to_json();
        assert_eq!(json["discovered_accelerators"], serde_json::json!(2));
        assert_eq!(json["accelerator_probe"], serde_json::json!("probed"));

        // 4. Discovered but unavailable/contended accelerator reports unavailable fallback honestly.
        let busy_report = disc_os_ffi::compute::Report {
            adapters: vec!["Neural Compute Engine".into()],
            devices: vec![disc_os_ffi::compute::DeviceInfo {
                id: "npu0".into(),
                name: "Neural Compute Engine".into(),
                backend: "npu".into(),
                dedicated_bytes: None,
                shared_bytes: None,
            }],
            npu: Err("device busy".into()),
            gpu: Err("no GPU detected".into()),
            direct_ml: Err("unavailable".into()),
        };
        let busy = compute_execution_receipt_for_probe(
            &auto_topo,
            4,
            1024,
            Some(&busy_report),
        );
        assert_eq!(busy.discovered_accelerators, 1);
        assert_eq!(
            busy.discovered_accelerator_summary,
            vec!["npu:Neural Compute Engine (unavailable)".to_owned()]
        );
        assert_eq!(
            busy.fallback_reason,
            Some("discovered_gpu_npu_accelerator_unavailable_cpu_simd_multicore_fallback")
        );

        // 5. Repeated live calls populate & reuse disc_os_ffi::compute::cached_probe() with deterministic identical receipts.
        let first = compute_execution_receipt(&auto_topo, 4, 512);
        assert!(disc_os_ffi::compute::cached_probe().is_some());
        let second = compute_execution_receipt(&auto_topo, 4, 512);
        assert_eq!(first, second);
    }
}
