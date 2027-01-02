//! Writing a clip again from what the recording held.
//!
//! A copy can only begin where the recording can be entered without decoding
//! what came before, so a copy of a clip begins at a key frame and the
//! boundary the caller asked for moves to the key frame before it. When the
//! clip must begin at the exact moment that was asked for, the recording is
//! decoded and written again with the product's own encoders: the pictures
//! are read and coded afresh, and the sound is read and coded afresh.
//!
//! Nothing outside the product is used. The pictures are read by the
//! product's own decoder and coded through the normal R20 accelerator
//! scheduling path (native Media Foundation, NVENC, Vulkan Video, or VA-API
//! hardware H.264 encoder when enabled and compatible, with truthful
//! deterministic multicore CPU fallback), and the sound is read and coded by
//! the product's own encoders.

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};

use super::cut::{self, Container, CutOutcome};
use super::R;
use crate::audio_track_splitter::stream::InputFormat;
use crate::audio_track_splitter::tags::TrackTags;
use crate::media_pipeline::aac::AacPcmStream;
use crate::media_pipeline::aac_lc::{self, AacLcStreamDecoder};
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mkv;
use crate::media_pipeline::mp4::{self, Mp4Track};
use crate::media_pipeline::profile::Colour;
use crate::media_pipeline::types::{MarkerSpan, MediaTags};
use crate::memory_budget::BudgetPolicy;

/// Truthful device execution receipt for video re-encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoEncodeReceipt {
    /// Operation name reported on the receipt.
    pub operation: String,
    /// Whether the active R20 policy enabled hardware accelerator scheduling.
    pub accelerators_policy_enabled: bool,
    /// Whether an actual hardware accelerator executed the video encode frames.
    pub hardware_accelerated: bool,
    /// Actual device that executed the encode (`gpu:*` or `cpu:0`).
    pub device_id: String,
    /// Actual encoder engine label (`hw-h264-*` or `owned-h264-*`).
    pub engine: String,
    /// Memory residency backing (`unified`, `device_local`, or `host_system`).
    pub residency: String,
    /// Active worker threads reported by the encoder/topology.
    pub threads: usize,
    /// Number of encoded video frames produced under this receipt.
    pub frames_encoded: usize,
    /// Raw pixel bytes processed across all encoded frames.
    pub bytes_processed: u64,
    /// Number of host/device transfers performed.
    pub host_device_transfers: u64,
    /// Whether CPU fallback occurred after hardware acceleration was enabled.
    pub fallback_used: bool,
    /// Truthful explanation whenever CPU fallback occurred or accelerators were disabled.
    pub fallback_reason: Option<String>,
    /// Measured wall-clock encode time in microseconds.
    pub elapsed_us: u64,
    /// Pixel precision / format fed to the active encoder.
    pub precision: String,
}

impl VideoEncodeReceipt {
    /// Serialize this execution receipt into its wire JSON representation.
    pub fn to_json(&self) -> Value {
        json!({
            "operation": self.operation,
            "accelerators_policy_enabled": self.accelerators_policy_enabled,
            "hardware_accelerated": self.hardware_accelerated,
            "device_id": self.device_id,
            "engine": self.engine,
            "residency": self.residency,
            "threads": self.threads,
            "frames_encoded": self.frames_encoded,
            "bytes_processed": self.bytes_processed,
            "host_device_transfers": self.host_device_transfers,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "elapsed_us": self.elapsed_us,
            "precision": self.precision,
        })
    }
}

/// Resolve whether hardware accelerators are enabled under the active R20
/// scheduling policy (enabled by default unless explicitly disabled via
/// `DISC_LIBRARY_DISABLE_ACCELERATORS=1`, `--accelerator cpu`, `--cpu`,
/// `DISC_SOFTWARE=1`, persisted `adv.accelerator=cpu`, `adv.force_software`,
/// or `studio.json` `enc.force_software=true` / `enc.device=cpu`).
pub fn accelerators_enabled_by_policy() -> bool {
    if std::env::var("DISC_LIBRARY_DISABLE_ACCELERATORS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    {
        return false;
    }
    if !crate::overrides::accelerators_enabled() {
        return false;
    }
    let extra = crate::overrides::load_extra_settings();
    if crate::overrides::resolve_force_software(&extra).value {
        return false;
    }
    let studio_path = crate::overrides::resolve_data_dir(&extra)
        .value
        .join("studio.json");
    if let Ok(text) = std::fs::read_to_string(&studio_path) {
        if let Ok(doc) = serde_json::from_str::<Value>(&text) {
            if let Some(overrides) = doc.get("overrides").and_then(Value::as_object) {
                if overrides
                    .get("enc.force_software")
                    .and_then(Value::as_bool)
                    == Some(true)
                {
                    return false;
                }
                if overrides
                    .get("enc.device")
                    .and_then(Value::as_str)
                    .is_some_and(|dev| dev.trim().eq_ignore_ascii_case("cpu"))
                {
                    return false;
                }
            }
        }
    }
    true
}

/// Discover the active [`ComputeTopology`] under the live R16 memory budget
/// and R20 accelerator scheduling policy.
pub fn active_reencode_topology() -> ComputeTopology {
    crate::media_pipeline::active_topology(accelerators_enabled_by_policy())
}

/// Adjust `topology.default_workers` so concurrent clip re-encodes do not
/// oversubscribe CPU cores in Standard/Performance mode while preserving
/// uncapped YOLO execution and explicit sequential execution.
pub(crate) fn topology_for_clip_workers(
    policy: &BudgetPolicy,
    clip_workers: usize,
    sequential: bool,
) -> ComputeTopology {
    let mut topology = active_reencode_topology();
    if sequential {
        topology.default_workers = 1;
    } else if !policy.mode.is_yolo() && clip_workers > 1 {
        topology.default_workers = (topology.cpu_cores / clip_workers).max(1);
    }
    topology
}

#[cfg(any(windows, target_os = "linux"))]
fn i420_planes_to_nv12(y: &[u8], u: &[u8], v: &[u8], dst: &mut Vec<u8>) {
    let y_len = y.len();
    let uv_len = u.len().min(v.len());
    dst.clear();
    dst.reserve(y_len + uv_len * 2);
    dst.extend_from_slice(y);
    for i in 0..uv_len {
        dst.push(u[i]);
        dst.push(v[i]);
    }
}

/// One encoded H.264 access unit emitted by [`ScheduledH264Encoder`].
pub(super) struct EncodedH264Unit {
    pub avcc_sample: Vec<u8>,
    pub keyframe: bool,
    pub avcc_record: Option<Vec<u8>>,
    pub pts_ms: u64,
}

/// Internal step failure distinguishing a recoverable mid-stream hardware
/// runtime fallback from an ordinary unrecoverable error.
pub(super) enum EncodeStepError {
    HwFallback(String),
    Fatal(String),
}

enum H264Backend {
    #[cfg(windows)]
    HardwareMf(disc_os_ffi::media_mf::MfLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareNvenc(disc_os_ffi::media_linux::NvencLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareVulkan(disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder),
    #[cfg(target_os = "linux")]
    HardwareVaapi(disc_os_ffi::media_linux::VaapiLiveVideoEncoder),
    Cpu(Box<RealH264Encoder>),
}

impl H264Backend {
    fn is_hardware(&self) -> bool {
        !matches!(self, Self::Cpu(_))
    }

    fn device_id(&self) -> &'static str {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(_) => "gpu:media_foundation",
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(_) => "gpu:nvenc",
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(_) => "gpu:vulkan_video",
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(_) => "gpu:vaapi",
            Self::Cpu(_) => "cpu:0",
        }
    }

    fn hardware_engine_label(&self) -> &'static str {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(_) => "hw-h264-media-foundation",
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(_) => "hw-h264-nvenc",
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(_) => "hw-h264-vulkan-video",
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(_) => "hw-h264-vaapi",
            Self::Cpu(_) => "owned-h264",
        }
    }
}

fn open_hardware_h264_backend(
    width: usize,
    height: usize,
    fps: u32,
    bitrate_kbps: u32,
    gop: u32,
) -> R<H264Backend> {
    let safe_w = width.max(2) as u32;
    let safe_h = height.max(2) as u32;
    let safe_fps = fps.max(1);
    let safe_br = bitrate_kbps.max(1);
    let safe_gop = gop.max(1);
    let mut probe_errors: Vec<String> = Vec::new();

    #[cfg(windows)]
    {
        use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
        match MfLiveVideoEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            safe_w,
            safe_h,
            safe_fps,
            safe_br,
            safe_gop,
            true,
        ) {
            Ok(hw) => return Ok(H264Backend::HardwareMf(hw)),
            Err(e) => probe_errors.push(format!("Media Foundation: {e}")),
        }
    }
    #[cfg(target_os = "linux")]
    {
        use disc_os_ffi::media_linux::{
            NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
        };
        match NvencLiveVideoEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            safe_w,
            safe_h,
            safe_fps,
            safe_br,
            safe_gop,
        ) {
            Ok(hw) => return Ok(H264Backend::HardwareNvenc(hw)),
            Err(e) => probe_errors.push(format!("NVENC: {e}")),
        }
        match disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            safe_w,
            safe_h,
            safe_fps,
            safe_br,
            safe_gop,
        ) {
            Ok(hw) => return Ok(H264Backend::HardwareVulkan(hw)),
            Err(e) => probe_errors.push(format!("Vulkan Video: {e}")),
        }
        match VaapiLiveVideoEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            safe_w,
            safe_h,
            safe_fps,
            safe_br,
            safe_gop,
        ) {
            Ok(hw) => return Ok(H264Backend::HardwareVaapi(hw)),
            Err(e) => probe_errors.push(format!("VA-API: {e}")),
        }
    }

    if probe_errors.is_empty() {
        Err("no hardware H.264 encoder backend compiled for this platform".to_owned())
    } else {
        Err(probe_errors.join("; "))
    }
}

/// H.264 encoder scheduled under the normal R20 accelerator path with
/// deterministic multicore CPU fallback and measured execution receipt.
pub(super) struct ScheduledH264Encoder {
    width: usize,
    height: usize,
    fps: u32,
    bitrate_kbps: u32,
    topology: ComputeTopology,
    backend: H264Backend,
    nv12_buf: Vec<u8>,
    pending_pts_ms: VecDeque<u64>,
    last_pts_ms: u64,
    avcc_record: Option<Vec<u8>>,
    fallback_used: bool,
    fallback_reason: Option<String>,
    frames_encoded: usize,
    bytes_processed: u64,
    host_device_transfers: u64,
    elapsed_us: u64,
    cpu_engine: String,
    cpu_threads: usize,
}

impl ScheduledH264Encoder {
    pub(super) fn new(
        width: usize,
        height: usize,
        fps: u32,
        bitrate_kbps: u32,
        topology: ComputeTopology,
        forced_cpu_fallback_reason: Option<String>,
    ) -> Self {
        let safe_w = width.max(2);
        let safe_h = height.max(2);
        let safe_fps = fps.max(1);
        let gop = safe_fps.saturating_mul(2).max(1);

        let build_cpu = || {
            let sw = RealH264Encoder::with_config(H264EncoderConfig::new(
                safe_w,
                safe_h,
                safe_fps,
                bitrate_kbps,
            ));
            let avcc = sw.avcc_record();
            (H264Backend::Cpu(Box::new(sw)), Some(avcc))
        };

        let (backend, avcc_record, fallback_used, fallback_reason) =
            if let Some(reason) = forced_cpu_fallback_reason {
                let (b, avcc) = build_cpu();
                (b, avcc, true, Some(reason))
            } else if topology.accelerators_enabled {
                match open_hardware_h264_backend(safe_w, safe_h, safe_fps, bitrate_kbps, gop) {
                    Ok(hw) => (hw, None, false, None),
                    Err(err) => {
                        let (b, avcc) = build_cpu();
                        (
                            b,
                            avcc,
                            true,
                            Some(format!(
                                "No compatible hardware H.264 encoder available ({err}); executed on multicore CPU"
                            )),
                        )
                    }
                }
            } else {
                let (b, avcc) = build_cpu();
                (
                    b,
                    avcc,
                    false,
                    Some(
                        "Hardware accelerators disabled by policy; executed on multicore CPU"
                            .to_owned(),
                    ),
                )
            };

        Self {
            width: safe_w,
            height: safe_h,
            fps: safe_fps,
            bitrate_kbps,
            topology,
            backend,
            nv12_buf: Vec::new(),
            pending_pts_ms: VecDeque::new(),
            last_pts_ms: 0,
            avcc_record,
            fallback_used,
            fallback_reason,
            frames_encoded: 0,
            bytes_processed: 0,
            host_device_transfers: 0,
            elapsed_us: 0,
            cpu_engine: "owned-h264".to_owned(),
            cpu_threads: 1,
        }
    }

    pub(super) fn avcc_record(&self) -> Option<&[u8]> {
        self.avcc_record.as_deref()
    }

    pub(super) fn is_hardware(&self) -> bool {
        self.backend.is_hardware()
    }

    fn switch_to_cpu_before_output(&mut self, reason: String) {
        let sw = RealH264Encoder::with_config(H264EncoderConfig::new(
            self.width,
            self.height,
            self.fps,
            self.bitrate_kbps,
        ));
        self.avcc_record = Some(sw.avcc_record());
        self.backend = H264Backend::Cpu(Box::new(sw));
        self.fallback_used = true;
        self.fallback_reason = Some(reason);
        self.pending_pts_ms.clear();
        self.bytes_processed = 0;
        self.host_device_transfers = 0;
        self.elapsed_us = 0;
    }

    pub(super) fn encode_yuv420p(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_ms: u64,
        force_keyframe: bool,
    ) -> Result<Vec<EncodedH264Unit>, EncodeStepError> {
        self.last_pts_ms = pts_ms;
        if self.backend.is_hardware() {
            #[cfg(any(windows, target_os = "linux"))]
            i420_planes_to_nv12(y, u, v, &mut self.nv12_buf);
            let started = Instant::now();
            let hw_result = match &mut self.backend {
                #[cfg(windows)]
                H264Backend::HardwareMf(hw) => {
                    let dur_hns = 10_000_000i64 / i64::from(self.fps.max(1));
                    let pts_hns = (pts_ms as i64).saturating_mul(10_000);
                    hw.encode_frame(&self.nv12_buf, pts_hns, dur_hns, force_keyframe)
                }
                #[cfg(target_os = "linux")]
                H264Backend::HardwareNvenc(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                    hw.encode_frame(&self.nv12_buf, pts_ms.saturating_mul(1_000), dur_us, force_keyframe)
                }
                #[cfg(target_os = "linux")]
                H264Backend::HardwareVulkan(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                    hw.encode_frame(&self.nv12_buf, pts_ms.saturating_mul(1_000), dur_us, force_keyframe)
                }
                #[cfg(target_os = "linux")]
                H264Backend::HardwareVaapi(hw) => {
                    let dur_us = 1_000_000u64 / u64::from(self.fps.max(1));
                    hw.encode_frame(&self.nv12_buf, pts_ms.saturating_mul(1_000), dur_us, force_keyframe)
                }
                H264Backend::Cpu(_) => unreachable!(),
            };
            let step_us = started.elapsed().as_micros() as u64;
            match hw_result {
                Ok(packets) => {
                    self.elapsed_us = self.elapsed_us.saturating_add(step_us);
                    self.bytes_processed = self
                        .bytes_processed
                        .saturating_add(self.nv12_buf.len() as u64);
                    if !self.topology.memory.unified_memory {
                        self.host_device_transfers = self.host_device_transfers.saturating_add(1);
                    }
                    self.pending_pts_ms.push_back(pts_ms);
                    let mut out = Vec::with_capacity(packets.len());
                    for pkt in packets {
                        if let Some(ref cfg) = pkt.config_record {
                            if !cfg.is_empty() {
                                self.avcc_record = Some(cfg.clone());
                            }
                        }
                        let pkt_pts = self.pending_pts_ms.pop_front().unwrap_or(self.last_pts_ms);
                        self.frames_encoded += 1;
                        out.push(EncodedH264Unit {
                            avcc_sample: pkt.sample,
                            keyframe: pkt.keyframe,
                            avcc_record: pkt.config_record,
                            pts_ms: pkt_pts,
                        });
                    }
                    return Ok(out);
                }
                Err(err) => {
                    let reason = format!(
                        "Hardware H.264 encoder runtime fallback ({err}); executed on multicore CPU"
                    );
                    if self.frames_encoded == 0 && self.pending_pts_ms.is_empty() {
                        self.switch_to_cpu_before_output(reason);
                    } else {
                        return Err(EncodeStepError::HwFallback(reason));
                    }
                }
            }
        }

        let H264Backend::Cpu(ref mut sw) = self.backend else {
            unreachable!();
        };
        let (frame, receipt) = sw
            .try_encode_yuv420p(
                &self.topology,
                y,
                u,
                v,
                pts_ms.saturating_mul(1_000),
                force_keyframe,
            )
            .map_err(EncodeStepError::Fatal)?;
        self.frames_encoded += 1;
        self.bytes_processed = self.bytes_processed.saturating_add(receipt.bytes_processed);
        self.elapsed_us = self.elapsed_us.saturating_add(receipt.elapsed_us);
        self.cpu_threads = self.cpu_threads.max(receipt.threads.max(1));
        self.cpu_engine = receipt.engine;
        let avcc = frame.keyframe.then(|| sw.avcc_record());
        if let Some(ref cfg) = avcc {
            self.avcc_record = Some(cfg.clone());
        }
        Ok(vec![EncodedH264Unit {
            avcc_sample: frame.avcc_sample,
            keyframe: frame.keyframe,
            avcc_record: avcc,
            pts_ms,
        }])
    }

    pub(super) fn flush(&mut self) -> Result<Vec<EncodedH264Unit>, EncodeStepError> {
        if !self.backend.is_hardware() {
            return Ok(Vec::new());
        }
        let started = Instant::now();
        let flushed = match &mut self.backend {
            #[cfg(windows)]
            H264Backend::HardwareMf(hw) => hw.flush_frames(),
            #[cfg(target_os = "linux")]
            H264Backend::HardwareNvenc(hw) => hw.flush_frames(),
            #[cfg(target_os = "linux")]
            H264Backend::HardwareVulkan(hw) => hw.flush_frames(),
            #[cfg(target_os = "linux")]
            H264Backend::HardwareVaapi(hw) => hw.flush_frames(),
            H264Backend::Cpu(_) => Ok(Vec::new()),
        };
        self.elapsed_us = self
            .elapsed_us
            .saturating_add(started.elapsed().as_micros() as u64);
        let packets = flushed.map_err(|err| {
            EncodeStepError::HwFallback(format!(
                "Hardware H.264 encoder flush fallback ({err}); executed on multicore CPU"
            ))
        })?;
        let mut out = Vec::with_capacity(packets.len());
        for pkt in packets {
            if let Some(ref cfg) = pkt.config_record {
                if !cfg.is_empty() {
                    self.avcc_record = Some(cfg.clone());
                }
            }
            let pkt_pts = self.pending_pts_ms.pop_front().unwrap_or(self.last_pts_ms);
            self.frames_encoded += 1;
            out.push(EncodedH264Unit {
                avcc_sample: pkt.sample,
                keyframe: pkt.keyframe,
                avcc_record: pkt.config_record,
                pts_ms: pkt_pts,
            });
        }
        Ok(out)
    }

    pub(super) fn receipt(&self) -> VideoEncodeReceipt {
        let hw_executed = self.backend.is_hardware() && self.frames_encoded > 0;
        let residency = if self.topology.memory.unified_memory {
            "unified"
        } else if hw_executed {
            "device_local"
        } else {
            "host_system"
        };
        VideoEncodeReceipt {
            operation: "music_video_rip_reencode".to_owned(),
            accelerators_policy_enabled: self.topology.accelerators_enabled,
            hardware_accelerated: hw_executed,
            device_id: if hw_executed {
                self.backend.device_id().to_owned()
            } else {
                "cpu:0".to_owned()
            },
            engine: if hw_executed {
                self.backend.hardware_engine_label().to_owned()
            } else {
                self.cpu_engine.clone()
            },
            residency: residency.to_owned(),
            threads: if hw_executed {
                1
            } else {
                self.cpu_threads.max(1)
            },
            frames_encoded: self.frames_encoded,
            bytes_processed: self.bytes_processed,
            host_device_transfers: if hw_executed {
                self.host_device_transfers
            } else {
                0
            },
            fallback_used: self.fallback_used,
            fallback_reason: self.fallback_reason.clone(),
            elapsed_us: self.elapsed_us,
            precision: if hw_executed {
                "8-bit NV12".to_owned()
            } else {
                "8-bit YUV420p".to_owned()
            },
        }
    }
}

/// Write one clip out of an ISO base media recording by coding it again.
#[allow(clippy::too_many_arguments)]
pub fn cut_mp4_reencoded(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
) -> R<CutOutcome> {
    let policy = crate::memory_budget::shared_system_policy();
    cut_mp4_reencoded_with_options(
        source,
        target,
        start_ms,
        end_ms,
        video_bitrate_kbps,
        audio_bitrate_kbps,
        media_tags,
        track_tags,
        false,
        &policy,
        active_reencode_topology(),
    )
}

/// Write one re-encoded clip from an MP4 or Matroska recording into MP4 or
/// Matroska under the active R16 resource policy and R20 accelerator topology.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_reencoded_with_options(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    container: Container,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
    topology: ComputeTopology,
) -> R<CutOutcome> {
    if matches!(super::detect_file_format(source), Some(InputFormat::Mkv)) {
        return cut::cut_mkv(
            source,
            target,
            start_ms,
            end_ms,
            container,
            Some(video_bitrate_kbps),
            audio_bitrate_kbps,
            media_tags,
            track_tags,
            overwrite,
            policy,
            Some(topology),
        );
    }
    if container == Container::Mkv {
        return cut_mp4_reencoded_to_mkv(
            source,
            target,
            start_ms,
            end_ms,
            video_bitrate_kbps,
            audio_bitrate_kbps,
            media_tags,
            track_tags,
            policy,
            topology,
        );
    }
    cut_mp4_reencoded_with_options(
        source,
        target,
        start_ms,
        end_ms,
        video_bitrate_kbps,
        audio_bitrate_kbps,
        media_tags,
        track_tags,
        overwrite,
        policy,
        topology,
    )
}

/// Write one re-encoded clip under the active R16 resource policy with
/// normal R20 accelerator scheduling, deterministic CPU fallback, streaming
/// video/audio decode+encode, and single-pass MP4 tagging.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cut_mp4_reencoded_with_options(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
    topology: ComputeTopology,
) -> R<CutOutcome> {
    match cut_mp4_reencoded_attempt(
        source,
        target,
        start_ms,
        end_ms,
        video_bitrate_kbps,
        audio_bitrate_kbps,
        media_tags,
        track_tags,
        overwrite,
        policy,
        topology.clone(),
        None,
    ) {
        Ok(outcome) => Ok(outcome),
        Err(EncodeStepError::HwFallback(reason)) => {
            let _ = std::fs::remove_file(target);
            cut_mp4_reencoded_attempt(
                source,
                target,
                start_ms,
                end_ms,
                video_bitrate_kbps,
                audio_bitrate_kbps,
                media_tags,
                track_tags,
                overwrite,
                policy,
                topology,
                Some(reason),
            )
            .map_err(|err| match err {
                EncodeStepError::HwFallback(msg) | EncodeStepError::Fatal(msg) => msg,
            })
        }
        Err(EncodeStepError::Fatal(err)) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
fn cut_mp4_reencoded_attempt(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    overwrite: bool,
    policy: &BudgetPolicy,
    topology: ComputeTopology,
    forced_cpu_fallback_reason: Option<String>,
) -> Result<CutOutcome, EncodeStepError> {
    let tracks = super::mp4_tracks(source).map_err(EncodeStepError::Fatal)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| EncodeStepError::Fatal("The recording carries no picture".into()))?;
    let times = cut::sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
    let (first, last, _) = cut::video_range(&video.sync_samples, &times, start_ms, end_ms);

    let frame_bytes = u64::from(video.width.max(16))
        .saturating_mul(u64::from(video.height.max(16)))
        .saturating_mul(3)
        / 2;
    let ilst_body = if track_tags.is_empty() {
        Vec::new()
    } else {
        crate::audio_track_splitter::mp4_audio::build_ilst_body(track_tags)
    };
    let work_bytes = frame_bytes
        .saturating_mul(4)
        .saturating_add(ilst_body.len() as u64)
        .saturating_add(256 * 1024);
    let _lease = super::acquire_budget(policy, "reencode_mp4", work_bytes)
        .map_err(EncodeStepError::Fatal)?;

    let chapters = cut::clip_chapters(source, start_ms, end_ms).map_err(EncodeStepError::Fatal)?;
    let fps = cut::picture_rate(video);
    let mut writer = if overwrite {
        mp4::Mp4Writer::create(target, video.width, video.height, fps, media_tags, &chapters)
    } else {
        mp4::Mp4Writer::create_exclusive(
            target,
            video.width,
            video.height,
            fps,
            media_tags,
            &chapters,
        )
    }
    .map_err(EncodeStepError::Fatal)?;
    writer
        .set_yolo(policy.mode.is_yolo())
        .map_err(EncodeStepError::Fatal)?;
    writer
        .set_picture_rate(video.timescale, video.sample_delta)
        .map_err(EncodeStepError::Fatal)?;
    if !ilst_body.is_empty() {
        writer.set_custom_ilst_body(ilst_body);
    }

    let mut encoder = ScheduledH264Encoder::new(
        video.width.max(2) as usize,
        video.height.max(2) as usize,
        fps,
        video_bitrate_kbps,
        topology,
        forced_cpu_fallback_reason,
    );
    let mut config_written = false;
    if let Some(avcc) = encoder.avcc_record() {
        writer.set_video_config(avcc.to_vec());
        config_written = true;
    }

    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)
        .map_err(|e| EncodeStepError::Fatal(format!("The picture of the recording cannot be read: {e}")))?;
    let mut file = File::open(source)
        .map_err(|e| EncodeStepError::Fatal(format!("Cannot open {}: {e}", source.display())))?;
    let mut sample_buf = Vec::new();

    let mut submitted_frames = 0usize;
    let mut video_samples = 0usize;
    for index in first..last {
        mp4::read_sample_into(&mut file, video, index, &mut sample_buf)
            .map_err(EncodeStepError::Fatal)?;
        let picture = decoder
            .decode_avcc_sample(&sample_buf)
            .map_err(|e| EncodeStepError::Fatal(format!("The picture at {index} cannot be read: {e}")))?;
        // Decode from the preceding sync sample only to warm the decoder.
        if times[index] < start_ms {
            continue;
        }
        let pts_ms = times
            .get(index)
            .copied()
            .unwrap_or(0)
            .saturating_sub(start_ms);
        let packets = encoder
            .encode_yuv420p(
                &picture.y,
                &picture.u,
                &picture.v,
                pts_ms,
                submitted_frames == 0,
            )
            .map_err(|err| match err {
                EncodeStepError::HwFallback(msg) => EncodeStepError::HwFallback(msg),
                EncodeStepError::Fatal(msg) => {
                    EncodeStepError::Fatal(format!("The picture at {index} cannot be coded: {msg}"))
                }
            })?;
        submitted_frames += 1;
        for frame in packets {
            if !config_written {
                if let Some(cfg) = frame.avcc_record {
                    if !cfg.is_empty() {
                        writer.set_video_config(cfg);
                        config_written = true;
                    }
                }
            }
            // Direct YUV encoding emits one frame in display order. Only the
            // encoder's reorder queue supplies meaningful composition offsets.
            writer
                .write_video_sample(&frame.avcc_sample, frame.keyframe)
                .map_err(EncodeStepError::Fatal)?;
            video_samples += 1;
        }
    }

    for frame in encoder.flush()? {
        if !config_written {
            if let Some(cfg) = frame.avcc_record {
                if !cfg.is_empty() {
                    writer.set_video_config(cfg);
                    config_written = true;
                }
            }
        }
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .map_err(EncodeStepError::Fatal)?;
        video_samples += 1;
    }

    if !config_written {
        if let Some(avcc) = encoder.avcc_record() {
            writer.set_video_config(avcc.to_vec());
            config_written = true;
        }
    }

    if submitted_frames > 0 && (video_samples == 0 || !config_written) && encoder.is_hardware() {
        return Err(EncodeStepError::HwFallback(
            "Hardware H.264 encoder returned no decodable output; executed on multicore CPU"
                .to_owned(),
        ));
    }

    if video_samples == 0 {
        return Err(EncodeStepError::Fatal(
            "The requested interval contains no video samples".into(),
        ));
    }
    if video_samples <= last {
        writer
            .set_video_durations(&video.sample_durations[last - video_samples..last])
            .map_err(EncodeStepError::Fatal)?;
    }

    let receipt = encoder.receipt();

    let mut audio_tracks = 0usize;
    for track in tracks.iter().filter(|track| track.is_audio()) {
        let track_times =
            cut::sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
        let (audio_first, audio_last, _) = cut::audio_range(&track_times, start_ms, end_ms);
        if audio_last <= audio_first {
            continue;
        }
        if track.codec != "mp4a" {
            return Err(EncodeStepError::Fatal(format!(
                "The sound of the recording is in {} and cannot be coded again",
                track.codec
            )));
        }
        let channels = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let mut aac_dec = AacLcStreamDecoder::new(channels, rate).map_err(EncodeStepError::Fatal)?;
        let sound =
            crate::media_pipeline::aac::AacEncoder::new(rate, track.channels.max(1), audio_bitrate_kbps);
        let index = writer.add_audio(mp4::AudioTrackSpec::aac(
            if track.name.trim().is_empty() {
                "Audio".to_owned()
            } else {
                track.name.clone()
            },
            track.language,
            rate,
            track.channels.max(1),
            sound.audio_specific_config(),
        ));
        // Stream-decode and re-encode audio in small bounded chunks (16 AAC
        // frames ≈ 16,384 samples/ch) so the whole clip's PCM is never held.
        let mut pcm_batch = Vec::with_capacity(16 * 1024 * channels);
        let mut stream = AacPcmStream::new(sound);
        for sample_index in audio_first..audio_last {
            mp4::read_sample_into(&mut file, track, sample_index, &mut sample_buf)
                .map_err(EncodeStepError::Fatal)?;
            aac_dec
                .decode_frame(&sample_buf, &mut pcm_batch)
                .map_err(EncodeStepError::Fatal)?;
            if pcm_batch.len() >= 16 * 1024 * channels || sample_index + 1 == audio_last {
                let frames = stream.push_f32(&pcm_batch);
                for frame in &frames {
                    let duration = frame.samples_per_channel;
                    writer
                        .write_audio_sample_with_duration(index, &frame.data, duration.max(1))
                        .map_err(EncodeStepError::Fatal)?;
                }
                pcm_batch.clear();
            }
        }
        audio_tracks += 1;
    }

    let subtitle_tracks = cut::copy_mp4_subtitles(&mut writer, &mut file, &tracks, video, start_ms, end_ms)
        .map_err(EncodeStepError::Fatal)?;
    writer.finish().map_err(EncodeStepError::Fatal)?;
    let cover_written = track_tags
        .cover
        .as_ref()
        .is_some_and(|cover| !cover.data.is_empty());
    let bytes_written = super::output_size(target).map_err(EncodeStepError::Fatal)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms,
        end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks,
        subtitle_tracks,
        container: Container::Mp4,
        cover_written,
        notes: vec![
            "The clip was coded again, so it begins at the exact moment that was asked for."
                .to_owned(),
        ],
        execution_receipt: Some(receipt),
    })
}

/// Re-encode one clip from an MP4 source directly into Matroska with tags and
/// cover art attachment, using normal R20 accelerator scheduling with CPU fallback.
#[allow(clippy::too_many_arguments)]
fn cut_mp4_reencoded_to_mkv(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    policy: &BudgetPolicy,
    topology: ComputeTopology,
) -> R<CutOutcome> {
    match cut_mp4_reencoded_to_mkv_attempt(
        source,
        target,
        start_ms,
        end_ms,
        video_bitrate_kbps,
        audio_bitrate_kbps,
        media_tags,
        track_tags,
        policy,
        topology.clone(),
        None,
    ) {
        Ok(outcome) => Ok(outcome),
        Err(EncodeStepError::HwFallback(reason)) => {
            let _ = std::fs::remove_file(target);
            cut_mp4_reencoded_to_mkv_attempt(
                source,
                target,
                start_ms,
                end_ms,
                video_bitrate_kbps,
                audio_bitrate_kbps,
                media_tags,
                track_tags,
                policy,
                topology,
                Some(reason),
            )
            .map_err(|err| match err {
                EncodeStepError::HwFallback(msg) | EncodeStepError::Fatal(msg) => msg,
            })
        }
        Err(EncodeStepError::Fatal(err)) => Err(err),
    }
}

#[allow(clippy::too_many_arguments)]
fn cut_mp4_reencoded_to_mkv_attempt(
    source: &Path,
    target: &Path,
    start_ms: u64,
    end_ms: u64,
    video_bitrate_kbps: u32,
    audio_bitrate_kbps: u32,
    media_tags: &MediaTags,
    track_tags: &TrackTags,
    policy: &BudgetPolicy,
    topology: ComputeTopology,
    forced_cpu_fallback_reason: Option<String>,
) -> Result<CutOutcome, EncodeStepError> {
    let tracks = super::mp4_tracks(source).map_err(EncodeStepError::Fatal)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| EncodeStepError::Fatal("The recording carries no picture".into()))?;
    let times = cut::sample_times_ms(video.timescale, &video.sample_durations, video.sample_delta);
    let (first, last, _) = cut::video_range(&video.sync_samples, &times, start_ms, end_ms);
    let chapters = cut::clip_chapters(source, start_ms, end_ms).map_err(EncodeStepError::Fatal)?;
    let fps = cut::picture_rate(video);
    let default_duration_ns = if video.timescale > 0 && video.sample_delta > 0 {
        (1_000_000_000u64 * u64::from(video.sample_delta)) / u64::from(video.timescale)
    } else {
        1_000_000_000 / u64::from(fps.max(1))
    };

    let attachments = cut::matroska_cover_attachments(track_tags);
    let cover_written = !attachments.is_empty();
    let att_bytes: u64 = attachments.iter().map(|a| a.data.len() as u64).sum();
    let frame_bytes = u64::from(video.width.max(16))
        .saturating_mul(u64::from(video.height.max(16)))
        .saturating_mul(3)
        / 2;
    let _lease = super::acquire_budget(
        policy,
        "reencode_mp4_to_mkv",
        frame_bytes
            .saturating_mul(4)
            .saturating_add(att_bytes.saturating_mul(4))
            .saturating_add(mkv::WRITER_BUFFER_BYTES),
    )
    .map_err(EncodeStepError::Fatal)?;

    let mut encoder = ScheduledH264Encoder::new(
        video.width.max(2) as usize,
        video.height.max(2) as usize,
        fps,
        video_bitrate_kbps,
        topology,
        forced_cpu_fallback_reason,
    );
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)
        .map_err(|e| EncodeStepError::Fatal(format!("The picture of the recording cannot be read: {e}")))?;

    let mut specs = vec![mkv::MkvTrackSpec {
        track_number: 1,
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: encoder.avcc_record().unwrap_or(&[]).to_vec(),
        language: *b"und",
        name: "Video".into(),
        default_track: true,
        kind: mkv::MkvTrackKind::Video {
            width: video.width,
            height: video.height,
            default_duration_ns,
            colour: Colour {
                space: Some("bt709".into()),
                ..Colour::default()
            },
            bits_per_channel: 8,
        },
    }];
    let mut audio_tracks_info = Vec::new();
    for track in tracks.iter().filter(|t| t.is_audio()) {
        if track.codec != "mp4a" {
            return Err(EncodeStepError::Fatal(format!(
                "The sound of the recording is in {} and cannot be coded again",
                track.codec
            )));
        }
        let rate = track.sample_rate.max(1);
        let ch = track.channels.max(1);
        let enc = crate::media_pipeline::aac::AacEncoder::new(rate, ch, audio_bitrate_kbps);
        let num = (specs.len() + 1) as u64;
        specs.push(mkv::MkvTrackSpec {
            track_number: num,
            codec_id: "A_AAC".into(),
            codec_private: enc.audio_specific_config().to_vec(),
            language: track.language,
            name: if track.name.trim().is_empty() {
                "Audio".into()
            } else {
                track.name.clone()
            },
            default_track: num == 2,
            kind: mkv::MkvTrackKind::Audio {
                sample_rate: rate,
                channels: ch,
            },
        });
        audio_tracks_info.push((track, num, AacPcmStream::new(enc)));
    }

    let mut subtitles = Vec::new();
    for (idx, track) in tracks.iter().enumerate().filter(|(_, t)| t.is_subtitle()) {
        subtitles.push((
            idx,
            cut::add_subtitle_spec(&mut specs, track).map_err(EncodeStepError::Fatal)?,
        ));
    }
    let tags = cut::matroska_tags(media_tags, track_tags);

    let mut writer: Option<mkv::MkvWriter> = None;
    let mut deferred_frames: Vec<EncodedH264Unit> = Vec::new();
    let ensure_writer = |writer: &mut Option<mkv::MkvWriter>,
                         specs: &mut [mkv::MkvTrackSpec],
                         avcc: &[u8],
                         deferred: &mut Vec<EncodedH264Unit>,
                         video_samples: &mut usize|
     -> Result<(), EncodeStepError> {
        if writer.is_none() {
            specs[0].codec_private = avcc.to_vec();
            let mut w = mkv::MkvWriter::create_with_tags_and_attachments(
                target,
                &media_tags.title,
                specs,
                &tags,
                &attachments,
            )
            .map_err(EncodeStepError::Fatal)?;
            for pending in deferred.drain(..) {
                w.write_block(1, pending.pts_ms, pending.keyframe, &pending.avcc_sample)
                    .map_err(EncodeStepError::Fatal)?;
                *video_samples += 1;
            }
            *writer = Some(w);
        }
        Ok(())
    };

    let mut file = File::open(source)
        .map_err(|e| EncodeStepError::Fatal(format!("Cannot open {}: {e}", source.display())))?;
    let mut sample_buf = Vec::new();
    let mut submitted_frames = 0usize;
    let mut video_samples = 0usize;
    for index in first..last {
        mp4::read_sample_into(&mut file, video, index, &mut sample_buf)
            .map_err(EncodeStepError::Fatal)?;
        let picture = decoder
            .decode_avcc_sample(&sample_buf)
            .map_err(|e| EncodeStepError::Fatal(format!("The picture at {index} cannot be read: {e}")))?;
        // Decode from the preceding sync sample only to warm the decoder.
        if times[index] < start_ms {
            continue;
        }
        let pts_ms = times
            .get(index)
            .copied()
            .unwrap_or(0)
            .saturating_sub(start_ms);
        let packets = encoder
            .encode_yuv420p(
                &picture.y,
                &picture.u,
                &picture.v,
                pts_ms,
                submitted_frames == 0,
            )
            .map_err(|err| match err {
                EncodeStepError::HwFallback(msg) => EncodeStepError::HwFallback(msg),
                EncodeStepError::Fatal(msg) => {
                    EncodeStepError::Fatal(format!("The picture at {index} cannot be coded: {msg}"))
                }
            })?;
        submitted_frames += 1;
        for frame in packets {
            if writer.is_none() {
                if let Some(avcc) = frame
                    .avcc_record
                    .as_deref()
                    .filter(|c| !c.is_empty())
                    .or_else(|| encoder.avcc_record())
                {
                    let avcc_owned = avcc.to_vec();
                    ensure_writer(
                        &mut writer,
                        &mut specs,
                        &avcc_owned,
                        &mut deferred_frames,
                        &mut video_samples,
                    )?;
                }
            }
            if let Some(ref mut w) = writer {
                w.write_block(1, frame.pts_ms, frame.keyframe, &frame.avcc_sample)
                    .map_err(EncodeStepError::Fatal)?;
                video_samples += 1;
            } else {
                deferred_frames.push(frame);
            }
        }
    }

    for frame in encoder.flush()? {
        if writer.is_none() {
            if let Some(avcc) = frame
                .avcc_record
                .as_deref()
                .filter(|c| !c.is_empty())
                .or_else(|| encoder.avcc_record())
            {
                let avcc_owned = avcc.to_vec();
                ensure_writer(
                    &mut writer,
                    &mut specs,
                    &avcc_owned,
                    &mut deferred_frames,
                    &mut video_samples,
                )?;
            }
        }
        if let Some(ref mut w) = writer {
            w.write_block(1, frame.pts_ms, frame.keyframe, &frame.avcc_sample)
                .map_err(EncodeStepError::Fatal)?;
            video_samples += 1;
        } else {
            deferred_frames.push(frame);
        }
    }

    if writer.is_none() {
        if let Some(avcc) = encoder.avcc_record() {
            if !deferred_frames.is_empty() {
                let avcc_owned = avcc.to_vec();
                ensure_writer(
                    &mut writer,
                    &mut specs,
                    &avcc_owned,
                    &mut deferred_frames,
                    &mut video_samples,
                )?;
            }
        }
    }

    if submitted_frames > 0 && (writer.is_none() || video_samples == 0) && encoder.is_hardware() {
        return Err(EncodeStepError::HwFallback(
            "Hardware H.264 encoder returned no decodable Matroska output; executed on multicore CPU"
                .to_owned(),
        ));
    }

    let Some(mut writer) = writer else {
        return Err(EncodeStepError::Fatal(
            "The requested interval contains no video samples".into(),
        ));
    };
    if video_samples == 0 {
        return Err(EncodeStepError::Fatal(
            "The requested interval contains no video samples".into(),
        ));
    }

    let receipt = encoder.receipt();

    let mut audio_tracks = 0usize;
    for (track, track_num, mut sound) in audio_tracks_info {
        let track_times =
            cut::sample_times_ms(track.timescale, &track.sample_durations, track.sample_delta);
        let (audio_first, audio_last, _) = cut::audio_range(&track_times, start_ms, end_ms);
        if audio_last <= audio_first {
            continue;
        }
        let channels = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let mut aac_dec = AacLcStreamDecoder::new(channels, rate).map_err(EncodeStepError::Fatal)?;
        let mut pcm_batch = Vec::with_capacity(16 * 1024 * channels);
        for sample_index in audio_first..audio_last {
            mp4::read_sample_into(&mut file, track, sample_index, &mut sample_buf)
                .map_err(EncodeStepError::Fatal)?;
            aac_dec
                .decode_frame(&sample_buf, &mut pcm_batch)
                .map_err(EncodeStepError::Fatal)?;
            if pcm_batch.len() >= 16 * 1024 * channels || sample_index + 1 == audio_last {
                let frames = sound.push_f32(&pcm_batch);
                for frame in &frames {
                    writer
                        .write_block(track_num, frame.pts_us / 1000, true, &frame.data)
                        .map_err(EncodeStepError::Fatal)?;
                }
                pcm_batch.clear();
            }
        }
        audio_tracks += 1;
    }

    cut::mux_samples(&mut file, &mut writer, &tracks, &subtitles, first..last, start_ms, end_ms)
        .map_err(EncodeStepError::Fatal)?;
    writer
        .finish_with_chapters(Some(end_ms.saturating_sub(start_ms)), &chapters)
        .map_err(EncodeStepError::Fatal)?;
    let bytes_written = super::output_size(target).map_err(EncodeStepError::Fatal)?;
    Ok(CutOutcome {
        path: target.to_path_buf(),
        start_ms,
        end_ms,
        bytes: bytes_written,
        video_samples,
        audio_tracks,
        subtitle_tracks: subtitles.len(),
        container: Container::Mkv,
        cover_written,
        notes: vec![
            "The clip was coded again, so it begins at the exact moment that was asked for."
                .to_owned(),
        ],
        execution_receipt: Some(receipt),
    })
}

enum MkvPictureDecoder {
    H264 {
        decoder: BaselineH264Decoder,
        nal_len_size: usize,
    },
    Vp8,
}

/// Decoder state is kept per track. Both container writers share the same
/// frame clock and decode preroll, even when audio or subtitle tracks differ.
pub(super) struct PictureEncoder {
    decoder: MkvPictureDecoder,
    encoder: ScheduledH264Encoder,
    _lease: super::BudgetLease,
}

impl PictureEncoder {
    pub(super) fn new(
        video: &mkv::MkvDemuxTrack,
        bitrate: u32,
        policy: &BudgetPolicy,
        topology: ComputeTopology,
        forced_cpu_fallback_reason: Option<String>,
    ) -> R<Self> {
        let is_vp8 = video.codec_id == "V_VP8";
        if !is_vp8 && (video.codec_id != "V_MPEG4/ISO/AVC" || video.codec_private.is_empty()) {
            return Err(format!("Cannot re-encode Matroska video codec {:?}", video.codec_id));
        }
        let frames = u64::from(video.width.max(16)) * u64::from(video.height.max(16));
        let lease = super::acquire_budget(policy, "reencode_mkv", frames.saturating_mul(6))?;
        let decoder = if is_vp8 {
            MkvPictureDecoder::Vp8
        } else {
            let mut avcc = video.codec_private.clone();
            let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
                let n = usize::from((avcc[4] & 3) + 1);
                avcc[4] |= 3;
                n
            } else {
                4
            };
            MkvPictureDecoder::H264 {
                decoder: BaselineH264Decoder::from_avcc(&avcc)?,
                nal_len_size,
            }
        };
        let fps = if video.default_duration_ns > 0 {
            ((1_000_000_000 + video.default_duration_ns / 2) / video.default_duration_ns).max(1) as u32
        } else {
            24
        };
        Ok(Self {
            decoder,
            encoder: ScheduledH264Encoder::new(
                video.width as usize,
                video.height as usize,
                fps,
                bitrate,
                topology,
                forced_cpu_fallback_reason,
            ),
            _lease: lease,
        })
    }

    pub(super) fn config(&self) -> Option<Vec<u8>> {
        self.encoder.avcc_record().map(|s| s.to_vec())
    }

    pub(super) fn is_hardware(&self) -> bool {
        self.encoder.is_hardware()
    }

    pub(super) fn picture(
        &mut self,
        raw: &[u8],
        pts: u64,
        start: u64,
        end: u64,
        first: bool,
    ) -> Result<Vec<EncodedH264Unit>, EncodeStepError> {
        if pts >= end {
            return Ok(Vec::new());
        }
        match &mut self.decoder {
            MkvPictureDecoder::H264 {
                decoder,
                nal_len_size,
            } => {
                let sample = mkv::normalize_video_nal_lengths(raw, *nal_len_size);
                let picture = decoder
                    .decode_avcc_sample(&sample)
                    .map_err(EncodeStepError::Fatal)?;
                if pts < start {
                    return Ok(Vec::new());
                }
                self.encoder
                    .encode_yuv420p(&picture.y, &picture.u, &picture.v, pts - start, first)
            }
            MkvPictureDecoder::Vp8 => {
                if pts < start {
                    return Ok(Vec::new());
                }
                let (_w, _h, y, u, v) = crate::media_pipeline::vp8::decode_vp8_keyframe(raw)
                    .map_err(EncodeStepError::Fatal)?;
                self.encoder.encode_yuv420p(&y, &u, &v, pts - start, first)
            }
        }
    }

    pub(super) fn flush(&mut self) -> Result<Vec<EncodedH264Unit>, EncodeStepError> {
        self.encoder.flush()
    }

    pub(super) fn receipt(&self) -> VideoEncodeReceipt {
        self.encoder.receipt()
    }
}

/// One bounded audio buffer per AAC track, with an independent sample clock.
pub(super) struct SoundEncoder {
    decoder: AacLcStreamDecoder,
    encoder: AacPcmStream,
    samples: Vec<f32>,
    channels: usize,
    first_ms: Option<u64>,
    _lease: super::BudgetLease,
}

impl SoundEncoder {
    pub(super) fn new(track: &mkv::MkvDemuxTrack, bitrate: u32, policy: &BudgetPolicy) -> R<Self> {
        let (rate, channels) = if track.codec_private.is_empty() {
            (track.sample_rate, track.channels)
        } else {
            aac_lc::validate_aac_lc_config(&track.codec_private)?
        };
        let lease = super::acquire_budget(policy, "reencode_audio", u64::from(channels) * 16 * 1024 * 8)?;
        Ok(Self {
            decoder: AacLcStreamDecoder::new(usize::from(channels), rate)?,
            encoder: AacPcmStream::new(crate::media_pipeline::aac::AacEncoder::new(rate, channels, bitrate)),
            channels: usize::from(channels),
            samples: Vec::new(),
            first_ms: None,
            _lease: lease,
        })
    }

    pub(super) fn config(&self) -> Vec<u8> {
        self.encoder.audio_specific_config().to_vec()
    }

    pub(super) fn push(&mut self, out: &mut mkv::MkvWriter, number: u64, pts: u64, raw: &[u8]) -> R<()> {
        self.first_ms.get_or_insert(pts);
        self.decoder.decode_frame(raw, &mut self.samples)?;
        if self.samples.len() >= self.channels * 16 * 1024 {
            self.flush(out, number)?;
        }
        Ok(())
    }

    pub(super) fn flush(&mut self, out: &mut mkv::MkvWriter, number: u64) -> R<()> {
        if self.samples.is_empty() {
            return Ok(());
        }
        let base = self.first_ms.unwrap_or_default();
        for frame in self.encoder.push_f32(&self.samples) {
            out.write_block(number, base + frame.pts_us / 1000, true, &frame.data)?;
        }
        self.samples.clear();
        Ok(())
    }
}

/// The chapters of the recording that fall inside the clip, for callers that
/// build the clip themselves.
pub fn chapters_of(source: &Path, start_ms: u64, end_ms: u64) -> R<Vec<MarkerSpan>> {
    cut::clip_chapters(source, start_ms, end_ms)
}

/// The sound track of a recording, for callers that read the recording.
pub fn sound_tracks(tracks: &[Mp4Track]) -> Vec<&Mp4Track> {
    tracks.iter().filter(|track| track.is_audio()).collect()
}
