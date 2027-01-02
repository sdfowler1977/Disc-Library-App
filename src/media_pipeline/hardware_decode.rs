//! The video decoders a stream is decoded with (H.264 and AV1).
//!
//! Uses the Vulkan Video hardware decoder (`VK_KHR_video_decode_h264` and
//! `VK_KHR_video_decode_av1`) when the Linux driver supports the stream's
//! profile and coded geometry, and falls back deterministically to the
//! pure-Rust multicore CPU decoders (`BaselineH264Decoder` and
//! `SoftwareAv1Decoder`) otherwise. Every decoded frame updates an explicit
//! execution receipt naming the engine and device that actually ran. If
//! hardware decoding fails — whether on the first frame or mid-GOP — software
//! fallback requires an IDR / keyframe anchor (re-seeding from the last anchor
//! or returning a truthful scoped error if none is available) so inter-frame
//! reference state is never corrupted.

use super::av1::SoftwareAv1Decoder;
use super::h264::{BaselineH264Decoder, DecodedYuvFrame};
#[cfg(target_os = "linux")]
use super::h264::{H264FieldOrder, YuvChromaFormat};
#[cfg(any(target_os = "linux", test))]
use disc_os_ffi::vulkan_video::av1::av1_sample_is_keyframe_anchor;
use disc_os_ffi::vulkan_video::av1::{
    parse_av1_sequence_header_for_decode, parse_av1c_sequence_header, Av1DecodeSequence,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Runtime-configurable operational parameters for hardware video decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardwareDecodeConfig {
    /// Master enable for hardware-accelerated video decoding (H.264 / AV1).
    pub enabled: bool,
    /// Enable Vulkan Video AV1 hardware decode (when `enabled` is true).
    pub av1_enabled: bool,
    /// Number of displayed AV1 frames verified against `SoftwareAv1Decoder` at
    /// stream start and after sequence header changes (`0` disables startup verification).
    pub av1_verify_window_frames: u64,
    /// Maximum permitted per-plane Mean Absolute Error (in 8-bit equivalent units;
    /// scaled cleanly for 10/12-bit native verification) between hardware and CPU reference.
    pub av1_verify_max_plane_mae: f64,
}

impl Default for HardwareDecodeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            av1_enabled: true,
            av1_verify_window_frames: 4,
            av1_verify_max_plane_mae: 0.25,
        }
    }
}

static HW_DECODE_ENABLED: AtomicBool = AtomicBool::new(true);
static HW_DECODE_AV1_ENABLED: AtomicBool = AtomicBool::new(true);
static HW_DECODE_AV1_VERIFY_WINDOW: AtomicU64 = AtomicU64::new(4);
static HW_DECODE_AV1_VERIFY_MAX_MAE_BITS: AtomicU64 = AtomicU64::new(0x3FD0_0000_0000_0000); // 0.25f64

/// Read the active runtime hardware decode configuration.
pub fn hardware_decode_config() -> HardwareDecodeConfig {
    HardwareDecodeConfig {
        enabled: HW_DECODE_ENABLED.load(Ordering::Relaxed),
        av1_enabled: HW_DECODE_AV1_ENABLED.load(Ordering::Relaxed),
        av1_verify_window_frames: HW_DECODE_AV1_VERIFY_WINDOW.load(Ordering::Relaxed),
        av1_verify_max_plane_mae: f64::from_bits(
            HW_DECODE_AV1_VERIFY_MAX_MAE_BITS.load(Ordering::Relaxed),
        ),
    }
}

/// Apply updated runtime hardware decode parameters from settings/CLI/RPC/GUI.
pub fn set_hardware_decode_config(cfg: HardwareDecodeConfig) {
    HW_DECODE_ENABLED.store(cfg.enabled, Ordering::Relaxed);
    HW_DECODE_AV1_ENABLED.store(cfg.av1_enabled, Ordering::Relaxed);
    HW_DECODE_AV1_VERIFY_WINDOW.store(cfg.av1_verify_window_frames, Ordering::Relaxed);
    let mae = if cfg.av1_verify_max_plane_mae.is_finite() && cfg.av1_verify_max_plane_mae >= 0.0 {
        cfg.av1_verify_max_plane_mae
    } else {
        0.25
    };
    HW_DECODE_AV1_VERIFY_MAX_MAE_BITS.store(mae.to_bits(), Ordering::Relaxed);
}

/// Fallibly append a compressed access unit / temporal unit to a GOP replay
/// buffer while respecting the active `MemoryPolicy` budget (uncapped in YOLO
/// mode, proportional RAM budget in Standard/Performance, and always fallible).
#[cfg(any(target_os = "linux", test))]
fn try_push_gop_unit(
    history: &mut Vec<Vec<u8>>,
    history_bytes: &mut usize,
    sample: &[u8],
) -> bool {
    let Some(next_bytes) = history_bytes.checked_add(sample.len()) else {
        return false;
    };
    let topology = disc_library::media_pipeline::active_topology(false);
    if !topology.memory.allows(next_bytes as u64) {
        return false;
    }
    if history.try_reserve(1).is_err() {
        return false;
    }
    let mut copy = Vec::new();
    if copy.try_reserve_exact(sample.len()).is_err() {
        return false;
    }
    copy.extend_from_slice(sample);
    history.push(copy);
    *history_bytes = next_bytes;
    true
}

/// Mean Absolute Error between two equal-length 8-bit pixel planes (`255.0` on size mismatch).
#[cfg(any(target_os = "linux", test))]
fn plane_mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    if a.len() != b.len() {
        return 255.0;
    }
    if a.is_empty() {
        return 0.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f64 / a.len() as f64
}

/// Mean Absolute Error between two equal-length high-bit-depth (`u16`) pixel
/// planes normalized to 8-bit equivalent units so thresholds remain consistent
/// across 8-bit, 10-bit, and 12-bit streams while verifying every native LSB.
#[cfg(any(target_os = "linux", test))]
fn plane_mean_abs_diff_u16_scaled(a: &[u16], b: &[u16], bit_depth: u8) -> f64 {
    if a.len() != b.len() {
        return 255.0;
    }
    if a.is_empty() {
        return 0.0;
    }
    let scale = f64::from(1u32 << bit_depth.saturating_sub(8));
    let sum: u64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    (sum as f64 / a.len() as f64) / scale
}

/// Validate decoded frame geometry, chroma layout, and native bit-depth plane lengths.
#[cfg(any(target_os = "linux", test))]
fn validate_decoded_frame_geometry(frame: &DecodedYuvFrame) -> Result<(), String> {
    if frame.width == 0 || frame.height == 0 {
        return Err(format!(
            "invalid decoded frame dimensions {}x{}",
            frame.width, frame.height
        ));
    }
    if !matches!(frame.bit_depth, 8 | 10 | 12 | 16) {
        return Err(format!("invalid decoded frame bit depth {}", frame.bit_depth));
    }
    let expected_y = frame
        .width
        .checked_mul(frame.height)
        .ok_or_else(|| "decoded luma size overflow".to_string())?;
    let (cw, ch) = frame.chroma_dimensions();
    let expected_uv = cw
        .checked_mul(ch)
        .ok_or_else(|| "decoded chroma size overflow".to_string())?;
    if frame.y.len() != expected_y || frame.u.len() != expected_uv || frame.v.len() != expected_uv {
        return Err(format!(
            "decoded plane byte-length mismatch (got Y={}, U={}, V={}, expected Y={expected_y}, UV={expected_uv})",
            frame.y.len(),
            frame.u.len(),
            frame.v.len()
        ));
    }
    if frame.bit_depth > 8 {
        if frame.y16.len() != expected_y
            || frame.u16_plane.len() != expected_uv
            || frame.v16_plane.len() != expected_uv
        {
            return Err(format!(
                "decoded {}-bit native plane length mismatch (got Y16={}, U16={}, V16={}, expected Y={expected_y}, UV={expected_uv})",
                frame.bit_depth,
                frame.y16.len(),
                frame.u16_plane.len(),
                frame.v16_plane.len()
            ));
        }
        let max_sample = if frame.bit_depth >= 16 {
            u16::MAX
        } else {
            (1u16 << frame.bit_depth) - 1
        };
        if frame
            .y16
            .iter()
            .chain(&frame.u16_plane)
            .chain(&frame.v16_plane)
            .any(|&s| s > max_sample)
        {
            return Err(format!(
                "decoded {}-bit native sample exceeds maximum value {max_sample}",
                frame.bit_depth
            ));
        }
    }
    Ok(())
}

/// The execution engine that decoded a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeEngine {
    /// Linux Vulkan Video H.264 hardware decode queue.
    VulkanVideoH264,
    /// Pure-Rust CPU H.264 decoder (`BaselineH264Decoder`).
    SoftwareH264,
    /// Linux Vulkan Video AV1 hardware decode queue.
    VulkanVideoAv1,
    /// Pure-Rust multicore CPU AV1 decoder (`SoftwareAv1Decoder`).
    SoftwareAv1,
}

impl DecodeEngine {
    /// Human-readable engine name for execution receipts.
    pub const fn label(self) -> &'static str {
        match self {
            Self::VulkanVideoH264 => "Vulkan Video H.264",
            Self::SoftwareH264 => "Pure-Rust H.264",
            Self::VulkanVideoAv1 => "Vulkan Video AV1",
            Self::SoftwareAv1 => "Pure-Rust Multicore AV1",
        }
    }
}

/// Truthful execution receipt recording which decode engine actually ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeExecutionReceipt {
    /// Engine that produced the most recently decoded frame, if any.
    pub last_engine: Option<DecodeEngine>,
    /// Physical hardware device name when Vulkan Video opened.
    pub device_name: Option<String>,
    /// Count of frames actually decoded on the hardware decode queue.
    pub hardware_frames: u64,
    /// Count of frames decoded on the pure-Rust CPU decoder.
    pub software_frames: u64,
    /// Diagnostic reason if hardware decode was unavailable or fell back.
    pub fallback_reason: Option<String>,
}

/// Execution receipt returned by [`live_decode_probe`] or
/// [`live_av1_decode_probe`] after running a real multi-frame decode on Vulkan
/// Video hardware and verifying Y/U/V pixels against the pure-Rust reference
/// decoder.
#[derive(Clone, Debug)]
pub struct HardwareDecodeProbeReceipt {
    pub decoder: &'static str,
    pub device: String,
    pub codec: &'static str,
    pub width: u32,
    pub height: u32,
    pub frames_decoded: usize,
    pub mad_y: f64,
    pub mad_u: f64,
    pub mad_v: f64,
    pub pixel_verified: bool,
    pub elapsed_ms: f64,
}

/// Return true if an AVCC (4-byte big-endian length-prefixed) or Annex-B sample
/// contains an H.264 IDR slice NAL unit (NAL unit type 5).
pub fn sample_contains_idr(sample: &[u8]) -> bool {
    let mut at = 0usize;
    let mut parsed_avcc = false;
    while at + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[at],
            sample[at + 1],
            sample[at + 2],
            sample[at + 3],
        ]) as usize;
        if len == 0 || at + 4 + len > sample.len() {
            break;
        }
        parsed_avcc = true;
        if (sample[at + 4] & 0x1F) == 5 {
            return true;
        }
        at += 4 + len;
    }
    if parsed_avcc && at == sample.len() {
        return false;
    }
    disc_os_ffi::h264_annexb::split_annex_b_nalus(sample)
        .iter()
        .any(|nal| !nal.is_empty() && (nal[0] & 0x1F) == 5)
}

/// The decoder an H.264 stream is decoded with.
pub struct VideoDecoder {
    software: BaselineH264Decoder,
    #[cfg(any(target_os = "linux", test))]
    avcc_config: Vec<u8>,
    #[cfg(any(target_os = "linux", test))]
    gop_history: Vec<Vec<u8>>,
    #[cfg(any(target_os = "linux", test))]
    gop_history_bytes: usize,
    #[cfg(any(target_os = "linux", test))]
    has_idr_anchor: bool,
    last_engine: Option<DecodeEngine>,
    hardware_frames: u64,
    software_frames: u64,
    fallback_reason: Option<String>,
    device_name: Option<String>,
    #[cfg(target_os = "linux")]
    hardware: Option<disc_os_ffi::vulkan_video::VulkanVideoDecoder>,
    #[cfg(target_os = "linux")]
    parameter_sets: disc_os_ffi::vulkan_video::h264::H264ParameterSets,
}

impl VideoDecoder {
    /// Open the decoder for an H.264 stream from its `avcC` configuration record.
    pub fn from_avcc(config: &[u8]) -> Result<Self, String> {
        let software = BaselineH264Decoder::from_avcc(config)?;
        #[cfg(target_os = "linux")]
        let (hardware, parameter_sets, device_name, fallback_reason) = {
            let parameter_sets = match configuration_parameter_sets(config) {
                Some(units) => {
                    let borrowed: Vec<&[u8]> = units.iter().map(|unit| unit.as_slice()).collect();
                    disc_os_ffi::vulkan_video::h264::parse_parameter_sets(&borrowed)
                        .unwrap_or_default()
                }
                None => disc_os_ffi::vulkan_video::h264::H264ParameterSets::default(),
            };
            if !hardware_decode_config().enabled {
                (
                    None,
                    parameter_sets,
                    None,
                    Some("Hardware video decode disabled by runtime configuration".to_owned()),
                )
            } else {
                let coded = parameter_sets.coded_size();
                let shown = (software.width() as u32, software.height() as u32);
                match coded {
                    Some(size) if size == shown => {
                        match disc_os_ffi::vulkan_video::VulkanVideoDecoder::open(
                            disc_os_ffi::media_linux::VideoCodec::H264,
                            size.0,
                            size.1,
                            &parameter_sets,
                        ) {
                            Ok(hw) => {
                                let name = hw.device_name().to_owned();
                                (Some(hw), parameter_sets, Some(name), None)
                            }
                            Err(reason) => (None, parameter_sets, None, Some(reason)),
                        }
                    }
                    Some(size) => (
                        None,
                        parameter_sets,
                        None,
                        Some(format!(
                            "Stream has frame cropping ({}x{} coded vs {}x{} display); using software decoder",
                            size.0, size.1, shown.0, shown.1
                        )),
                    ),
                    None => (
                        None,
                        parameter_sets,
                        None,
                        Some("Stream avcC record carries no parseable H.264 SPS".to_owned()),
                    ),
                }
            }
        };
        #[cfg(not(target_os = "linux"))]
        let (device_name, fallback_reason) = (
            None,
            Some("This platform carries no Vulkan Video hardware decoder".to_owned()),
        );
        Ok(Self {
            software,
            #[cfg(any(target_os = "linux", test))]
            avcc_config: config.to_vec(),
            #[cfg(any(target_os = "linux", test))]
            gop_history: Vec::new(),
            #[cfg(any(target_os = "linux", test))]
            gop_history_bytes: 0,
            #[cfg(any(target_os = "linux", test))]
            has_idr_anchor: false,
            last_engine: None,
            hardware_frames: 0,
            software_frames: 0,
            fallback_reason,
            device_name,
            #[cfg(target_os = "linux")]
            hardware,
            #[cfg(target_os = "linux")]
            parameter_sets,
        })
    }

    /// Whether the machine's hardware decoder is currently active for this stream.
    pub fn uses_hardware(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.hardware.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// The engine that decoded the most recent frame, if any.
    pub fn last_engine(&self) -> Option<DecodeEngine> {
        self.last_engine
    }

    /// Current execution receipt naming engine, hardware device, frame counts,
    /// and any fallback reason.
    pub fn receipt(&self) -> DecodeExecutionReceipt {
        DecodeExecutionReceipt {
            last_engine: self.last_engine,
            device_name: self.device_name.clone(),
            hardware_frames: self.hardware_frames,
            software_frames: self.software_frames,
            fallback_reason: self.fallback_reason.clone(),
        }
    }

    /// Record a sample into the GOP replay buffer while hardware decode is
    /// running so a later fallback can re-seed the software decoder from the
    /// most recent IDR. Uses active memory policy and fallible allocation with
    /// no artificial frame-count cap.
    #[cfg(any(target_os = "linux", test))]
    fn record_gop_sample(&mut self, sample: &[u8]) {
        if sample_contains_idr(sample) {
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_idr_anchor =
                try_push_gop_unit(&mut self.gop_history, &mut self.gop_history_bytes, sample);
        } else if self.has_idr_anchor
            && !try_push_gop_unit(&mut self.gop_history, &mut self.gop_history_bytes, sample)
        {
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_idr_anchor = false;
        }
    }

    /// Re-seed `self.software` when hardware decoding fails so the software DPB
    /// matches the exact reference state before `failed_sample`.
    ///
    /// Both initial-frame (`hardware_frames == 0`) and mid-GOP failures require
    /// either `failed_sample` itself to carry an IDR anchor or a recorded IDR
    /// GOP history to replay; an unanchored non-IDR sample returns a scoped
    /// error rather than feeding missing reference state to a fresh decoder.
    #[cfg(any(target_os = "linux", test))]
    fn reseed_software_after_hw_failure(
        &mut self,
        failed_sample: &[u8],
        hw_err: &str,
    ) -> Result<(), String> {
        self.fallback_reason = Some(hw_err.to_owned());
        if sample_contains_idr(failed_sample) {
            self.software = BaselineH264Decoder::from_avcc(&self.avcc_config)?;
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_idr_anchor = false;
            return Ok(());
        }
        if self.has_idr_anchor && !self.gop_history.is_empty() {
            let mut reseeded = BaselineH264Decoder::from_avcc(&self.avcc_config)?;
            for prior in &self.gop_history {
                reseeded.decode_avcc_sample(prior)?;
            }
            self.software = reseeded;
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_idr_anchor = false;
            return Ok(());
        }
        if self.hardware_frames == 0 {
            return Err(format!(
                "Hardware H.264 decode failed on initial non-IDR access unit ({hw_err}) without an IDR anchor to seed software reference state"
            ));
        }
        Err(format!(
            "Hardware H.264 decode failed mid-GOP ({hw_err}) without an IDR anchor to re-seed software reference state"
        ))
    }

    /// Decode one access unit into a picture.
    ///
    /// Uses Vulkan Video hardware when open. If a hardware decode error occurs,
    /// drops hardware, re-seeds the software decoder from the last IDR so its
    /// reference state is valid (or returns an explicit error if no IDR anchor
    /// exists), and decodes the sample with the software decoder.
    #[cfg(target_os = "linux")]
    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<DecodedYuvFrame, String> {
        if let Some(decoder) = self.hardware.as_mut() {
            match decoder.decode(sample, &self.parameter_sets) {
                Ok(picture) => {
                    self.hardware_frames += 1;
                    self.last_engine = Some(DecodeEngine::VulkanVideoH264);
                    self.record_gop_sample(sample);
                    return Ok(DecodedYuvFrame {
                        width: picture.width as usize,
                        height: picture.height as usize,
                        bit_depth: picture.bit_depth,
                        chroma_format: YuvChromaFormat::from_subsampling(
                            picture.mono_chrome,
                            picture.subsampling_x,
                            picture.subsampling_y,
                        ),
                        y: picture.y,
                        u: picture.u,
                        v: picture.v,
                        y16: picture.y16,
                        u16_plane: picture.u16_plane,
                        v16_plane: picture.v16_plane,
                        field_order: H264FieldOrder::Progressive,
                        high_bit_depth: None,
                    });
                }
                Err(hw_err) => {
                    self.hardware = None;
                    self.reseed_software_after_hw_failure(sample, &hw_err)?;
                }
            }
        }
        let frame = self.software.decode_avcc_sample(sample)?;
        self.software_frames += 1;
        self.last_engine = Some(DecodeEngine::SoftwareH264);
        Ok(frame)
    }

    /// Decode one access unit into a picture.
    #[cfg(not(target_os = "linux"))]
    pub fn decode_avcc_sample(&mut self, sample: &[u8]) -> Result<DecodedYuvFrame, String> {
        let frame = self.software.decode_avcc_sample(sample)?;
        self.software_frames += 1;
        self.last_engine = Some(DecodeEngine::SoftwareH264);
        Ok(frame)
    }

    /// Decode one access unit and return only its cropped 8-bit luma plane,
    /// skipping chroma reconstruction and deblocking on the CPU path.
    pub fn decode_avcc_sample_luma(
        &mut self,
        sample: &[u8],
    ) -> Result<(Vec<u8>, usize, usize), String> {
        if self.uses_hardware() {
            let frame = self.decode_avcc_sample(sample)?;
            return Ok((frame.y, frame.width, frame.height));
        }
        let out = self.software.decode_avcc_sample_luma(sample)?;
        self.software_frames += 1;
        self.last_engine = Some(DecodeEngine::SoftwareH264);
        Ok(out)
    }

    /// Decode one access unit solely to verify stream integrity without
    /// returning pixel buffers.
    pub fn decode_avcc_sample_checked(&mut self, sample: &[u8]) -> Result<(), String> {
        if self.uses_hardware() {
            return self.decode_avcc_sample(sample).map(|_| ());
        }
        self.software.decode_avcc_sample_checked(sample)?;
        self.software_frames += 1;
        self.last_engine = Some(DecodeEngine::SoftwareH264);
        Ok(())
    }
}

/// The decoder an AV1 stream is decoded with (`VK_KHR_video_decode_av1` when
/// available on Linux, with truthful multicore CPU fallback via
/// `SoftwareAv1Decoder`).
pub struct Av1VideoDecoder {
    software: SoftwareAv1Decoder,
    sequence: Av1DecodeSequence,
    #[cfg(any(target_os = "linux", test))]
    gop_history: Vec<Vec<u8>>,
    #[cfg(any(target_os = "linux", test))]
    gop_history_bytes: usize,
    #[cfg(any(target_os = "linux", test))]
    has_keyframe_anchor: bool,
    #[cfg(any(target_os = "linux", test))]
    hw_verified_frames: u64,
    #[cfg(any(target_os = "linux", test))]
    sw_in_sync: bool,
    last_engine: Option<DecodeEngine>,
    hardware_frames: u64,
    software_frames: u64,
    fallback_reason: Option<String>,
    device_name: Option<String>,
    #[cfg(target_os = "linux")]
    hardware: Option<disc_os_ffi::vulkan_video::VulkanVideoDecoder>,
}

impl Av1VideoDecoder {
    /// Open an AV1 decoder from an ISO/IEC 14496-15 `av1C` configuration record.
    pub fn from_av1c(av1c: &[u8]) -> Result<Self, String> {
        let seq = parse_av1c_sequence_header(av1c)?;
        Self::from_sequence(seq)
    }

    /// Open an AV1 decoder from an OBU byte stream carrying `OBU_SEQUENCE_HEADER`.
    pub fn from_sequence_obu(obu: &[u8]) -> Result<Self, String> {
        let seq = parse_av1_sequence_header_for_decode(obu)?;
        Self::from_sequence(seq)
    }

    /// Open an AV1 decoder from a parsed [`Av1DecodeSequence`].
    pub fn from_sequence(sequence: Av1DecodeSequence) -> Result<Self, String> {
        let software = SoftwareAv1Decoder::from_sequence(sequence.clone())?;
        #[cfg(target_os = "linux")]
        let (hardware, device_name, fallback_reason) = {
            let cfg = hardware_decode_config();
            if !cfg.enabled || !cfg.av1_enabled {
                (
                    None,
                    None,
                    Some("Hardware AV1 video decode disabled by runtime configuration".to_owned()),
                )
            } else {
                match disc_os_ffi::vulkan_video::VulkanVideoDecoder::open_av1(&sequence) {
                    Ok(hw) => {
                        let name = hw.device_name().to_owned();
                        (Some(hw), Some(name), None)
                    }
                    Err(reason) => (None, None, Some(reason)),
                }
            }
        };
        #[cfg(not(target_os = "linux"))]
        let (device_name, fallback_reason) = (
            None,
            Some("This platform carries no Vulkan Video AV1 hardware decoder".to_owned()),
        );
        Ok(Self {
            software,
            sequence,
            #[cfg(any(target_os = "linux", test))]
            gop_history: Vec::new(),
            #[cfg(any(target_os = "linux", test))]
            gop_history_bytes: 0,
            #[cfg(any(target_os = "linux", test))]
            has_keyframe_anchor: false,
            #[cfg(any(target_os = "linux", test))]
            hw_verified_frames: 0,
            #[cfg(any(target_os = "linux", test))]
            sw_in_sync: false,
            last_engine: None,
            hardware_frames: 0,
            software_frames: 0,
            fallback_reason,
            device_name,
            #[cfg(target_os = "linux")]
            hardware,
        })
    }

    /// Whether Vulkan Video AV1 hardware decode is currently active.
    pub fn uses_hardware(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.hardware.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// The engine that decoded the most recent AV1 frame, if any.
    pub fn last_engine(&self) -> Option<DecodeEngine> {
        self.last_engine
    }

    /// Current truthful execution receipt naming engine, hardware device,
    /// frame counts, and any fallback reason.
    pub fn receipt(&self) -> DecodeExecutionReceipt {
        DecodeExecutionReceipt {
            last_engine: self.last_engine,
            device_name: self.device_name.clone(),
            hardware_frames: self.hardware_frames,
            software_frames: self.software_frames,
            fallback_reason: self.fallback_reason.clone(),
        }
    }

    /// Coded sequence geometry.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.sequence.width as usize, self.sequence.height as usize)
    }

    #[cfg(any(target_os = "linux", test))]
    fn record_gop_temporal_unit(&mut self, temporal_unit: &[u8]) {
        if av1_sample_is_keyframe_anchor(temporal_unit, &self.sequence) {
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_keyframe_anchor = try_push_gop_unit(
                &mut self.gop_history,
                &mut self.gop_history_bytes,
                temporal_unit,
            );
        } else if self.has_keyframe_anchor
            && !try_push_gop_unit(
                &mut self.gop_history,
                &mut self.gop_history_bytes,
                temporal_unit,
            )
        {
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_keyframe_anchor = false;
        }
    }

    #[cfg(any(target_os = "linux", test))]
    fn reseed_software_after_hw_failure(
        &mut self,
        failed_tu: &[u8],
        hw_err: &str,
    ) -> Result<(), String> {
        self.fallback_reason = Some(hw_err.to_owned());
        if self.sw_in_sync && self.has_keyframe_anchor {
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_keyframe_anchor = false;
            return Ok(());
        }
        if av1_sample_is_keyframe_anchor(failed_tu, &self.sequence) {
            self.software = SoftwareAv1Decoder::from_sequence(self.sequence.clone())?;
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_keyframe_anchor = false;
            self.sw_in_sync = true;
            return Ok(());
        }
        if self.has_keyframe_anchor && !self.gop_history.is_empty() {
            let mut reseeded = SoftwareAv1Decoder::from_sequence(self.sequence.clone())?;
            for prior in &self.gop_history {
                let _ = reseeded.decode_temporal_unit(prior)?;
            }
            self.software = reseeded;
            self.gop_history.clear();
            self.gop_history_bytes = 0;
            self.has_keyframe_anchor = false;
            self.sw_in_sync = true;
            return Ok(());
        }
        if self.hardware_frames == 0 {
            return Err(format!(
                "Hardware AV1 decode failed on initial non-keyframe temporal unit ({hw_err}) without a keyframe anchor to seed software reference state"
            ));
        }
        Err(format!(
            "Hardware AV1 decode failed mid-GOP ({hw_err}) without a keyframe anchor to re-seed software reference state"
        ))
    }

    /// Verify Vulkan Video AV1 hardware output for structural integrity and
    /// (during the startup / post-sequence-header verification window) pixel
    /// agreement against `SoftwareAv1Decoder`. On any divergence or invalid
    /// output, drops the hardware session, records a truthful fallback reason,
    /// and returns the verified CPU frames instead of corrupt hardware output.
    #[cfg(any(target_os = "linux", test))]
    fn accept_or_fallback_hw_frames(
        &mut self,
        temporal_unit: &[u8],
        hw_frames: Vec<DecodedYuvFrame>,
    ) -> Result<Vec<DecodedYuvFrame>, String> {
        if let Ok(inband_seq) = parse_av1_sequence_header_for_decode(temporal_unit) {
            if inband_seq.header.obu != self.sequence.header.obu {
                self.sequence = inband_seq;
                self.hw_verified_frames = 0;
            }
        }

        for frame in &hw_frames {
            if let Err(geom_err) = validate_decoded_frame_geometry(frame) {
                #[cfg(target_os = "linux")]
                {
                    self.hardware = None;
                }
                let reason = format!(
                    "Vulkan Video AV1 produced invalid frame geometry ({geom_err}); fell back to pure-Rust CPU AV1 decoder"
                );
                self.reseed_software_after_hw_failure(temporal_unit, &reason)?;
                let sw_frames = self.software.decode_temporal_unit(temporal_unit)?;
                self.software_frames += sw_frames.len() as u64;
                self.last_engine = Some(DecodeEngine::SoftwareAv1);
                return Ok(sw_frames);
            }
        }

        let cfg = hardware_decode_config();
        if self.hw_verified_frames < cfg.av1_verify_window_frames {
            if !self.sw_in_sync {
                if av1_sample_is_keyframe_anchor(temporal_unit, &self.sequence) {
                    if let Ok(fresh) = SoftwareAv1Decoder::from_sequence(self.sequence.clone()) {
                        self.software = fresh;
                        self.sw_in_sync = true;
                    }
                } else if self.has_keyframe_anchor && !self.gop_history.is_empty() {
                    if let Ok(mut reseeded) =
                        SoftwareAv1Decoder::from_sequence(self.sequence.clone())
                    {
                        let mut ok = true;
                        for prior in &self.gop_history {
                            if reseeded.decode_temporal_unit(prior).is_err() {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            self.software = reseeded;
                            self.sw_in_sync = true;
                        }
                    }
                }
            }

            if self.sw_in_sync {
                match self.software.decode_temporal_unit(temporal_unit) {
                    Ok(sw_frames) => {
                        let mut divergence: Option<String> = None;
                        if hw_frames.len() != sw_frames.len() {
                            divergence = Some(format!(
                                "frame count mismatch (hw={} vs cpu={})",
                                hw_frames.len(),
                                sw_frames.len()
                            ));
                        } else {
                            let max_mae = cfg.av1_verify_max_plane_mae;
                            for (idx, (hw, sw)) in
                                hw_frames.iter().zip(sw_frames.iter()).enumerate()
                            {
                                if hw.width != sw.width
                                    || hw.height != sw.height
                                    || hw.bit_depth != sw.bit_depth
                                    || hw.chroma_format != sw.chroma_format
                                {
                                    divergence = Some(format!(
                                        "frame {idx} format mismatch (hw={}x{} {}-bit {:?} vs cpu={}x{} {}-bit {:?})",
                                        hw.width,
                                        hw.height,
                                        hw.bit_depth,
                                        hw.chroma_format,
                                        sw.width,
                                        sw.height,
                                        sw.bit_depth,
                                        sw.chroma_format
                                    ));
                                    break;
                                }
                                let (mae_y, mae_u, mae_v) = if hw.is_high_bit_depth() {
                                    (
                                        plane_mean_abs_diff_u16_scaled(
                                            &hw.y16,
                                            &sw.y16,
                                            hw.bit_depth,
                                        ),
                                        plane_mean_abs_diff_u16_scaled(
                                            &hw.u16_plane,
                                            &sw.u16_plane,
                                            hw.bit_depth,
                                        ),
                                        plane_mean_abs_diff_u16_scaled(
                                            &hw.v16_plane,
                                            &sw.v16_plane,
                                            hw.bit_depth,
                                        ),
                                    )
                                } else {
                                    (
                                        plane_mean_abs_diff(&hw.y, &sw.y),
                                        plane_mean_abs_diff(&hw.u, &sw.u),
                                        plane_mean_abs_diff(&hw.v, &sw.v),
                                    )
                                };
                                if mae_y > max_mae || mae_u > max_mae || mae_v > max_mae {
                                    divergence = Some(format!(
                                        "frame {idx} pixel divergence (MAE Y={mae_y:.3}, U={mae_u:.3}, V={mae_v:.3}, limit={max_mae:.2})"
                                    ));
                                    break;
                                }
                            }
                        }

                        if let Some(detail) = divergence {
                            #[cfg(target_os = "linux")]
                            {
                                self.hardware = None;
                            }
                            self.fallback_reason = Some(format!(
                                "Vulkan Video AV1 output diverged from CPU reference ({detail}); fell back to pure-Rust CPU AV1 decoder"
                            ));
                            self.gop_history.clear();
                            self.gop_history_bytes = 0;
                            self.has_keyframe_anchor = false;
                            self.software_frames += sw_frames.len() as u64;
                            self.last_engine = Some(DecodeEngine::SoftwareAv1);
                            return Ok(sw_frames);
                        }

                        self.hw_verified_frames += hw_frames.len() as u64;
                    }
                    Err(_) => {
                        // Hardware decoded a feature the CPU verifier cannot yet compare
                        // (e.g. super-resolution or film-grain synthesis); preserve the
                        // structurally valid hardware output.
                        self.sw_in_sync = false;
                    }
                }
            }
        } else {
            self.sw_in_sync = false;
        }

        self.hardware_frames += hw_frames.len() as u64;
        self.last_engine = Some(DecodeEngine::VulkanVideoAv1);
        self.record_gop_temporal_unit(temporal_unit);
        Ok(hw_frames)
    }

    /// Decode one AV1 temporal unit and return every displayed frame in order.
    #[cfg(target_os = "linux")]
    pub fn decode_temporal_unit(
        &mut self,
        temporal_unit: &[u8],
    ) -> Result<Vec<DecodedYuvFrame>, String> {
        if let Some(decoder) = self.hardware.as_mut() {
            match decoder.decode_av1(temporal_unit) {
                Ok(pictures) => {
                    let frames: Vec<DecodedYuvFrame> = pictures
                        .into_iter()
                        .map(|p| DecodedYuvFrame {
                            width: p.width as usize,
                            height: p.height as usize,
                            bit_depth: p.bit_depth,
                            chroma_format: YuvChromaFormat::from_subsampling(
                                p.mono_chrome,
                                p.subsampling_x,
                                p.subsampling_y,
                            ),
                            y: p.y,
                            u: p.u,
                            v: p.v,
                            y16: p.y16,
                            u16_plane: p.u16_plane,
                            v16_plane: p.v16_plane,
                            field_order: H264FieldOrder::Progressive,
                            high_bit_depth: None,
                        })
                        .collect();
                    return self.accept_or_fallback_hw_frames(temporal_unit, frames);
                }
                Err(hw_err) => {
                    self.hardware = None;
                    self.reseed_software_after_hw_failure(temporal_unit, &hw_err)?;
                }
            }
        }
        let frames = self.software.decode_temporal_unit(temporal_unit)?;
        self.software_frames += frames.len() as u64;
        self.last_engine = Some(DecodeEngine::SoftwareAv1);
        Ok(frames)
    }

    /// Decode one AV1 temporal unit and return every displayed frame in order.
    #[cfg(not(target_os = "linux"))]
    pub fn decode_temporal_unit(
        &mut self,
        temporal_unit: &[u8],
    ) -> Result<Vec<DecodedYuvFrame>, String> {
        let frames = self.software.decode_temporal_unit(temporal_unit)?;
        self.software_frames += frames.len() as u64;
        self.last_engine = Some(DecodeEngine::SoftwareAv1);
        Ok(frames)
    }

    /// Decode one AV1 temporal unit solely to verify integrity and return how
    /// many displayed frames were emitted.
    pub fn decode_temporal_unit_checked(&mut self, temporal_unit: &[u8]) -> Result<usize, String> {
        self.decode_temporal_unit(temporal_unit).map(|f| f.len())
    }
}

/// Run a live multi-frame H.264 hardware decode probe (IDR -> P -> IDR) on the
/// Vulkan Video decode queue and verify every decoded Y, U, and V plane
/// against the pure-Rust `BaselineH264Decoder`.
pub fn live_decode_probe() -> Result<HardwareDecodeProbeReceipt, String> {
    #[cfg(target_os = "linux")]
    {
        use super::compute::ComputeTopology;
        use super::h264::RealH264Encoder;
        use super::types::MemoryPolicy;
        use std::time::Instant;

        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 30, 800);
        let avcc = enc.avcc_record();
        let units = configuration_parameter_sets(&avcc)
            .ok_or("Synthetic H.264 avcC record carries no parameter sets")?;
        let borrowed: Vec<&[u8]> = units.iter().map(|unit| unit.as_slice()).collect();
        let sets = disc_os_ffi::vulkan_video::h264::parse_parameter_sets(&borrowed)?;

        let started = Instant::now();
        let mut hw = disc_os_ffi::vulkan_video::VulkanVideoDecoder::open(
            disc_os_ffi::media_linux::VideoCodec::H264,
            w as u32,
            h as u32,
            &sets,
        )?;
        let mut sw = BaselineH264Decoder::from_avcc(&avcc)?;

        let make_yuv = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; w * h];
            for row in 0..h {
                for col in 0..w {
                    let bar = ((col + shift * 8) % 32) < 10;
                    y[row * w + col] = if bar {
                        200
                    } else {
                        (32 + ((col * 2 + row + shift * 5) % 180)) as u8
                    };
                }
            }
            let cw = w / 2;
            let ch = h / 2;
            let mut u = vec![0u8; cw * ch];
            let mut v = vec![0u8; cw * ch];
            for row in 0..ch {
                for col in 0..cw {
                    u[row * cw + col] = (64 + ((col * 2 + shift * 9) % 128)) as u8;
                    v[row * cw + col] = (192 - ((row * 2 + shift * 7) % 128)) as u8;
                }
            }
            (y, u, v)
        };

        let plan = [(0usize, true), (1usize, false), (2usize, true)];
        let mut max_mad_y = 0.0f64;
        let mut max_mad_u = 0.0f64;
        let mut max_mad_v = 0.0f64;

        let plane_mad = |a: &[u8], b: &[u8]| -> f64 {
            if a.len() != b.len() || a.is_empty() {
                return 255.0;
            }
            let sum: u64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| u64::from(x.abs_diff(y)))
                .sum();
            sum as f64 / a.len() as f64
        };

        for (idx, &(shift, keyframe)) in plan.iter().enumerate() {
            let (y, u, v) = make_yuv(shift);
            let pts_us = idx as u64 * 33_333;
            let (encoded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, pts_us, keyframe);
            let hw_pic = hw.decode(&encoded.avcc_sample, &sets)?;
            let sw_pic = sw.decode_avcc_sample(&encoded.avcc_sample)?;
            if hw_pic.width as usize != w || hw_pic.height as usize != h {
                return Err(format!(
                    "Vulkan Video H.264 returned unexpected size {}x{} (expected {w}x{h})",
                    hw_pic.width, hw_pic.height
                ));
            }
            max_mad_y = max_mad_y.max(plane_mad(&hw_pic.y, &sw_pic.y));
            max_mad_u = max_mad_u.max(plane_mad(&hw_pic.u, &sw_pic.u));
            max_mad_v = max_mad_v.max(plane_mad(&hw_pic.v, &sw_pic.v));
        }

        let elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        let pixel_verified = max_mad_y <= 2.0 && max_mad_u <= 2.0 && max_mad_v <= 2.0;
        if !pixel_verified {
            return Err(format!(
                "Vulkan Video H.264 decoded pixels diverged from reference (MAD Y={max_mad_y:.2}, U={max_mad_u:.2}, V={max_mad_v:.2})"
            ));
        }

        Ok(HardwareDecodeProbeReceipt {
            decoder: DecodeEngine::VulkanVideoH264.label(),
            device: hw.device_name().to_owned(),
            codec: "H.264",
            width: w as u32,
            height: h as u32,
            frames_decoded: plan.len(),
            mad_y: (max_mad_y * 1000.0).round() / 1000.0,
            mad_u: (max_mad_u * 1000.0).round() / 1000.0,
            mad_v: (max_mad_v * 1000.0).round() / 1000.0,
            pixel_verified,
            elapsed_ms,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("this platform carries no hardware video decoder".to_owned())
    }
}

/// Default dimensions used by [`live_av1_decode_probe`]. `128x128` satisfies
/// hardware AV1 minimum coded-extent bounds (e.g. `128x128..8192x8192`) while
/// still exercising 2-tile (`64x128` x 2) decode.
pub const AV1_LIVE_PROBE_DEFAULT_SIZE: (usize, usize) = (128, 128);

/// Run a live multi-frame AV1 hardware decode probe (2-tile KEY -> hidden INTER
/// -> INTER -> `show_existing_frame`) on `VK_KHR_video_decode_av1` at the
/// default `128x128` geometry and verify every decoded Y, U, and V plane
/// against `SoftwareAv1Decoder`.
pub fn live_av1_decode_probe() -> Result<HardwareDecodeProbeReceipt, String> {
    live_av1_decode_probe_with_size(
        AV1_LIVE_PROBE_DEFAULT_SIZE.0,
        AV1_LIVE_PROBE_DEFAULT_SIZE.1,
    )
}

/// Run a live multi-frame AV1 hardware decode probe at an explicit coded size
/// (multiples of 16, at least `128x128` recommended for desktop GPUs).
pub fn live_av1_decode_probe_with_size(
    width: usize,
    height: usize,
) -> Result<HardwareDecodeProbeReceipt, String> {
    #[cfg(target_os = "linux")]
    {
        use super::av1::RealAv1Encoder;
        use std::time::Instant;

        let (w, h) = (width.max(16) & !15, height.max(16) & !15);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let seq = parse_av1_sequence_header_for_decode(enc.sequence_header_obu())?;

        let started = Instant::now();
        let mut hw = disc_os_ffi::vulkan_video::VulkanVideoDecoder::open_av1(&seq)?;
        let mut sw = SoftwareAv1Decoder::from_sequence(seq)?;

        let make_yuv = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; w * h];
            for row in 0..h {
                for col in 0..w {
                    y[row * w + col] = (32 + ((col * 2 + row + shift * 9) % 180)) as u8;
                }
            }
            let cw = w / 2;
            let ch = h / 2;
            let mut u = vec![0u8; cw * ch];
            let mut v = vec![0u8; cw * ch];
            for row in 0..ch {
                for col in 0..cw {
                    u[row * cw + col] = (72 + ((col * 2 + shift * 7) % 110)) as u8;
                    v[row * cw + col] = (188 - ((row * 2 + shift * 5) % 110)) as u8;
                }
            }
            (y, u, v)
        };

        let (y0, u0, v0) = make_yuv(0);
        let (y1, u1, v1) = make_yuv(1);
        let (y2, u2, v2) = make_yuv(2);
        let tus = vec![
            enc.encode_yuv420p(&y0, &u0, &v0, true, true, 0xFF)?,
            enc.encode_yuv420p(&y1, &u1, &v1, false, false, 1 << 2)?,
            enc.encode_yuv420p(&y2, &u2, &v2, false, true, 1 << 1)?,
            enc.encode_show_existing_frame(2),
        ];

        let plane_mad = |a: &[u8], b: &[u8]| -> f64 {
            if a.len() != b.len() || a.is_empty() {
                return 255.0;
            }
            let sum: u64 = a
                .iter()
                .zip(b.iter())
                .map(|(&x, &y)| u64::from(x.abs_diff(y)))
                .sum();
            sum as f64 / a.len() as f64
        };

        let mut max_mad_y = 0.0f64;
        let mut max_mad_u = 0.0f64;
        let mut max_mad_v = 0.0f64;
        let mut total_frames = 0usize;

        for tu in &tus {
            let hw_pics = hw.decode_av1(tu)?;
            let sw_pics = sw.decode_temporal_unit(tu)?;
            if hw_pics.len() != sw_pics.len() {
                return Err(format!(
                    "Vulkan Video AV1 emitted {} frames vs {} from reference",
                    hw_pics.len(),
                    sw_pics.len()
                ));
            }
            for (hp, sp) in hw_pics.iter().zip(sw_pics.iter()) {
                if hp.width as usize != w || hp.height as usize != h {
                    return Err(format!(
                        "Vulkan Video AV1 returned unexpected size {}x{} (expected {w}x{h})",
                        hp.width, hp.height
                    ));
                }
                max_mad_y = max_mad_y.max(plane_mad(&hp.y, &sp.y));
                max_mad_u = max_mad_u.max(plane_mad(&hp.u, &sp.u));
                max_mad_v = max_mad_v.max(plane_mad(&hp.v, &sp.v));
                total_frames += 1;
            }
        }

        let elapsed_ms = (started.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        let pixel_verified = max_mad_y <= 2.0 && max_mad_u <= 2.0 && max_mad_v <= 2.0;
        if !pixel_verified {
            return Err(format!(
                "Vulkan Video AV1 decoded pixels diverged from reference (MAD Y={max_mad_y:.2}, U={max_mad_u:.2}, V={max_mad_v:.2})"
            ));
        }

        Ok(HardwareDecodeProbeReceipt {
            decoder: DecodeEngine::VulkanVideoAv1.label(),
            device: hw.device_name().to_owned(),
            codec: "AV1",
            width: w as u32,
            height: h as u32,
            frames_decoded: total_frames,
            mad_y: (max_mad_y * 1000.0).round() / 1000.0,
            mad_u: (max_mad_u * 1000.0).round() / 1000.0,
            mad_v: (max_mad_v * 1000.0).round() / 1000.0,
            pixel_verified,
            elapsed_ms,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (width, height);
        Err("this platform carries no hardware video decoder".to_owned())
    }
}

/// Run the live hardware decoder probe and return a human-readable summary.
pub fn open_probe() -> Result<String, String> {
    let receipt = live_decode_probe()?;
    Ok(format!("{} ({})", receipt.decoder, receipt.device))
}

/// The parameter sets an AVC configuration record carries.
pub fn configuration_parameter_sets(config: &[u8]) -> Option<Vec<Vec<u8>>> {
    if config.len() < 7 || config[0] != 1 {
        return None;
    }
    let mut units = Vec::new();
    let mut at = 5usize;
    let sequence_sets = config[at] & 0x1F;
    at += 1;
    for _ in 0..sequence_sets {
        if at + 2 > config.len() {
            return None;
        }
        let length = u16::from_be_bytes([config[at], config[at + 1]]) as usize;
        at += 2;
        if at + length > config.len() {
            return None;
        }
        units.push(config[at..at + length].to_vec());
        at += length;
    }
    if at >= config.len() {
        return None;
    }
    let picture_sets = config[at] as usize;
    at += 1;
    for _ in 0..picture_sets {
        if at + 2 > config.len() {
            return None;
        }
        let length = u16::from_be_bytes([config[at], config[at + 1]]) as usize;
        at += 2;
        if at + length > config.len() {
            return None;
        }
        units.push(config[at..at + length].to_vec());
        at += length;
    }
    Some(units)
}

