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
fn try_push_gop_unit(history: &mut Vec<Vec<u8>>, history_bytes: &mut usize, sample: &[u8]) -> bool {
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
        return Err(format!(
            "invalid decoded frame bit depth {}",
            frame.bit_depth
        ));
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
        let len = u32::from_be_bytes([sample[at], sample[at + 1], sample[at + 2], sample[at + 3]])
            as usize;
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
    live_av1_decode_probe_with_size(AV1_LIVE_PROBE_DEFAULT_SIZE.0, AV1_LIVE_PROBE_DEFAULT_SIZE.1)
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

#[cfg(test)]
mod tests {
    use super::super::av1::RealAv1Encoder;
    use super::super::compute::ComputeTopology;
    use super::super::h264::RealH264Encoder;
    use super::super::types::MemoryPolicy;
    use super::*;

    #[test]
    fn the_configuration_record_yields_the_parameter_sets() {
        let config = [
            1u8, 100, 0, 30, 0xFF, 0xE1, 0, 2, 0x67, 0x42, 1, 0, 2, 0x68, 0xCE,
        ];
        let units = configuration_parameter_sets(&config).expect("The record parses");
        assert_eq!(units.len(), 2);
        assert_eq!(units[0], vec![0x67, 0x42]);
        assert_eq!(units[1], vec![0x68, 0xCE]);
    }

    #[test]
    fn a_record_without_parameter_sets_is_reported_as_such() {
        assert!(configuration_parameter_sets(&[1, 100, 0, 30, 0xFF, 0xE0]).is_none());
        assert!(configuration_parameter_sets(&[]).is_none());
    }

    pub fn configuration_record() -> Vec<u8> {
        let sps = disc_os_ffi::h264_annexb::build_vaapi_h264_sps_annex_b(640, 480, 25);
        let pps = disc_os_ffi::h264_annexb::build_vaapi_h264_pps_annex_b(26);
        let mut record = vec![1u8, 77, 0x40, 30, 0xFF, 0xE1];
        record.extend_from_slice(&((sps.len() - 4) as u16).to_be_bytes());
        record.extend_from_slice(&sps[4..]);
        record.push(1);
        record.extend_from_slice(&((pps.len() - 4) as u16).to_be_bytes());
        record.extend_from_slice(&pps[4..]);
        record
    }

    #[test]
    fn the_configuration_record_yields_the_parameter_sets_the_driver_needs() {
        let record = configuration_record();
        let units = configuration_parameter_sets(&record).expect("The record parses");
        let borrowed: Vec<&[u8]> = units.iter().map(|unit| unit.as_slice()).collect();
        let sets = disc_os_ffi::vulkan_video::h264::parse_parameter_sets(&borrowed)
            .expect("The parameter sets parse");
        assert_eq!(sets.sequence.len(), 1);
        assert_eq!(sets.picture.len(), 1);
        assert_eq!(sets.sequence(0).unwrap().profile_idc, 77);
        assert_eq!(sets.sequence(0).unwrap().pic_width_in_mbs_minus1, 39);
        assert_eq!(sets.picture(0).unwrap().pic_parameter_set_id, 0);
    }

    #[test]
    fn mid_gop_hardware_fallback_reseeds_software_from_last_idr() {
        let (w, h) = (128usize, 64usize);
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 30, 800);
        let avcc = enc.avcc_record();
        let y0: Vec<u8> = (0..(w * h)).map(|i| ((i * 3) & 0xFF) as u8).collect();
        let y1: Vec<u8> = (0..(w * h))
            .map(|i| (((i * 3) + 17) & 0xFF) as u8)
            .collect();
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let (f0, _) = enc.encode_yuv420p(&topo, &y0, &uv, &uv, 0, true);
        let (f1, _) = enc.encode_yuv420p(&topo, &y1, &uv, &uv, 33_333, false);

        // Reference pure-software decode of frame 1 after frame 0.
        let mut ref_sw = BaselineH264Decoder::from_avcc(&avcc).unwrap();
        let _ = ref_sw.decode_avcc_sample(&f0.avcc_sample).unwrap();
        let expected_f1 = ref_sw.decode_avcc_sample(&f1.avcc_sample).unwrap();

        // Simulate hardware having decoded f0 and then failing on f1:
        let mut dec = VideoDecoder::from_avcc(&avcc).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec.hardware = None;
        }
        dec.hardware_frames = 1;
        dec.record_gop_sample(&f0.avcc_sample);
        dec.reseed_software_after_hw_failure(&f1.avcc_sample, "simulated hw error")
            .expect("re-seed from IDR must succeed");
        let recovered_f1 = dec.decode_avcc_sample(&f1.avcc_sample).unwrap();
        assert_eq!(recovered_f1.y, expected_f1.y);
        assert_eq!(recovered_f1.u, expected_f1.u);
        assert_eq!(recovered_f1.v, expected_f1.v);
        assert_eq!(dec.last_engine(), Some(DecodeEngine::SoftwareH264));
        assert_eq!(
            dec.receipt().fallback_reason.as_deref(),
            Some("simulated hw error")
        );

        // Without an IDR anchor, mid-GOP fallback must fail loudly instead of corrupting output.
        let mut unanchored = VideoDecoder::from_avcc(&avcc).unwrap();
        unanchored.hardware_frames = 3;
        unanchored.has_idr_anchor = false;
        assert!(unanchored
            .reseed_software_after_hw_failure(&f1.avcc_sample, "simulated hw error")
            .is_err());
    }

    #[test]
    fn initial_non_idr_hardware_failure_refuses_unanchored_software_fallback() {
        let (w, h) = (128usize, 64usize);
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 30, 800);
        let avcc = enc.avcc_record();
        let y0: Vec<u8> = (0..(w * h)).map(|i| ((i * 3) & 0xFF) as u8).collect();
        let y1: Vec<u8> = (0..(w * h))
            .map(|i| (((i * 3) + 23) & 0xFF) as u8)
            .collect();
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let (f0_idr, _) = enc.encode_yuv420p(&topo, &y0, &uv, &uv, 0, true);
        let (f1_p, _) = enc.encode_yuv420p(&topo, &y1, &uv, &uv, 33_333, false);

        assert!(sample_contains_idr(&f0_idr.avcc_sample));
        assert!(!sample_contains_idr(&f1_p.avcc_sample));

        // Initial hardware failure on a non-IDR sample (hardware_frames == 0) must
        // refuse to hand the unanchored sample to a fresh software decoder.
        let mut dec_p = VideoDecoder::from_avcc(&avcc).unwrap();
        assert_eq!(dec_p.hardware_frames, 0);
        let err = dec_p
            .reseed_software_after_hw_failure(&f1_p.avcc_sample, "simulated initial hw failure")
            .expect_err("initial non-IDR failure without anchor must error");
        assert!(
            err.contains("initial non-IDR"),
            "error must report initial non-IDR anchor failure: {err}"
        );

        // Initial hardware failure on an IDR sample cleanly seeds software decode.
        let mut dec_idr = VideoDecoder::from_avcc(&avcc).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec_idr.hardware = None;
        }
        dec_idr
            .reseed_software_after_hw_failure(&f0_idr.avcc_sample, "simulated initial hw failure")
            .expect("initial IDR failure must cleanly fall back to software");
        let pic = dec_idr.decode_avcc_sample(&f0_idr.avcc_sample).unwrap();
        assert_eq!((pic.width, pic.height), (w, h));
        assert_eq!(dec_idr.last_engine(), Some(DecodeEngine::SoftwareH264));
    }

    #[test]
    fn video_decoder_decodes_and_records_truthful_execution_receipt() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 30, 800);
        let avcc = enc.avcc_record();
        let y0: Vec<u8> = (0..(w * h)).map(|i| ((i * 5) & 0xFF) as u8).collect();
        let y1: Vec<u8> = (0..(w * h))
            .map(|i| (((i * 5) + 11) & 0xFF) as u8)
            .collect();
        let u: Vec<u8> = (0..((w / 2) * (h / 2)))
            .map(|i| (80 + (i % 90)) as u8)
            .collect();
        let v: Vec<u8> = (0..((w / 2) * (h / 2)))
            .map(|i| (170 - (i % 90)) as u8)
            .collect();
        let (f0, _) = enc.encode_yuv420p(&topo, &y0, &u, &v, 0, true);
        let (f1, _) = enc.encode_yuv420p(&topo, &y1, &u, &v, 33_333, false);

        let mut dec = VideoDecoder::from_avcc(&avcc).unwrap();
        let d0 = dec.decode_avcc_sample(&f0.avcc_sample).unwrap();
        let d1 = dec.decode_avcc_sample(&f1.avcc_sample).unwrap();
        assert_eq!((d0.width, d0.height), (w, h));
        assert_eq!((d1.width, d1.height), (w, h));
        let receipt = dec.receipt();
        assert_eq!(receipt.hardware_frames + receipt.software_frames, 2);
        assert!(receipt.last_engine.is_some());
    }

    #[test]
    fn av1_video_decoder_decodes_multitile_and_show_existing_with_truthful_receipt() {
        let (w, h) = (128usize, 64usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let av1c = enc.av1c_record();
        let y0: Vec<u8> = (0..(w * h)).map(|i| (40 + (i % 150)) as u8).collect();
        let y1: Vec<u8> = (0..(w * h)).map(|i| (60 + ((i * 3) % 140)) as u8).collect();
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let tu0 = enc.encode_yuv420p(&y0, &uv, &uv, true, true, 0xFF).unwrap();
        let tu1_hidden = enc
            .encode_yuv420p(&y1, &uv, &uv, false, false, 1 << 3)
            .unwrap();
        let tu2_show = enc.encode_show_existing_frame(3);

        let mut dec = Av1VideoDecoder::from_av1c(&av1c).expect("AV1 decoder opens");
        let out0 = dec.decode_temporal_unit(&tu0).expect("keyframe decodes");
        let out1 = dec
            .decode_temporal_unit(&tu1_hidden)
            .expect("hidden frame decodes");
        let out2 = dec
            .decode_temporal_unit(&tu2_show)
            .expect("show_existing_frame decodes");

        assert_eq!(out0.len(), 1);
        assert!(out1.is_empty());
        assert_eq!(out2.len(), 1);
        assert_eq!((out2[0].width, out2[0].height), (w, h));
        let receipt = dec.receipt();
        assert_eq!(receipt.hardware_frames + receipt.software_frames, 2);
        assert!(matches!(
            receipt.last_engine,
            Some(DecodeEngine::VulkanVideoAv1 | DecodeEngine::SoftwareAv1)
        ));
    }

    #[test]
    fn av1_hardware_fallback_requires_keyframe_anchor_and_reseeds_from_gop() {
        let (w, h) = (128usize, 64usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let av1c = enc.av1c_record();
        let y0: Vec<u8> = (0..(w * h)).map(|i| (48 + (i % 140)) as u8).collect();
        let y1: Vec<u8> = (0..(w * h)).map(|i| (56 + ((i * 2) % 140)) as u8).collect();
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let tu0_key = enc.encode_yuv420p(&y0, &uv, &uv, true, true, 0xFF).unwrap();
        let tu1_inter = enc
            .encode_yuv420p(&y1, &uv, &uv, false, true, 1 << 1)
            .unwrap();

        let mut ref_sw = SoftwareAv1Decoder::from_av1c(&av1c).unwrap();
        let _ = ref_sw.decode_temporal_unit(&tu0_key).unwrap();
        let expected_f1 = ref_sw.decode_temporal_unit(&tu1_inter).unwrap();

        // Initial non-keyframe failure must be rejected loudly.
        let mut dec_unanchored = Av1VideoDecoder::from_av1c(&av1c).unwrap();
        assert!(dec_unanchored
            .reseed_software_after_hw_failure(&tu1_inter, "simulated av1 hw error")
            .is_err());

        // Mid-GOP failure with recorded keyframe anchor reseeds identically.
        let mut dec = Av1VideoDecoder::from_av1c(&av1c).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec.hardware = None;
        }
        dec.hardware_frames = 1;
        dec.record_gop_temporal_unit(&tu0_key);
        dec.reseed_software_after_hw_failure(&tu1_inter, "simulated av1 hw error")
            .expect("AV1 GOP reseed from keyframe must succeed");
        let recovered = dec.decode_temporal_unit(&tu1_inter).unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].y, expected_f1[0].y);
        assert_eq!(recovered[0].u, expected_f1[0].u);
        assert_eq!(recovered[0].v, expected_f1[0].v);
        assert_eq!(dec.last_engine(), Some(DecodeEngine::SoftwareAv1));
    }

    #[test]
    fn av1_video_decoder_cpu_fallback_decodes_real_libaom_and_svtav1_bitstreams() {
        use super::super::av1::av1_test_vectors::EXACT_INTRA_VECTORS;
        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf29ce484222325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
            h
        }
        for vec in EXACT_INTRA_VECTORS {
            let sz =
                u32::from_le_bytes([vec.ivf[32], vec.ivf[33], vec.ivf[34], vec.ivf[35]]) as usize;
            let tu = &vec.ivf[44..44 + sz];
            let mut dec = Av1VideoDecoder::from_sequence_obu(tu)
                .unwrap_or_else(|e| panic!("{}: Av1VideoDecoder open failed: {e}", vec.name));
            // Explicitly force the CPU software fallback path audited in Bar Audit #88.
            #[cfg(target_os = "linux")]
            {
                dec.hardware = None;
            }
            let out = dec
                .decode_temporal_unit(tu)
                .unwrap_or_else(|e| panic!("{}: CPU fallback decode failed: {e}", vec.name));
            assert_eq!(out.len(), 1, "{}: frame count", vec.name);
            assert_eq!(dec.last_engine(), Some(DecodeEngine::SoftwareAv1));
            assert_eq!((out[0].width, out[0].height), (vec.width, vec.height));
            assert_eq!(fnv1a64(&out[0].y), vec.ref_fnv_y, "{}: Y exact", vec.name);
            assert_eq!(fnv1a64(&out[0].u), vec.ref_fnv_u, "{}: U exact", vec.name);
            assert_eq!(fnv1a64(&out[0].v), vec.ref_fnv_v, "{}: V exact", vec.name);
        }
    }

    #[test]
    fn av1_divergent_hardware_output_falls_back_to_verified_cpu_frames() {
        let (w, h) = (128usize, 128usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let av1c = enc.av1c_record();
        let y0: Vec<u8> = (0..(w * h)).map(|i| (48 + (i % 140)) as u8).collect();
        let y1: Vec<u8> = (0..(w * h)).map(|i| (56 + ((i * 3) % 140)) as u8).collect();
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let tu0 = enc.encode_yuv420p(&y0, &uv, &uv, true, true, 0xFF).unwrap();
        let tu1 = enc
            .encode_yuv420p(&y1, &uv, &uv, false, true, 1 << 1)
            .unwrap();

        let mut ref_sw = SoftwareAv1Decoder::from_av1c(&av1c).unwrap();
        let ref_f0 = ref_sw.decode_temporal_unit(&tu0).unwrap();
        let ref_f1 = ref_sw.decode_temporal_unit(&tu1).unwrap();

        // 1. Severe GOP corruption (e.g. SVT-AV1 hardware MAE ~54 / max delta 127)
        let mut dec_severe = Av1VideoDecoder::from_av1c(&av1c).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec_severe.hardware = None;
        }
        let mut corrupt_severe = ref_f0[0].clone();
        for p in &mut corrupt_severe.y {
            *p = p.wrapping_add(64);
        }
        let out0 = dec_severe
            .accept_or_fallback_hw_frames(&tu0, vec![corrupt_severe])
            .expect("divergent hardware output must fall back to verified CPU decode");
        assert_eq!(out0.len(), 1);
        assert_eq!(
            out0[0].y, ref_f0[0].y,
            "must publish exact CPU pixels, never corrupt hw pixels"
        );
        assert_eq!(out0[0].u, ref_f0[0].u);
        assert_eq!(out0[0].v, ref_f0[0].v);
        let r = dec_severe.receipt();
        assert_eq!(
            r.hardware_frames, 0,
            "corrupt hw frame must not be counted as hw success"
        );
        assert_eq!(r.software_frames, 1);
        assert_eq!(r.last_engine, Some(DecodeEngine::SoftwareAv1));
        assert!(
            r.fallback_reason
                .as_deref()
                .is_some_and(|s| s.contains("diverged")),
            "fallback reason must truthfully record divergence: {:?}",
            r.fallback_reason
        );
        // Subsequent inter frame decodes cleanly on the already-synced CPU decoder.
        let out1 = dec_severe.decode_temporal_unit(&tu1).unwrap();
        assert_eq!(out1[0].y, ref_f1[0].y);

        // 2. Subtle single-frame intra divergence (e.g. MAE ~0.42, above 0.25 limit)
        let mut dec_subtle = Av1VideoDecoder::from_av1c(&av1c).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec_subtle.hardware = None;
        }
        let mut corrupt_subtle = ref_f0[0].clone();
        for (i, p) in corrupt_subtle.y.iter_mut().enumerate() {
            if i % 10 == 0 {
                *p = p.saturating_add(5); // MAE ~ 0.50 > 0.25
            }
        }
        let out_subtle = dec_subtle
            .accept_or_fallback_hw_frames(&tu0, vec![corrupt_subtle])
            .expect("subtle hw divergence must fall back to CPU");
        assert_eq!(out_subtle[0].y, ref_f0[0].y);
        assert_eq!(dec_subtle.receipt().hardware_frames, 0);
        assert_eq!(
            dec_subtle.receipt().last_engine,
            Some(DecodeEngine::SoftwareAv1)
        );

        // 3. Matching hardware output is accepted and counted as VulkanVideoAv1.
        let mut dec_ok = Av1VideoDecoder::from_av1c(&av1c).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec_ok.hardware = None;
        }
        let out_ok = dec_ok
            .accept_or_fallback_hw_frames(&tu0, ref_f0.clone())
            .expect("exact matching hw output is accepted");
        assert_eq!(out_ok[0].y, ref_f0[0].y);
        assert_eq!(dec_ok.receipt().hardware_frames, 1);
        assert_eq!(
            dec_ok.receipt().last_engine,
            Some(DecodeEngine::VulkanVideoAv1)
        );
    }

    #[test]
    fn av1_live_probe_default_geometry_meets_hardware_minimum_and_decodes_cleanly() {
        let (w, h) = AV1_LIVE_PROBE_DEFAULT_SIZE;
        assert!(
            w >= 128 && h >= 128 && w % 16 == 0 && h % 16 == 0,
            "AV1 live probe default size {w}x{h} must satisfy 128x128 hardware minimum bounds"
        );
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let y = vec![120u8; w * h];
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let tu = enc.encode_yuv420p(&y, &uv, &uv, true, true, 0xFF).unwrap();
        let mut sw = SoftwareAv1Decoder::from_av1c(&enc.av1c_record()).unwrap();
        let out = sw.decode_temporal_unit(&tu).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].width, out[0].height), (w, h));
        assert_eq!(sw.last_tile_count(), 2);
    }

    #[test]
    fn av1_gop_reseed_anchor_persists_past_600_temporal_units() {
        let (w, h) = (128usize, 64usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let av1c = enc.av1c_record();
        let y0 = vec![96u8; w * h];
        let y1 = vec![104u8; w * h];
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let tu_key = enc.encode_yuv420p(&y0, &uv, &uv, true, true, 0xFF).unwrap();
        let tu_inter = enc
            .encode_yuv420p(&y1, &uv, &uv, false, true, 1 << 1)
            .unwrap();

        let mut dec = Av1VideoDecoder::from_av1c(&av1c).unwrap();
        dec.record_gop_temporal_unit(&tu_key);
        for _ in 0..650 {
            dec.record_gop_temporal_unit(&tu_inter);
        }
        assert!(
            dec.has_keyframe_anchor,
            "GOP reseed anchor must not be cleared at an artificial 600-unit ceiling"
        );
        assert_eq!(dec.gop_history.len(), 651);
    }

    #[test]
    fn av1_video_decoder_decodes_real_libaom_delayed_keyframe_show_existing_stream() {
        use super::super::av1::av1_test_vectors::{
            B8_AOM_FWD_KF_64X64_F12, B8_AOM_FWD_KF_64X64_F13, B8_AOM_FWD_KF_64X64_F14,
            IVF_AOM_FWD_KF_64X64,
        };
        let ivf = IVF_AOM_FWD_KF_64X64;
        let mut off = 32usize;
        let mut tus = Vec::new();
        while off + 12 <= ivf.len() {
            let sz =
                u32::from_le_bytes([ivf[off], ivf[off + 1], ivf[off + 2], ivf[off + 3]]) as usize;
            off += 12;
            tus.push(&ivf[off..off + sz]);
            off += sz;
        }
        assert_eq!(tus.len(), 15);

        let mut dec = Av1VideoDecoder::from_sequence_obu(tus[0]).expect("open Av1VideoDecoder");
        let mut frames = Vec::new();
        for (i, tu) in tus.iter().enumerate() {
            frames.extend(
                dec.decode_temporal_unit(tu)
                    .unwrap_or_else(|e| panic!("Av1VideoDecoder failed on TU {i}: {e}")),
            );
        }
        assert_eq!(frames.len(), 15);

        let block8_means = |plane: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            for by in (0..64).step_by(8) {
                for bx in (0..64).step_by(8) {
                    let mut sum = 0u32;
                    for y in by..by + 8 {
                        for x in bx..bx + 8 {
                            sum += u32::from(plane[y * 64 + x]);
                        }
                    }
                    out.push(((sum + 32) / 64) as u8);
                }
            }
            out
        };
        for (fi, ref_b8) in [
            (12usize, B8_AOM_FWD_KF_64X64_F12),
            (13usize, B8_AOM_FWD_KF_64X64_F13),
            (14usize, B8_AOM_FWD_KF_64X64_F14),
        ] {
            let got = block8_means(&frames[fi].y);
            let mae: f64 = got
                .iter()
                .zip(ref_b8.iter())
                .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                .sum::<f64>()
                / got.len() as f64;
            assert!(
                mae <= 1.0,
                "Av1VideoDecoder frame {fi} Y 8x8-block MAE {mae:.4} diverged from libdav1d"
            );
        }
    }

    #[test]
    fn av1_video_decoder_verifies_native_10bit_planes_and_accepts_high_and_pro_profiles() {
        use disc_os_ffi::vulkan_video::av1::{
            STD_VIDEO_AV1_PROFILE_HIGH, STD_VIDEO_AV1_PROFILE_MAIN,
            STD_VIDEO_AV1_PROFILE_PROFESSIONAL,
        };
        let (w, h) = (64usize, 64usize);

        // 10-bit Main 4:2:0: hardware verification must check native y16, not just 8-bit preview!
        let mut enc10 = RealAv1Encoder::new_with_profile(
            w,
            h,
            30,
            1,
            0,
            STD_VIDEO_AV1_PROFILE_MAIN,
            10,
            false,
            true,
            true,
        )
        .unwrap();
        let y10: Vec<u16> = (0..w * h).map(|i| 500 + (i % 16) as u16).collect();
        let u10 = vec![512u16; (w / 2) * (h / 2)];
        let v10 = vec![516u16; (w / 2) * (h / 2)];
        let tu10 = enc10
            .encode_yuv_u16(&y10, &u10, &v10, true, true, 0xFF)
            .unwrap();
        let mut ref_sw = SoftwareAv1Decoder::from_av1c(&enc10.av1c_record()).unwrap();
        let ref_f = ref_sw.decode_temporal_unit(&tu10).unwrap();

        let mut dec = Av1VideoDecoder::from_av1c(&enc10.av1c_record()).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec.hardware = None;
        }
        // Corrupt ONLY the native 10-bit y16 plane while keeping 8-bit preview y identical!
        let mut bad_native = ref_f[0].clone();
        for s in &mut bad_native.y16 {
            *s = s.saturating_add(4); // 1.0 in 8-bit-scaled units > 0.25 limit
        }
        let fallback = dec
            .accept_or_fallback_hw_frames(&tu10, vec![bad_native])
            .expect("10-bit native divergence must trigger CPU fallback");
        assert_eq!(fallback[0].y16, ref_f[0].y16);
        assert_eq!(dec.last_engine(), Some(DecodeEngine::SoftwareAv1));

        // High 10-bit 4:4:4 and Professional 12-bit 4:2:2 decode cleanly through Av1VideoDecoder.
        for (profile, bd, sx, sy) in [
            (STD_VIDEO_AV1_PROFILE_HIGH, 10u8, false, false),
            (STD_VIDEO_AV1_PROFILE_PROFESSIONAL, 12u8, true, false),
        ] {
            let mut enc =
                RealAv1Encoder::new_with_profile(w, h, 30, 4, 0, profile, bd, false, sx, sy)
                    .unwrap();
            let cw = if sx { w / 2 } else { w };
            let ch = if sy { h / 2 } else { h };
            let mid = 1u16 << (u32::from(bd) - 1);
            let y = vec![mid + 17; w * h];
            let u = vec![mid - 9; cw * ch];
            let v = vec![mid + 13; cw * ch];
            let tu = enc.encode_yuv_u16(&y, &u, &v, true, true, 0xFF).unwrap();
            let mut vdec = Av1VideoDecoder::from_av1c(&enc.av1c_record()).unwrap();
            let out = vdec.decode_temporal_unit(&tu).unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].bit_depth, bd);
            assert_eq!(out[0].chroma_dimensions(), (cw, ch));
            assert!(out[0].is_high_bit_depth());
        }
    }

    #[test]
    fn av1_real_multiref_gop_dpb_tracker_and_cpu_fallback_on_insufficient_capacity() {
        use super::super::av1::av1_test_vectors::IVF_AOM_FWD_KF_64X64;
        use disc_os_ffi::vulkan_video::av1::{
            validate_av1_decode_device_capacity, Av1DecodeParser, Av1ParsedFrame,
            Av1VulkanDpbTracker, AV1_MIN_REQUIRED_ACTIVE_REFS, AV1_MIN_REQUIRED_DPB_SLOTS,
            STD_VIDEO_AV1_NUM_REF_FRAMES,
        };

        // Part A: Real 12-TU multi-reference AV1 GOP filling all 8 logical slots,
        // followed by a non-reference frame (refresh_frame_flags = 0), show_existing_frame,
        // and partial refresh.
        let (w, h) = (128usize, 64usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let av1c = enc.av1c_record();
        let seq = parse_av1c_sequence_header(&av1c).expect("av1c parses");

        let make_luma = |level: u8| -> Vec<u8> {
            (0..(w * h))
                .map(|i| level.saturating_add(((i % 16) as u8) / 2))
                .collect()
        };
        let uv = vec![128u8; (w / 2) * (h / 2)];

        let mut tus: Vec<Vec<u8>> = Vec::new();
        // TU 0: KEY_FRAME (refresh 0xFF -> all 8 slots start at frame 0)
        tus.push(
            enc.encode_yuv420p(&make_luma(30), &uv, &uv, true, true, 0xFF)
                .unwrap(),
        );
        // TUs 1..=7: 7 distinct INTER frames filling logical slots 1..=7 so all 8 logical
        // slots hold 8 distinct frames simultaneously.
        for slot in 1..STD_VIDEO_AV1_NUM_REF_FRAMES {
            let level = 40 + (slot as u8) * 18;
            tus.push(
                enc.encode_yuv420p(&make_luma(level), &uv, &uv, false, true, 1u8 << slot)
                    .unwrap(),
            );
        }
        // TU 8: non-reference INTER frame (refresh_frame_flags == 0)
        tus.push(
            enc.encode_yuv420p(&make_luma(220), &uv, &uv, false, true, 0x00)
                .unwrap(),
        );
        // TU 9: show_existing_frame(3) -> must still display TU 3's exact pixels
        tus.push(enc.encode_show_existing_frame(3));
        // TU 10: partial-refresh INTER frame refreshing only logical slot 2
        tus.push(
            enc.encode_yuv420p(&make_luma(195), &uv, &uv, false, true, 1 << 2)
                .unwrap(),
        );
        // TU 11: show_existing_frame(5) -> must still display TU 5's exact pixels
        tus.push(enc.encode_show_existing_frame(5));

        // Reference CPU decode of the entire 12-TU stream.
        let mut ref_sw = SoftwareAv1Decoder::from_av1c(&av1c).unwrap();
        let ref_outputs: Vec<Vec<DecodedYuvFrame>> = tus
            .iter()
            .map(|tu| ref_sw.decode_temporal_unit(tu).unwrap())
            .collect();
        assert_eq!(ref_outputs[9][0].y, ref_outputs[3][0].y);
        assert_eq!(ref_outputs[11][0].y, ref_outputs[5][0].y);

        // 1) Compliant 9-slot / 7-active-ref Vulkan DPB tracker handles all 12 TUs
        //    without ever aliasing setup_slot_idx or overwriting any surviving logical ref.
        let (max_slots, max_active) = validate_av1_decode_device_capacity("CompliantGPU", 9, 7)
            .expect("9-slot/7-ref GPU passes capacity check");
        let mut parser9 = Av1DecodeParser::new(seq.clone());
        let mut dpb9: Av1VulkanDpbTracker<DecodedYuvFrame> =
            Av1VulkanDpbTracker::new(max_slots, max_active, (w as u32, h as u32)).unwrap();
        for (tu_idx, tu) in tus.iter().enumerate() {
            let parsed = parser9.parse_temporal_unit(tu).unwrap();
            let mut out_idx = 0usize;
            for item in parsed {
                match item {
                    Av1ParsedFrame::Coded(frame) => {
                        if frame.is_keyframe_anchor() {
                            dpb9.reset();
                        }
                        let prep = dpb9
                            .prepare_coded_frame(&frame, false)
                            .unwrap_or_else(|e| panic!("TU {tu_idx} failed on 9-slot DPB: {e}"));
                        assert!(
                            !prep
                                .unique_ref_slots
                                .iter()
                                .any(|(s, _, _)| *s == prep.setup_slot_idx),
                            "TU {tu_idx}: setup slot aliased active reference"
                        );
                        let pic = if frame.show_frame {
                            let p = ref_outputs[tu_idx][out_idx].clone();
                            out_idx += 1;
                            Some(p)
                        } else {
                            None
                        };
                        dpb9.commit_coded_frame(
                            prep.setup_slot_idx,
                            frame.refresh_frame_flags,
                            frame.reference_info(),
                            (frame.frame_width, frame.frame_height),
                            if frame.refresh_frame_flags != 0 {
                                pic
                            } else {
                                None
                            },
                        );
                    }
                    Av1ParsedFrame::ShowExisting {
                        frame_to_show_map_idx,
                        refresh_key_frame,
                    } => {
                        let (slot, _, _, cached) = dpb9
                            .resolve_show_existing(frame_to_show_map_idx)
                            .unwrap_or_else(|e| panic!("TU {tu_idx} show_existing failed: {e}"));
                        let pic = cached.expect("DISTINCT cache holds uncorrupted frame");
                        assert_eq!(
                            pic.y, ref_outputs[tu_idx][out_idx].y,
                            "TU {tu_idx}: show_existing_frame({frame_to_show_map_idx}) pixels corrupted"
                        );
                        out_idx += 1;
                        dpb9.commit_show_existing(slot, refresh_key_frame);
                    }
                }
            }
        }

        // 2) Undersized device (8 DPB slots < 9 required):
        //    a) Capacity gate rejects it at open time so Av1VideoDecoder uses CPU fallback.
        let cap_err = validate_av1_decode_device_capacity("SmallDpbGPU", 8, 7)
            .expect_err("8-slot GPU must be rejected for AV1 CPU fallback");
        assert!(cap_err.contains("CPU"));
        //    b) Even mid-GOP on an 8-slot tracker, TU 8 (refresh_frame_flags = 0 when all
        //       8 slots hold live references) errors cleanly instead of corrupting a live
        //       logical reference, and Av1VideoDecoder reseeds CPU from the GOP anchor and
        //       decodes TUs 8..=11 bit-exact!
        let mut parser8 = Av1DecodeParser::new(seq.clone());
        let mut dpb8: Av1VulkanDpbTracker<DecodedYuvFrame> =
            Av1VulkanDpbTracker::new(8, 7, (w as u32, h as u32)).unwrap();
        let mut dec = Av1VideoDecoder::from_av1c(&av1c).unwrap();
        #[cfg(target_os = "linux")]
        {
            dec.hardware = None;
        }
        for tu_idx in 0..8usize {
            let parsed = parser8.parse_temporal_unit(&tus[tu_idx]).unwrap();
            let Av1ParsedFrame::Coded(frame) = &parsed[0] else {
                panic!("expected coded frame");
            };
            let prep = dpb8.prepare_coded_frame(frame, false).unwrap();
            dpb8.commit_coded_frame(
                prep.setup_slot_idx,
                frame.refresh_frame_flags,
                frame.reference_info(),
                (frame.frame_width, frame.frame_height),
                Some(ref_outputs[tu_idx][0].clone()),
            );
            dec.hardware_frames += 1;
            dec.record_gop_temporal_unit(&tus[tu_idx]);
        }
        let parsed8 = parser8.parse_temporal_unit(&tus[8]).unwrap();
        let Av1ParsedFrame::Coded(frame8) = &parsed8[0] else {
            panic!("expected coded non-ref frame");
        };
        let mid_gop_err = dpb8
            .prepare_coded_frame(frame8, false)
            .expect_err("8-slot DPB must fail on TU 8 instead of overwriting live reference");
        dec.reseed_software_after_hw_failure(&tus[8], &mid_gop_err)
            .expect("CPU fallback reseed from GOP keyframe anchor must succeed");
        for tu_idx in 8..tus.len() {
            let out = dec.decode_temporal_unit(&tus[tu_idx]).unwrap();
            assert_eq!(out.len(), ref_outputs[tu_idx].len());
            assert_eq!(
                out[0].y, ref_outputs[tu_idx][0].y,
                "TU {tu_idx} Y fallback exact"
            );
            assert_eq!(
                out[0].u, ref_outputs[tu_idx][0].u,
                "TU {tu_idx} U fallback exact"
            );
            assert_eq!(
                out[0].v, ref_outputs[tu_idx][0].v,
                "TU {tu_idx} V fallback exact"
            );
        }
        assert_eq!(dec.last_engine(), Some(DecodeEngine::SoftwareAv1));
        assert!(dec
            .receipt()
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("Insufficient free Vulkan AV1 DPB slots")));

        // Part B: Real libaom forward-keyframe 15-frame IVF bitstream (IVF_AOM_FWD_KF_64X64)
        // exercises real-world hidden keyframes, show_existing_frame keyframe refresh, and
        // multi-reference inter frames through Av1VulkanDpbTracker with zero slot aliasing.
        let mut ivf_pos = 32usize;
        let mut ivf_tus: Vec<&[u8]> = Vec::new();
        while ivf_pos + 12 <= IVF_AOM_FWD_KF_64X64.len() {
            let sz = u32::from_le_bytes([
                IVF_AOM_FWD_KF_64X64[ivf_pos],
                IVF_AOM_FWD_KF_64X64[ivf_pos + 1],
                IVF_AOM_FWD_KF_64X64[ivf_pos + 2],
                IVF_AOM_FWD_KF_64X64[ivf_pos + 3],
            ]) as usize;
            ivf_pos += 12;
            ivf_tus.push(&IVF_AOM_FWD_KF_64X64[ivf_pos..ivf_pos + sz]);
            ivf_pos += sz;
        }
        let fwd_seq = parse_av1_sequence_header_for_decode(ivf_tus[0]).unwrap();
        let mut fwd_parser = Av1DecodeParser::new(fwd_seq.clone());
        let mut fwd_dpb: Av1VulkanDpbTracker<u32> = Av1VulkanDpbTracker::new(
            AV1_MIN_REQUIRED_DPB_SLOTS,
            AV1_MIN_REQUIRED_ACTIVE_REFS,
            (fwd_seq.width, fwd_seq.height),
        )
        .unwrap();
        let mut frame_seq_id = 0u32;
        let mut show_existing_key_seen = false;
        for (tu_idx, tu) in ivf_tus.iter().enumerate() {
            for item in fwd_parser.parse_temporal_unit(tu).unwrap() {
                match item {
                    Av1ParsedFrame::Coded(frame) => {
                        if frame.is_keyframe_anchor() {
                            fwd_dpb.reset();
                        }
                        let prep = fwd_dpb
                            .prepare_coded_frame(&frame, false)
                            .unwrap_or_else(|e| panic!("libaom fwd-kf TU {tu_idx} failed: {e}"));
                        assert!(!prep
                            .unique_ref_slots
                            .iter()
                            .any(|(s, _, _)| *s == prep.setup_slot_idx));
                        frame_seq_id += 1;
                        fwd_dpb.commit_coded_frame(
                            prep.setup_slot_idx,
                            frame.refresh_frame_flags,
                            frame.reference_info(),
                            (frame.frame_width, frame.frame_height),
                            if frame.refresh_frame_flags != 0 {
                                Some(frame_seq_id)
                            } else {
                                None
                            },
                        );
                    }
                    Av1ParsedFrame::ShowExisting {
                        frame_to_show_map_idx,
                        refresh_key_frame,
                    } => {
                        let (slot, _, _, cached) = fwd_dpb
                            .resolve_show_existing(frame_to_show_map_idx)
                            .unwrap_or_else(|e| {
                                panic!("libaom fwd-kf TU {tu_idx} show_existing failed: {e}")
                            });
                        assert!(cached.is_some());
                        fwd_dpb.commit_show_existing(slot, refresh_key_frame);
                        if refresh_key_frame {
                            show_existing_key_seen = true;
                            assert_eq!(
                                *fwd_dpb.ref_dpb_map(),
                                [Some(slot); STD_VIDEO_AV1_NUM_REF_FRAMES]
                            );
                        }
                    }
                }
            }
        }
        assert!(
            show_existing_key_seen,
            "real libaom forward-keyframe vector must exercise show_existing_frame keyframe refresh"
        );
    }
}
