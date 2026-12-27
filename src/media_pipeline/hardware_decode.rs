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
use super::h264::H264FieldOrder;
#[cfg(any(target_os = "linux", test))]
use disc_os_ffi::vulkan_video::av1::av1_sample_is_keyframe_anchor;
use disc_os_ffi::vulkan_video::av1::{
    parse_av1_sequence_header_for_decode, parse_av1c_sequence_header, Av1DecodeSequence,
};

/// Maximum number of access units / temporal units retained since the last
/// IDR / keyframe anchor so a hardware decode failure can cleanly re-seed the
/// software decoder.
#[cfg(any(target_os = "linux", test))]
const MAX_GOP_RESEED_HISTORY: usize = 600;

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

    /// Record a sample into the bounded GOP replay buffer while hardware decode
    /// is running so a later fallback can re-seed the software decoder from the
    /// most recent IDR.
    #[cfg(any(target_os = "linux", test))]
    fn record_gop_sample(&mut self, sample: &[u8]) {
        if sample_contains_idr(sample) {
            self.gop_history.clear();
            self.gop_history.push(sample.to_vec());
            self.has_idr_anchor = true;
        } else if self.has_idr_anchor {
            if self.gop_history.len() < MAX_GOP_RESEED_HISTORY {
                self.gop_history.push(sample.to_vec());
            } else {
                self.gop_history.clear();
                self.has_idr_anchor = false;
            }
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
                        y: picture.y,
                        u: picture.u,
                        v: picture.v,
                        field_order: H264FieldOrder::Progressive,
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
    has_keyframe_anchor: bool,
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
        let (hardware, device_name, fallback_reason) =
            match disc_os_ffi::vulkan_video::VulkanVideoDecoder::open_av1(&sequence) {
                Ok(hw) => {
                    let name = hw.device_name().to_owned();
                    (Some(hw), Some(name), None)
                }
                Err(reason) => (None, None, Some(reason)),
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
            has_keyframe_anchor: false,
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
            self.gop_history.push(temporal_unit.to_vec());
            self.has_keyframe_anchor = true;
        } else if self.has_keyframe_anchor {
            if self.gop_history.len() < MAX_GOP_RESEED_HISTORY {
                self.gop_history.push(temporal_unit.to_vec());
            } else {
                self.gop_history.clear();
                self.has_keyframe_anchor = false;
            }
        }
    }

    #[cfg(any(target_os = "linux", test))]
    fn reseed_software_after_hw_failure(
        &mut self,
        failed_tu: &[u8],
        hw_err: &str,
    ) -> Result<(), String> {
        self.fallback_reason = Some(hw_err.to_owned());
        if av1_sample_is_keyframe_anchor(failed_tu, &self.sequence) {
            self.software = SoftwareAv1Decoder::from_sequence(self.sequence.clone())?;
            self.gop_history.clear();
            self.has_keyframe_anchor = false;
            return Ok(());
        }
        if self.has_keyframe_anchor && !self.gop_history.is_empty() {
            let mut reseeded = SoftwareAv1Decoder::from_sequence(self.sequence.clone())?;
            for prior in &self.gop_history {
                let _ = reseeded.decode_temporal_unit(prior)?;
            }
            self.software = reseeded;
            self.gop_history.clear();
            self.has_keyframe_anchor = false;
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
                            y: p.y,
                            u: p.u,
                            v: p.v,
                            field_order: H264FieldOrder::Progressive,
                        })
                        .collect();
                    self.hardware_frames += frames.len() as u64;
                    self.last_engine = Some(DecodeEngine::VulkanVideoAv1);
                    self.record_gop_temporal_unit(temporal_unit);
                    return Ok(frames);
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

/// Run a live multi-frame AV1 hardware decode probe (2-tile KEY -> hidden INTER
/// -> INTER -> `show_existing_frame`) on `VK_KHR_video_decode_av1` and verify
/// every decoded Y, U, and V plane against `SoftwareAv1Decoder`.
pub fn live_av1_decode_probe() -> Result<HardwareDecodeProbeReceipt, String> {
    #[cfg(target_os = "linux")]
    {
        use super::av1::RealAv1Encoder;
        use std::time::Instant;

        let (w, h) = (128usize, 64usize);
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
        let y1: Vec<u8> = (0..(w * h)).map(|i| (((i * 3) + 17) & 0xFF) as u8).collect();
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
        let y1: Vec<u8> = (0..(w * h)).map(|i| (((i * 3) + 23) & 0xFF) as u8).collect();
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
        let y1: Vec<u8> = (0..(w * h)).map(|i| (((i * 5) + 11) & 0xFF) as u8).collect();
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
        let tu1_hidden = enc.encode_yuv420p(&y1, &uv, &uv, false, false, 1 << 3).unwrap();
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
        let tu1_inter = enc.encode_yuv420p(&y1, &uv, &uv, false, true, 1 << 1).unwrap();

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
            let sz = u32::from_le_bytes([vec.ivf[32], vec.ivf[33], vec.ivf[34], vec.ivf[35]])
                as usize;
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
}
