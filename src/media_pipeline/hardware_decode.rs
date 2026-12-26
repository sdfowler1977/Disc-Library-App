//! The video decoder a stream is decoded with.
//!
//! Uses the Vulkan Video H.264 hardware decoder when the Linux driver supports
//! the stream's profile and coded geometry, and falls back deterministically
//! to the pure-Rust `BaselineH264Decoder` otherwise. Every decoded frame
//! updates an explicit execution receipt naming the engine and device that
//! actually ran. If hardware decoding fails mid-GOP, the software decoder is
//! re-seeded from the last IDR access unit (or the error is returned loudly if
//! no IDR anchor is available) so inter-frame reference state is never lost.

use super::h264::{BaselineH264Decoder, DecodedYuvFrame};
#[cfg(target_os = "linux")]
use super::h264::H264FieldOrder;

/// Maximum number of AVCC access units retained since the last IDR so a
/// mid-GOP hardware decode failure can cleanly re-seed the software decoder.
#[cfg(any(target_os = "linux", test))]
const MAX_GOP_RESEED_HISTORY: usize = 600;

/// The execution engine that decoded a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeEngine {
    /// Linux Vulkan Video H.264 hardware decode queue.
    VulkanVideoH264,
    /// Pure-Rust CPU H.264 decoder (`BaselineH264Decoder`).
    SoftwareH264,
}

impl DecodeEngine {
    /// Human-readable engine name for execution receipts.
    pub const fn label(self) -> &'static str {
        match self {
            Self::VulkanVideoH264 => "Vulkan Video H.264",
            Self::SoftwareH264 => "Pure-Rust H.264",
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

/// Execution receipt returned by [`live_decode_probe`] after running a real
/// multi-frame H.264 IDR + P + IDR decode on Vulkan Video hardware and
/// verifying Y/U/V pixels against the pure-Rust reference decoder.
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

/// The decoder a stream is decoded with.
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

    /// Re-seed `self.software` when hardware decoding fails mid-stream so the
    /// software DPB matches the exact reference state before `failed_sample`.
    /// Returns `Err` loudly if prior frames ran on hardware without an IDR
    /// anchor (refusing to silently emit corrupted inter-frame output).
    #[cfg(any(target_os = "linux", test))]
    fn reseed_software_after_hw_failure(
        &mut self,
        failed_sample: &[u8],
        hw_err: &str,
    ) -> Result<(), String> {
        self.fallback_reason = Some(hw_err.to_owned());
        if self.hardware_frames == 0 {
            return Ok(());
        }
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

        // Build 3 frames with distinct luma + distinct U and V gradients so
        // chroma stride, P-frame DPB references, and IDR DPB reset are all tested.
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
    use super::*;
    use super::super::compute::ComputeTopology;
    use super::super::h264::RealH264Encoder;
    use super::super::types::MemoryPolicy;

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
        assert_eq!(dec.receipt().fallback_reason.as_deref(), Some("simulated hw error"));

        // Without an IDR anchor, mid-GOP fallback must fail loudly instead of corrupting output.
        let mut unanchored = VideoDecoder::from_avcc(&avcc).unwrap();
        unanchored.hardware_frames = 3;
        unanchored.has_idr_anchor = false;
        assert!(
            unanchored
                .reseed_software_after_hw_failure(&f1.avcc_sample, "simulated hw error")
                .is_err()
        );
    }

    #[test]
    fn video_decoder_decodes_and_records_truthful_execution_receipt() {
        let (w, h) = (128usize, 96usize);
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut enc = RealH264Encoder::new(w, h, 30, 800);
        let avcc = enc.avcc_record();
        let y0: Vec<u8> = (0..(w * h)).map(|i| ((i * 5) & 0xFF) as u8).collect();
        let y1: Vec<u8> = (0..(w * h)).map(|i| (((i * 5) + 11) & 0xFF) as u8).collect();
        let u: Vec<u8> = (0..((w / 2) * (h / 2))).map(|i| (80 + (i % 90)) as u8).collect();
        let v: Vec<u8> = (0..((w / 2) * (h / 2))).map(|i| (170 - (i % 90)) as u8).collect();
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
}
