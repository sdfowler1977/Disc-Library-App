//! Pure-Rust VP9 software encoder for picture coding.
//!
//! Encodes 8-bit 4:2:0 YCbCr pictures into standard VP9 Profile 0 keyframes
//! and inter-coded P-frames that the crate's own VP9 decoder reads back. Every
//! frame opens with an uncompressed header carrying the frame marker, profile,
//! frame type, geometry/reference state, base quantizer index, tile layout, and
//! colour description, followed by a compressed header and boolean-arithmetic-
//! coded superblock tiles.
//!
//! The encoder honors configured rate-control modes (CBR, VBR, CRF, CQP, and
//! lossless), target and maximum bitrates, frame rate, keyframe intervals, and
//! multicore `ComputeTopology` tile scheduling, propagating all encoder and
//! input-validation errors truthfully.

use super::compute::ComputeTopology;
use super::hevc::{SoftwareRateControlConfig, SoftwareRateController};
use super::vp9::{encode_vp9_frame_with_recon, Vp9Frame};

/// Pure-Rust VP9 Profile 0 software encoder for one picture geometry.
///
/// Supports keyframes, inter-coded P-frames with reference tracking across the
/// configured GOP interval, per-frame rate control, multicore tile encoding,
/// and truthful error propagation.
pub struct Vp9SoftwareEncoder {
    width: usize,
    height: usize,
    fps: (u32, u32),
    rate_control: SoftwareRateController,
    last_q_index: u8,
    frame_index: u64,
    last_ref: Option<Vp9Frame>,
    last_frame: Option<Vec<u8>>,
    last_was_keyframe: bool,
    topology: ComputeTopology,
}

impl Vp9SoftwareEncoder {
    /// Build a software VP9 encoder using CRF rate control at `qp_crf`.
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        qp_crf: u8,
        topology: &ComputeTopology,
    ) -> Self {
        let rc = if qp_crf == 0 || qp_crf > 51 {
            SoftwareRateControlConfig {
                mode: super::h264::RateControlMode::Crf { crf: 10 },
                target_bitrate_kbps: 0,
                max_bitrate_kbps: None,
                qp_crf: 10,
                keyframe_interval: 60,
            }
        } else {
            SoftwareRateControlConfig::crf(qp_crf)
        };
        Self::with_rate_control(width, height, fps, rc, topology)
            .expect("valid default VP9 encoder configuration")
    }

    /// Build a software VP9 encoder honoring the complete rate-control surface
    /// (mode, target bitrate, max bitrate, QP/CRF, and keyframe interval).
    pub fn with_rate_control(
        width: usize,
        height: usize,
        fps: (u32, u32),
        rc_config: SoftwareRateControlConfig,
        topology: &ComputeTopology,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!(
                "VP9 software encoder requires dimensions >= 2x2 (got {width}x{height})"
            ));
        }
        let rate_control = SoftwareRateController::new(width, height, fps, rc_config);
        let initial_q = rate_control.next_q_index(true, true);
        Ok(Self {
            width,
            height,
            fps,
            rate_control,
            last_q_index: initial_q,
            frame_index: 0,
            last_ref: None,
            last_frame: None,
            last_was_keyframe: false,
            topology: topology.clone(),
        })
    }

    /// The configured frame rate numerator/denominator used for rate control.
    pub fn fps(&self) -> (u32, u32) {
        self.fps
    }

    /// The quantizer index used for the most recently encoded frame.
    pub fn last_q_index(&self) -> u8 {
        self.last_q_index
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into a VP9 keyframe or inter
    /// P-frame according to `force_keyframe` and the configured GOP interval.
    ///
    /// Returns `(packet_bytes, is_keyframe)` and propagates validation or
    /// encoding failures truthfully.
    pub fn encode_frame(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> Result<(Vec<u8>, bool), String> {
        let interval = u64::from(self.rate_control.keyframe_interval());
        let is_keyframe = force_keyframe
            || self.last_ref.is_none()
            || self.rate_control.is_lossless()
            || (self.frame_index % interval == 0);
        let q_index = self.rate_control.next_q_index(is_keyframe, true);
        let reference = if is_keyframe {
            None
        } else {
            self.last_ref.as_ref()
        };
        let (frame, recon) = encode_vp9_frame_with_recon(
            self.width,
            self.height,
            y,
            u,
            v,
            q_index,
            reference,
            Some(&self.topology),
        )?;
        self.rate_control.record_frame_bytes(frame.len());
        self.last_q_index = q_index;
        self.frame_index = self.frame_index.saturating_add(1);
        self.last_ref = Some(recon);
        self.last_frame = Some(frame.clone());
        self.last_was_keyframe = is_keyframe;
        Ok((frame, is_keyframe))
    }

    /// Encode a duplicate frame holding the most recent reconstructed picture.
    pub fn encode_duplicate_frame(&mut self) -> Result<(Vec<u8>, bool), String> {
        let Some(ref_frame) = self.last_ref.clone() else {
            return Err("No encoded VP9 picture available to hold".into());
        };
        let y: Vec<u8> = ref_frame.y.iter().map(|&s| s.min(255) as u8).collect();
        let u: Vec<u8> = ref_frame.u.iter().map(|&s| s.min(255) as u8).collect();
        let v: Vec<u8> = ref_frame.v.iter().map(|&s| s.min(255) as u8).collect();
        self.encode_frame(&y, &u, &v, false)
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture as a VP9 keyframe, propagating any
    /// input or encoder error truthfully.
    pub fn encode_keyframe_checked(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<Vec<u8>, String> {
        self.encode_frame(y, u, v, true).map(|(pkt, _)| pkt)
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into a VP9 keyframe.
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        self.encode_keyframe_checked(y, u, v)
            .expect("valid YUV420p plane slices for VP9 keyframe")
    }

    /// The most recent frame this encoder produced, for replay.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Whether the most recently produced frame was a keyframe.
    pub fn last_was_keyframe(&self) -> bool {
        self.last_was_keyframe
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::h264::RateControlMode;
    use crate::media_pipeline::types::MemoryPolicy;
    use crate::media_pipeline::vp9::Vp9Decoder;

    /// Read `count` bits starting at bit `start` of a byte slice, most
    /// significant bit first.
    fn read_bits(data: &[u8], start: usize, count: usize) -> u64 {
        let mut value = 0u64;
        for offset in 0..count {
            let position = start + offset;
            let bit = (data[position >> 3] >> (7 - (position & 7))) & 1;
            value = (value << 1) | u64::from(bit);
        }
        value
    }

    fn planes(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = (0..width * height)
            .map(|i| ((i * 7) % 220 + 16) as u8)
            .collect();
        let u = vec![110u8; (width / 2) * (height / 2)];
        let v = vec![145u8; (width / 2) * (height / 2)];
        (y, u, v)
    }

    #[test]
    fn the_encoded_keyframe_decodes_with_the_in_tree_decoder() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let (y, u, v) = planes(w, h);

        let mut enc = Vp9SoftwareEncoder::new(w, h, (30, 1), 24, &topology);
        let frame = enc.encode_keyframe(&y, &u, &v);

        let mut dec = Vp9Decoder::new();
        let decoded = dec
            .decode_packet(&frame)
            .expect("the recorded keyframe must decode with the in-tree decoder");
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert!(decoded.keyframe);
    }

    #[test]
    fn the_keyframe_opens_with_the_vp9_frame_sync_code() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(64, 48);
        let mut encoder = Vp9SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        assert_eq!(read_bits(&frame, 0, 2), 2);
        assert_eq!(read_bits(&frame, 2, 1), 0); // profile_low_bit
        assert_eq!(read_bits(&frame, 4, 1), 0); // show_existing_frame
        assert_eq!(read_bits(&frame, 5, 1), 0); // frame_type: keyframe
        assert_eq!(read_bits(&frame, 6, 1), 1); // show_frame
    }

    #[test]
    fn the_frame_header_carries_the_picture_geometry() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(320, 240);
        let mut encoder = Vp9SoftwareEncoder::new(320, 240, (25, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        assert_eq!(read_bits(&frame, 0, 2), 2); // frame sync code
        assert_eq!(read_bits(&frame, 8, 24), 0x49_83_42); // keyframe marker
        assert_eq!(read_bits(&frame, 36, 16), 319); // width minus one
        assert_eq!(read_bits(&frame, 52, 16), 239); // height minus one
    }

    #[test]
    fn the_frame_header_carries_the_quantizer_and_colour() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(64, 64);
        let mut encoder = Vp9SoftwareEncoder::new(64, 64, (30, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        assert_eq!(read_bits(&frame, 32, 3), 2); // colour space: BT.709
        assert_eq!(read_bits(&frame, 35, 1), 0); // limited range
        let expected_q = ((24u16 * 127) / 63).clamp(4, 110) as u64;
        assert_eq!(read_bits(&frame, 81, 8), expected_q);
    }

    #[test]
    fn the_last_frame_replays_the_most_recent_keyframe() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(32, 32);
        let mut encoder = Vp9SoftwareEncoder::new(32, 32, (25, 1), 20, &topology);
        assert!(encoder.last_frame().is_none());
        let frame = encoder.encode_keyframe(&y, &u, &v);
        assert_eq!(encoder.last_frame(), Some(frame.as_slice()));

        let y2: Vec<u8> = (0..32 * 32).map(|i| ((i * 13) % 200 + 20) as u8).collect();
        let second = encoder.encode_keyframe(&y2, &u, &v);
        assert_ne!(frame, second);
        assert_eq!(encoder.last_frame(), Some(second.as_slice()));
    }

    #[test]
    fn the_coded_payload_carries_the_picture_data() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let u = vec![128u8; 32 * 24];
        let v = vec![128u8; 32 * 24];

        let mut flat = Vp9SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let flat_frame = flat.encode_keyframe(&vec![128u8; 64 * 48], &u, &v);

        let mut textured = Vp9SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let y: Vec<u8> = (0..64 * 48).map(|i| ((i * 37) % 255) as u8).collect();
        let textured_frame = textured.encode_keyframe(&y, &u, &v);
        assert_ne!(flat_frame, textured_frame);
        assert!(
            textured_frame.len() > flat_frame.len(),
            "the textured frame must carry more coded data than the flat frame"
        );

        let mut again = Vp9SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let repeat = again.encode_keyframe(&y, &u, &v);
        assert_eq!(textured_frame, repeat);
    }

    #[test]
    fn inter_frames_gop_multi_tile_rate_control_and_errors_work_end_to_end() {
        let topology = ComputeTopology::discover(MemoryPolicy::Performance, false);
        let (w, h) = (320usize, 128usize);
        let (y0, u0, v0) = planes(w, h);
        let y1: Vec<u8> = y0.iter().map(|&p| p.saturating_add(12).min(235)).collect();

        // GOP of 3: keyframe, inter, inter, keyframe (multi-tile inter at width 320).
        let mut enc = Vp9SoftwareEncoder::with_rate_control(
            w,
            h,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Vbr,
                target_bitrate_kbps: 800,
                max_bitrate_kbps: Some(1_200),
                qp_crf: 24,
                keyframe_interval: 3,
            },
            &topology,
        )
        .expect("vp9 encoder");

        let (p0, k0) = enc.encode_frame(&y0, &u0, &v0, false).unwrap();
        let (p1, k1) = enc.encode_frame(&y1, &u0, &v0, false).unwrap();
        let (p2, k2) = enc.encode_frame(&y1, &u0, &v0, false).unwrap();
        let (p3, k3) = enc.encode_frame(&y0, &u0, &v0, false).unwrap();
        assert!(k0, "frame 0 must be a keyframe");
        assert!(!k1, "frame 1 must be an inter P-frame");
        assert!(!k2, "frame 2 must be an inter P-frame");
        assert!(k3, "frame 3 must start the next GOP with a keyframe");

        // All 4 packets must decode cleanly through the in-tree VP9 decoder.
        let mut dec = Vp9Decoder::new();
        let d0 = dec.decode_packet(&p0).expect("decode kf 0");
        let d1 = dec.decode_packet(&p1).expect("decode inter 1");
        let d2 = dec.decode_packet(&p2).expect("decode inter 2");
        let d3 = dec.decode_packet(&p3).expect("decode kf 3");
        assert!(d0.keyframe && !d1.keyframe && !d2.keyframe && d3.keyframe);
        assert_eq!((d1.width, d1.height), (w, h));

        // Higher target bitrate must produce a larger bitstream than lower bitrate.
        let mut low_enc = Vp9SoftwareEncoder::with_rate_control(
            96,
            64,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Cbr,
                target_bitrate_kbps: 30,
                max_bitrate_kbps: Some(45),
                qp_crf: 24,
                keyframe_interval: 30,
            },
            &topology,
        )
        .unwrap();
        let mut high_enc = Vp9SoftwareEncoder::with_rate_control(
            96,
            64,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Cbr,
                target_bitrate_kbps: 2_000,
                max_bitrate_kbps: Some(2_500),
                qp_crf: 24,
                keyframe_interval: 30,
            },
            &topology,
        )
        .unwrap();
        let (sy, su, sv) = planes(96, 64);
        let mut low_bytes = 0usize;
        let mut high_bytes = 0usize;
        for _ in 0..5 {
            low_bytes += low_enc.encode_frame(&sy, &su, &sv, false).unwrap().0.len();
            high_bytes += high_enc.encode_frame(&sy, &su, &sv, false).unwrap().0.len();
        }
        assert!(
            high_bytes > low_bytes,
            "higher bitrate must emit more VP9 bytes ({high_bytes} vs {low_bytes})"
        );
        assert!(low_enc.last_q_index() > high_enc.last_q_index());

        // Short plane slice must return Err (never silently swallow into empty Vec).
        let err = low_enc.encode_frame(&sy[..10], &su, &sv, false);
        assert!(err.is_err(), "short plane must propagate an explicit error");
    }
}
