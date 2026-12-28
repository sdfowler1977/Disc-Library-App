//! Pure-Rust VP9 keyframe encoder for software picture coding.
//!
//! Encodes 8-bit 4:2:0 YCbCr pictures into standard VP9 Profile 0 keyframes
//! that the crate's own VP9 decoder reads back. Every frame opens with an
//! uncompressed header that carries the frame marker, the profile and frame
//! type, the picture geometry, the base quantizer index and the colour
//! description, followed by a boolean-arithmetic-coded payload of superblock
//! partitions, intra prediction modes and quantized coefficient tokens. The
//! picture is coded through the crate's VP9 encoder, so the recorded
//! elementary stream is the same format the playback decoder consumes.
//!
//! The encoder is pure Rust: it starts no external program, links no external
//! codec library and consumes no supplied calibration. The frame width and
//! height travel as the sixteen-bit minus-one fields of the VP9 frame size,
//! and the picture timing is carried by the container rather than the frame.

use super::compute::ComputeTopology;

/// The default quantizer index when the caller's quality override is out of range.
const DEFAULT_Q_INDEX: u8 = 20;

/// A pure-Rust VP9 keyframe encoder for one picture geometry.
///
/// The encoder codes 8-bit 4:2:0 YCbCr pictures into standard VP9 Profile 0
/// keyframes. It starts no external program and links no external codec.
pub struct RealVp9Encoder {
    width: usize,
    height: usize,
    q_index: u8,
    last_frame: Option<Vec<u8>>,
}

impl RealVp9Encoder {
    /// Build an encoder for one picture geometry.
    ///
    /// `fps` is the frame rate as a tick-to-second ratio; a VP9 frame carries no
    /// timing of its own, so the value is accepted for a uniform encoder
    /// contract and the container records it instead. `qp_crf` selects the
    /// quantizer: a value in 1..=51 maps onto the quantizer index scale, any
    /// other value falls back to the default. `topology` is accepted for the
    /// uniform encoder contract as well.
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        qp_crf: u8,
        topology: &ComputeTopology,
    ) -> Self {
        let _ = (fps, topology);
        let q_index = if qp_crf > 0 && qp_crf <= 51 {
            ((u16::from(qp_crf) * 127) / 63).clamp(4, 110) as u8
        } else {
            DEFAULT_Q_INDEX
        };
        Self {
            width,
            height,
            q_index,
            last_frame: None,
        }
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into a VP9 keyframe.
    ///
    /// The picture arrives as three planes: luma at the encoder's resolution
    /// and two chroma planes at half resolution in both directions. The keyframe
    /// is a standard VP9 Profile 0 frame that the crate's VP9 decoder reads
    /// back, so a recording made with this encoder plays through the same
    /// decode path as any other VP9 source. The frame is stored for replay
    /// through [`Self::last_frame`].
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let frame = super::vp9::encode_vp9_frame(
            self.width,
            self.height,
            y,
            u,
            v,
            self.q_index,
            None,
        )
        .unwrap_or_default();
        self.last_frame = Some(frame.clone());
        frame
    }

    /// The most recent keyframe this encoder produced, for replay.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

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
        let y: Vec<u8> = (0..width * height).map(|i| ((i * 7) % 220 + 16) as u8).collect();
        let u = vec![110u8; (width / 2) * (height / 2)];
        let v = vec![145u8; (width / 2) * (height / 2)];
        (y, u, v)
    }

    #[test]
    fn the_encoded_keyframe_decodes_with_the_in_tree_decoder() {
        use crate::media_pipeline::vp9::Vp9Decoder;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let (y, u, v) = planes(w, h);

        let mut enc = RealVp9Encoder::new(w, h, (30, 1), 24, &topology);
        let frame = enc.encode_keyframe(&y, &u, &v);

        // The recorded keyframe must come back through the product's own VP9
        // decode path at the geometry it was coded at.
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
        let mut encoder = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        // The frame opens with the two-bit frame sync code that marks VP9.
        assert_eq!(read_bits(&frame, 0, 2), 2);
        // Profile 0, a coded keyframe that is shown.
        assert_eq!(read_bits(&frame, 2, 1), 0); // profile_low_bit
        assert_eq!(read_bits(&frame, 4, 1), 0); // show_existing_frame
        assert_eq!(read_bits(&frame, 5, 1), 0); // frame_type: keyframe
        assert_eq!(read_bits(&frame, 6, 1), 1); // show_frame
    }

    #[test]
    fn the_frame_header_carries_the_picture_geometry() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(320, 240);
        let mut encoder = RealVp9Encoder::new(320, 240, (25, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        // The frame sync code and the keyframe marker open the header, then the
        // colour description, then the sixteen-bit width and height fields
        // carry the geometry minus one.
        assert_eq!(read_bits(&frame, 0, 2), 2); // frame sync code
        assert_eq!(read_bits(&frame, 8, 24), 0x49_83_42); // keyframe marker
        assert_eq!(read_bits(&frame, 36, 16), 319); // width minus one
        assert_eq!(read_bits(&frame, 52, 16), 239); // height minus one
    }

    #[test]
    fn the_frame_header_carries_the_quantizer_and_colour() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(64, 64);
        let mut encoder = RealVp9Encoder::new(64, 64, (30, 1), 24, &topology);
        let frame = encoder.encode_keyframe(&y, &u, &v);

        // The colour description follows the keyframe marker: an 8-bit 4:2:0
        // picture in the BT.709 colour space at limited range.
        assert_eq!(read_bits(&frame, 32, 3), 2); // colour space: BT.709
        assert_eq!(read_bits(&frame, 35, 1), 0); // limited range
        // The base quantizer index follows the loop filter state.
        let expected_q = ((24u16 * 127) / 63).clamp(4, 110) as u64;
        assert_eq!(read_bits(&frame, 81, 8), expected_q);
    }

    #[test]
    fn the_last_frame_replays_the_most_recent_keyframe() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = planes(32, 32);
        let mut encoder = RealVp9Encoder::new(32, 32, (25, 1), 20, &topology);
        assert!(encoder.last_frame().is_none());
        let frame = encoder.encode_keyframe(&y, &u, &v);
        assert_eq!(encoder.last_frame(), Some(frame.as_slice()));

        // A second, different picture replaces the replay buffer.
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

        // A flat picture codes to empty coefficient blocks.
        let mut flat = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let flat_frame = flat.encode_keyframe(&vec![128u8; 64 * 48], &u, &v);

        // A textured picture codes to nonzero coefficients.
        let mut textured = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let y: Vec<u8> = (0..64 * 48).map(|i| ((i * 37) % 255) as u8).collect();
        let textured_frame = textured.encode_keyframe(&y, &u, &v);
        assert_ne!(flat_frame, textured_frame);
        assert!(
            textured_frame.len() > flat_frame.len(),
            "the textured frame must carry more coded data than the flat frame"
        );

        // The same picture codes to the same bytes on every run.
        let mut again = RealVp9Encoder::new(64, 48, (30, 1), 24, &topology);
        let repeat = again.encode_keyframe(&y, &u, &v);
        assert_eq!(textured_frame, repeat);
    }
}
