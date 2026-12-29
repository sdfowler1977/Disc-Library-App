//! Pure-Rust AV1 software encoder for picture coding.
//!
//! Encodes 8-bit 4:2:0 YCbCr pictures into spec-compliant AV1 temporal units:
//! an `OBU_SEQUENCE_HEADER` describing picture geometry, level, timing, and
//! colour, followed by an `OBU_FRAME` coding keyframes and inter-coded
//! P-frames. Multi-tile encoding spreads independent tile columns across the
//! supplied `ComputeTopology` worker pool while keeping the output bitstream
//! deterministic.
//!
//! The encoder honors configured rate-control modes (CBR, VBR, CRF, CQP),
//! target and maximum bitrates, frame rate, keyframe intervals, and truthful
//! error propagation, and its emitted bitstreams decode cleanly through both
//! in-tree AV1 decoders (`media_pipeline::av1::Av1Decoder` and
//! `media_pipeline::av1_comparison_codec::Av1Decoder`).

use super::av1::RealAv1Encoder as Av1TileEncoder;
use disc_library::media_pipeline::av1_comparison_codec::{encode_keyframe_obu, Av1EncodeConfig};
use super::compute::ComputeTopology;
use super::hevc::{SoftwareRateControlConfig, SoftwareRateController};
use crate::hevc_av1::{build_av1c, Av1Configuration, OBU_SEQUENCE_HEADER};

/// The picture limits the defined AV1 levels carry, from the specification's
/// level table: the level index, the largest luma picture size in samples, and
/// the largest picture edges in samples.
const LEVEL_LIMITS: [(u8, u64, u32, u32); 14] = [
    (0, 147_456, 2_048, 1_152),      // 2.0
    (1, 278_784, 2_816, 1_584),      // 2.1
    (4, 665_856, 4_352, 2_448),      // 3.0
    (5, 1_065_024, 5_504, 3_096),    // 3.1
    (8, 2_359_296, 6_144, 3_456),    // 4.0
    (9, 2_359_296, 6_144, 3_456),    // 4.1
    (12, 8_912_896, 8_192, 4_352),   // 5.0
    (13, 8_912_896, 8_192, 4_352),   // 5.1
    (14, 8_912_896, 8_192, 4_352),   // 5.2
    (15, 8_912_896, 8_192, 4_352),   // 5.3
    (16, 35_651_584, 16_384, 8_704), // 6.0
    (17, 35_651_584, 16_384, 8_704), // 6.1
    (18, 35_651_584, 16_384, 8_704), // 6.2
    (19, 35_651_584, 16_384, 8_704), // 6.3
];

/// A writer over the bit-packed fields of an AV1 sequence header.
struct BitWriter {
    bytes: Vec<u8>,
    position: usize,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            bytes: Vec::new(),
            position: 0,
        }
    }

    fn u(&mut self, count: usize, value: u64) -> &mut Self {
        for index in (0..count).rev() {
            let bit = ((value >> index) & 1) as u8;
            if self.position % 8 == 0 {
                self.bytes.push(0);
            }
            let last = self.bytes.len() - 1;
            self.bytes[last] |= bit << (7 - self.position % 8);
            self.position += 1;
        }
        self
    }

    fn trailing_bits(&mut self) {
        self.u(1, 1);
        while self.position % 8 != 0 {
            self.u(1, 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.trailing_bits();
        self.bytes
    }
}

fn leb128(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
    out
}

fn wrap_obu(unit_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut unit = Vec::with_capacity(1 + 10 + payload.len());
    unit.push((unit_type << 3) | 0x02);
    unit.extend_from_slice(&leb128(payload.len() as u64));
    unit.extend_from_slice(payload);
    unit
}

/// Choose the lowest level index whose picture limits hold for the geometry; a
/// picture larger than every defined level carries level index 31.
fn select_level_index(width: usize, height: usize) -> u8 {
    let samples = (width as u64) * (height as u64);
    for &(level_index, max_samples, max_width, max_height) in &LEVEL_LIMITS {
        if samples <= max_samples
            && (width as u64) <= u64::from(max_width)
            && (height as u64) <= u64::from(max_height)
        {
            return level_index;
        }
    }
    31
}

fn frame_size_bits(value: u64) -> usize {
    if value == 0 {
        1
    } else {
        64 - value.leading_zeros() as usize
    }
}

/// Build an AV1 §5.5.1 `OBU_SEQUENCE_HEADER` matching either the multi-tile
/// KEY+INTER backend (`enable_inter_tools == true`) or the arbitrary-geometry
/// intra backend (`enable_inter_tools == false`).
fn build_sequence_header(
    width: usize,
    height: usize,
    fps: (u32, u32),
    level_index: u8,
    enable_inter_tools: bool,
) -> Vec<u8> {
    let mut bits = BitWriter::new();
    bits.u(3, 0); // seq_profile: Main (0)
    bits.u(1, 0); // still_picture
    bits.u(1, 0); // reduced_still_picture_header
    let timing_present = fps.0 > 0 && fps.1 > 0;
    bits.u(1, u64::from(timing_present));
    if timing_present {
        bits.u(32, u64::from(fps.1)); // num_units_in_display_tick
        bits.u(32, u64::from(fps.0)); // time_scale
        bits.u(1, 0); // equal_picture_interval
        bits.u(1, 0); // decoder_model_info_present_flag
    }
    bits.u(1, 0); // initial_display_delay_present_flag
    bits.u(5, 0); // operating_points_cnt_minus_1 = 0
    bits.u(12, 0); // operating_point_idc[0]
    bits.u(5, u64::from(level_index));
    if level_index > 7 {
        bits.u(1, 0); // seq_tier[0]: Main
    }
    let width_m1 = (width as u64).saturating_sub(1);
    let height_m1 = (height as u64).saturating_sub(1);
    let width_bits = frame_size_bits(width_m1);
    let height_bits = frame_size_bits(height_m1);
    bits.u(4, (width_bits - 1) as u64);
    bits.u(4, (height_bits - 1) as u64);
    bits.u(width_bits, width_m1);
    bits.u(height_bits, height_m1);
    bits.u(1, 0); // frame_id_numbers_present_flag
    bits.u(1, 0); // use_128x128_superblock = 0 (64x64)
    bits.u(1, 0); // enable_filter_intra
    bits.u(1, 0); // enable_intra_edge_filter
    bits.u(1, 0); // enable_interintra_compound
    bits.u(1, 0); // enable_masked_compound
    bits.u(1, 0); // enable_warped_motion
    bits.u(1, 0); // enable_dual_filter
    if enable_inter_tools {
        bits.u(1, 1); // enable_order_hint = 1
        bits.u(1, 0); // enable_jnt_comp = 0
        bits.u(1, 0); // enable_ref_frame_mvs = 0
        bits.u(1, 0); // seq_choose_screen_content_tools = 0
        bits.u(1, 0); // seq_force_screen_content_tools = 0
        bits.u(3, 6); // order_hint_bits_minus_1 = 6
        bits.u(1, 0); // enable_superres = 0
        bits.u(1, 1); // enable_cdef = 1
        bits.u(1, 0); // enable_restoration = 0
    } else {
        bits.u(1, 0); // enable_order_hint = 0
        bits.u(1, 1); // seq_choose_screen_content_tools = 1
        bits.u(1, 1); // seq_choose_integer_mv = 1
        bits.u(1, 0); // enable_superres = 0
        bits.u(1, 0); // enable_cdef = 0
        bits.u(1, 0); // enable_restoration = 0
    }
    // color_config(): 8-bit 4:2:0 BT.709 full range.
    bits.u(1, 0); // high_bitdepth
    bits.u(1, 0); // monochrome
    bits.u(1, 1); // color_description_present_flag
    bits.u(8, 1); // color_primaries: BT.709
    bits.u(8, 1); // transfer_characteristics: BT.709
    bits.u(8, 1); // matrix_coefficients: BT.709
    bits.u(1, 1); // color_range: full range
    bits.u(2, 0); // chroma_sample_position: unknown
    bits.u(1, 0); // separate_uv_delta_q
    bits.u(1, 0); // film_grain_params_present
    wrap_obu(OBU_SEQUENCE_HEADER, &bits.finish())
}

enum Av1CodingBackend {
    /// Spec-compliant multi-tile KEY + INTER encoder (16-aligned geometry).
    MultiTileInter(Box<Av1TileEncoder>),
    /// Spec-compliant arbitrary-geometry keyframe encoder.
    ArbitraryIntra,
}

/// Pure-Rust AV1 Main Profile 8-bit 4:2:0 software encoder.
///
/// Codes YUV 4:2:0 pictures into spec-compliant AV1 temporal units with
/// keyframes, inter-coded P-frames across the configured GOP interval,
/// per-frame rate control, multicore tile encoding across `ComputeTopology`,
/// and truthful error propagation.
pub struct Av1SoftwareEncoder {
    width: usize,
    height: usize,
    fps: (u32, u32),
    rate_control: SoftwareRateController,
    last_q_index: u8,
    level_index: u8,
    sequence_header_obu: Vec<u8>,
    frame_index: u64,
    last_frame: Option<Vec<u8>>,
    backend: Av1CodingBackend,
    topology: ComputeTopology,
}

impl Av1SoftwareEncoder {
    /// Build a software AV1 encoder using CRF rate control at `qp_crf`.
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
            .expect("valid default AV1 encoder configuration")
    }

    /// Build a software AV1 encoder honoring the complete rate-control surface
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
                "AV1 software encoder requires dimensions >= 2x2 (got {width}x{height})"
            ));
        }
        let rate_control = SoftwareRateController::new(width, height, fps, rc_config);
        let initial_q = rate_control.next_q_index(true, false).max(1);
        let level_index = select_level_index(width, height);
        let use_inter = width >= 16 && height >= 16 && width % 16 == 0 && height % 16 == 0;
        let sequence_header_obu = build_sequence_header(width, height, fps, level_index, use_inter);
        let av1c_record = build_av1c(&Av1Configuration {
            profile: 0,
            level_index,
            tier: 0,
            bit_depth: 8,
            monochrome: false,
            chroma_subsampling_x: true,
            chroma_subsampling_y: true,
            chroma_sample_position: 0,
            initial_presentation_delay: None,
            config_obus: sequence_header_obu.clone(),
        });
        let backend = if use_inter {
            let sb_cols = width.div_ceil(64).max(1);
            let max_cols_log2 = if sb_cols <= 1 {
                0u8
            } else {
                (usize::BITS - (sb_cols - 1).leading_zeros()) as u8
            };
            let workers = topology.resolve_workers(0, sb_cols);
            let mut tile_cols_log2 = 0u8;
            while tile_cols_log2 < max_cols_log2 && (1usize << (tile_cols_log2 + 1)) <= workers {
                tile_cols_log2 += 1;
            }
            let fps_int = if fps.0 > 0 && fps.1 > 0 {
                (fps.0 / fps.1).max(1)
            } else {
                30
            };
            let mut inner = Av1TileEncoder::new(width, height, fps_int, initial_q, tile_cols_log2);
            inner.set_sequence_header_obu(sequence_header_obu.clone(), av1c_record);
            Av1CodingBackend::MultiTileInter(Box::new(inner))
        } else {
            Av1CodingBackend::ArbitraryIntra
        };
        Ok(Self {
            width,
            height,
            fps,
            rate_control,
            last_q_index: initial_q,
            level_index,
            sequence_header_obu,
            frame_index: 0,
            last_frame: None,
            backend,
            topology: topology.clone(),
        })
    }

    /// The quantizer index used for the most recently encoded frame.
    pub fn last_q_index(&self) -> u8 {
        self.last_q_index
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into a spec-compliant AV1 temporal
    /// unit (keyframe or inter P-frame according to `force_keyframe` and the
    /// configured GOP interval). Returns `(temporal_unit, is_keyframe)`.
    pub fn encode_frame(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> Result<(Vec<u8>, bool), String> {
        let width = self.width;
        let height = self.height;
        let cw = width.div_ceil(2);
        let ch = height.div_ceil(2);
        let expected_y = width
            .checked_mul(height)
            .ok_or_else(|| "AV1 luma plane size overflow".to_string())?;
        let expected_c = cw
            .checked_mul(ch)
            .ok_or_else(|| "AV1 chroma plane size overflow".to_string())?;
        if y.len() < expected_y || u.len() < expected_c || v.len() < expected_c {
            return Err(format!(
                "AV1 software encoder plane size mismatch for {width}x{height}: got Y={}, U={}, V={} (need >= {expected_y}/{expected_c}/{expected_c})",
                y.len(),
                u.len(),
                v.len()
            ));
        }
        let y_slice = &y[..expected_y];
        let u_slice = &u[..expected_c];
        let v_slice = &v[..expected_c];

        let interval = u64::from(self.rate_control.keyframe_interval());
        let is_keyframe = match self.backend {
            Av1CodingBackend::MultiTileInter(_) => {
                force_keyframe || self.frame_index == 0 || (self.frame_index % interval == 0)
            }
            Av1CodingBackend::ArbitraryIntra => true,
        };
        let q_index = self.rate_control.next_q_index(is_keyframe, false).max(1);

        let temporal_unit = match &mut self.backend {
            Av1CodingBackend::MultiTileInter(inner) => {
                inner.set_base_q_idx(q_index);
                inner.encode_yuv420p_with_topology(
                    &self.topology,
                    y_slice,
                    u_slice,
                    v_slice,
                    is_keyframe,
                    true,
                    0xFF,
                )?
            }
            Av1CodingBackend::ArbitraryIntra => {
                let y16: Vec<u16> = y_slice.iter().map(|&b| u16::from(b)).collect();
                let u16p: Vec<u16> = u_slice.iter().map(|&b| u16::from(b)).collect();
                let v16p: Vec<u16> = v_slice.iter().map(|&b| u16::from(b)).collect();
                let cfg = Av1EncodeConfig {
                    width,
                    height,
                    bit_depth: 8,
                    subsampling_x: true,
                    subsampling_y: true,
                    monochrome: false,
                    base_q_idx: q_index,
                    color_primaries: 1,
                    transfer_characteristics: 1,
                    matrix_coefficients: 1,
                    full_range: true,
                    frame_rate: if self.fps.0 > 0 && self.fps.1 > 0 {
                        Some(self.fps)
                    } else {
                        None
                    },
                };
                let frame_obu = encode_keyframe_obu(&cfg, &y16, &u16p, &v16p)?;
                let mut tu = Vec::with_capacity(self.sequence_header_obu.len() + frame_obu.len());
                tu.extend_from_slice(&self.sequence_header_obu);
                tu.extend_from_slice(&frame_obu);
                tu
            }
        };

        self.rate_control.record_frame_bytes(temporal_unit.len());
        self.last_q_index = q_index;
        self.frame_index = self.frame_index.saturating_add(1);
        self.last_frame = Some(temporal_unit.clone());
        Ok((temporal_unit, is_keyframe))
    }

    /// Emit a duplicate frame holding the most recent encoded picture.
    pub fn encode_duplicate_frame(&mut self) -> Result<(Vec<u8>, bool), String> {
        if self.last_frame.is_none() {
            return Err("No encoded AV1 picture available to hold".into());
        }
        match &mut self.backend {
            Av1CodingBackend::MultiTileInter(inner) => {
                let obu = inner.encode_show_existing_frame(0);
                self.frame_index = self.frame_index.saturating_add(1);
                Ok((obu, false))
            }
            Av1CodingBackend::ArbitraryIntra => {
                let sample = self
                    .last_frame
                    .clone()
                    .ok_or("No encoded AV1 picture available to hold")?;
                self.frame_index = self.frame_index.saturating_add(1);
                Ok((sample, true))
            }
        }
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into an AV1 keyframe temporal unit,
    /// returning an explicit error on invalid plane sizes.
    pub fn encode_keyframe_checked(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<Vec<u8>, String> {
        self.encode_frame(y, u, v, true).map(|(tu, _)| tu)
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into an AV1 keyframe temporal unit.
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        self.encode_keyframe_checked(y, u, v)
            .expect("valid YUV420p plane slices for AV1 keyframe")
    }

    /// The most recent temporal unit this encoder produced, for replay.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// The codec configuration record (`av1C`) that describes this stream.
    pub fn av1c(&self) -> Vec<u8> {
        let configuration = Av1Configuration {
            profile: 0,
            level_index: self.level_index,
            tier: 0,
            bit_depth: 8,
            monochrome: false,
            chroma_subsampling_x: true,
            chroma_subsampling_y: true,
            chroma_sample_position: 0,
            initial_presentation_delay: None,
            config_obus: self.sequence_header_obu.clone(),
        };
        build_av1c(&configuration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevc_av1::{parse_av1c, parse_sequence_header, split_obu};
    use crate::media_pipeline::av1::SoftwareAv1Decoder;
    use disc_library::media_pipeline::av1_comparison_codec::Av1Decoder as ComparisonAv1Decoder;
    use crate::media_pipeline::h264::RateControlMode;
    use crate::media_pipeline::types::MemoryPolicy;

    const OBU_FRAME: u8 = 6;

    fn frame_payload(unit: &[u8]) -> Vec<u8> {
        let sequence = split_obu(unit).expect("the sequence unit splits");
        let frame = split_obu(&unit[sequence.length..]).expect("the frame unit splits");
        frame.payload.to_vec()
    }

    #[test]
    fn the_keyframe_temporal_unit_carries_a_sequence_header_that_reads_back() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = Av1SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let y: Vec<u8> = (0..64 * 48).map(|i| ((i * 7) % 220 + 16) as u8).collect();
        let u = vec![110u8; 32 * 24];
        let v = vec![145u8; 32 * 24];
        let unit = encoder.encode_keyframe(&y, &u, &v);

        let first = split_obu(&unit).expect("the first unit splits");
        assert_eq!(first.header.unit_type, OBU_SEQUENCE_HEADER);
        assert!(first.header.has_size_field);
        let header =
            parse_sequence_header(&unit[..first.length]).expect("the sequence header reads");
        assert_eq!(header.profile, 0);
        assert_eq!(header.width, 64);
        assert_eq!(header.height, 48);
        assert_eq!(header.level_index, 0);
        assert_eq!(header.tier, 0);
        assert_eq!(header.frame_rate, Some((30, 1)));
        assert_eq!(header.bit_depth, 8);
        assert!(!header.monochrome);
        assert!(header.chroma_subsampling_x && header.chroma_subsampling_y);
        assert!(!header.film_grain_params_present);
        let colour = header.colour.expect("the header describes its colour");
        assert_eq!(
            (
                colour.primaries,
                colour.transfer_characteristics,
                colour.matrix_coefficients
            ),
            (1, 1, 1)
        );
        assert!(colour.full_range);

        let frame = split_obu(&unit[first.length..]).expect("the frame unit splits");
        assert_eq!(frame.header.unit_type, OBU_FRAME);
        assert!(frame.header.has_size_field);
        assert!(frame.payload.len() > 2);
    }

    #[test]
    fn the_codec_configuration_record_describes_the_sequence() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let encoder = Av1SoftwareEncoder::new(128, 96, (30, 1), 24, &topology);
        let record = encoder.av1c();
        assert_eq!(record[0], 0x81);
        assert_eq!(record[1], encoder.level_index);
        assert_eq!(record[1] & 0x1f, 0);
        assert_eq!(record[2], 0b0000_1100);
        assert_eq!(record[3], 0b0000_0000);

        let parsed = parse_av1c(&record).expect("the record reads");
        assert_eq!(parsed.profile, 0);
        assert_eq!(parsed.level_index, encoder.level_index);
        assert_eq!(parsed.bit_depth, 8);
        assert!(!parsed.monochrome);
        assert!(parsed.chroma_subsampling_x && parsed.chroma_subsampling_y);
        assert_eq!(parsed.initial_presentation_delay, None);
        assert_eq!(parsed.config_obus, encoder.sequence_header_obu);

        let header = parse_sequence_header(&parsed.config_obus).expect("the header reads");
        assert_eq!(header.width, 128);
        assert_eq!(header.height, 96);
        assert_eq!(header.frame_rate, Some((30, 1)));
    }

    #[test]
    fn the_last_frame_replays_the_most_recent_temporal_unit() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = Av1SoftwareEncoder::new(32, 32, (25, 1), 20, &topology);
        let u = vec![120u8; 16 * 16];
        let v = vec![135u8; 16 * 16];
        let y = vec![90u8; 32 * 32];
        assert!(encoder.last_frame().is_none());
        let unit = encoder.encode_keyframe(&y, &u, &v);
        assert_eq!(encoder.last_frame(), Some(unit.as_slice()));

        let y2: Vec<u8> = (0..32 * 32).map(|i| ((i * 13) % 200 + 20) as u8).collect();
        let second = encoder.encode_keyframe(&y2, &u, &v);
        assert_ne!(unit, second);
        assert_eq!(encoder.last_frame(), Some(second.as_slice()));
    }

    #[test]
    fn the_level_selection_follows_the_picture_size() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let encoder = Av1SoftwareEncoder::new(1920, 1080, (30, 1), 24, &topology);
        assert_eq!(encoder.level_index, 8);
        let header =
            parse_sequence_header(&encoder.sequence_header_obu).expect("the header reads");
        assert_eq!(header.level_index, 8);
        assert_eq!(header.tier, 0);
        assert_eq!(header.level_name(), "4.0");
        assert_eq!(header.width, 1920);
        assert_eq!(header.height, 1080);
        let record = encoder.av1c();
        assert_eq!(record[1], 8);
    }

    #[test]
    fn a_picture_with_no_frame_rate_carries_no_timing_information() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let encoder = Av1SoftwareEncoder::new(64, 48, (0, 0), 24, &topology);
        let header =
            parse_sequence_header(&encoder.sequence_header_obu).expect("the sequence header reads");
        assert_eq!(header.frame_rate, None);
        assert_eq!(header.width, 64);
        let record = encoder.av1c();
        let parsed = parse_av1c(&record).expect("the record reads");
        assert_eq!(parsed.config_obus, encoder.sequence_header_obu);
    }

    #[test]
    fn the_coded_payload_carries_the_picture_data() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let u = vec![128u8; 32 * 24];
        let v = vec![128u8; 32 * 24];

        let mut flat = Av1SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let flat_unit = flat.encode_keyframe(&vec![128u8; 64 * 48], &u, &v);

        let mut textured = Av1SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let y: Vec<u8> = (0..64 * 48).map(|i| ((i * 37) % 255) as u8).collect();
        let textured_unit = textured.encode_keyframe(&y, &u, &v);
        assert_ne!(flat_unit, textured_unit);
        assert!(
            frame_payload(&textured_unit).len() > frame_payload(&flat_unit).len(),
            "the textured frame must carry more coded data than the flat frame"
        );

        let mut again = Av1SoftwareEncoder::new(64, 48, (30, 1), 24, &topology);
        let repeat = again.encode_keyframe(&y, &u, &v);
        assert_eq!(textured_unit, repeat);
    }

    #[test]
    fn gop_key_and_inter_frames_decode_in_both_in_tree_av1_decoders() {
        let topology = ComputeTopology::discover(MemoryPolicy::Performance, false);
        let (w, h) = (128usize, 64usize);
        let y0: Vec<u8> = (0..w * h).map(|i| ((i * 19 + 24) % 220 + 16) as u8).collect();
        let y1: Vec<u8> = y0.iter().map(|&p| p.saturating_add(14).min(235)).collect();
        let u = vec![116u8; (w / 2) * (h / 2)];
        let v = vec![142u8; (w / 2) * (h / 2)];

        let mut enc = Av1SoftwareEncoder::with_rate_control(
            w,
            h,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Vbr,
                target_bitrate_kbps: 600,
                max_bitrate_kbps: Some(900),
                qp_crf: 24,
                keyframe_interval: 3,
            },
            &topology,
        )
        .expect("av1 encoder");

        let (tu0, k0) = enc.encode_frame(&y0, &u, &v, false).unwrap();
        let (tu1, k1) = enc.encode_frame(&y1, &u, &v, false).unwrap();
        let (tu2, k2) = enc.encode_frame(&y1, &u, &v, false).unwrap();
        let (tu3, k3) = enc.encode_frame(&y0, &u, &v, false).unwrap();
        assert!(k0 && !k1 && !k2 && k3, "GOP must alternate KEY, INTER, INTER, KEY");

        // 1. Decode through media_pipeline::av1::SoftwareAv1Decoder.
        let mut primary_dec =
            SoftwareAv1Decoder::from_av1c(&enc.av1c()).expect("open primary AV1 decoder");
        let mut primary_count = 0usize;
        for tu in [&tu0, &tu1, &tu2, &tu3] {
            let frames = primary_dec
                .decode_temporal_unit(tu)
                .expect("primary AV1 decoder must decode KEY+INTER stream");
            assert_eq!(frames.len(), 1);
            assert_eq!((frames[0].width, frames[0].height), (w, h));
            primary_count += 1;
        }
        assert_eq!(primary_count, 4);

        // 2. Decode through media_pipeline::av1_comparison_codec::Av1Decoder (used by MKV source loader).
        let mut cmp_dec = ComparisonAv1Decoder::new();
        cmp_dec
            .load_av1c(&enc.av1c())
            .expect("comparison AV1 decoder must load av1C");
        let mut cmp_count = 0usize;
        for tu in [&tu0, &tu1, &tu2, &tu3] {
            cmp_dec
                .decode_temporal_unit(
                    tu,
                    |_| Ok(()),
                    |frame| {
                        assert_eq!((frame.width, frame.height), (w, h));
                        cmp_count += 1;
                        Ok(())
                    },
                )
                .expect("comparison AV1 decoder must decode KEY+INTER stream");
        }
        assert_eq!(cmp_count, 4);
    }

    #[test]
    fn rate_control_bitrate_arbitrary_geometry_and_error_propagation_work() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (96usize, 64usize);
        let y: Vec<u8> = (0..w * h).map(|i| ((i * 37) % 235 + 10) as u8).collect();
        let u = vec![118u8; (w / 2) * (h / 2)];
        let v = vec![138u8; (w / 2) * (h / 2)];

        let mut low_br = Av1SoftwareEncoder::with_rate_control(
            w,
            h,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Cbr,
                target_bitrate_kbps: 25,
                max_bitrate_kbps: Some(40),
                qp_crf: 24,
                keyframe_interval: 30,
            },
            &topology,
        )
        .unwrap();
        let mut high_br = Av1SoftwareEncoder::with_rate_control(
            w,
            h,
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

        let mut low_bytes = 0usize;
        let mut high_bytes = 0usize;
        for _ in 0..5 {
            low_bytes += low_br.encode_frame(&y, &u, &v, false).unwrap().0.len();
            high_bytes += high_br.encode_frame(&y, &u, &v, false).unwrap().0.len();
        }
        assert!(
            high_bytes > low_bytes,
            "higher target bitrate must emit more AV1 bytes ({high_bytes} vs {low_bytes})"
        );
        assert!(low_br.last_q_index() > high_br.last_q_index());

        // Short plane slice must fail truthfully.
        assert!(low_br.encode_frame(&y[..8], &u, &v, false).is_err());

        // Non-16-multiple geometry (e.g. 80x44) must encode and decode cleanly.
        let mut odd = Av1SoftwareEncoder::new(80, 44, (30, 1), 24, &topology);
        let oy: Vec<u8> = (0..80 * 44).map(|i| ((i * 23) % 220 + 16) as u8).collect();
        let ou = vec![128u8; 40 * 22];
        let ov = vec![128u8; 40 * 22];
        let (otu, okf) = odd.encode_frame(&oy, &ou, &ov, false).unwrap();
        assert!(okf);
        let mut cmp_dec = ComparisonAv1Decoder::new();
        let mut decoded = 0usize;
        cmp_dec
            .decode_temporal_unit(
                &otu,
                |_| Ok(()),
                |f| {
                    assert_eq!((f.width, f.height), (80, 44));
                    decoded += 1;
                    Ok(())
                },
            )
            .expect("non-16-multiple AV1 frame decodes");
        assert_eq!(decoded, 1);
    }
}
