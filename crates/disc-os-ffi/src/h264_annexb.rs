//! Pure-Rust live bitstream packers shared by Windows Media Foundation hardware
//! MFT and Linux NVENC/VA-API live encoders:
//!
//! - **H.264 / AVC**: Annex-B -> ISO/IEC 14496-15 AVCC (`avcC` + 4-byte BE length-prefixed NALUs)
//! - **HEVC / H.265**: Annex-B -> ISO/IEC 14496-15 HVCC (`hvcC` + 4-byte BE length-prefixed NALUs)
//! - **AV1**: Raw OBUs -> ISO/IEC AV1 `av1C` (`AV1CodecConfigurationRecord`) + raw OBU access units

/// Codec carried by a live hardware or software stream encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveVideoCodec {
    H264,
    Hevc,
    Av1,
}

impl LiveVideoCodec {
    /// FourCC used by Enhanced RTMP v2 (`avc1`, `hvc1`, `av01`).
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::H264 => *b"avc1",
            Self::Hevc => *b"hvc1",
            Self::Av1 => *b"av01",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
        }
    }
}

/// One encoded H.264 access unit formatted for RTMP/FLV, SRT, WHIP, and Replay Buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedH264Frame {
    /// Four-byte big-endian length-prefixed NAL units (slices/SEI; SPS/PPS/AUD excluded).
    pub avcc_sample: Vec<u8>,
    /// True when the access unit contains an IDR slice (NALU type 5).
    pub keyframe: bool,
    /// Updated ISO/IEC 14496-15 `AVCDecoderConfigurationRecord` whenever SPS/PPS
    /// are available (emitted on every keyframe so late-joining receivers lock cleanly).
    pub avcc_record: Option<Vec<u8>>,
}

/// Codec-agnostic encoded video access unit for H.264 (`avcC`), HEVC (`hvcC`), or AV1 (`av1C`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedVideoFrame {
    pub codec: LiveVideoCodec,
    /// Wire-ready access unit bytes: 4-byte length-prefixed NALUs for H.264/HEVC,
    /// or raw OBU sequence for AV1.
    pub sample: Vec<u8>,
    /// True for IDR / IRAP / AV1 KEY_FRAME access units.
    pub keyframe: bool,
    /// Codec configuration record (`avcC` / `hvcC` / `av1C`) emitted on keyframes or config changes.
    pub config_record: Option<Vec<u8>>,
}

impl From<EncodedH264Frame> for EncodedVideoFrame {
    fn from(f: EncodedH264Frame) -> Self {
        Self {
            codec: LiveVideoCodec::H264,
            sample: f.avcc_sample,
            keyframe: f.keyframe,
            config_record: f.avcc_record,
        }
    }
}

/// Stateful H.264 Annex-B splitter that caches the active SPS/PPS and packages
/// hardware-encoder output into AVCC samples + `avcC` configuration records.
#[derive(Clone, Debug, Default)]
pub struct H264AnnexBPacker {
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
}

impl H264AnnexBPacker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the current ISO/IEC 14496-15 `AVCDecoderConfigurationRecord`, if
    /// both SPS and PPS have been observed.
    pub fn avcc_record(&self) -> Option<Vec<u8>> {
        let sps = self.sps.as_deref()?;
        let pps = self.pps.as_deref()?;
        if sps.len() < 4
            || pps.is_empty()
            || sps.len() > u16::MAX as usize
            || pps.len() > u16::MAX as usize
        {
            return None;
        }
        let mut out = Vec::with_capacity(11 + sps.len() + pps.len());
        out.push(0x01); // configurationVersion
        out.push(sps[1]); // AVCProfileIndication
        out.push(sps[2]); // profile_compatibility
        out.push(sps[3]); // AVCLevelIndication
        out.push(0xFF); // 6 bits reserved (1s) + lengthSizeMinusOne (3 => 4-byte NALU lengths)
        out.push(0xE1); // 3 bits reserved (1s) + numOfSequenceParameterSets (1)
        out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        out.extend_from_slice(sps);
        out.push(0x01); // numOfPictureParameterSets (1)
        out.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        out.extend_from_slice(pps);
        Some(out)
    }

    /// Parse one Annex-B access unit produced by a hardware encoder and package
    /// it into an [`EncodedH264Frame`]. Returns `None` if the buffer contained
    /// only parameter sets or padding with no coded slice NAL units.
    pub fn pack_annex_b(&mut self, annex_b: &[u8]) -> Option<EncodedH264Frame> {
        let mut avcc_sample = Vec::with_capacity(annex_b.len() + 16);
        let mut keyframe = false;
        let mut has_vcl = false;
        let mut updated_ps = false;

        for nalu in split_annex_b_nalus(annex_b) {
            if nalu.is_empty() {
                continue;
            }
            let nalu_type = nalu[0] & 0x1F;
            match nalu_type {
                7 => {
                    if self.sps.as_deref() != Some(nalu) {
                        self.sps = Some(nalu.to_vec());
                        updated_ps = true;
                    }
                }
                8 => {
                    if self.pps.as_deref() != Some(nalu) {
                        self.pps = Some(nalu.to_vec());
                        updated_ps = true;
                    }
                }
                9 | 12 => {
                    // Omit Access Unit Delimiter & Filler Data from AVCC payload.
                }
                5 => {
                    keyframe = true;
                    has_vcl = true;
                    push_len_prefixed_nalu(&mut avcc_sample, nalu);
                }
                1..=4 => {
                    has_vcl = true;
                    push_len_prefixed_nalu(&mut avcc_sample, nalu);
                }
                _ => {
                    // Keep SEI (6) and any supplemental units intact.
                    push_len_prefixed_nalu(&mut avcc_sample, nalu);
                }
            }
        }

        if !has_vcl || avcc_sample.is_empty() {
            return None;
        }
        let avcc_record = if keyframe || updated_ps {
            self.avcc_record()
        } else {
            None
        };
        Some(EncodedH264Frame {
            avcc_sample,
            keyframe,
            avcc_record,
        })
    }
}

/// Stateful HEVC (H.265) Annex-B splitter that caches VPS/SPS/PPS and packages
/// hardware-encoder output into HVCC samples + ISO/IEC 14496-15 `hvcC` records.
#[derive(Clone, Debug, Default)]
pub struct HevcAnnexBPacker {
    vps: Option<Vec<u8>>,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
}

impl HevcAnnexBPacker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a standards-compliant ISO/IEC 14496-15 §8.3.3.1.2 `HEVCDecoderConfigurationRecord`
    /// (`hvcC`) from cached VPS, SPS, and PPS NAL units.
    pub fn hvcc_record(&self) -> Option<Vec<u8>> {
        let sps = self.sps.as_deref()?;
        let pps = self.pps.as_deref()?;
        if sps.len() < 15 || pps.len() < 2 {
            return None;
        }
        // Unescape emulation-prevention bytes (`00 00 03`) from SPS RBSP to extract
        // the exact 12-byte `profile_tier_level` block starting at `rbsp[1..13]`.
        let rbsp = unescape_rbsp(&sps[2..]);
        if rbsp.len() < 13 {
            return None;
        }
        let ptl = &rbsp[1..13];
        let profile_idc = ptl[0] & 0x1F;
        let bit_depth_minus8: u8 = if profile_idc == 2 { 2 } else { 0 }; // Main 10 => 10-bit

        let mut arrays: Vec<(u8, &[u8])> = Vec::with_capacity(3);
        if let Some(vps) = self.vps.as_deref() {
            if vps.len() <= u16::MAX as usize {
                arrays.push((32, vps));
            }
        }
        if sps.len() <= u16::MAX as usize {
            arrays.push((33, sps));
        }
        if pps.len() <= u16::MAX as usize {
            arrays.push((34, pps));
        }

        let mut out = Vec::with_capacity(64 + sps.len() + pps.len());
        out.push(0x01); // configurationVersion
        out.extend_from_slice(ptl); // general_profile_space..general_level_idc (12 bytes)
        out.extend_from_slice(&[0xF0, 0x00]); // reserved + min_spatial_segmentation_idc=0
        out.push(0xFC); // reserved + parallelismType=0
        out.push(0xFD); // reserved + chromaFormat=1 (4:2:0)
        out.push(0xF8 | (bit_depth_minus8 & 0x07)); // bitDepthLumaMinus8
        out.push(0xF8 | (bit_depth_minus8 & 0x07)); // bitDepthChromaMinus8
        out.extend_from_slice(&[0x00, 0x00]); // avgFrameRate=0
        out.push(0x0F); // constantFrameRate=0, numTemporalLayers=1, temporalIdNested=1, lengthSizeMinusOne=3
        out.push(arrays.len() as u8);
        for (nal_type, nalu) in arrays {
            out.push(0x80 | (nal_type & 0x3F)); // array_completeness=1
            out.extend_from_slice(&1u16.to_be_bytes());
            out.extend_from_slice(&(nalu.len() as u16).to_be_bytes());
            out.extend_from_slice(nalu);
        }
        Some(out)
    }

    pub fn pack_annex_b(&mut self, annex_b: &[u8]) -> Option<EncodedVideoFrame> {
        let mut hvcc_sample = Vec::with_capacity(annex_b.len() + 16);
        let mut keyframe = false;
        let mut has_vcl = false;
        let mut updated_ps = false;

        for nalu in split_annex_b_nalus(annex_b) {
            if nalu.len() < 2 {
                continue;
            }
            let nal_type = (nalu[0] >> 1) & 0x3F;
            match nal_type {
                32 => {
                    if self.vps.as_deref() != Some(nalu) {
                        self.vps = Some(nalu.to_vec());
                        updated_ps = true;
                    }
                }
                33 => {
                    if self.sps.as_deref() != Some(nalu) {
                        self.sps = Some(nalu.to_vec());
                        updated_ps = true;
                    }
                }
                34 => {
                    if self.pps.as_deref() != Some(nalu) {
                        self.pps = Some(nalu.to_vec());
                        updated_ps = true;
                    }
                }
                35 | 38 => {
                    // Omit AUD (35) and Filler Data (38).
                }
                19..=21 => {
                    // IRAP keyframes: IDR_W_RADL (19), IDR_N_LP (20), CRA_NUT (21).
                    keyframe = true;
                    has_vcl = true;
                    push_len_prefixed_nalu(&mut hvcc_sample, nalu);
                }
                0..=31 => {
                    has_vcl = true;
                    push_len_prefixed_nalu(&mut hvcc_sample, nalu);
                }
                _ => {
                    // Preserve SEI (39/40) and supplemental NALUs.
                    push_len_prefixed_nalu(&mut hvcc_sample, nalu);
                }
            }
        }

        if !has_vcl || hvcc_sample.is_empty() {
            return None;
        }
        let config_record = if keyframe || updated_ps {
            self.hvcc_record()
        } else {
            None
        };
        Some(EncodedVideoFrame {
            codec: LiveVideoCodec::Hevc,
            sample: hvcc_sample,
            keyframe,
            config_record,
        })
    }
}

/// Stateful AV1 Open Bitstream Unit (OBU) packer producing ISO/IEC `av1C`
/// configuration records and raw OBU access units for Enhanced RTMP v2 (`av01`).
#[derive(Clone, Debug, Default)]
pub struct Av1ObuPacker {
    seq_hdr_obu: Option<Vec<u8>>,
    av1c: Option<Vec<u8>>,
}

impl Av1ObuPacker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn av1c_record(&self) -> Option<Vec<u8>> {
        self.av1c.clone()
    }

    pub fn pack_obu_stream(&mut self, data: &[u8]) -> Option<EncodedVideoFrame> {
        if data.is_empty() {
            return None;
        }
        let mut out_sample = Vec::with_capacity(data.len());
        let mut keyframe = false;
        let mut has_frame = false;
        let mut updated_seq = false;

        let mut off = 0usize;
        while off < data.len() {
            let start = off;
            let hdr = data[off];
            off += 1;
            let obu_type = (hdr >> 3) & 0x0F;
            let has_ext = (hdr & 0x04) != 0;
            let has_size = (hdr & 0x02) != 0;
            if has_ext {
                if off >= data.len() {
                    break;
                }
                off += 1;
            }
            let payload_len = if has_size {
                let Some((val, consumed)) = read_leb128(&data[off..]) else {
                    break;
                };
                off += consumed;
                val
            } else {
                data.len().saturating_sub(off)
            };
            if off + payload_len > data.len() {
                break;
            }
            let payload = &data[off..off + payload_len];
            let full_obu = &data[start..off + payload_len];
            off += payload_len;

            match obu_type {
                1 => {
                    // OBU_SEQUENCE_HEADER
                    keyframe = true;
                    if self.seq_hdr_obu.as_deref() != Some(full_obu) {
                        self.seq_hdr_obu = Some(full_obu.to_vec());
                        self.av1c = Some(build_av1c_record(full_obu, payload));
                        updated_seq = true;
                    }
                    out_sample.extend_from_slice(full_obu);
                }
                2 | 15 => {
                    // Omit OBU_TEMPORAL_DELIMITER (2) and OBU_PADDING (15).
                }
                3 | 6 => {
                    // OBU_FRAME_HEADER (3) or OBU_FRAME (6)
                    has_frame = true;
                    if let Some(&b0) = payload.first() {
                        // In uncompressed_header (non-reduced): show_existing_frame (bit 7 == 0),
                        // frame_type (bits 6..5 == 00 => KEY_FRAME).
                        if (b0 & 0xE0) == 0 {
                            keyframe = true;
                        }
                    }
                    out_sample.extend_from_slice(full_obu);
                }
                4 => {
                    // OBU_TILE_GROUP
                    has_frame = true;
                    out_sample.extend_from_slice(full_obu);
                }
                _ => {
                    out_sample.extend_from_slice(full_obu);
                }
            }
        }

        if !has_frame || out_sample.is_empty() {
            return None;
        }
        let config_record = if keyframe || updated_seq {
            self.av1c.clone()
        } else {
            None
        };
        Some(EncodedVideoFrame {
            codec: LiveVideoCodec::Av1,
            sample: out_sample,
            keyframe,
            config_record,
        })
    }
}

/// Unified stateful bitstream packer across H.264, HEVC, and AV1.
#[derive(Clone, Debug)]
pub enum LiveBitstreamPacker {
    H264(H264AnnexBPacker),
    Hevc(HevcAnnexBPacker),
    Av1(Av1ObuPacker),
}

impl LiveBitstreamPacker {
    pub fn new(codec: LiveVideoCodec) -> Self {
        match codec {
            LiveVideoCodec::H264 => Self::H264(H264AnnexBPacker::new()),
            LiveVideoCodec::Hevc => Self::Hevc(HevcAnnexBPacker::new()),
            LiveVideoCodec::Av1 => Self::Av1(Av1ObuPacker::new()),
        }
    }

    pub fn codec(&self) -> LiveVideoCodec {
        match self {
            Self::H264(_) => LiveVideoCodec::H264,
            Self::Hevc(_) => LiveVideoCodec::Hevc,
            Self::Av1(_) => LiveVideoCodec::Av1,
        }
    }

    pub fn config_record(&self) -> Option<Vec<u8>> {
        match self {
            Self::H264(p) => p.avcc_record(),
            Self::Hevc(p) => p.hvcc_record(),
            Self::Av1(p) => p.av1c_record(),
        }
    }

    pub fn pack(&mut self, raw: &[u8]) -> Option<EncodedVideoFrame> {
        match self {
            Self::H264(p) => p.pack_annex_b(raw).map(EncodedVideoFrame::from),
            Self::Hevc(p) => p.pack_annex_b(raw),
            Self::Av1(p) => p.pack_obu_stream(raw),
        }
    }
}

fn push_len_prefixed_nalu(out: &mut Vec<u8>, nalu: &[u8]) {
    if let Ok(len) = u32::try_from(nalu.len()) {
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(nalu);
    }
}

fn unescape_rbsp(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0u32;
    for &b in data {
        if zeros >= 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    out
}

fn read_leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut val = 0usize;
    for (i, &b) in data.iter().take(8).enumerate() {
        val |= ((b & 0x7F) as usize) << (i * 7);
        if (b & 0x80) == 0 {
            return Some((val, i + 1));
        }
    }
    None
}

fn build_av1c_record(full_seq_obu: &[u8], payload: &[u8]) -> Vec<u8> {
    // Minimal bit-accurate AV1 sequence_header_obu header extraction for `av1C` bytes 1..3.
    let mut seq_profile = 0u8;
    let mut seq_level_idx_0 = 8u8; // Level 4.0 fallback
    let mut seq_tier_0 = 0u8;
    let mut high_bitdepth = 0u8;
    let mut twelve_bit = 0u8;
    let mut monochrome = 0u8;
    let mut sub_x = 1u8;
    let mut sub_y = 1u8;
    let mut chroma_pos = 0u8;

    let mut br = BitReader::new(payload);
    if let (Some(prof), Some(_still), Some(reduced)) = (br.read(3), br.read(1), br.read(1)) {
        seq_profile = prof as u8;
        if reduced != 0 {
            if let Some(lvl) = br.read(5) {
                seq_level_idx_0 = lvl as u8;
            }
        } else if let Some(timing) = br.read(1) {
            let mut dec_model = 0u32;
            if timing != 0 {
                let _ = br.read(32); // num_units_in_display_tick
                let _ = br.read(32); // time_scale
                if br.read(1).unwrap_or(0) != 0 {
                    let _ = br.read_uvlc();
                }
                dec_model = br.read(1).unwrap_or(0);
                if dec_model != 0 {
                    let _ = br.read(5); // buffer_delay_length_minus_1
                    let _ = br.read(32);
                    let _ = br.read(10);
                }
            }
            let init_delay_present = br.read(1).unwrap_or(0);
            let op_cnt_m1 = br.read(5).unwrap_or(0);
            for i in 0..=op_cnt_m1 {
                let _ = br.read(12); // operating_point_idc
                let lvl = br.read(5).unwrap_or(8) as u8;
                let tier = if lvl > 7 {
                    br.read(1).unwrap_or(0) as u8
                } else {
                    0
                };
                if i == 0 {
                    seq_level_idx_0 = lvl;
                    seq_tier_0 = tier;
                }
                if dec_model != 0 && br.read(1).unwrap_or(0) != 0 {
                    // Variable-width buffer delays skipped conservatively when present.
                    break;
                }
                if init_delay_present != 0 && br.read(1).unwrap_or(0) != 0 {
                    let _ = br.read(5);
                }
            }
            // If we stayed aligned (no custom decoder model), also read color_config bit depth.
            if dec_model == 0 {
                if let (Some(w_bits), Some(h_bits)) = (br.read(4), br.read(4)) {
                    let _ = br.read(w_bits as usize + 1);
                    let _ = br.read(h_bits as usize + 1);
                    if br.read(1).unwrap_or(0) != 0 {
                        let _ = br.read(7); // frame_id_numbers
                    }
                    let _ = br.read(3); // use_128x128_sb, enable_filter_intra, enable_intra_edge_filter
                    let _ = br.read(4); // interintra, masked, warped, dual
                    let order_hint = br.read(1).unwrap_or(0);
                    if order_hint != 0 {
                        let _ = br.read(2); // jnt_comp, ref_frame_mvs
                    }
                    let force_screen = if br.read(1).unwrap_or(0) != 0 {
                        2
                    } else {
                        br.read(1).unwrap_or(0)
                    };
                    if force_screen > 0 && br.read(1).unwrap_or(0) == 0 {
                        let _ = br.read(1);
                    }
                    if order_hint != 0 {
                        let _ = br.read(3); // order_hint_bits_minus_1
                    }
                    let _ = br.read(3); // superres, cdef, restoration
                    // color_config()
                    high_bitdepth = br.read(1).unwrap_or(0) as u8;
                    if seq_profile == 2 && high_bitdepth != 0 {
                        twelve_bit = br.read(1).unwrap_or(0) as u8;
                    }
                    monochrome = if seq_profile == 1 {
                        0
                    } else {
                        br.read(1).unwrap_or(0) as u8
                    };
                    let color_desc = br.read(1).unwrap_or(0);
                    let (mut cp, mut tc, mut mc) = (2u32, 2u32, 2u32);
                    if color_desc != 0 {
                        cp = br.read(8).unwrap_or(2);
                        tc = br.read(8).unwrap_or(2);
                        mc = br.read(8).unwrap_or(2);
                    }
                    if monochrome != 0 {
                        let _ = br.read(1); // color_range
                        sub_x = 1;
                        sub_y = 1;
                    } else if cp == 1 && tc == 13 && mc == 0 {
                        sub_x = 0;
                        sub_y = 0;
                    } else {
                        let _ = br.read(1); // color_range
                        if seq_profile == 0 {
                            sub_x = 1;
                            sub_y = 1;
                        } else if seq_profile == 1 {
                            sub_x = 0;
                            sub_y = 0;
                        } else if twelve_bit != 0 {
                            sub_x = br.read(1).unwrap_or(1) as u8;
                            sub_y = if sub_x != 0 {
                                br.read(1).unwrap_or(1) as u8
                            } else {
                                0
                            };
                        } else {
                            sub_x = 1;
                            sub_y = 0;
                        }
                        if sub_x != 0 && sub_y != 0 {
                            chroma_pos = br.read(2).unwrap_or(0) as u8;
                        }
                    }
                }
            }
        }
    }

    let mut av1c = Vec::with_capacity(4 + full_seq_obu.len());
    av1c.push(0x81); // marker=1, version=1
    av1c.push(((seq_profile & 0x07) << 5) | (seq_level_idx_0 & 0x1F));
    av1c.push(
        ((seq_tier_0 & 1) << 7)
            | ((high_bitdepth & 1) << 6)
            | ((twelve_bit & 1) << 5)
            | ((monochrome & 1) << 4)
            | ((sub_x & 1) << 3)
            | ((sub_y & 1) << 2)
            | (chroma_pos & 0x03),
    );
    av1c.push(0x00); // initial_presentation_delay_present=0
    av1c.extend_from_slice(full_seq_obu);
    av1c
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read(&mut self, bits: usize) -> Option<u32> {
        if bits == 0 {
            return Some(0);
        }
        if bits > 32 || self.bit_pos + bits > self.data.len() * 8 {
            return None;
        }
        let mut out = 0u32;
        for _ in 0..bits {
            let byte = self.data[self.bit_pos >> 3];
            let shift = 7 - (self.bit_pos & 7);
            out = (out << 1) | u32::from((byte >> shift) & 1);
            self.bit_pos += 1;
        }
        Some(out)
    }

    fn read_uvlc(&mut self) -> Option<u32> {
        let mut zeros = 0usize;
        while zeros < 32 {
            if self.read(1)? != 0 {
                break;
            }
            zeros += 1;
        }
        if zeros >= 32 {
            return Some(u32::MAX);
        }
        let val = self.read(zeros)?;
        Some(val.wrapping_add((1u32 << zeros) - 1))
    }
}

/// Split an Annex-B byte stream (`00 00 01` or `00 00 00 01` start codes) into
/// individual raw NAL unit slices without copying.
pub fn split_annex_b_nalus(data: &[u8]) -> Vec<&[u8]> {
    let mut starts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            } else if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
        }
        i += 1;
    }
    let mut nalus = Vec::with_capacity(starts.len());
    for (idx, &(_, payload_start)) in starts.iter().enumerate() {
        let end = starts
            .get(idx + 1)
            .map_or(data.len(), |&(sc_start, _)| sc_start);
        if payload_start < end {
            // Trim trailing zero padding bytes before the next start code.
            let mut trimmed_end = end;
            while trimmed_end > payload_start && data[trimmed_end - 1] == 0 {
                trimmed_end -= 1;
            }
            if trimmed_end > payload_start {
                nalus.push(&data[payload_start..trimmed_end]);
            }
        }
    }
    nalus
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_annex_b_sps_pps_and_idr_into_valid_avcc_and_sample() {
        let mut bitstream = Vec::new();
        // 4-byte start code + AUD (omitted)
        bitstream.extend_from_slice(&[0, 0, 0, 1, 0x09, 0x10]);
        // 4-byte start code + SPS (Main profile 77, compat 0x40, level 31)
        bitstream.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x4D, 0x40, 0x1F, 0xAA, 0xBB]);
        // 3-byte start code + PPS
        bitstream.extend_from_slice(&[0, 0, 1, 0x68, 0xEE, 0x3C, 0x80]);
        // 4-byte start code + IDR slice
        bitstream.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84, 0x21]);

        let mut packer = H264AnnexBPacker::new();
        let frame = packer.pack_annex_b(&bitstream).unwrap();
        assert!(frame.keyframe);
        let avcc = frame.avcc_record.expect("avcC must be emitted on IDR");
        assert_eq!(&avcc[0..6], &[0x01, 0x4D, 0x40, 0x1F, 0xFF, 0xE1]);
        assert_eq!(frame.avcc_sample, vec![0, 0, 0, 4, 0x65, 0x88, 0x84, 0x21]);

        // Subsequent P-frame reuses cached SPS/PPS and emits no redundant avcC.
        let p_frame = packer
            .pack_annex_b(&[0, 0, 0, 1, 0x41, 0x9A, 0x01])
            .unwrap();
        assert!(!p_frame.keyframe);
        assert!(p_frame.avcc_record.is_none());
        assert_eq!(p_frame.avcc_sample, vec![0, 0, 0, 3, 0x41, 0x9A, 0x01]);
    }

    #[test]
    fn packs_hevc_vps_sps_pps_and_idr_into_valid_hvcc_and_sample() {
        let mut bs = Vec::new();
        // VPS (nal_type 32 => byte0 = 0x40)
        bs.extend_from_slice(&[0, 0, 0, 1, 0x40, 0x01, 0x0C, 0x01, 0xFF]);
        // SPS (nal_type 33 => byte0 = 0x42): Main 10 profile (2), level 120 (4.0)
        bs.extend_from_slice(&[
            0, 0, 0, 1, 0x42, 0x01, 0x01, 0x02, 0x20, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00,
            0x03, 0x00, 0x00, 0x03, 0x00, 0x78,
        ]);
        // PPS (nal_type 34 => byte0 = 0x44)
        bs.extend_from_slice(&[0, 0, 0, 1, 0x44, 0x01, 0xC1, 0x73]);
        // IDR_W_RADL (nal_type 19 => byte0 = 0x26)
        bs.extend_from_slice(&[0, 0, 0, 1, 0x26, 0x01, 0xAF, 0x11, 0x22]);

        let mut packer = HevcAnnexBPacker::new();
        let frame = packer.pack_annex_b(&bs).expect("HEVC IDR must pack");
        assert_eq!(frame.codec, LiveVideoCodec::Hevc);
        assert!(frame.keyframe);
        let hvcc = frame.config_record.expect("hvcC must be emitted on IRAP");
        assert_eq!(hvcc[0], 0x01, "hvcC configurationVersion == 1");
        assert_eq!(hvcc[1] & 0x1F, 2, "Main 10 profile_idc == 2");
        assert_eq!(hvcc[12], 0x78, "general_level_idc == 120 (4.0)");
        assert_eq!(hvcc[17] & 0x07, 2, "10-bit luma bitDepthMinus8 == 2");
        assert_eq!(hvcc[22], 3, "3 NALU arrays (VPS, SPS, PPS)");
        assert_eq!(frame.sample, vec![0, 0, 0, 5, 0x26, 0x01, 0xAF, 0x11, 0x22]);
    }

    #[test]
    fn packs_av1_seq_header_and_keyframe_obu_into_valid_av1c() {
        // Minimal reduced_still_picture_header OBU_SEQUENCE_HEADER:
        // seq_profile=0 (000), still_picture=1 (1), reduced=1 (1), seq_level_idx[0]=8 (01000) -> 0b0001_1010 = 0x1A, 0x00
        let seq_obu = [0x0A, 0x02, 0x1A, 0x00]; // type=1, has_size=1, size=2
        // OBU_FRAME (type=6 => 0x32 with has_size=1), payload starts with 0x00 (KEY_FRAME)
        let frame_obu = [0x32, 0x04, 0x00, 0xAA, 0xBB, 0xCC];
        let mut raw = Vec::new();
        raw.extend_from_slice(&[0x12, 0x00]); // OBU_TEMPORAL_DELIMITER (skipped)
        raw.extend_from_slice(&seq_obu);
        raw.extend_from_slice(&frame_obu);

        let mut packer = Av1ObuPacker::new();
        let frame = packer.pack_obu_stream(&raw).expect("AV1 keyframe must pack");
        assert_eq!(frame.codec, LiveVideoCodec::Av1);
        assert!(frame.keyframe);
        let av1c = frame.config_record.expect("av1C must be emitted");
        assert_eq!(av1c[0], 0x81);
        assert_eq!(av1c[1], 0x08, "profile=0, level=8 (4.0)");
        assert_eq!(&av1c[4..], &seq_obu);
        assert_eq!(frame.sample.len(), seq_obu.len() + frame_obu.len());
    }
}
