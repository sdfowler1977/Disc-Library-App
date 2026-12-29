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

/// Remove the emulation prevention bytes from a raw byte sequence payload.
pub fn unescape_rbsp(data: &[u8]) -> Vec<u8> {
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

// ---------------------------------------------------------------------------
// Pure-Rust Annex-B Packed Parameter Set Builders (for Linux VA-API Encoders)
// ---------------------------------------------------------------------------

/// A bit writer that lays syntax elements down most significant bit first.
pub struct RbspWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl RbspWriter {
    /// Start an empty bit writer.
    pub fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(64),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    /// Write the low `count` bits of `val`, most significant bit first.
    pub fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits_in_cur += 1;
            if self.bits_in_cur == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits_in_cur = 0;
            }
        }
    }

    /// Write one bit.
    pub fn write_bit(&mut self, b: bool) {
        self.write_bits(u32::from(b), 1);
    }

    /// Write an unsigned Exp-Golomb coded value.
    pub fn write_ue(&mut self, val: u32) {
        let code_num = u64::from(val) + 1;
        let bits = 64 - code_num.leading_zeros() as u8;
        let leading_zeros = bits - 1;
        for _ in 0..leading_zeros {
            self.write_bit(false);
        }
        self.write_bits(code_num as u32, bits);
    }

    /// Write a signed Exp-Golomb coded value.
    pub fn write_se(&mut self, val: i32) {
        let mapped = if val <= 0 {
            ((-val) as u32) * 2
        } else {
            (val as u32) * 2 - 1
        };
        self.write_ue(mapped);
    }

    /// Finish the stream with a stop bit and pad it to a byte boundary.
    pub fn finish_rbsp(mut self) -> Vec<u8> {
        self.write_bit(true); // rbsp_stop_one_bit
        if self.bits_in_cur > 0 {
            self.cur <<= 8 - self.bits_in_cur;
            self.bytes.push(self.cur);
        }
        // Insert H.264/HEVC emulation prevention bytes (`00 00 03`) before `00 00 00..03`.
        let mut ebsp = Vec::with_capacity(self.bytes.len() + 8);
        let mut zeros = 0u32;
        for b in self.bytes {
            if zeros >= 2 && b <= 3 {
                ebsp.push(0x03);
                zeros = 0;
            }
            ebsp.push(b);
            if b == 0 {
                zeros += 1;
            } else {
                zeros = 0;
            }
        }
        ebsp
    }

    /// Zero-pad the current partial byte to a byte boundary without appending a
    /// stop bit or emulation-prevention bytes (used by AV1 `byte_alignment()`).
    pub fn finish_byte_aligned(mut self) -> Vec<u8> {
        if self.bits_in_cur > 0 {
            self.cur <<= 8 - self.bits_in_cur;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

/// Build an ISO/IEC 14496-10 Annex-B H.264 Main Profile SPS NAL unit (`00 00 00 01 67 ...`)
/// matching our VA-API low-latency IPPP encoder parameters.
pub fn build_vaapi_h264_sps_annex_b(width: u32, height: u32, fps: u32) -> Vec<u8> {
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let crop_r = (mb_w * 16).saturating_sub(width) / 2;
    let crop_b = (mb_h * 16).saturating_sub(height) / 2;
    let mb_rate = mb_w.saturating_mul(mb_h).saturating_mul(fps.max(1));
    let level_idc = if mb_rate > 983_040 {
        52u32 // Level 5.2 (4K60)
    } else if mb_rate > 522_240 {
        51u32 // Level 5.1 (4K30 / 1440p60)
    } else if mb_rate > 245_760 {
        42u32 // Level 4.2 (1080p60)
    } else {
        40u32 // Level 4.0 (1080p30)
    };

    let mut w = RbspWriter::new();
    w.write_bits(77, 8); // profile_idc = Main (77)
    w.write_bits(0x40, 8); // constraint_set1_flag = 1
    w.write_bits(level_idc, 8);
    w.write_ue(0); // seq_parameter_set_id = 0
    w.write_ue(0); // log2_max_frame_num_minus4 = 0 (max_frame_num = 16)
    w.write_ue(2); // pic_order_cnt_type = 2 (zero B-frame display order == decode order)
    w.write_ue(1); // max_num_ref_frames = 1
    w.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(mb_w.saturating_sub(1));
    w.write_ue(mb_h.saturating_sub(1));
    w.write_bit(true); // frame_mbs_only_flag = 1
    w.write_bit(true); // direct_8x8_inference_flag = 1
    if crop_r > 0 || crop_b > 0 {
        w.write_bit(true); // frame_cropping_flag
        w.write_ue(0);
        w.write_ue(crop_r);
        w.write_ue(0);
        w.write_ue(crop_b);
    } else {
        w.write_bit(false);
    }
    // VUI parameters carrying timing info (`num_units_in_tick = 1`, `time_scale = 2 * fps`)
    w.write_bit(true); // vui_parameters_present_flag
    w.write_bit(false); // aspect_ratio_info_present_flag
    w.write_bit(false); // overscan_info_present_flag
    w.write_bit(false); // video_signal_type_present_flag
    w.write_bit(false); // chroma_loc_info_present_flag
    w.write_bit(true); // timing_info_present_flag
    w.write_bits(1, 32); // num_units_in_tick
    w.write_bits(fps.max(1).saturating_mul(2), 32); // time_scale
    w.write_bit(true); // fixed_frame_rate_flag
    w.write_bit(false); // nal_hrd_parameters_present_flag
    w.write_bit(false); // vcl_hrd_parameters_present_flag
    w.write_bit(false); // pic_struct_present_flag
    w.write_bit(false); // bitstream_restriction_flag

    let rbsp = w.finish_rbsp();
    let mut out = Vec::with_capacity(5 + rbsp.len());
    out.extend_from_slice(&[0, 0, 0, 1, 0x67]);
    out.extend_from_slice(&rbsp);
    out
}

/// Build an ISO/IEC 14496-10 Annex-B H.264 CABAC PPS NAL unit (`00 00 00 01 68 ...`).
pub fn build_vaapi_h264_pps_annex_b(init_qp: i32) -> Vec<u8> {
    let mut w = RbspWriter::new();
    w.write_ue(0); // pic_parameter_set_id = 0
    w.write_ue(0); // seq_parameter_set_id = 0
    w.write_bit(true); // entropy_coding_mode_flag = 1 (CABAC)
    w.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bit(false); // weighted_pred_flag
    w.write_bits(0, 2); // weighted_bipred_idc
    w.write_se(init_qp.clamp(12, 51) - 26); // pic_init_qp_minus26
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(0); // chroma_qp_index_offset
    w.write_bit(true); // deblocking_filter_control_present_flag
    w.write_bit(false); // constrained_intra_pred_flag
    w.write_bit(false); // redundant_pic_cnt_present_flag

    let rbsp = w.finish_rbsp();
    let mut out = Vec::with_capacity(5 + rbsp.len());
    out.extend_from_slice(&[0, 0, 0, 1, 0x68]);
    out.extend_from_slice(&rbsp);
    out
}

fn write_hevc_profile_tier_level(w: &mut RbspWriter, main10: bool, level_idc: u32) {
    let profile_idc = if main10 { 2u32 } else { 1u32 };
    w.write_bits(0, 2); // general_profile_space
    w.write_bit(false); // general_tier_flag (Main tier)
    w.write_bits(profile_idc, 5);
    let compat_mask: u32 = if main10 {
        1u32 << (31 - 2)
    } else {
        1u32 << (31 - 1)
    };
    w.write_bits(compat_mask, 32);
    w.write_bit(true); // general_progressive_source_flag
    w.write_bit(false); // general_interlaced_source_flag
    w.write_bit(false); // general_non_packed_constraint_flag
    w.write_bit(true); // general_frame_only_constraint_flag
                       // 44 reserved zero bits
    w.write_bits(0, 22);
    w.write_bits(0, 22);
    w.write_bits(level_idc, 8);
}

/// Build an ISO/IEC 23008-2 Annex-B HEVC VPS NAL unit (`00 00 00 01 40 01 ...`).
pub fn build_vaapi_hevc_vps_annex_b(main10: bool, width: u32, height: u32, fps: u32) -> Vec<u8> {
    let level_idc = if width * height * fps.max(1) > 125_000_000 {
        153u32 // Level 5.1
    } else if width * height * fps.max(1) > 62_500_000 {
        123u32 // Level 4.1
    } else {
        120u32 // Level 4.0
    };
    let mut w = RbspWriter::new();
    w.write_bits(0, 4); // vps_video_parameter_set_id
    w.write_bit(true); // vps_base_layer_internal_flag
    w.write_bit(true); // vps_base_layer_available_flag
    w.write_bits(0, 6); // vps_max_layers_minus1
    w.write_bits(0, 3); // vps_max_sub_layers_minus1
    w.write_bit(true); // vps_temporal_id_nesting_flag
    w.write_bits(0xFFFF, 16); // vps_reserved_0xffff_16bits
    write_hevc_profile_tier_level(&mut w, main10, level_idc);
    w.write_bit(false); // vps_sub_layer_ordering_info_present_flag
    w.write_ue(2); // vps_max_dec_pic_buffering_minus1[0]
    w.write_ue(0); // vps_max_num_reorder_pics[0]
    w.write_ue(0); // vps_max_latency_increase_plus1[0]
    w.write_bits(0, 6); // vps_max_layer_id
    w.write_ue(0); // vps_num_layer_sets_minus1
    w.write_bit(false); // vps_timing_info_present_flag
    w.write_bit(false); // vps_extension_flag

    let rbsp = w.finish_rbsp();
    let mut out = Vec::with_capacity(6 + rbsp.len());
    out.extend_from_slice(&[0, 0, 0, 1, 0x40, 0x01]); // nal_unit_type = 32 (VPS)
    out.extend_from_slice(&rbsp);
    out
}

/// Build an ISO/IEC 23008-2 Annex-B HEVC SPS NAL unit (`00 00 00 01 42 01 ...`).
pub fn build_vaapi_hevc_sps_annex_b(main10: bool, width: u32, height: u32, fps: u32) -> Vec<u8> {
    let aligned_w = (width + 15) & !15;
    let aligned_h = (height + 15) & !15;
    let level_idc = if width * height * fps.max(1) > 125_000_000 {
        153u32
    } else if width * height * fps.max(1) > 62_500_000 {
        123u32
    } else {
        120u32
    };
    let mut w = RbspWriter::new();
    w.write_bits(0, 4); // sps_video_parameter_set_id
    w.write_bits(0, 3); // sps_max_sub_layers_minus1
    w.write_bit(true); // sps_temporal_id_nesting_flag
    write_hevc_profile_tier_level(&mut w, main10, level_idc);
    w.write_ue(0); // sps_seq_parameter_set_id
    w.write_ue(1); // chroma_format_idc = 1 (4:2:0)
    w.write_ue(aligned_w); // pic_width_in_luma_samples
    w.write_ue(aligned_h); // pic_height_in_luma_samples
    if aligned_w > width || aligned_h > height {
        w.write_bit(true); // conformance_window_flag
        w.write_ue(0);
        w.write_ue((aligned_w - width) / 2);
        w.write_ue(0);
        w.write_ue((aligned_h - height) / 2);
    } else {
        w.write_bit(false);
    }
    let bd_minus8 = if main10 { 2u32 } else { 0u32 };
    w.write_ue(bd_minus8); // bit_depth_luma_minus8
    w.write_ue(bd_minus8); // bit_depth_chroma_minus8
    w.write_ue(4); // log2_max_pic_order_cnt_lsb_minus4 (8-bit POC)
    w.write_bit(false); // sps_sub_layer_ordering_info_present_flag
    w.write_ue(2); // sps_max_dec_pic_buffering_minus1[0]
    w.write_ue(0); // sps_max_num_reorder_pics[0]
    w.write_ue(0); // sps_max_latency_increase_plus1[0]
    w.write_ue(0); // log2_min_luma_coding_block_size_minus3 (8x8)
    w.write_ue(2); // log2_diff_max_min_luma_coding_block_size (32x32 CTU)
    w.write_ue(0); // log2_min_luma_transform_block_size_minus2 (4x4)
    w.write_ue(3); // log2_diff_max_min_luma_transform_block_size (32x32)
    w.write_ue(0); // max_transform_hierarchy_depth_inter
    w.write_ue(0); // max_transform_hierarchy_depth_intra
    w.write_bit(false); // scaling_list_enabled_flag
    w.write_bit(false); // amp_enabled_flag
    w.write_bit(false); // sample_adaptive_offset_enabled_flag
    w.write_bit(false); // pcm_enabled_flag
    w.write_ue(0); // num_short_term_ref_pic_sets
    w.write_bit(false); // long_term_ref_pics_present_flag
    w.write_bit(false); // sps_temporal_mvp_enabled_flag
    w.write_bit(true); // strong_intra_smoothing_enabled_flag
    w.write_bit(false); // vui_parameters_present_flag
    w.write_bit(false); // sps_extension_present_flag

    let rbsp = w.finish_rbsp();
    let mut out = Vec::with_capacity(6 + rbsp.len());
    out.extend_from_slice(&[0, 0, 0, 1, 0x42, 0x01]); // nal_unit_type = 33 (SPS)
    out.extend_from_slice(&rbsp);
    out
}

/// Build an ISO/IEC 23008-2 Annex-B HEVC PPS NAL unit (`00 00 00 01 44 01 ...`).
pub fn build_vaapi_hevc_pps_annex_b(init_qp: i32) -> Vec<u8> {
    let mut w = RbspWriter::new();
    w.write_ue(0); // pps_pic_parameter_set_id
    w.write_ue(0); // pps_seq_parameter_set_id
    w.write_bit(false); // dependent_slice_segments_enabled_flag
    w.write_bit(false); // output_flag_present_flag
    w.write_bits(0, 3); // num_extra_slice_header_bits
    w.write_bit(false); // sign_data_hiding_enabled_flag
    w.write_bit(false); // cabac_init_present_flag
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_se(init_qp.clamp(12, 51) - 26); // init_qp_minus26
    w.write_bit(false); // constrained_intra_pred_flag
    w.write_bit(false); // transform_skip_enabled_flag
    w.write_bit(true); // cu_qp_delta_enabled_flag
    w.write_ue(0); // diff_cu_qp_delta_depth
    w.write_se(0); // pps_cb_qp_offset
    w.write_se(0); // pps_cr_qp_offset
    w.write_bit(false); // pps_slice_chroma_qp_offsets_present_flag
    w.write_bit(false); // weighted_pred_flag
    w.write_bit(false); // weighted_bipred_flag
    w.write_bit(false); // transquant_bypass_enabled_flag
    w.write_bit(false); // tiles_enabled_flag
    w.write_bit(false); // entropy_coding_sync_enabled_flag
    w.write_bit(true); // pps_loop_filter_across_slices_enabled_flag
    w.write_bit(false); // deblocking_filter_control_present_flag
    w.write_bit(false); // pps_scaling_list_data_present_flag
    w.write_bit(false); // lists_modification_present_flag
    w.write_ue(0); // log2_parallel_merge_level_minus2
    w.write_bit(false); // slice_segment_header_extension_present_flag
    w.write_bit(false); // pps_extension_present_flag

    let rbsp = w.finish_rbsp();
    let mut out = Vec::with_capacity(6 + rbsp.len());
    out.extend_from_slice(&[0, 0, 0, 1, 0x44, 0x01]); // nal_unit_type = 34 (PPS)
    out.extend_from_slice(&rbsp);
    out
}

/// Write an unsigned LEB128 number, the length prefix an AV1 OBU carries.
pub fn write_obu_leb128(out: &mut Vec<u8>, mut val: usize) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

/// Finish an AV1 OBU payload (trailing_one_bit + zero-pad to byte boundary, NO H.264 EPB).
pub fn finish_av1_obu_bits(mut w: RbspWriter) -> Vec<u8> {
    w.write_bit(true);
    if w.bits_in_cur > 0 {
        w.cur <<= 8 - w.bits_in_cur;
        w.bytes.push(w.cur);
    }
    w.bytes
}

/// The AV1 level a picture size and rate needs, as the sequence header index
/// (`seq_level_idx` per AOMedia AV1 Specification Annex A).
///
/// Checks `MaxPicSize`, `MaxHSize`, `MaxVSize`, and `MaxDisplayRate` across
/// levels 4.0 through 6.2, falling back to `31` (maximum parameters) when a
/// stream exceeds level 6.2 limits.
pub fn av1_level_idx(width: u32, height: u32, fps: u32) -> u32 {
    let w = u64::from(width.max(1));
    let h = u64::from(height.max(1));
    let pic_size = w.saturating_mul(h);
    let display_rate = pic_size.saturating_mul(u64::from(fps.max(1)));
    // (seq_level_idx, MaxPicSize, MaxHSize, MaxVSize, MaxDisplayRate)
    const LEVELS: &[(u32, u64, u64, u64, u64)] = &[
        (8, 2_359_296, 6_144, 3_456, 70_778_880),   // 4.0 (1080p30)
        (9, 2_359_296, 6_144, 3_456, 141_557_760),  // 4.1 (1080p60)
        (12, 8_912_896, 8_192, 4_352, 267_386_880), // 5.0 (4K30)
        (13, 8_912_896, 8_192, 4_352, 534_773_760), // 5.1 (4K60)
        (14, 8_912_896, 8_192, 4_352, 1_069_547_520), // 5.2 (4K120)
        (16, 35_651_584, 16_384, 8_704, 1_069_547_520), // 6.0 (8K30)
        (17, 35_651_584, 16_384, 8_704, 2_139_095_040), // 6.1 (8K60)
        (18, 35_651_584, 16_384, 8_704, 4_278_190_080), // 6.2 (8K120)
    ];
    for &(idx, max_pic, max_h, max_v, max_rate) in LEVELS {
        if pic_size <= max_pic && w <= max_h && h <= max_v && display_rate <= max_rate {
            return idx;
        }
    }
    31 // Maximum parameters (exceeds level 6.2)
}

/// Build an AOMedia AV1 `OBU_SEQUENCE_HEADER` (`0x0A` + LEB128 size + payload)
/// matching our Linux VA-API `VAProfileAV1Profile0` low-latency IPPP encoder.
pub fn build_vaapi_av1_seq_header_obu(main10: bool, width: u32, height: u32, fps: u32) -> Vec<u8> {
    let w_val = width.max(16);
    let h_val = height.max(16);
    let w_bits = (32 - (w_val - 1).leading_zeros()).clamp(1, 16);
    let h_bits = (32 - (h_val - 1).leading_zeros()).clamp(1, 16);
    let lvl = av1_level_idx(w_val, h_val, fps);

    let mut w = RbspWriter::new();
    w.write_bits(0, 3); // seq_profile = 0 (Main 4:2:0 8/10-bit)
    w.write_bit(false); // still_picture = 0
    w.write_bit(false); // reduced_still_picture_header = 0
    w.write_bit(false); // timing_info_present_flag = 0
    w.write_bit(false); // initial_display_delay_present_flag = 0
    w.write_bits(0, 5); // operating_points_cnt_minus_1 = 0
    w.write_bits(0, 12); // operating_point_idc[0] = 0
    w.write_bits(lvl, 5); // seq_level_idx[0]
    if lvl > 7 {
        w.write_bit(false); // seq_tier[0] = 0 (Main tier)
    }
    w.write_bits(w_bits - 1, 4); // frame_width_bits_minus_1
    w.write_bits(h_bits - 1, 4); // frame_height_bits_minus_1
    w.write_bits(w_val - 1, w_bits as u8);
    w.write_bits(h_val - 1, h_bits as u8);
    w.write_bit(false); // frame_id_numbers_present_flag = 0
    w.write_bit(false); // use_128x128_superblock = 0 (64x64 SB for universal Intel/AMD LP)
    w.write_bit(false); // enable_filter_intra = 0
    w.write_bit(false); // enable_intra_edge_filter = 0
    w.write_bit(false); // enable_interintra_compound = 0
    w.write_bit(false); // enable_masked_compound = 0
    w.write_bit(false); // enable_warped_motion = 0
    w.write_bit(false); // enable_dual_filter = 0
    w.write_bit(true); // enable_order_hint = 1
    w.write_bit(false); // enable_jnt_comp = 0
    w.write_bit(false); // enable_ref_frame_mvs = 0
    w.write_bit(false); // seq_choose_screen_content_tools = 0
    w.write_bit(false); // seq_force_screen_content_tools = 0
    w.write_bits(6, 3); // order_hint_bits_minus_1 = 6 (7-bit order hint)
    w.write_bit(false); // enable_superres = 0
    w.write_bit(true); // enable_cdef = 1
    w.write_bit(false); // enable_restoration = 0
                        // color_config():
    w.write_bit(main10); // high_bitdepth (0=8-bit, 1=10-bit)
    w.write_bit(false); // mono_chrome = 0
    w.write_bit(true); // color_description_present_flag = 1
    w.write_bits(1, 8); // color_primaries = CP_BT_709
    w.write_bits(1, 8); // transfer_characteristics = TC_BT_709
    w.write_bits(1, 8); // matrix_coefficients = MC_BT_709
    w.write_bit(false); // color_range = 0 (TV/limited)
    w.write_bits(0, 2); // chroma_sample_position = CSP_UNKNOWN
    w.write_bit(false); // separate_uv_delta_q = 0
    w.write_bit(false); // film_grain_params_present = 0

    let payload = finish_av1_obu_bits(w);
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push(0x0A); // OBU_SEQUENCE_HEADER (type=1), obu_has_size_field=1
    write_obu_leb128(&mut out, payload.len());
    out.extend_from_slice(&payload);
    out
}

/// Build an uncompressed AOMedia AV1 `OBU_FRAME_HEADER` (`0x1A` + LEB128 size)
/// paired with `VAEncPictureParameterBufferAV1` for VA-API live IPPP encoding.
pub fn build_vaapi_av1_frame_header_obu(
    keyframe: bool,
    order_hint: u8,
    refresh_frame_flags: u8,
    base_q_idx: u8,
) -> Vec<u8> {
    let mut w = RbspWriter::new();
    w.write_bit(false); // show_existing_frame = 0
    w.write_bits(if keyframe { 0 } else { 1 }, 2); // KEY_FRAME=0, INTER_FRAME=1
    w.write_bit(true); // show_frame = 1
    if !keyframe {
        w.write_bit(false); // error_resilient_mode = 0
    }
    w.write_bit(false); // disable_cdf_update = 0
    w.write_bit(false); // frame_size_override_flag = 0
    w.write_bits(u32::from(order_hint & 0x7F), 7); // 7-bit order_hint
    if !keyframe {
        w.write_bits(7, 3); // primary_ref_frame = PRIMARY_REF_NONE
        w.write_bits(u32::from(refresh_frame_flags), 8);
        // ref_frame_idx[0..7] -> slot 0
        for _ in 0..7 {
            w.write_bits(0, 3);
        }
        w.write_bit(false); // allow_high_precision_mv = 0
        w.write_bit(false); // is_filter_switchable = 0
        w.write_bits(0, 2); // interpolation_filter = EIGHTTAP
        w.write_bit(false); // is_motion_mode_switchable = 0
    }
    w.write_bit(false); // disable_frame_end_update_cdf = 0
                        // tile_info(): uniform 1x1 tile
    w.write_bit(true); // uniform_tile_spacing_flag
    w.write_bit(false); // no extra tile cols
    w.write_bit(false); // no extra tile rows
                        // quantization_params():
    w.write_bits(u32::from(base_q_idx), 8);
    w.write_bit(false); // diff_uv_delta = 0 (y_dc_delta)
    w.write_bit(false); // u_dc_delta
    w.write_bit(false); // u_ac_delta
    w.write_bit(false); // using_qmatrix = 0
                        // segmentation_params():
    w.write_bit(false); // segmentation_enabled = 0
                        // delta_q_params():
    if base_q_idx > 0 {
        w.write_bit(false); // delta_q_present = 0
    }
    // loop_filter_params():
    w.write_bits(12, 6); // loop_filter_level[0]
    w.write_bits(12, 6); // loop_filter_level[1]
    w.write_bits(6, 6); // loop_filter_level[2]
    w.write_bits(6, 6); // loop_filter_level[3]
    w.write_bits(0, 3); // loop_filter_sharpness
    w.write_bit(false); // loop_filter_delta_enabled
                        // cdef_params():
    w.write_bits(2, 2); // cdef_damping_minus_3 = 2
    w.write_bits(0, 2); // cdef_bits = 0 (1 strength)
    w.write_bits(4, 4); // cdef_y_pri_strength[0]
    w.write_bits(0, 2); // cdef_y_sec_strength[0]
    w.write_bits(2, 4); // cdef_uv_pri_strength[0]
    w.write_bits(0, 2); // cdef_uv_sec_strength[0]
                        // tx_mode():
    w.write_bit(false); // TX_MODE_LARGEST
    if !keyframe {
        w.write_bit(false); // reference_select = SINGLE_REFERENCE
    }
    w.write_bit(false); // reduced_tx_set = 0

    let payload = finish_av1_obu_bits(w);
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push(0x1A); // OBU_FRAME_HEADER (type=3), obu_has_size_field=1
    write_obu_leb128(&mut out, payload.len());
    out.extend_from_slice(&payload);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vaapi_packed_h264_and_hevc_headers_roundtrip_into_avcc_and_hvcc() {
        let mut h264_bs = build_vaapi_h264_sps_annex_b(1920, 1080, 60);
        h264_bs.extend_from_slice(&build_vaapi_h264_pps_annex_b(26));
        h264_bs.extend_from_slice(&[0, 0, 0, 1, 0x65, 0x88, 0x84]);
        let mut h264_packer = H264AnnexBPacker::new();
        let h264_frame = h264_packer
            .pack_annex_b(&h264_bs)
            .expect("VA-API H.264 packed SPS+PPS+IDR must pack");
        let avcc = h264_frame.avcc_record.expect("must emit avcC");
        assert_eq!(avcc[0], 1);
        assert_eq!(avcc[1], 77, "Main profile");
        assert_eq!(avcc[3], 42, "Level 4.2 for 1080p60");

        let mut hevc_bs = build_vaapi_hevc_vps_annex_b(true, 1920, 1080, 60);
        hevc_bs.extend_from_slice(&build_vaapi_hevc_sps_annex_b(true, 1920, 1080, 60));
        hevc_bs.extend_from_slice(&build_vaapi_hevc_pps_annex_b(26));
        hevc_bs.extend_from_slice(&[0, 0, 0, 1, 0x26, 0x01, 0xAF, 0x01]);
        let mut hevc_packer = HevcAnnexBPacker::new();
        let hevc_frame = hevc_packer
            .pack_annex_b(&hevc_bs)
            .expect("VA-API HEVC Main10 packed VPS+SPS+PPS+IDR must pack");
        let hvcc = hevc_frame.config_record.expect("must emit hvcC");
        assert_eq!(hvcc[0], 1);
        assert_eq!(hvcc[1] & 0x1F, 2, "Main 10 profile");
        assert_eq!(hvcc[12], 123, "Level 4.1 for 1080p60");
        assert_eq!(hvcc[22], 3, "VPS + SPS + PPS");
    }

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
        let frame = packer
            .pack_obu_stream(&raw)
            .expect("AV1 keyframe must pack");
        assert_eq!(frame.codec, LiveVideoCodec::Av1);
        assert!(frame.keyframe);
        let av1c = frame.config_record.expect("av1C must be emitted");
        assert_eq!(av1c[0], 0x81);
        assert_eq!(av1c[1], 0x08, "profile=0, level=8 (4.0)");
        assert_eq!(&av1c[4..], &seq_obu);
        assert_eq!(frame.sample.len(), seq_obu.len() + frame_obu.len());
    }

    #[test]
    fn vaapi_packed_av1_seq_and_frame_header_roundtrip_into_av1c() {
        let seq_8 = build_vaapi_av1_seq_header_obu(false, 1920, 1080, 60);
        let fh_key = build_vaapi_av1_frame_header_obu(true, 0, 0xFF, 100);
        let mut bs = seq_8.clone();
        bs.extend_from_slice(&fh_key);
        let mut packer = Av1ObuPacker::new();
        let f8 = packer
            .pack_obu_stream(&bs)
            .expect("VA-API AV1 8-bit must pack");
        assert!(f8.keyframe);
        let av1c8 = f8.config_record.expect("must emit av1C");
        assert_eq!(av1c8[0], 0x81);
        assert_eq!(av1c8[1], 9, "Profile 0, Level 4.1 (9) for 1080p60");
        assert_eq!(av1c8[2] & 0x40, 0, "8-bit high_bitdepth=0");

        let seq_10 = build_vaapi_av1_seq_header_obu(true, 3840, 2160, 60);
        let mut bs10 = seq_10;
        bs10.extend_from_slice(&fh_key);
        let mut packer10 = Av1ObuPacker::new();
        let f10 = packer10
            .pack_obu_stream(&bs10)
            .expect("VA-API AV1 10-bit must pack");
        let av1c10 = f10.config_record.expect("must emit 10-bit av1C");
        assert_eq!(av1c10[0], 0x81);
        assert_eq!(av1c10[1], 13, "Profile 0, Level 5.1 (13) for 4K60");
        assert_ne!(av1c10[2] & 0x40, 0, "10-bit high_bitdepth=1");
    }

    #[test]
    fn av1_level_idx_signals_annex_a_levels_above_5_1_accurately() {
        assert_eq!(av1_level_idx(1280, 720, 24), 8); // 4.0
        assert_eq!(av1_level_idx(1920, 1080, 30), 8); // 4.0
        assert_eq!(av1_level_idx(1920, 1080, 60), 9); // 4.1
        assert_eq!(av1_level_idx(3840, 2160, 10), 12); // 5.0 (MaxPicSize > 4.x)
        assert_eq!(av1_level_idx(3840, 2160, 30), 12); // 5.0
        assert_eq!(av1_level_idx(3840, 2160, 60), 13); // 5.1
        assert_eq!(av1_level_idx(3840, 2160, 120), 14); // 5.2
        assert_eq!(av1_level_idx(7680, 4320, 30), 16); // 6.0
        assert_eq!(av1_level_idx(7680, 4320, 60), 17); // 6.1
        assert_eq!(av1_level_idx(7680, 4320, 120), 18); // 6.2
        assert_eq!(av1_level_idx(15360, 8640, 30), 31); // Maximum parameters
    }
}
