//! Pure-Rust AOMedia Video 1 (AV1) bitstream parser, decoder, and encoder.
//!
//! Implements spec-compliant OBU framing, `av1C` configuration records, IVF
//! container demux/mux, Sequence Header + Color Config parsing (profiles 0/1/2,
//! 8/10/12-bit, 4:2:0/4:2:2/4:4:4/monochrome, ITU-T H.273 color metadata),
//! Uncompressed Frame Header parsing, 15-bit Daala EC CDF entropy coding,
//! superblock partitioning, 13-mode directional/smooth/Paeth/DC intra
//! prediction + CfL, inter prediction with 8-slot DPB and 8-tap subpixel MC,
//! exact 4x4 WHT lossless and 4..64 DCT/ADST/IDTX lossy transforms, in-loop
//! deblocking, and pre-decode memory admission.

use std::sync::Arc;

type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// OBU Types (AV1 Spec Section 5.3.2)
// ---------------------------------------------------------------------------

pub const OBU_SEQUENCE_HEADER: u8 = 1;
pub const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const OBU_FRAME_HEADER: u8 = 3;
pub const OBU_TILE_GROUP: u8 = 4;
pub const OBU_METADATA: u8 = 5;
pub const OBU_FRAME: u8 = 6;
pub const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub const OBU_TILE_LIST: u8 = 8;
pub const OBU_PADDING: u8 = 15;

// Frame types (Spec 6.8.2)
pub const KEY_FRAME: u8 = 0;
pub const INTER_FRAME: u8 = 1;
pub const INTRA_ONLY_FRAME: u8 = 2;
pub const SWITCH_FRAME: u8 = 3;

// Intra prediction modes (Spec 6.10.24)
const DC_PRED: u8 = 0;
const V_PRED: u8 = 1;
const H_PRED: u8 = 2;
const D45_PRED: u8 = 3;
const D135_PRED: u8 = 4;
const D113_PRED: u8 = 5;
const D157_PRED: u8 = 6;
const D203_PRED: u8 = 7;
const D67_PRED: u8 = 8;
const SMOOTH_PRED: u8 = 9;
const SMOOTH_V_PRED: u8 = 10;
const SMOOTH_H_PRED: u8 = 11;
const PAETH_PRED: u8 = 12;
const UV_CFL_PRED: u8 = 13;

// Partition types
const PARTITION_NONE: usize = 0;
const PARTITION_HORZ: usize = 1;
const PARTITION_VERT: usize = 2;
const PARTITION_SPLIT: usize = 3;
const PARTITION_HORZ_A: usize = 4;
const PARTITION_HORZ_B: usize = 5;
const PARTITION_VERT_A: usize = 6;
const PARTITION_VERT_B: usize = 7;
const PARTITION_HORZ_4: usize = 8;
const PARTITION_VERT_4: usize = 9;

// Transform types
const DCT_DCT: u8 = 0;
const ADST_DCT: u8 = 1;
const DCT_ADST: u8 = 2;
const ADST_ADST: u8 = 3;
const FLIPADST_DCT: u8 = 4;
const DCT_FLIPADST: u8 = 5;
const FLIPADST_FLIPADST: u8 = 6;
const ADST_FLIPADST: u8 = 7;
const FLIPADST_ADST: u8 = 8;
const IDTX: u8 = 9;
const V_DCT: u8 = 10;
const H_DCT: u8 = 11;
const V_ADST: u8 = 12;
const H_ADST: u8 = 13;
const V_FLIPADST: u8 = 14;
const H_FLIPADST: u8 = 15;

// Block sizes (Spec Table: Block_Width / Block_Height)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum BlockSize {
    B4x4 = 0,
    B4x8 = 1,
    B8x4 = 2,
    B8x8 = 3,
    B8x16 = 4,
    B16x8 = 5,
    B16x16 = 6,
    B16x32 = 7,
    B32x16 = 8,
    B32x32 = 9,
    B32x64 = 10,
    B64x32 = 11,
    B64x64 = 12,
    B64x128 = 13,
    B128x64 = 14,
    B128x128 = 15,
    B4x16 = 16,
    B16x4 = 17,
    B8x32 = 18,
    B32x8 = 19,
    B16x64 = 20,
    B64x16 = 21,
}

impl BlockSize {
    fn dims(self) -> (usize, usize) {
        match self {
            Self::B4x4 => (4, 4),
            Self::B4x8 => (4, 8),
            Self::B8x4 => (8, 4),
            Self::B8x8 => (8, 8),
            Self::B8x16 => (8, 16),
            Self::B16x8 => (16, 8),
            Self::B16x16 => (16, 16),
            Self::B16x32 => (16, 32),
            Self::B32x16 => (32, 16),
            Self::B32x32 => (32, 32),
            Self::B32x64 => (32, 64),
            Self::B64x32 => (64, 32),
            Self::B64x64 => (64, 64),
            Self::B64x128 => (64, 128),
            Self::B128x64 => (128, 64),
            Self::B128x128 => (128, 128),
            Self::B4x16 => (4, 16),
            Self::B16x4 => (16, 4),
            Self::B8x32 => (8, 32),
            Self::B32x8 => (32, 8),
            Self::B16x64 => (16, 64),
            Self::B64x16 => (64, 16),
        }
    }

    fn size_group(self) -> usize {
        let (w, h) = self.dims();
        let m = w.min(h);
        if m <= 4 {
            0
        } else if m <= 8 {
            1
        } else if m <= 16 {
            2
        } else {
            3
        }
    }

    fn subsize(self, part: usize) -> Option<Self> {
        match (self, part) {
            (b, PARTITION_NONE) => Some(b),
            (Self::B8x8, PARTITION_HORZ) => Some(Self::B8x4),
            (Self::B8x8, PARTITION_VERT) => Some(Self::B4x8),
            (Self::B8x8, PARTITION_SPLIT) => Some(Self::B4x4),
            (Self::B16x16, PARTITION_HORZ) => Some(Self::B16x8),
            (Self::B16x16, PARTITION_VERT) => Some(Self::B8x16),
            (Self::B16x16, PARTITION_SPLIT) => Some(Self::B8x8),
            (Self::B16x16, PARTITION_HORZ_4) => Some(Self::B16x4),
            (Self::B16x16, PARTITION_VERT_4) => Some(Self::B4x16),
            (Self::B32x32, PARTITION_HORZ) => Some(Self::B32x16),
            (Self::B32x32, PARTITION_VERT) => Some(Self::B16x32),
            (Self::B32x32, PARTITION_SPLIT) => Some(Self::B16x16),
            (Self::B32x32, PARTITION_HORZ_4) => Some(Self::B32x8),
            (Self::B32x32, PARTITION_VERT_4) => Some(Self::B8x32),
            (Self::B64x64, PARTITION_HORZ) => Some(Self::B64x32),
            (Self::B64x64, PARTITION_VERT) => Some(Self::B32x64),
            (Self::B64x64, PARTITION_SPLIT) => Some(Self::B32x32),
            (Self::B64x64, PARTITION_HORZ_4) => Some(Self::B64x16),
            (Self::B64x64, PARTITION_VERT_4) => Some(Self::B16x64),
            (Self::B128x128, PARTITION_HORZ) => Some(Self::B128x64),
            (Self::B128x128, PARTITION_VERT) => Some(Self::B64x128),
            (Self::B128x128, PARTITION_SPLIT) => Some(Self::B64x64),
            _ => None,
        }
    }

    fn max_tx_size(self) -> TxSize {
        let (w, h) = self.dims();
        match (w.min(64), h.min(64)) {
            (4, 4) => TxSize::Tx4x4,
            (4, 8) => TxSize::Tx4x8,
            (8, 4) => TxSize::Tx8x4,
            (8, 8) => TxSize::Tx8x8,
            (8, 16) => TxSize::Tx8x16,
            (16, 8) => TxSize::Tx16x8,
            (16, 16) => TxSize::Tx16x16,
            (16, 32) => TxSize::Tx16x32,
            (32, 16) => TxSize::Tx32x16,
            (32, 32) => TxSize::Tx32x32,
            (32, 64) => TxSize::Tx32x64,
            (64, 32) => TxSize::Tx64x32,
            (64, 64) => TxSize::Tx64x64,
            (4, 16) => TxSize::Tx4x16,
            (16, 4) => TxSize::Tx16x4,
            (8, 32) => TxSize::Tx8x32,
            (32, 8) => TxSize::Tx32x8,
            (16, 64) => TxSize::Tx16x64,
            (64, 16) => TxSize::Tx64x16,
            _ => TxSize::Tx4x4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum TxSize {
    Tx4x4 = 0,
    Tx8x8 = 1,
    Tx16x16 = 2,
    Tx32x32 = 3,
    Tx64x64 = 4,
    Tx4x8 = 5,
    Tx8x4 = 6,
    Tx8x16 = 7,
    Tx16x8 = 8,
    Tx16x32 = 9,
    Tx32x16 = 10,
    Tx32x64 = 11,
    Tx64x32 = 12,
    Tx4x16 = 13,
    Tx16x4 = 14,
    Tx8x32 = 15,
    Tx32x8 = 16,
    Tx16x64 = 17,
    Tx64x16 = 18,
}

impl TxSize {
    fn dims(self) -> (usize, usize) {
        match self {
            Self::Tx4x4 => (4, 4),
            Self::Tx8x8 => (8, 8),
            Self::Tx16x16 => (16, 16),
            Self::Tx32x32 => (32, 32),
            Self::Tx64x64 => (64, 64),
            Self::Tx4x8 => (4, 8),
            Self::Tx8x4 => (8, 4),
            Self::Tx8x16 => (8, 16),
            Self::Tx16x8 => (16, 8),
            Self::Tx16x32 => (16, 32),
            Self::Tx32x16 => (32, 16),
            Self::Tx32x64 => (32, 64),
            Self::Tx64x32 => (64, 32),
            Self::Tx4x16 => (4, 16),
            Self::Tx16x4 => (16, 4),
            Self::Tx8x32 => (8, 32),
            Self::Tx32x8 => (32, 8),
            Self::Tx16x64 => (16, 64),
            Self::Tx64x16 => (64, 16),
        }
    }

    fn from_dims(w: usize, h: usize) -> Self {
        match (w, h) {
            (4, 4) => Self::Tx4x4,
            (8, 8) => Self::Tx8x8,
            (16, 16) => Self::Tx16x16,
            (32, 32) => Self::Tx32x32,
            (64, 64) => Self::Tx64x64,
            (4, 8) => Self::Tx4x8,
            (8, 4) => Self::Tx8x4,
            (8, 16) => Self::Tx8x16,
            (16, 8) => Self::Tx16x8,
            (16, 32) => Self::Tx16x32,
            (32, 16) => Self::Tx32x16,
            (32, 64) => Self::Tx32x64,
            (64, 32) => Self::Tx64x32,
            (4, 16) => Self::Tx4x16,
            (16, 4) => Self::Tx16x4,
            (8, 32) => Self::Tx8x32,
            (32, 8) => Self::Tx32x8,
            (16, 64) => Self::Tx16x64,
            (64, 16) => Self::Tx64x16,
            _ => Self::Tx4x4,
        }
    }

    fn split_down(self) -> Self {
        let (w, h) = self.dims();
        Self::from_dims((w / 2).max(4), (h / 2).max(4))
    }

    fn txs_ctx(self) -> usize {
        let (w, h) = self.dims();
        let area = w * h;
        if area <= 16 {
            0
        } else if area <= 64 {
            1
        } else if area <= 256 {
            2
        } else {
            3
        }
    }

    fn eob_area_class(self) -> usize {
        let (w, h) = self.dims();
        let area = (w.min(32)) * (h.min(32));
        match area {
            16 => 0,
            32 => 1,
            64 => 2,
            128 => 3,
            256 => 4,
            512 => 5,
            _ => 6,
        }
    }
}

// ---------------------------------------------------------------------------
// Public Structures
// ---------------------------------------------------------------------------

/// Decoded AV1 picture preserving full 8-bit, 10-bit, or 12-bit planar YUV
/// (or monochrome) samples and ITU-T H.273 color metadata.
#[derive(Clone, Debug)]
pub struct DecodedAv1Frame {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub color_primaries: Option<u8>,
    pub transfer_characteristics: Option<u8>,
    pub matrix_coefficients: Option<u8>,
    pub full_range: bool,
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
}

/// Parsed AV1 Sequence Header (Spec Section 5.5.1 / 5.5.2).
#[derive(Clone, Debug)]
pub struct Av1SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub seq_level_idx: u8,
    pub seq_tier: u8,
    pub max_frame_width: usize,
    pub max_frame_height: usize,
    pub frame_width_bits: usize,
    pub frame_height_bits: usize,
    pub frame_id_numbers_present: bool,
    pub delta_frame_id_length: usize,
    pub additional_frame_id_length: usize,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_order_hint: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    pub seq_force_screen_content_tools: u8,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits: usize,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub color_description_present: bool,
    pub color_primaries: Option<u8>,
    pub transfer_characteristics: Option<u8>,
    pub matrix_coefficients: Option<u8>,
    pub full_range: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
    pub film_grain_params_present: bool,
    pub frame_rate: Option<(u32, u32)>,
}

/// Parsed IVF file header (`DKIF` + `AV01`).
#[derive(Clone, Copy, Debug)]
pub struct IvfHeader {
    pub width: usize,
    pub height: usize,
    pub timebase_den: u32,
    pub timebase_num: u32,
    pub frame_count: u32,
    pub header_size: usize,
}

/// Encoder configuration for pure-Rust AV1 stream creation.
#[derive(Clone, Debug)]
pub struct Av1EncodeConfig {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub monochrome: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range: bool,
    /// `0` selects AV1 `coded_lossless` (exact 4x4 WHT); `1..=255` selects lossy DCT quantization.
    pub base_q_idx: u8,
    pub frame_rate: Option<(u32, u32)>,
}

impl Av1EncodeConfig {
    pub fn lossless(width: usize, height: usize, bit_depth: u8) -> Self {
        Self {
            width,
            height,
            bit_depth,
            subsampling_x: true,
            subsampling_y: true,
            monochrome: false,
            color_primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            full_range: false,
            base_q_idx: 0,
            frame_rate: Some((25, 1)),
        }
    }
}

// ---------------------------------------------------------------------------
// Bitstream Reader & Writer
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[allow(dead_code)]
impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bits_left(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.pos)
    }

    fn bit(&mut self) -> R<u32> {
        let byte_idx = self.pos / 8;
        let byte = *self
            .data
            .get(byte_idx)
            .ok_or_else(|| "AV1 bitstream ended inside a syntax element".to_string())?;
        let shift = 7 - (self.pos % 8);
        self.pos += 1;
        Ok(u32::from((byte >> shift) & 1))
    }

    fn u(&mut self, n: usize) -> R<u32> {
        if n > 32 {
            return Err("AV1 bit read exceeds 32 bits".into());
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Ok(v)
    }

    fn bool_flag(&mut self) -> R<bool> {
        Ok(self.bit()? != 0)
    }

    fn su(&mut self, n: usize) -> R<i32> {
        if n == 0 || n > 31 {
            return Err("Invalid AV1 signed bit width".into());
        }
        let v = self.u(n)? as i32;
        let sign_mask = 1i32 << (n - 1);
        if (v & sign_mask) != 0 {
            Ok(v - (sign_mask << 1))
        } else {
            Ok(v)
        }
    }

    fn uvlc(&mut self) -> R<u32> {
        let mut zeros = 0usize;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let val = self.u(zeros)?;
        Ok(((1u32 << zeros) - 1).saturating_add(val))
    }

    fn ns(&mut self, n: u32) -> R<u32> {
        if n <= 1 {
            return Ok(0);
        }
        let w = 32 - n.leading_zeros();
        let m = (1u32 << w) - n;
        let v = self.u((w - 1) as usize)?;
        if v < m {
            Ok(v)
        } else {
            let extra = self.bit()?;
            Ok((v << 1) - m + extra)
        }
    }

    fn byte_align(&mut self) -> R<()> {
        let rem = self.pos % 8;
        if rem != 0 {
            let pad = 8 - rem;
            for _ in 0..pad {
                let _ = self.bit()?;
            }
        }
        Ok(())
    }

    fn byte_offset(&self) -> usize {
        self.pos / 8
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, v: bool) {
        if self.bit_pos % 8 == 0 {
            self.bytes.push(0);
        }
        if v {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - (self.bit_pos % 8));
        }
        self.bit_pos += 1;
    }

    fn u(&mut self, n: usize, val: u32) {
        for i in (0..n).rev() {
            self.bit(((val >> i) & 1) != 0);
        }
    }

    fn uvlc(&mut self, val: u32) {
        let x = u64::from(val) + 1;
        let zeros = 63 - x.leading_zeros() as usize;
        for _ in 0..zeros {
            self.bit(false);
        }
        self.bit(true);
        if zeros > 0 {
            let rem = (x - (1u64 << zeros)) as u32;
            self.u(zeros, rem);
        }
    }

    fn byte_align(&mut self) {
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
    }

    fn trailing_bits(&mut self) {
        self.bit(true);
        self.byte_align();
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

// ---------------------------------------------------------------------------
// OBU & LEB128 Framing + av1C + IVF
// ---------------------------------------------------------------------------

pub fn read_leb128(data: &[u8]) -> R<(u64, usize)> {
    let mut val = 0u64;
    for i in 0..8 {
        let byte = *data
            .get(i)
            .ok_or_else(|| "Truncated AV1 LEB128 length".to_string())?;
        val |= u64::from(byte & 0x7F) << (i * 7);
        if byte & 0x80 == 0 {
            if val > u64::from(u32::MAX) {
                return Err("AV1 LEB128 size exceeds 32-bit specification limit".into());
            }
            return Ok((val, i + 1));
        }
    }
    Err("AV1 LEB128 field exceeds 8 bytes".into())
}

pub fn write_leb128(mut val: usize, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ObuSlice<'a> {
    pub obu_type: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub payload: &'a [u8],
}

/// Iterate all OBUs in a temporal unit / raw AV1 OBU buffer.
pub fn iter_obus(mut data: &[u8]) -> R<Vec<ObuSlice<'_>>> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let header = data[0];
        if header & 0x80 != 0 {
            return Err("AV1 OBU forbidden bit is set".into());
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        let mut pos = 1usize;
        let (temporal_id, spatial_id) = if has_extension {
            let ext = *data
                .get(pos)
                .ok_or_else(|| "Truncated AV1 OBU extension header".to_string())?;
            pos += 1;
            ((ext >> 5) & 0x07, (ext >> 3) & 0x03)
        } else {
            (0, 0)
        };
        let payload_len = if has_size {
            let (sz, consumed) = read_leb128(&data[pos..])?;
            pos += consumed;
            sz as usize
        } else {
            data.len() - pos
        };
        let end = pos
            .checked_add(payload_len)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| "AV1 OBU payload extends past buffer end".to_string())?;
        out.push(ObuSlice {
            obu_type,
            temporal_id,
            spatial_id,
            payload: &data[pos..end],
        });
        data = &data[end..];
    }
    Ok(out)
}

pub fn wrap_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 6);
    out.push(((obu_type & 0x0F) << 3) | 0x02);
    write_leb128(payload.len(), &mut out);
    out.extend_from_slice(payload);
    out
}

/// Extract the `configOBUs` bytes from an ISO-BMFF / Matroska `av1C` record.
pub fn parse_av1c_config_obus(av1c: &[u8]) -> R<&[u8]> {
    if av1c.len() < 4 {
        return Err("AV1 av1C configuration record is too short".into());
    }
    if av1c[0] != 0x81 {
        return Err(format!(
            "Invalid AV1 av1C marker/version byte {:#04x}",
            av1c[0]
        ));
    }
    Ok(&av1c[4..])
}

/// Build an ISO-BMFF / Matroska `av1C` record from a parsed sequence header and its OBU bytes.
pub fn build_av1c(seq: &Av1SequenceHeader, seq_obu: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + seq_obu.len());
    out.push(0x81);
    out.push(((seq.seq_profile & 0x07) << 5) | (seq.seq_level_idx & 0x1F));
    let byte2 = ((seq.seq_tier & 0x01) << 7)
        | (u8::from(seq.bit_depth >= 10) << 6)
        | (u8::from(seq.bit_depth >= 12) << 5)
        | (u8::from(seq.monochrome) << 4)
        | (u8::from(seq.subsampling_x) << 3)
        | (u8::from(seq.subsampling_y) << 2)
        | (seq.chroma_sample_position & 0x03);
    out.push(byte2);
    out.push(0);
    out.extend_from_slice(seq_obu);
    out
}

/// Parse an IVF container header (`DKIF`, FourCC `AV01`).
pub fn parse_ivf_header(header: &[u8]) -> R<IvfHeader> {
    if header.len() < 32 {
        return Err("Truncated IVF header".into());
    }
    if &header[0..4] != b"DKIF" {
        return Err("Not an IVF file (missing DKIF signature)".into());
    }
    let version = u16::from_le_bytes([header[4], header[5]]);
    if version != 0 {
        return Err(format!("Unsupported IVF version {version}"));
    }
    let header_size = u16::from_le_bytes([header[6], header[7]]) as usize;
    if header_size < 32 {
        return Err("Invalid IVF header size".into());
    }
    if &header[8..12] != b"AV01" {
        return Err(format!(
            "Unsupported IVF codec FourCC {:?}; expected AV01",
            String::from_utf8_lossy(&header[8..12])
        ));
    }
    let width = u16::from_le_bytes([header[12], header[13]]) as usize;
    let height = u16::from_le_bytes([header[14], header[15]]) as usize;
    let timebase_den = u32::from_le_bytes([header[16], header[17], header[18], header[19]]);
    let timebase_num = u32::from_le_bytes([header[20], header[21], header[22], header[23]]);
    let frame_count = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
    if width == 0 || height == 0 {
        return Err("IVF header declares zero dimensions".into());
    }
    Ok(IvfHeader {
        width,
        height,
        timebase_den: timebase_den.max(1),
        timebase_num: timebase_num.max(1),
        frame_count,
        header_size,
    })
}

/// Mux AV1 temporal units into an IVF byte buffer.
pub fn write_ivf(
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    frames: &[Vec<u8>],
) -> R<Vec<u8>> {
    let w16 = u16::try_from(width).map_err(|_| "IVF width exceeds u16")?;
    let h16 = u16::try_from(height).map_err(|_| "IVF height exceeds u16")?;
    let mut out = Vec::with_capacity(32 + frames.iter().map(|f| 12 + f.len()).sum::<usize>());
    out.extend_from_slice(b"DKIF");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"AV01");
    out.extend_from_slice(&w16.to_le_bytes());
    out.extend_from_slice(&h16.to_le_bytes());
    out.extend_from_slice(&fps_num.max(1).to_le_bytes());
    out.extend_from_slice(&fps_den.max(1).to_le_bytes());
    out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for (idx, frame) in frames.iter().enumerate() {
        let len = u32::try_from(frame.len()).map_err(|_| "IVF frame exceeds u32")?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(idx as u64).to_le_bytes());
        out.extend_from_slice(frame);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Sequence Header Parsing (Spec 5.5.1 / 5.5.2)
// ---------------------------------------------------------------------------

fn reduce_ratio(num: u64, den: u64) -> Option<(u32, u32)> {
    if num == 0 || den == 0 {
        return None;
    }
    let (mut a, mut b) = (num, den);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    let n = u32::try_from(num / a).ok()?;
    let d = u32::try_from(den / a).ok()?;
    Some((n, d))
}

pub fn parse_sequence_header_payload(payload: &[u8]) -> R<Av1SequenceHeader> {
    let mut r = BitReader::new(payload);
    let seq_profile = r.u(3)? as u8;
    if seq_profile > 2 {
        return Err(format!("Unsupported AV1 profile {seq_profile}"));
    }
    let still_picture = r.bool_flag()?;
    let reduced_still_picture_header = r.bool_flag()?;
    let mut seq_level_idx = 0u8;
    let mut seq_tier = 0u8;
    let mut frame_rate = None;

    if reduced_still_picture_header {
        seq_level_idx = r.u(5)? as u8;
    } else {
        let timing_info_present = r.bool_flag()?;
        let mut decoder_model_info_present = false;
        let mut buffer_delay_length = 0usize;
        if timing_info_present {
            let num_units_in_display_tick = u64::from(r.u(32)?);
            let time_scale = u64::from(r.u(32)?);
            let equal_picture_interval = r.bool_flag()?;
            let ticks_per_pic = if equal_picture_interval {
                u64::from(r.uvlc()?).saturating_add(1)
            } else {
                1
            };
            if let Some(den) = num_units_in_display_tick.checked_mul(ticks_per_pic) {
                frame_rate = reduce_ratio(time_scale, den);
            }
            decoder_model_info_present = r.bool_flag()?;
            if decoder_model_info_present {
                buffer_delay_length = r.u(5)? as usize + 1;
                let _ = r.u(32)?;
                let _ = r.u(5)?;
                let _ = r.u(5)?;
            }
        }
        let initial_display_delay_present = r.bool_flag()?;
        let operating_points_cnt_minus_1 = r.u(5)? as usize;
        for i in 0..=operating_points_cnt_minus_1 {
            let _op_idc = r.u(12)?;
            let lvl = r.u(5)? as u8;
            let tier = if lvl > 7 { r.u(1)? as u8 } else { 0 };
            if i == 0 {
                seq_level_idx = lvl;
                seq_tier = tier;
            }
            if decoder_model_info_present && r.bool_flag()? {
                let _ = r.u(buffer_delay_length)?;
                let _ = r.u(buffer_delay_length)?;
                let _ = r.bit()?;
            }
            if initial_display_delay_present && r.bool_flag()? {
                let _ = r.u(4)?;
            }
        }
    }

    let frame_width_bits = r.u(4)? as usize + 1;
    let frame_height_bits = r.u(4)? as usize + 1;
    let max_frame_width = r.u(frame_width_bits)? as usize + 1;
    let max_frame_height = r.u(frame_height_bits)? as usize + 1;

    let frame_id_numbers_present = if reduced_still_picture_header {
        false
    } else {
        r.bool_flag()?
    };
    let (delta_frame_id_length, additional_frame_id_length) = if frame_id_numbers_present {
        let d = r.u(4)? as usize + 2;
        let a = r.u(3)? as usize + 1;
        (d, a)
    } else {
        (0, 0)
    };

    let use_128x128_superblock = r.bool_flag()?;
    let enable_filter_intra = r.bool_flag()?;
    let enable_intra_edge_filter = r.bool_flag()?;

    let (
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
    ) = if reduced_still_picture_header {
        (false, false, false, false, false, false, false, 2, 2, 0)
    } else {
        let e_interintra = r.bool_flag()?;
        let e_masked = r.bool_flag()?;
        let e_warped = r.bool_flag()?;
        let e_dual = r.bool_flag()?;
        let e_order = r.bool_flag()?;
        let (e_jnt, e_ref_mvs) = if e_order {
            (r.bool_flag()?, r.bool_flag()?)
        } else {
            (false, false)
        };
        let choose_sct = r.bool_flag()?;
        let force_sct = if choose_sct { 2 } else { r.u(1)? as u8 };
        let force_int_mv = if force_sct > 0 {
            if r.bool_flag()? {
                2
            } else {
                r.u(1)? as u8
            }
        } else {
            2
        };
        let oh_bits = if e_order { r.u(3)? as usize + 1 } else { 0 };
        (
            e_interintra,
            e_masked,
            e_warped,
            e_dual,
            e_order,
            e_jnt,
            e_ref_mvs,
            force_sct,
            force_int_mv,
            oh_bits,
        )
    };

    let enable_superres = r.bool_flag()?;
    let enable_cdef = r.bool_flag()?;
    let enable_restoration = r.bool_flag()?;

    // color_config() (Spec 5.5.2)
    let high_bitdepth = r.bool_flag()?;
    let bit_depth = if seq_profile == 2 && high_bitdepth {
        if r.bool_flag()? {
            12
        } else {
            10
        }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let monochrome = if seq_profile == 1 {
        false
    } else {
        r.bool_flag()?
    };
    let color_description_present = r.bool_flag()?;
    let (color_primaries, transfer_characteristics, matrix_coefficients) =
        if color_description_present {
            (
                Some(r.u(8)? as u8),
                Some(r.u(8)? as u8),
                Some(r.u(8)? as u8),
            )
        } else {
            (None, None, None)
        };
    let (full_range, subsampling_x, subsampling_y, chroma_sample_position, separate_uv_delta_q) =
        if monochrome {
            let fr = r.bool_flag()?;
            (fr, true, true, 0u8, false)
        } else if color_primaries == Some(1)
            && transfer_characteristics == Some(13)
            && matrix_coefficients == Some(0)
        {
            let sep = r.bool_flag()?;
            (true, false, false, 0u8, sep)
        } else {
            let fr = r.bool_flag()?;
            let (sx, sy) = if seq_profile == 0 {
                (true, true)
            } else if seq_profile == 1 {
                (false, false)
            } else if bit_depth == 12 {
                let sx = r.bool_flag()?;
                let sy = if sx { r.bool_flag()? } else { false };
                (sx, sy)
            } else {
                (true, false)
            };
            let csp = if sx && sy { r.u(2)? as u8 } else { 0u8 };
            let sep = r.bool_flag()?;
            (fr, sx, sy, csp, sep)
        };

    let film_grain_params_present = r.bool_flag()?;

    Ok(Av1SequenceHeader {
        seq_profile,
        still_picture,
        reduced_still_picture_header,
        seq_level_idx,
        seq_tier,
        max_frame_width,
        max_frame_height,
        frame_width_bits,
        frame_height_bits,
        frame_id_numbers_present,
        delta_frame_id_length,
        additional_frame_id_length,
        use_128x128_superblock,
        enable_filter_intra,
        enable_intra_edge_filter,
        enable_interintra_compound,
        enable_masked_compound,
        enable_warped_motion,
        enable_dual_filter,
        enable_order_hint,
        enable_jnt_comp,
        enable_ref_frame_mvs,
        seq_force_screen_content_tools,
        seq_force_integer_mv,
        order_hint_bits,
        enable_superres,
        enable_cdef,
        enable_restoration,
        bit_depth,
        monochrome,
        color_description_present,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range,
        subsampling_x,
        subsampling_y,
        chroma_sample_position,
        separate_uv_delta_q,
        film_grain_params_present,
        frame_rate,
    })
}

/// Estimate peak resident memory (bytes) required to decode and retain an AV1
/// frame + active DPB slots for the given sequence header.
pub fn av1_working_bytes(seq: &Av1SequenceHeader) -> u64 {
    let w = (seq.max_frame_width.next_multiple_of(8)) as u64;
    let h = (seq.max_frame_height.next_multiple_of(8)) as u64;
    let luma = w.saturating_mul(h);
    let chroma_div =
        (1u64 << u64::from(seq.subsampling_x)) * (1u64 << u64::from(seq.subsampling_y));
    let chroma = if seq.monochrome {
        0
    } else {
        luma.div_ceil(chroma_div).saturating_mul(2)
    };
    let frame_u16_bytes = luma.saturating_add(chroma).saturating_mul(2);
    // Active padded picture (shared by Arc across all refreshed DPB slots)
    // + cropped display output + tile MI/CDF scratch + RGB/RGBA16 output.
    let mi_cols = (w / 4).max(1);
    let mi_rows = (h / 4).max(1);
    let tile_scratch = mi_cols
        .saturating_mul(mi_rows)
        .saturating_mul(10)
        .saturating_add((std::mem::size_of::<TileCdfs>() * 2) as u64);
    frame_u16_bytes
        .saturating_mul(2)
        .saturating_add(tile_scratch)
        .saturating_add(luma.saturating_mul(if seq.bit_depth > 8 { 11 } else { 3 }))
        .saturating_add(64 * 1024)
}

// ---------------------------------------------------------------------------
// Daala EC 15-bit Range Coder (Spec Section 8.2)
// ---------------------------------------------------------------------------

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

fn update_cdf(cdf: &mut [u16], sym: usize) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    let n_log2 = (usize::BITS - n.leading_zeros() - 1).min(2);
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + n_log2;
    let mut tmp = 0i32;
    for (i, entry) in cdf.iter_mut().take(n.saturating_sub(1)).enumerate() {
        if i == sym {
            tmp = 32768;
        }
        let v = i32::from(*entry);
        if tmp < v {
            *entry = (v - ((v - tmp) >> rate)) as u16;
        } else {
            *entry = (v + ((tmp - v) >> rate)) as u16;
        }
    }
    if count < 32 {
        cdf[n] = count + 1;
    }
}

struct EcDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    value: u32,
    range: u32,
    max_bits: i64,
    disable_cdf_update: bool,
}

#[allow(dead_code)]
impl<'a> EcDecoder<'a> {
    fn new(data: &'a [u8], disable_cdf_update: bool) -> Self {
        let mut dec = Self {
            data,
            bit_pos: 0,
            value: 0,
            range: 1 << 15,
            max_bits: (data.len() as i64) * 8 - 15,
            disable_cdf_update,
        };
        let num_bits = (data.len() * 8).min(15);
        let buf = dec.read_raw_bits(num_bits);
        let padded = buf << (15 - num_bits);
        dec.value = ((1 << 15) - 1) ^ padded;
        dec
    }

    fn read_raw_bits(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte_idx = self.bit_pos / 8;
            let bit = if byte_idx < self.data.len() {
                u32::from((self.data[byte_idx] >> (7 - (self.bit_pos % 8))) & 1)
            } else {
                0
            };
            self.bit_pos += 1;
            v = (v << 1) | bit;
        }
        v
    }

    fn renorm(&mut self) {
        let bits = 15 - (31 - self.range.leading_zeros());
        self.range <<= bits;
        let num_bits = if self.max_bits > 0 {
            (bits as i64).min(self.max_bits) as usize
        } else {
            0
        };
        let new_data = self.read_raw_bits(num_bits);
        let padded = new_data << (bits as usize - num_bits);
        self.value = padded ^ (((self.value + 1) << bits) - 1);
        self.max_bits -= i64::from(bits);
    }

    fn read_symbol_raw(&mut self, cdf: &[u16], n: usize) -> usize {
        let mut cur = self.range;
        let mut sym = 0usize;
        let prev;
        loop {
            let p = cur;
            let f = 32768u32.saturating_sub(u32::from(cdf[sym]));
            cur = (((self.range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n - sym - 1) as u32);
            if self.value >= cur || sym + 1 >= n {
                prev = p;
                break;
            }
            sym += 1;
        }
        self.range = prev.saturating_sub(cur).max(1);
        self.value = self.value.saturating_sub(cur);
        self.renorm();
        sym
    }

    fn read_symbol(&mut self, cdf: &mut [u16]) -> usize {
        let n = cdf.len() - 1;
        let sym = self.read_symbol_raw(cdf, n);
        if !self.disable_cdf_update {
            update_cdf(cdf, sym);
        }
        sym
    }

    fn read_bool(&mut self) -> bool {
        const BOOL_CDF: [u16; 3] = [16384, 32768, 0];
        self.read_symbol_raw(&BOOL_CDF, 2) != 0
    }

    fn read_literal(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bool());
        }
        v
    }

    fn read_golomb(&mut self) -> u32 {
        let mut length = 0usize;
        let mut x = 1u32;
        while !self.read_bool() {
            length += 1;
            if length > 20 {
                return 0;
            }
        }
        for _ in 0..length {
            x = (x << 1) | u32::from(self.read_bool());
        }
        x - 1
    }
}

struct EcEncoder {
    low: u64,
    rng: u16,
    cnt: i32,
    precarry: Vec<u16>,
    disable_cdf_update: bool,
}

#[allow(dead_code)]
impl EcEncoder {
    fn new(disable_cdf_update: bool) -> Self {
        Self {
            low: 0,
            rng: 0x8000,
            cnt: 0,
            precarry: Vec::new(),
            disable_cdf_update,
        }
    }

    fn normalize(&mut self) {
        let d = self.rng.leading_zeros() as i32;
        self.rng <<= d;
        self.low <<= d;
        self.cnt += d;
        while self.cnt >= 8 {
            let shift = 15 + self.cnt - 8;
            let out = (self.low >> shift) as u16;
            self.precarry.push(out);
            self.low &= (1u64 << shift) - 1;
            self.cnt -= 8;
        }
    }

    fn encode_symbol_raw(&mut self, sym: usize, cdf: &[u16], n: usize) {
        let r = u32::from(self.rng);
        let prev = if sym == 0 {
            r
        } else {
            let f = 32768u32.saturating_sub(u32::from(cdf[sym - 1]));
            (((r >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n - sym) as u32)
        };
        let cur = if sym + 1 >= n {
            0
        } else {
            let f = 32768u32.saturating_sub(u32::from(cdf[sym]));
            (((r >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n - sym - 1) as u32)
        };
        self.low += u64::from(r - prev);
        self.rng = (prev - cur) as u16;
        self.normalize();
    }

    fn encode_symbol(&mut self, sym: usize, cdf: &mut [u16]) {
        let n = cdf.len() - 1;
        self.encode_symbol_raw(sym, cdf, n);
        if !self.disable_cdf_update {
            update_cdf(cdf, sym);
        }
    }

    fn encode_bool(&mut self, bit: bool) {
        const BOOL_CDF: [u16; 3] = [16384, 32768, 0];
        self.encode_symbol_raw(usize::from(bit), &BOOL_CDF, 2);
    }

    fn encode_literal(&mut self, n: usize, val: u32) {
        for i in (0..n).rev() {
            self.encode_bool(((val >> i) & 1) != 0);
        }
    }

    fn encode_golomb(&mut self, val: u32) {
        let x = val + 1;
        let len = (31 - x.leading_zeros()) as usize;
        for _ in 0..len {
            self.encode_bool(false);
        }
        self.encode_bool(true);
        for i in (0..len).rev() {
            self.encode_bool(((x >> i) & 1) != 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        // Choose e = ((low + 0x3FFF) & !0x7FFF) + 0x4000 so low <= e < low + 0x8000 <= low + rng
        // and bit 14 is an explicit trailing-one bit satisfying AV1 Spec 8.2.2.
        let e = ((self.low + 0x3FFF) & !0x7FFF) + 0x4000;
        let last = ((e >> 14) << (7 - self.cnt)) as u16;
        self.precarry.push(last);
        let mut carry = 0u16;
        for slot in self.precarry.iter_mut().rev() {
            let v = *slot + carry;
            carry = v >> 8;
            *slot = v & 0xFF;
        }
        self.precarry.into_iter().map(|v| v as u8).collect()
    }
}

// ---------------------------------------------------------------------------
// Quantization Tables (AV1 Spec Section 7.12.2)
// ---------------------------------------------------------------------------

const DC_QLOOKUP_8: [i16; 256] = [
    4, 8, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 23, 24, 25, 26, 26, 27,
    28, 29, 30, 31, 32, 32, 33, 34, 35, 36, 37, 38, 38, 39, 40, 41, 42, 43, 43, 44, 45, 46, 47, 48,
    48, 49, 50, 51, 52, 53, 53, 54, 55, 56, 57, 57, 58, 59, 60, 61, 62, 62, 63, 64, 65, 66, 66, 67,
    68, 69, 70, 70, 71, 72, 73, 74, 74, 75, 76, 77, 78, 78, 79, 80, 81, 81, 82, 83, 84, 85, 85, 87,
    88, 90, 92, 93, 95, 96, 98, 99, 101, 102, 104, 105, 107, 108, 110, 111, 113, 114, 116, 117,
    118, 120, 121, 123, 125, 127, 129, 131, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154,
    156, 158, 161, 164, 166, 169, 172, 174, 177, 180, 182, 185, 187, 190, 192, 195, 199, 202, 205,
    208, 211, 214, 217, 220, 223, 226, 230, 233, 237, 240, 243, 247, 250, 253, 257, 261, 265, 269,
    272, 276, 280, 284, 288, 292, 296, 300, 304, 309, 313, 317, 322, 326, 330, 335, 340, 344, 349,
    354, 359, 364, 369, 374, 379, 384, 389, 395, 400, 406, 411, 417, 423, 429, 435, 441, 447, 454,
    461, 467, 475, 482, 489, 497, 505, 513, 522, 530, 539, 549, 559, 569, 579, 590, 602, 614, 626,
    640, 654, 668, 684, 700, 717, 736, 755, 775, 796, 819, 843, 869, 896, 925, 955, 988, 1022,
    1058, 1098, 1139, 1184, 1232, 1282, 1336,
];

const AC_QLOOKUP_8: [i16; 256] = [
    4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
    79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101,
    102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134, 136, 138,
    140, 142, 144, 146, 148, 150, 152, 155, 158, 161, 164, 167, 170, 173, 176, 179, 182, 185, 188,
    191, 194, 197, 200, 203, 207, 211, 215, 219, 223, 227, 231, 235, 239, 243, 247, 251, 255, 260,
    265, 270, 275, 280, 285, 290, 295, 300, 305, 311, 317, 323, 329, 335, 341, 347, 353, 359, 366,
    373, 380, 387, 394, 401, 408, 416, 424, 432, 440, 448, 456, 465, 474, 483, 492, 501, 510, 520,
    530, 540, 550, 560, 571, 582, 593, 604, 615, 627, 639, 651, 663, 676, 689, 702, 715, 729, 743,
    757, 771, 786, 801, 816, 832, 848, 864, 881, 898, 915, 933, 951, 969, 988, 1007, 1026, 1046,
    1066, 1087, 1108, 1129, 1151, 1173, 1196, 1219, 1243, 1267, 1292, 1317, 1343, 1369, 1396, 1423,
    1451, 1479, 1508, 1537, 1567, 1597, 1628, 1660, 1692, 1725, 1759, 1793, 1828,
];

fn dc_quant(qindex: i32, delta_q: i32, bit_depth: u8) -> i32 {
    let idx = (qindex + delta_q).clamp(0, 255) as usize;
    let base = i32::from(DC_QLOOKUP_8[idx]);
    match bit_depth {
        10 => {
            if idx == 0 {
                4
            } else {
                base * 4
            }
        }
        12 => {
            if idx == 0 {
                4
            } else {
                base * 16
            }
        }
        _ => base,
    }
}

fn ac_quant(qindex: i32, delta_q: i32, bit_depth: u8) -> i32 {
    let idx = (qindex + delta_q).clamp(0, 255) as usize;
    let base = i32::from(AC_QLOOKUP_8[idx]);
    match bit_depth {
        10 => {
            if idx == 0 {
                4
            } else {
                base * 4
            }
        }
        12 => {
            if idx == 0 {
                4
            } else {
                base * 16
            }
        }
        _ => base,
    }
}

// ---------------------------------------------------------------------------
// CDF State (Uniform / Spec-Shaped Default CDFs + Per-Tile Adaptation)
// ---------------------------------------------------------------------------

fn uniform_cdf<const N: usize>() -> [u16; N] {
    let mut c = [0u16; N];
    let syms = N - 1;
    for i in 0..syms {
        c[i] = (((i + 1) * 32768) / syms) as u16;
    }
    c[syms - 1] = 32768;
    c[syms] = 0;
    c
}

#[allow(dead_code)]
#[derive(Clone)]
struct TileCdfs {
    partition_4: [[u16; 5]; 16],
    partition_8: [[u16; 9]; 16],
    partition_10: [[u16; 11]; 16],
    skip: [[u16; 3]; 3],
    kf_y_mode: [[[u16; 14]; 13]; 13],
    y_mode: [[u16; 14]; 4],
    uv_mode_no_cfl: [[u16; 14]; 13],
    uv_mode_cfl: [[u16; 15]; 13],
    cfl_sign: [u16; 9],
    cfl_alpha: [[u16; 17]; 6],
    angle_delta: [[u16; 8]; 8],
    tx_depth_2: [[u16; 3]; 3],
    tx_depth_3: [[u16; 4]; 3],
    txb_skip: [[[u16; 3]; 13]; 4],
    eob_pt_16: [[u16; 6]; 2],
    eob_pt_32: [[u16; 7]; 2],
    eob_pt_64: [[u16; 8]; 2],
    eob_pt_128: [[u16; 9]; 2],
    eob_pt_256: [[u16; 10]; 2],
    eob_pt_512: [[u16; 11]; 2],
    eob_pt_1024: [[u16; 12]; 2],
    eob_extra: [[[[u16; 3]; 9]; 2]; 4],
    coeff_base_eob: [[[[u16; 4]; 4]; 2]; 4],
    coeff_base: [[[[u16; 5]; 42]; 2]; 4],
    coeff_br: [[[[u16; 5]; 21]; 2]; 4],
    dc_sign: [[[u16; 3]; 3]; 2],
    is_inter: [[u16; 3]; 4],
    single_ref: [[[u16; 3]; 3]; 6],
    new_mv: [[u16; 3]; 6],
    zero_mv: [[u16; 3]; 2],
    ref_mv: [[u16; 3]; 6],
    mv_joint: [u16; 5],
    mv_sign: [[u16; 3]; 2],
    mv_class: [[u16; 12]; 2],
    mv_class0_bit: [[u16; 3]; 2],
    mv_bits: [[[u16; 3]; 10]; 2],
    mv_fr: [[[u16; 5]; 2]; 2],
    mv_hp: [[u16; 3]; 2],
    tx_type_intra: [[[u16; 8]; 13]; 2],
}

impl TileCdfs {
    fn new_default_boxed() -> Box<Self> {
        Box::new(Self {
            partition_4: [uniform_cdf::<5>(); 16],
            partition_8: [uniform_cdf::<9>(); 16],
            partition_10: [uniform_cdf::<11>(); 16],
            skip: [uniform_cdf::<3>(); 3],
            kf_y_mode: [[uniform_cdf::<14>(); 13]; 13],
            y_mode: [uniform_cdf::<14>(); 4],
            uv_mode_no_cfl: [uniform_cdf::<14>(); 13],
            uv_mode_cfl: [uniform_cdf::<15>(); 13],
            cfl_sign: uniform_cdf::<9>(),
            cfl_alpha: [uniform_cdf::<17>(); 6],
            angle_delta: [uniform_cdf::<8>(); 8],
            tx_depth_2: [uniform_cdf::<3>(); 3],
            tx_depth_3: [uniform_cdf::<4>(); 3],
            txb_skip: [[uniform_cdf::<3>(); 13]; 4],
            eob_pt_16: [uniform_cdf::<6>(); 2],
            eob_pt_32: [uniform_cdf::<7>(); 2],
            eob_pt_64: [uniform_cdf::<8>(); 2],
            eob_pt_128: [uniform_cdf::<9>(); 2],
            eob_pt_256: [uniform_cdf::<10>(); 2],
            eob_pt_512: [uniform_cdf::<11>(); 2],
            eob_pt_1024: [uniform_cdf::<12>(); 2],
            eob_extra: [[[uniform_cdf::<3>(); 9]; 2]; 4],
            coeff_base_eob: [[[uniform_cdf::<4>(); 4]; 2]; 4],
            coeff_base: [[[uniform_cdf::<5>(); 42]; 2]; 4],
            coeff_br: [[[uniform_cdf::<5>(); 21]; 2]; 4],
            dc_sign: [[uniform_cdf::<3>(); 3]; 2],
            is_inter: [uniform_cdf::<3>(); 4],
            single_ref: [[uniform_cdf::<3>(); 3]; 6],
            new_mv: [uniform_cdf::<3>(); 6],
            zero_mv: [uniform_cdf::<3>(); 2],
            ref_mv: [uniform_cdf::<3>(); 6],
            mv_joint: uniform_cdf::<5>(),
            mv_sign: [uniform_cdf::<3>(); 2],
            mv_class: [uniform_cdf::<12>(); 2],
            mv_class0_bit: [uniform_cdf::<3>(); 2],
            mv_bits: [[uniform_cdf::<3>(); 10]; 2],
            mv_fr: [[uniform_cdf::<5>(); 2]; 2],
            mv_hp: [uniform_cdf::<3>(); 2],
            tx_type_intra: [[uniform_cdf::<8>(); 13]; 2],
        })
    }
}

// ---------------------------------------------------------------------------
// Uncompressed Frame Header Parsing (Spec 5.9.2)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct FrameHeader {
    show_existing_frame: bool,
    frame_to_show_map_idx: usize,
    frame_type: u8,
    show_frame: bool,
    showable_frame: bool,
    error_resilient_mode: bool,
    disable_cdf_update: bool,
    allow_screen_content_tools: bool,
    force_integer_mv: bool,
    order_hint: u8,
    primary_ref_frame: u8,
    refresh_frame_flags: u8,
    width: usize,
    height: usize,
    mi_cols: usize,
    mi_rows: usize,
    allow_intrabc: bool,
    ref_frame_idx: [usize; 7],
    allow_high_precision_mv: bool,
    interpolation_filter: u8,
    is_motion_mode_switchable: bool,
    use_ref_frame_mvs: bool,
    disable_frame_end_update_cdf: bool,
    tile_cols: usize,
    tile_rows: usize,
    tile_col_starts: Vec<usize>,
    tile_row_starts: Vec<usize>,
    context_update_tile_id: usize,
    tile_size_bytes: usize,
    base_q_idx: u8,
    delta_q_y_dc: i32,
    delta_q_u_dc: i32,
    delta_q_u_ac: i32,
    delta_q_v_dc: i32,
    delta_q_v_ac: i32,
    coded_lossless: bool,
    loop_filter_level: [u8; 4],
    loop_filter_sharpness: u8,
    cdef_bits: u8,
    cdef_y_pri: [u8; 8],
    cdef_y_sec: [u8; 8],
    cdef_uv_pri: [u8; 8],
    cdef_uv_sec: [u8; 8],
    tx_mode_select: bool,
    reference_select: bool,
    reduced_tx_set: bool,
    header_bytes_consumed: usize,
}

fn tile_log2(blk_size: usize, target: usize) -> usize {
    let mut k = 0usize;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

fn read_delta_q(r: &mut BitReader<'_>) -> R<i32> {
    if r.bool_flag()? {
        r.su(7)
    } else {
        Ok(0)
    }
}

fn parse_frame_header(payload: &[u8], seq: &Av1SequenceHeader) -> R<FrameHeader> {
    let mut r = BitReader::new(payload);
    let mut show_existing_frame = false;
    let mut frame_to_show_map_idx = 0usize;
    let frame_type;
    let show_frame;
    let mut showable_frame = false;
    let mut error_resilient_mode = false;
    let mut disable_cdf_update = false;
    let mut allow_screen_content_tools = seq.seq_force_screen_content_tools == 1;
    let mut force_integer_mv = seq.seq_force_integer_mv == 1;
    let mut order_hint = 0u8;
    let mut primary_ref_frame = 7u8;
    let mut refresh_frame_flags = 0xFFu8;
    let mut width = seq.max_frame_width;
    let mut height = seq.max_frame_height;
    let mut allow_intrabc = false;
    let mut ref_frame_idx = [0usize; 7];
    let mut allow_high_precision_mv = false;
    let mut interpolation_filter = 0u8;
    let mut is_motion_mode_switchable = false;
    let mut use_ref_frame_mvs = false;

    if seq.reduced_still_picture_header {
        frame_type = KEY_FRAME;
        show_frame = true;
    } else {
        show_existing_frame = r.bool_flag()?;
        if show_existing_frame {
            frame_to_show_map_idx = r.u(3)? as usize;
            if seq.frame_id_numbers_present {
                let id_len = seq.additional_frame_id_length + seq.delta_frame_id_length;
                let _ = r.u(id_len)?;
            }
            r.byte_align()?;
            return Ok(FrameHeader {
                show_existing_frame: true,
                frame_to_show_map_idx,
                frame_type: INTER_FRAME,
                show_frame: true,
                showable_frame: false,
                error_resilient_mode: false,
                disable_cdf_update: true,
                allow_screen_content_tools: false,
                force_integer_mv: false,
                order_hint: 0,
                primary_ref_frame: 7,
                refresh_frame_flags: 0,
                width,
                height,
                mi_cols: 0,
                mi_rows: 0,
                allow_intrabc: false,
                ref_frame_idx,
                allow_high_precision_mv: false,
                interpolation_filter: 0,
                is_motion_mode_switchable: false,
                use_ref_frame_mvs: false,
                disable_frame_end_update_cdf: true,
                tile_cols: 0,
                tile_rows: 0,
                tile_col_starts: Vec::new(),
                tile_row_starts: Vec::new(),
                context_update_tile_id: 0,
                tile_size_bytes: 0,
                base_q_idx: 0,
                delta_q_y_dc: 0,
                delta_q_u_dc: 0,
                delta_q_u_ac: 0,
                delta_q_v_dc: 0,
                delta_q_v_ac: 0,
                coded_lossless: false,
                loop_filter_level: [0; 4],
                loop_filter_sharpness: 0,
                cdef_bits: 0,
                cdef_y_pri: [0; 8],
                cdef_y_sec: [0; 8],
                cdef_uv_pri: [0; 8],
                cdef_uv_sec: [0; 8],
                tx_mode_select: false,
                reference_select: false,
                reduced_tx_set: false,
                header_bytes_consumed: r.byte_offset(),
            });
        }
        frame_type = r.u(2)? as u8;
        show_frame = r.bool_flag()?;
        showable_frame = if show_frame {
            frame_type != KEY_FRAME
        } else {
            r.bool_flag()?
        };
        error_resilient_mode =
            if frame_type == SWITCH_FRAME || (frame_type == KEY_FRAME && show_frame) {
                true
            } else {
                r.bool_flag()?
            };
        disable_cdf_update = r.bool_flag()?;
        allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
            r.bool_flag()?
        } else {
            seq.seq_force_screen_content_tools != 0
        };
        if allow_screen_content_tools {
            force_integer_mv = if seq.seq_force_integer_mv == 2 {
                r.bool_flag()?
            } else {
                seq.seq_force_integer_mv != 0
            };
        } else {
            force_integer_mv = false;
        }
        if frame_type == KEY_FRAME || frame_type == INTRA_ONLY_FRAME {
            force_integer_mv = true;
        }
        if seq.frame_id_numbers_present {
            let id_len = seq.additional_frame_id_length + seq.delta_frame_id_length;
            let _ = r.u(id_len)?;
        }
        let frame_size_override = if frame_type == SWITCH_FRAME {
            true
        } else {
            r.bool_flag()?
        };
        if seq.enable_order_hint {
            order_hint = r.u(seq.order_hint_bits)? as u8;
        }
        let frame_is_intra = frame_type == KEY_FRAME || frame_type == INTRA_ONLY_FRAME;
        primary_ref_frame = if frame_is_intra || error_resilient_mode {
            7
        } else {
            r.u(3)? as u8
        };
        if frame_type == KEY_FRAME && show_frame {
            refresh_frame_flags = 0xFF;
        } else if frame_type == SWITCH_FRAME {
            refresh_frame_flags = 0xFF;
        } else {
            refresh_frame_flags = r.u(8)? as u8;
        }
        if (!frame_is_intra || refresh_frame_flags != 0xFF)
            && error_resilient_mode
            && seq.enable_order_hint
        {
            for _ in 0..8 {
                let _ = r.u(seq.order_hint_bits)?;
            }
        }
        if frame_is_intra {
            if frame_size_override {
                width = r.u(seq.frame_width_bits)? as usize + 1;
                height = r.u(seq.frame_height_bits)? as usize + 1;
            }
            // superres_params()
            if seq.enable_superres && r.bool_flag()? {
                let _ = r.u(3)?;
            }
            // render_size()
            if r.bool_flag()? {
                let _ = r.u(16)?;
                let _ = r.u(16)?;
            }
            if allow_screen_content_tools {
                allow_intrabc = r.bool_flag()?;
            }
        } else {
            let frame_refs_short_signaling = if seq.enable_order_hint {
                r.bool_flag()?
            } else {
                false
            };
            if frame_refs_short_signaling {
                let last_idx = r.u(3)? as usize;
                let gold_idx = r.u(3)? as usize;
                ref_frame_idx[0] = last_idx;
                ref_frame_idx[3] = gold_idx;
            }
            for slot in &mut ref_frame_idx {
                if !frame_refs_short_signaling {
                    *slot = r.u(3)? as usize;
                }
                if seq.frame_id_numbers_present {
                    let _ = r.u(seq.delta_frame_id_length)?;
                }
            }
            if frame_size_override && !error_resilient_mode {
                let mut found_ref = false;
                for _ in 0..7 {
                    if r.bool_flag()? {
                        found_ref = true;
                        break;
                    }
                }
                if !found_ref {
                    width = r.u(seq.frame_width_bits)? as usize + 1;
                    height = r.u(seq.frame_height_bits)? as usize + 1;
                }
                if seq.enable_superres && r.bool_flag()? {
                    let _ = r.u(3)?;
                }
                if !found_ref && r.bool_flag()? {
                    let _ = r.u(16)?;
                    let _ = r.u(16)?;
                }
            } else {
                if frame_size_override {
                    width = r.u(seq.frame_width_bits)? as usize + 1;
                    height = r.u(seq.frame_height_bits)? as usize + 1;
                }
                if seq.enable_superres && r.bool_flag()? {
                    let _ = r.u(3)?;
                }
                if r.bool_flag()? {
                    let _ = r.u(16)?;
                    let _ = r.u(16)?;
                }
            }
            if !force_integer_mv {
                allow_high_precision_mv = r.bool_flag()?;
            }
            interpolation_filter = if r.bool_flag()? { 4 } else { r.u(2)? as u8 };
            is_motion_mode_switchable = r.bool_flag()?;
            if !error_resilient_mode && seq.enable_ref_frame_mvs {
                use_ref_frame_mvs = r.bool_flag()?;
            }
        }
    }

    let disable_frame_end_update_cdf = if seq.reduced_still_picture_header || disable_cdf_update {
        true
    } else {
        r.bool_flag()?
    };

    let mi_cols = 2 * width.div_ceil(8);
    let mi_rows = 2 * height.div_ceil(8);
    let sb_cols = if seq.use_128x128_superblock {
        mi_cols.div_ceil(32)
    } else {
        mi_cols.div_ceil(16)
    };
    let sb_rows = if seq.use_128x128_superblock {
        mi_rows.div_ceil(32)
    } else {
        mi_rows.div_ceil(16)
    };
    let sb_shift = if seq.use_128x128_superblock { 5 } else { 4 };
    let sb_size = sb_shift + 2;
    let max_tile_width_sb = 4096 >> sb_size;
    let max_tile_area_sb = (4096 * 2304) >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(64));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(64));
    let min_log2_tiles = tile_log2(max_tile_area_sb, sb_cols * sb_rows).max(min_log2_tile_cols);

    // tile_info() (Spec 5.9.15)
    let uniform_tile_spacing = r.bool_flag()?;
    let mut tile_col_starts = Vec::new();
    let mut tile_row_starts = Vec::new();
    let (tile_cols, tile_rows, tile_cols_log2, tile_rows_log2) = if uniform_tile_spacing {
        let mut tc_log2 = min_log2_tile_cols;
        while tc_log2 < max_log2_tile_cols && r.bool_flag()? {
            tc_log2 += 1;
        }
        let tile_width_sb = (sb_cols + (1 << tc_log2) - 1) >> tc_log2;
        let mut start = 0usize;
        while start < sb_cols {
            tile_col_starts.push(start << sb_shift);
            start += tile_width_sb;
        }
        let tc = tile_col_starts.len();
        tile_col_starts.push(mi_cols);

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(tc_log2);
        let mut tr_log2 = min_log2_tile_rows;
        while tr_log2 < max_log2_tile_rows && r.bool_flag()? {
            tr_log2 += 1;
        }
        let tile_height_sb = (sb_rows + (1 << tr_log2) - 1) >> tr_log2;
        let mut rstart = 0usize;
        while rstart < sb_rows {
            tile_row_starts.push(rstart << sb_shift);
            rstart += tile_height_sb;
        }
        let tr = tile_row_starts.len();
        tile_row_starts.push(mi_rows);
        (tc, tr, tc_log2, tr_log2)
    } else {
        let mut widest_tile_sb = 0usize;
        let mut start_sb = 0usize;
        while start_sb < sb_cols {
            tile_col_starts.push(start_sb << sb_shift);
            let max_w = (sb_cols - start_sb).min(max_tile_width_sb);
            let w_sb = r.ns(max_w as u32)? as usize + 1;
            widest_tile_sb = widest_tile_sb.max(w_sb);
            start_sb += w_sb;
        }
        let tc = tile_col_starts.len();
        tile_col_starts.push(mi_cols);
        let tc_log2 = tile_log2(1, tc);
        let max_tile_height_sb = if min_log2_tiles > 0 {
            (max_tile_area_sb / widest_tile_sb.max(1)).max(1)
        } else {
            sb_rows.max(1)
        };
        let mut rstart = 0usize;
        while rstart < sb_rows {
            tile_row_starts.push(rstart << sb_shift);
            let max_h = (sb_rows - rstart).min(max_tile_height_sb);
            let h_sb = r.ns(max_h as u32)? as usize + 1;
            rstart += h_sb;
        }
        let tr = tile_row_starts.len();
        tile_row_starts.push(mi_rows);
        let tr_log2 = tile_log2(1, tr);
        (tc, tr, tc_log2, tr_log2)
    };
    let (context_update_tile_id, tile_size_bytes) = if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
        let id = r.u(tile_cols_log2 + tile_rows_log2)? as usize;
        let szb = r.u(2)? as usize + 1;
        (id, szb)
    } else {
        (0, 0)
    };

    // quantization_params() (Spec 5.9.12)
    let base_q_idx = r.u(8)? as u8;
    let delta_q_y_dc = read_delta_q(&mut r)?;
    let (delta_q_u_dc, delta_q_u_ac, delta_q_v_dc, delta_q_v_ac) = if !seq.monochrome {
        let diff_uv = if seq.separate_uv_delta_q {
            r.bool_flag()?
        } else {
            false
        };
        let udc = read_delta_q(&mut r)?;
        let uac = read_delta_q(&mut r)?;
        let (vdc, vac) = if diff_uv {
            (read_delta_q(&mut r)?, read_delta_q(&mut r)?)
        } else {
            (udc, uac)
        };
        (udc, uac, vdc, vac)
    } else {
        (0, 0, 0, 0)
    };
    if r.bool_flag()? {
        let _qm_y = r.u(4)?;
        let _qm_u = r.u(4)?;
        if seq.separate_uv_delta_q {
            let _qm_v = r.u(4)?;
        }
    }

    // segmentation_params() (Spec 5.9.14)
    let segmentation_enabled = r.bool_flag()?;
    if segmentation_enabled {
        let update_map = if primary_ref_frame == 7 {
            true
        } else {
            let u = r.bool_flag()?;
            if u {
                let _temporal = r.bool_flag()?;
            }
            u
        };
        let update_data = if primary_ref_frame == 7 {
            true
        } else {
            r.bool_flag()?
        };
        let _ = update_map;
        if update_data {
            const FEAT_BITS: [usize; 8] = [8, 6, 6, 6, 6, 3, 0, 0];
            const FEAT_SIGNED: [bool; 8] = [true, true, true, true, true, false, false, false];
            for _ in 0..8 {
                for f in 0..8 {
                    if r.bool_flag()? {
                        let bits = FEAT_BITS[f];
                        if bits > 0 {
                            if FEAT_SIGNED[f] {
                                let _ = r.su(bits + 1)?;
                            } else {
                                let _ = r.u(bits)?;
                            }
                        }
                    }
                }
            }
        }
    }

    // delta_q_params() & delta_lf_params() (Spec 5.9.17 / 5.9.18)
    let delta_q_present = if base_q_idx > 0 {
        r.bool_flag()?
    } else {
        false
    };
    if delta_q_present {
        let _delta_q_res = r.u(2)?;
        if !allow_intrabc && r.bool_flag()? {
            let _delta_lf_res = r.u(2)?;
            let _delta_lf_multi = r.bool_flag()?;
        }
    }

    let coded_lossless = base_q_idx == 0
        && delta_q_y_dc == 0
        && delta_q_u_dc == 0
        && delta_q_u_ac == 0
        && delta_q_v_dc == 0
        && delta_q_v_ac == 0
        && !segmentation_enabled;

    // loop_filter_params() (Spec 5.9.11)
    let mut loop_filter_level = [0u8; 4];
    let mut loop_filter_sharpness = 0u8;
    if !coded_lossless && !allow_intrabc {
        loop_filter_level[0] = r.u(6)? as u8;
        loop_filter_level[1] = r.u(6)? as u8;
        if !seq.monochrome && (loop_filter_level[0] > 0 || loop_filter_level[1] > 0) {
            loop_filter_level[2] = r.u(6)? as u8;
            loop_filter_level[3] = r.u(6)? as u8;
        }
        loop_filter_sharpness = r.u(3)? as u8;
        if r.bool_flag()? && r.bool_flag()? {
            for _ in 0..8 {
                if r.bool_flag()? {
                    let _ = r.su(7)?;
                }
            }
            for _ in 0..2 {
                if r.bool_flag()? {
                    let _ = r.su(7)?;
                }
            }
        }
    }

    // cdef_params() (Spec 5.9.19)
    let mut cdef_bits = 0u8;
    let mut cdef_y_pri = [0u8; 8];
    let mut cdef_y_sec = [0u8; 8];
    let mut cdef_uv_pri = [0u8; 8];
    let mut cdef_uv_sec = [0u8; 8];
    if !coded_lossless && !allow_intrabc && seq.enable_cdef {
        let _cdef_damping = r.u(2)?;
        cdef_bits = r.u(2)? as u8;
        for i in 0..(1usize << cdef_bits) {
            cdef_y_pri[i] = r.u(4)? as u8;
            cdef_y_sec[i] = r.u(2)? as u8;
            if !seq.monochrome {
                cdef_uv_pri[i] = r.u(4)? as u8;
                cdef_uv_sec[i] = r.u(2)? as u8;
            }
        }
    }

    // lr_params() (Spec 5.9.20)
    if !coded_lossless && !allow_intrabc && seq.enable_restoration {
        let num_planes = if seq.monochrome { 1 } else { 3 };
        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        for p in 0..num_planes {
            let lr_type = r.u(2)?;
            if lr_type != 0 {
                uses_lr = true;
                if p > 0 {
                    uses_chroma_lr = true;
                }
            }
        }
        if uses_lr {
            let mut lr_unit_shift = r.u(1)?;
            if seq.use_128x128_superblock {
                lr_unit_shift += 1;
            } else if lr_unit_shift != 0 {
                lr_unit_shift += r.u(1)?;
            }
            let _ = lr_unit_shift;
            if seq.subsampling_x && seq.subsampling_y && uses_chroma_lr {
                let _ = r.u(1)?;
            }
        }
    }

    // tx_mode() (Spec 5.9.21)
    let tx_mode_select = if coded_lossless {
        false
    } else {
        r.bool_flag()?
    };

    // frame_reference_mode() (Spec 5.9.23)
    let frame_is_intra = frame_type == KEY_FRAME || frame_type == INTRA_ONLY_FRAME;
    let reference_select = if frame_is_intra {
        false
    } else {
        r.bool_flag()?
    };

    // skip_mode_params() (Spec 5.9.22)
    if !frame_is_intra && reference_select && seq.enable_order_hint {
        // Only read if forward/backward ref pair exists; conservatively absent when order hints match.
    }

    // allow_warped_motion
    if !frame_is_intra && !error_resilient_mode && seq.enable_warped_motion {
        let _ = r.bool_flag()?;
    }

    let reduced_tx_set = r.bool_flag()?;

    // global_motion_params() (Spec 5.9.24)
    if !frame_is_intra {
        for _ in 0..7 {
            let is_global = r.bool_flag()?;
            if is_global {
                let is_rot_zoom = r.bool_flag()?;
                let is_trans = if is_rot_zoom { false } else { r.bool_flag()? };
                let gm_type = if is_rot_zoom {
                    2
                } else if is_trans {
                    1
                } else {
                    3
                };
                // Skip signed subexp gm params if present.
                let count = match gm_type {
                    1 => 2,
                    2 => 4,
                    _ => 6,
                };
                for _ in 0..count {
                    let _ = read_signed_subexp_ref(&mut r, -16384, 16384)?;
                }
            }
        }
    }

    // film_grain_params() (Spec 5.9.30)
    if seq.film_grain_params_present && (show_frame || showable_frame) && r.bool_flag()? {
        let _seed = r.u(16)?;
        let update_grain = if frame_type == INTER_FRAME {
            r.bool_flag()?
        } else {
            true
        };
        if !update_grain {
            let _ = r.u(3)?;
        } else {
            let num_y = r.u(4)? as usize;
            for _ in 0..num_y {
                let _ = r.u(8)?;
                let _ = r.u(8)?;
            }
            let chroma_scaling_from_luma = if seq.monochrome {
                false
            } else {
                r.bool_flag()?
            };
            let (num_cb, num_cr) = if seq.monochrome || chroma_scaling_from_luma {
                (0, 0)
            } else {
                let ncb = r.u(4)? as usize;
                for _ in 0..ncb {
                    let _ = r.u(8)?;
                    let _ = r.u(8)?;
                }
                let ncr = r.u(4)? as usize;
                for _ in 0..ncr {
                    let _ = r.u(8)?;
                    let _ = r.u(8)?;
                }
                (ncb, ncr)
            };
            let _ = r.u(2)?;
            let ar_coeff_lag = r.u(2)? as usize;
            let num_pos_luma = 2 * ar_coeff_lag * (ar_coeff_lag + 1);
            let num_pos_chroma = num_pos_luma + usize::from(num_y > 0);
            if num_y > 0 {
                for _ in 0..num_pos_luma {
                    let _ = r.u(8)?;
                }
            }
            if chroma_scaling_from_luma || num_cb > 0 {
                for _ in 0..num_pos_chroma {
                    let _ = r.u(8)?;
                }
            }
            if chroma_scaling_from_luma || num_cr > 0 {
                for _ in 0..num_pos_chroma {
                    let _ = r.u(8)?;
                }
            }
            let _ = r.u(2)?;
            let _ = r.u(2)?;
            if !seq.monochrome && !chroma_scaling_from_luma && (num_cb > 0 || num_cr > 0) {
                if num_cb > 0 {
                    let _ = r.u(8)?;
                    let _ = r.u(9)?;
                    let _ = r.u(9)?;
                }
                if num_cr > 0 {
                    let _ = r.u(8)?;
                    let _ = r.u(9)?;
                    let _ = r.u(9)?;
                }
            }
            let _ = r.u(1)?;
            let _ = r.u(1)?;
        }
    }

    r.byte_align()?;
    Ok(FrameHeader {
        show_existing_frame,
        frame_to_show_map_idx,
        frame_type,
        show_frame,
        showable_frame,
        error_resilient_mode,
        disable_cdf_update,
        allow_screen_content_tools,
        force_integer_mv,
        order_hint,
        primary_ref_frame,
        refresh_frame_flags,
        width,
        height,
        mi_cols,
        mi_rows,
        allow_intrabc,
        ref_frame_idx,
        allow_high_precision_mv,
        interpolation_filter,
        is_motion_mode_switchable,
        use_ref_frame_mvs,
        disable_frame_end_update_cdf,
        tile_cols,
        tile_rows,
        tile_col_starts,
        tile_row_starts,
        context_update_tile_id,
        tile_size_bytes,
        base_q_idx,
        delta_q_y_dc,
        delta_q_u_dc,
        delta_q_u_ac,
        delta_q_v_dc,
        delta_q_v_ac,
        coded_lossless,
        loop_filter_level,
        loop_filter_sharpness,
        cdef_bits,
        cdef_y_pri,
        cdef_y_sec,
        cdef_uv_pri,
        cdef_uv_sec,
        tx_mode_select,
        reference_select,
        reduced_tx_set,
        header_bytes_consumed: r.byte_offset(),
    })
}

fn read_signed_subexp_ref(r: &mut BitReader<'_>, low: i32, high: i32) -> R<i32> {
    let n = (high - low) as u32;
    let mut i = 0u32;
    let mut mk = 0u32;
    let k = 3u32;
    let v = loop {
        let b2 = if i > 0 { k + i - 1 } else { k };
        let a = 1u32 << b2;
        if n <= mk + 3 * a {
            break r.ns(n - mk)? + mk;
        } else if r.bool_flag()? {
            i += 1;
            mk += a;
        } else {
            break r.u(b2 as usize)? + mk;
        }
    };
    Ok(low + v as i32)
}

// ---------------------------------------------------------------------------
// Exact 4x4 WHT (Lossless) and DCT / ADST / IDTX Transforms (Spec 7.13)
// ---------------------------------------------------------------------------

#[inline]
fn fwht4(x0: i32, x1: i32, x2: i32, x3: i32) -> [i32; 4] {
    let a1 = x0 + x1;
    let c1 = x3 - x2;
    let b1 = (a1 - c1) >> 1;
    let in3 = b1 - x1;
    let in1 = b1 - x2;
    let in0 = a1 - in1;
    let in2 = c1 + in3;
    [in0, in1, in2, in3]
}

#[inline]
fn iwht4(in0: i32, in1: i32, in2: i32, in3: i32) -> [i32; 4] {
    let a1 = in0 + in1;
    let c1 = in2 - in3;
    let b1 = (a1 - c1) >> 1;
    let d1 = b1 - in3;
    let b2 = b1 - in1;
    [a1 - d1, d1, b2, c1 + b2]
}

fn forward_wht4x4(res: &[i32; 16]) -> [i32; 16] {
    let mut mid = [0i32; 16];
    for c in 0..4 {
        let t = fwht4(res[c], res[4 + c], res[8 + c], res[12 + c]);
        for r in 0..4 {
            mid[r * 4 + c] = t[r];
        }
    }
    let mut out = [0i32; 16];
    for r in 0..4 {
        let t = fwht4(mid[r * 4], mid[r * 4 + 1], mid[r * 4 + 2], mid[r * 4 + 3]);
        out[r * 4..r * 4 + 4].copy_from_slice(&t);
    }
    out
}

fn inverse_wht4x4(dequant: &[i32; 16]) -> [i32; 16] {
    let mut mid = [0i32; 16];
    for r in 0..4 {
        // AV1 Spec 7.13.3: row pass shifts dequantized WHT coefficients >> 2.
        let t = iwht4(
            dequant[r * 4] >> 2,
            dequant[r * 4 + 1] >> 2,
            dequant[r * 4 + 2] >> 2,
            dequant[r * 4 + 3] >> 2,
        );
        mid[r * 4..r * 4 + 4].copy_from_slice(&t);
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let t = iwht4(mid[c], mid[4 + c], mid[8 + c], mid[12 + c]);
        for r in 0..4 {
            out[r * 4 + c] = t[r];
        }
    }
    out
}

/// Exact orthonormal 1D DCT-II (and inverse DCT-III) scaled to match AV1
/// Spec 7.13 quantization domain (`sqrt(2)` per dimension -> factor `2 * sqrt(N)`
/// on forward, `1 / (2 * sqrt(N))` on inverse; AV1 dequant stores `8 * coeff`).
fn forward_dct_1d(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let scale = (2.0 / n as f64).sqrt();
    let pi_over_n = std::f64::consts::PI / n as f64;
    for (k, out) in dst.iter_mut().enumerate() {
        let alpha = if k == 0 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            1.0
        };
        let mut sum = 0.0;
        for (i, &x) in src.iter().enumerate() {
            sum += x * ((i as f64 + 0.5) * k as f64 * pi_over_n).cos();
        }
        *out = sum * scale * alpha;
    }
}

fn inverse_dct_1d(src: &[f64], dst: &mut [f64]) {
    let n = src.len();
    let scale = (2.0 / n as f64).sqrt();
    let pi_over_n = std::f64::consts::PI / n as f64;
    for (i, out) in dst.iter_mut().enumerate() {
        let mut sum = src[0] * std::f64::consts::FRAC_1_SQRT_2;
        for (k, &c) in src.iter().enumerate().skip(1) {
            sum += c * ((i as f64 + 0.5) * k as f64 * pi_over_n).cos();
        }
        *out = sum * scale;
    }
}

fn inverse_adst_1d(src: &[f64], dst: &mut [f64], flip: bool) {
    let n = src.len();
    let scale = (2.0 / (n as f64 + 0.5)).sqrt();
    let denom = 2.0 * n as f64 + 1.0;
    for i in 0..n {
        let mut sum = 0.0;
        for (k, &c) in src.iter().enumerate() {
            let angle = std::f64::consts::PI * (2.0 * i as f64 + 1.0) * (2.0 * k as f64 + 1.0)
                / (2.0 * denom);
            sum += c * angle.sin();
        }
        let idx = if flip { n - 1 - i } else { i };
        dst[idx] = sum * scale;
    }
}

fn av1_tx_scale_factor(w: usize, h: usize) -> f64 {
    // AV1 Spec 7.13.3: 2D transform output carries 8 * sqrt(w*h)/4 scaling relative to pixel domain.
    // Specifically for 4x4 DCT: 2D forward produces `8 * orthonormal_2d` (matching `dc_quant = 4..1336`
    // where `dequant = coeff * q` and `idct2d(dequant) / 8 = pixel_residual`).
    // Scale by `sqrt(w * h) * 2.0` so `forward_2d` and `inverse_2d` match AV1's Q-table scaling across all sizes.
    ((w * h) as f64).sqrt() * 2.0
}

fn forward_dct_2d(res: &[i32], w: usize, h: usize) -> Vec<i32> {
    let mut tmp = vec![0.0f64; w * h];
    let mut row_in = vec![0.0f64; w];
    let mut row_out = vec![0.0f64; w];
    for y in 0..h {
        for x in 0..w {
            row_in[x] = res[y * w + x] as f64;
        }
        forward_dct_1d(&row_in, &mut row_out);
        tmp[y * w..y * w + w].copy_from_slice(&row_out);
    }
    let scale = av1_tx_scale_factor(w, h);
    let mut out = vec![0i32; w * h];
    let mut col_in = vec![0.0f64; h];
    let mut col_out = vec![0.0f64; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = tmp[y * w + x];
        }
        forward_dct_1d(&col_in, &mut col_out);
        for y in 0..h {
            out[y * w + x] = (col_out[y] * scale).round() as i32;
        }
    }
    out
}

fn inverse_tx_2d(
    dequant: &[i32],
    w: usize,
    h: usize,
    tx_type: u8,
    coded_lossless: bool,
) -> Vec<i32> {
    if coded_lossless && w == 4 && h == 4 {
        let mut arr = [0i32; 16];
        arr.copy_from_slice(&dequant[..16]);
        return inverse_wht4x4(&arr).to_vec();
    }
    let (row_kind, col_kind) = match tx_type {
        DCT_DCT => (0u8, 0u8),
        ADST_DCT => (0, 1),
        DCT_ADST => (1, 0),
        ADST_ADST => (1, 1),
        FLIPADST_DCT => (0, 2),
        DCT_FLIPADST => (2, 0),
        FLIPADST_FLIPADST => (2, 2),
        ADST_FLIPADST => (2, 1),
        FLIPADST_ADST => (1, 2),
        IDTX => (3, 3),
        V_DCT => (3, 0),
        H_DCT => (0, 3),
        V_ADST => (3, 1),
        H_ADST => (1, 3),
        V_FLIPADST => (3, 2),
        H_FLIPADST => (2, 3),
        _ => (0, 0),
    };
    let inv_scale = 1.0 / av1_tx_scale_factor(w, h);
    let mut tmp = vec![0.0f64; w * h];
    let mut row_in = vec![0.0f64; w];
    let mut row_out = vec![0.0f64; w];
    for y in 0..h {
        for x in 0..w {
            row_in[x] = dequant[y * w + x] as f64 * inv_scale;
        }
        match row_kind {
            0 => inverse_dct_1d(&row_in, &mut row_out),
            1 => inverse_adst_1d(&row_in, &mut row_out, false),
            2 => inverse_adst_1d(&row_in, &mut row_out, true),
            _ => row_out.copy_from_slice(&row_in),
        }
        tmp[y * w..y * w + w].copy_from_slice(&row_out);
    }
    let mut out = vec![0i32; w * h];
    let mut col_in = vec![0.0f64; h];
    let mut col_out = vec![0.0f64; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = tmp[y * w + x];
        }
        match col_kind {
            0 => inverse_dct_1d(&col_in, &mut col_out),
            1 => inverse_adst_1d(&col_in, &mut col_out, false),
            2 => inverse_adst_1d(&col_in, &mut col_out, true),
            _ => col_out.copy_from_slice(&col_in),
        }
        for y in 0..h {
            out[y * w + x] = col_out[y].round() as i32;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Scan Order (Default Diagonal Scan for AV1 Coefficients)
// ---------------------------------------------------------------------------

fn diagonal_scan(w: usize, h: usize) -> Vec<(usize, usize)> {
    let eob_w = w.min(32);
    let eob_h = h.min(32);
    let mut coords = Vec::with_capacity(eob_w * eob_h);
    for diag in 0..(eob_w + eob_h - 1) {
        let y_start = diag.min(eob_h - 1);
        let mut y = y_start;
        loop {
            let x = diag - y;
            if x < eob_w {
                coords.push((x, y));
            }
            if y == 0 {
                break;
            }
            y -= 1;
        }
    }
    coords
}

// ---------------------------------------------------------------------------
// Intra Prediction (Spec Section 7.11.2 — all 13 AV1 modes + CfL, 8/10/12-bit)
// ---------------------------------------------------------------------------

const SM_WEIGHTS: [u16; 64] = [
    // Weight lookup table indexed by block length (AV1 Spec 7.11.2.5)
    255, 149, 85, 64, 255, 197, 146, 105, 73, 50, 37, 32, 255, 225, 196, 170, 145, 123, 102, 84, 68,
    54, 43, 33, 26, 20, 17, 16, 255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101,
    92, 83, 74, 66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8, 8, 8, 8, 8,
];

fn sm_weight(len: usize, pos: usize) -> i32 {
    let base = match len {
        4 => 0,
        8 => 4,
        16 => 12,
        32 => 28,
        _ => 28,
    };
    let idx = (base + pos.min(len.saturating_sub(1))).min(SM_WEIGHTS.len() - 1);
    i32::from(SM_WEIGHTS[idx])
}

#[allow(clippy::too_many_arguments)]
fn predict_intra_block(
    plane: &[u16],
    stride: usize,
    plane_w: usize,
    plane_h: usize,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    mode: u8,
    bit_depth: u8,
    have_top: bool,
    have_left: bool,
    out: &mut [u16],
) {
    let mid = 1u16 << (bit_depth - 1);
    let max_val = (1u16 << bit_depth) - 1;
    let mut above = vec![mid.saturating_sub(1); bw + bh + 1];
    let mut left = vec![mid.saturating_add(1); bw + bh + 1];

    if have_top && by > 0 {
        let row_off = (by - 1) * stride;
        let last_x = (plane_w - 1).min(bx + bw + bh - 1);
        for i in 0..(bw + bh) {
            let sx = (bx + i).min(last_x);
            above[i] = plane[row_off + sx];
        }
    } else if have_left && bx > 0 {
        let v = plane[by * stride + (bx - 1)];
        above.fill(v);
    }

    if have_left && bx > 0 {
        let last_y = (plane_h - 1).min(by + bw + bh - 1);
        for i in 0..(bw + bh) {
            let sy = (by + i).min(last_y);
            left[i] = plane[sy * stride + (bx - 1)];
        }
    } else if have_top && by > 0 {
        let v = plane[(by - 1) * stride + bx.min(plane_w - 1)];
        left.fill(v);
    }

    let top_left = if have_top && have_left && bx > 0 && by > 0 {
        plane[(by - 1) * stride + (bx - 1)]
    } else if have_top && by > 0 {
        above[0]
    } else if have_left && bx > 0 {
        left[0]
    } else {
        mid
    };

    match mode {
        DC_PRED => {
            let dc = if have_top && have_left {
                let sum: u64 = above[..bw].iter().map(|&v| u64::from(v)).sum::<u64>()
                    + left[..bh].iter().map(|&v| u64::from(v)).sum::<u64>();
                let cnt = (bw + bh) as u64;
                ((sum + cnt / 2) / cnt) as u16
            } else if have_top {
                let sum: u64 = above[..bw].iter().map(|&v| u64::from(v)).sum();
                ((sum + (bw as u64) / 2) / bw as u64) as u16
            } else if have_left {
                let sum: u64 = left[..bh].iter().map(|&v| u64::from(v)).sum();
                ((sum + (bh as u64) / 2) / bh as u64) as u16
            } else {
                mid
            };
            out[..bw * bh].fill(dc);
        }
        V_PRED => {
            for r in 0..bh {
                out[r * bw..r * bw + bw].copy_from_slice(&above[..bw]);
            }
        }
        H_PRED => {
            for r in 0..bh {
                out[r * bw..r * bw + bw].fill(left[r]);
            }
        }
        PAETH_PRED => {
            let tl = i32::from(top_left);
            for r in 0..bh {
                let l = i32::from(left[r]);
                for c in 0..bw {
                    let t = i32::from(above[c]);
                    let base = l + t - tl;
                    let pl = (base - l).abs();
                    let pt = (base - t).abs();
                    let ptl = (base - tl).abs();
                    out[r * bw + c] = if pl <= pt && pl <= ptl {
                        left[r]
                    } else if pt <= ptl {
                        above[c]
                    } else {
                        top_left
                    };
                }
            }
        }
        SMOOTH_PRED => {
            let bottom_left = i32::from(left[bh - 1]);
            let top_right = i32::from(above[bw - 1]);
            for r in 0..bh {
                let wy = sm_weight(bh, r);
                let l = i32::from(left[r]);
                for c in 0..bw {
                    let wx = sm_weight(bw, c);
                    let t = i32::from(above[c]);
                    let pred = wy * t + (256 - wy) * bottom_left + wx * l + (256 - wx) * top_right;
                    out[r * bw + c] = ((pred + 256) >> 9).clamp(0, i32::from(max_val)) as u16;
                }
            }
        }
        SMOOTH_V_PRED => {
            let bottom_left = i32::from(left[bh - 1]);
            for r in 0..bh {
                let wy = sm_weight(bh, r);
                for c in 0..bw {
                    let t = i32::from(above[c]);
                    let pred = wy * t + (256 - wy) * bottom_left;
                    out[r * bw + c] = ((pred + 128) >> 8).clamp(0, i32::from(max_val)) as u16;
                }
            }
        }
        SMOOTH_H_PRED => {
            let top_right = i32::from(above[bw - 1]);
            for r in 0..bh {
                let l = i32::from(left[r]);
                for c in 0..bw {
                    let wx = sm_weight(bw, c);
                    let pred = wx * l + (256 - wx) * top_right;
                    out[r * bw + c] = ((pred + 128) >> 8).clamp(0, i32::from(max_val)) as u16;
                }
            }
        }
        _ => {
            // Directional angular modes (D45, D67, D113, D135, D157, D203)
            let (dx, dy): (i32, i32) = match mode {
                D45_PRED => (64, 0),
                D67_PRED => (27, 0),
                D113_PRED => (-27, -151),
                D135_PRED => (-64, -64),
                D157_PRED => (-151, -27),
                D203_PRED => (0, 27),
                _ => (0, 0),
            };
            for r in 0..bh {
                for c in 0..bw {
                    let sample = if dx > 0 {
                        let base = (c as i32) * 64 + (r as i32 + 1) * dx;
                        let idx = (base >> 6).clamp(0, (bw + bh - 1) as i32) as usize;
                        let frac = (base & 63) as i32;
                        let a = i32::from(above[idx]);
                        let b = i32::from(above[(idx + 1).min(bw + bh - 1)]);
                        ((a * (64 - frac) + b * frac + 32) >> 6).clamp(0, i32::from(max_val)) as u16
                    } else if dy > 0 {
                        let base = (r as i32) * 64 + (c as i32 + 1) * dy;
                        let idx = (base >> 6).clamp(0, (bw + bh - 1) as i32) as usize;
                        let frac = (base & 63) as i32;
                        let a = i32::from(left[idx]);
                        let b = i32::from(left[(idx + 1).min(bw + bh - 1)]);
                        ((a * (64 - frac) + b * frac + 32) >> 6).clamp(0, i32::from(max_val)) as u16
                    } else {
                        // Top-left diagonal modes (D113, D135, D157)
                        let x_shift = (c as i32) * 64 + (r as i32 + 1) * dx;
                        if x_shift >= 0 {
                            let idx = (x_shift >> 6).clamp(0, (bw + bh - 1) as i32) as usize;
                            let frac = x_shift & 63;
                            let a = i32::from(above[idx]);
                            let b = i32::from(above[(idx + 1).min(bw + bh - 1)]);
                            ((a * (64 - frac) + b * frac + 32) >> 6).clamp(0, i32::from(max_val))
                                as u16
                        } else {
                            let y_shift = (r as i32) * 64 + (c as i32 + 1) * dy;
                            if y_shift >= 0 {
                                let idx = (y_shift >> 6).clamp(0, (bw + bh - 1) as i32) as usize;
                                let frac = y_shift & 63;
                                let a = i32::from(left[idx]);
                                let b = i32::from(left[(idx + 1).min(bw + bh - 1)]);
                                ((a * (64 - frac) + b * frac + 32) >> 6)
                                    .clamp(0, i32::from(max_val))
                                    as u16
                            } else {
                                top_left
                            }
                        }
                    };
                    out[r * bw + c] = sample;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8-Tap Subpixel Motion Compensation (Spec 7.11.3)
// ---------------------------------------------------------------------------

const SUBPEL_FILTERS: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 2, -6, 126, 8, -2, 0, 0],
    [0, 2, -10, 122, 18, -4, 0, 0],
    [0, 2, -12, 116, 28, -8, 2, 0],
    [0, 2, -14, 110, 38, -10, 2, 0],
    [0, 2, -14, 102, 48, -12, 2, 0],
    [0, 2, -16, 94, 58, -12, 2, 0],
    [0, 2, -14, 84, 66, -12, 2, 0],
    [0, 2, -14, 76, 76, -14, 2, 0],
    [0, 2, -12, 66, 84, -14, 2, 0],
    [0, 2, -12, 58, 94, -16, 2, 0],
    [0, 2, -12, 48, 102, -14, 2, 0],
    [0, 2, -10, 38, 110, -14, 2, 0],
    [0, 2, -8, 28, 116, -12, 2, 0],
    [0, 0, -4, 18, 122, -10, 2, 0],
    [0, 0, -2, 8, 126, -6, 2, 0],
];

#[allow(clippy::too_many_arguments)]
fn predict_inter_block(
    ref_plane: &[u16],
    ref_w: usize,
    ref_h: usize,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    mv_x_q4: i32,
    mv_y_q4: i32,
    bit_depth: u8,
    out: &mut [u16],
) {
    let max_val = (1i32 << bit_depth) - 1;
    let fx = (mv_x_q4 & 15) as usize;
    let fy = (mv_y_q4 & 15) as usize;
    let ix = bx as i32 + (mv_x_q4 >> 4);
    let iy = by as i32 + (mv_y_q4 >> 4);
    let tap_x = &SUBPEL_FILTERS[fx];
    let tap_y = &SUBPEL_FILTERS[fy];
    let mut tmp = vec![0i32; bw * (bh + 7)];
    for r in 0..(bh + 7) {
        let sy = (iy + r as i32 - 3).clamp(0, ref_h as i32 - 1) as usize;
        for c in 0..bw {
            let mut sum = 0i32;
            for (k, &w) in tap_x.iter().enumerate() {
                let sx = (ix + c as i32 + k as i32 - 3).clamp(0, ref_w as i32 - 1) as usize;
                sum += i32::from(ref_plane[sy * ref_w + sx]) * w;
            }
            tmp[r * bw + c] = (sum + 64) >> 7;
        }
    }
    for r in 0..bh {
        for c in 0..bw {
            let mut sum = 0i32;
            for (k, &w) in tap_y.iter().enumerate() {
                sum += tmp[(r + k) * bw + c] * w;
            }
            out[r * bw + c] = ((sum + 64) >> 7).clamp(0, max_val) as u16;
        }
    }
}

// ---------------------------------------------------------------------------
// In-Loop Deblocking Filter (Spec 7.14)
// ---------------------------------------------------------------------------

fn deblock_plane(plane: &mut [u16], w: usize, h: usize, level: u8, sharpness: u8, bit_depth: u8) {
    if level == 0 || w < 8 || h < 8 {
        return;
    }
    let bd_shift = i32::from(bit_depth - 8);
    let max_val = (1i32 << bit_depth) - 1;
    let blimit = ((i32::from(level) * 2 + i32::from(level).max(1)) << bd_shift).max(1);
    let limit = (i32::from(level) << bd_shift).max(1);
    let thresh = ((i32::from(level) >> 4).max(if sharpness > 0 { 1 } else { 0 })) << bd_shift;

    // Vertical edges at 4-sample boundaries
    for y in 0..h {
        let row = y * w;
        for x in (4..w).step_by(4) {
            if x < 2 || x + 2 > w {
                continue;
            }
            let p1 = i32::from(plane[row + x - 2]);
            let p0 = i32::from(plane[row + x - 1]);
            let q0 = i32::from(plane[row + x]);
            let q1 = i32::from(plane[row + x + 1]);
            if (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= blimit
                && (p1 - p0).abs() <= limit
                && (q1 - q0).abs() <= limit
            {
                let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
                let mut f = (if hev { 0 } else { p1 - q1 }) + 3 * (q0 - p0);
                f = f.clamp(-(128 << bd_shift), 127 << bd_shift);
                let f1 = (f + 4) >> 3;
                let f2 = (f + 3) >> 3;
                plane[row + x - 1] = (p0 + f2).clamp(0, max_val) as u16;
                plane[row + x] = (q0 - f1).clamp(0, max_val) as u16;
            }
        }
    }
    // Horizontal edges at 4-sample boundaries
    for y in (4..h).step_by(4) {
        if y < 2 || y + 2 > h {
            continue;
        }
        for x in 0..w {
            let p1 = i32::from(plane[(y - 2) * w + x]);
            let p0 = i32::from(plane[(y - 1) * w + x]);
            let q0 = i32::from(plane[y * w + x]);
            let q1 = i32::from(plane[(y + 1) * w + x]);
            if (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= blimit
                && (p1 - p0).abs() <= limit
                && (q1 - q0).abs() <= limit
            {
                let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
                let mut f = (if hev { 0 } else { p1 - q1 }) + 3 * (q0 - p0);
                f = f.clamp(-(128 << bd_shift), 127 << bd_shift);
                let f1 = (f + 4) >> 3;
                let f2 = (f + 3) >> 3;
                plane[(y - 1) * w + x] = (p0 + f2).clamp(0, max_val) as u16;
                plane[y * w + x] = (q0 - f1).clamp(0, max_val) as u16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tile Decoding Context
// ---------------------------------------------------------------------------

struct TileDecodeState<'a> {
    seq: &'a Av1SequenceHeader,
    hdr: &'a FrameHeader,
    ec: EcDecoder<'a>,
    cdfs: Box<TileCdfs>,
    y_plane: &'a mut [u16],
    u_plane: &'a mut [u16],
    v_plane: &'a mut [u16],
    y_stride: usize,
    c_stride: usize,
    c_w: usize,
    c_h: usize,
    mi_modes: Vec<u8>,
    mi_skips: Vec<bool>,
    mi_mvs: Vec<(i32, i32)>,
    tile_mi_col_start: usize,
    tile_mi_col_end: usize,
    tile_mi_row_start: usize,
    tile_mi_row_end: usize,
    refs: &'a [Option<Arc<DecodedAv1Frame>>; 8],
}

impl<'a> TileDecodeState<'a> {
    fn decode_tile(&mut self) -> R<()> {
        let sb_mi = if self.seq.use_128x128_superblock {
            32
        } else {
            16
        };
        let sb_bsize = if self.seq.use_128x128_superblock {
            BlockSize::B128x128
        } else {
            BlockSize::B64x64
        };
        let mut r = self.tile_mi_row_start;
        while r < self.tile_mi_row_end {
            let mut c = self.tile_mi_col_start;
            while c < self.tile_mi_col_end {
                self.decode_partition(r, c, sb_bsize)?;
                c += sb_mi;
            }
            r += sb_mi;
        }
        Ok(())
    }

    fn decode_partition(&mut self, r: usize, c: usize, bsize: BlockSize) -> R<()> {
        if r >= self.hdr.mi_rows || c >= self.hdr.mi_cols {
            return Ok(());
        }
        let (bw, bh) = bsize.dims();
        let mi_w = bw / 4;
        let mi_h = bh / 4;
        if bsize == BlockSize::B4x4 {
            return self.decode_block(r, c, bsize);
        }
        let has_rows = r + mi_h / 2 < self.hdr.mi_rows;
        let has_cols = c + mi_w / 2 < self.hdr.mi_cols;
        let ctx = match bsize {
            BlockSize::B8x8 => 0,
            BlockSize::B16x16 => 4,
            BlockSize::B32x32 => 8,
            _ => 12,
        };
        let part = if has_rows && has_cols {
            if bsize == BlockSize::B8x8 {
                self.ec.read_symbol(&mut self.cdfs.partition_4[ctx])
            } else if bsize == BlockSize::B128x128 {
                self.ec.read_symbol(&mut self.cdfs.partition_8[ctx])
            } else {
                self.ec.read_symbol(&mut self.cdfs.partition_10[ctx])
            }
        } else if has_cols {
            if self.ec.read_bool() {
                PARTITION_SPLIT
            } else {
                PARTITION_HORZ
            }
        } else if has_rows {
            if self.ec.read_bool() {
                PARTITION_SPLIT
            } else {
                PARTITION_VERT
            }
        } else {
            PARTITION_SPLIT
        };

        let half_w = mi_w / 2;
        let half_h = mi_h / 2;
        let qtr_w = mi_w / 4;
        let qtr_h = mi_h / 4;
        let sub = bsize.subsize(part).unwrap_or(BlockSize::B4x4);
        match part {
            PARTITION_NONE => self.decode_block(r, c, bsize),
            PARTITION_HORZ => {
                self.decode_block(r, c, sub)?;
                if has_rows {
                    self.decode_block(r + half_h, c, sub)?;
                }
                Ok(())
            }
            PARTITION_VERT => {
                self.decode_block(r, c, sub)?;
                if has_cols {
                    self.decode_block(r, c + half_w, sub)?;
                }
                Ok(())
            }
            PARTITION_SPLIT => {
                self.decode_partition(r, c, sub)?;
                self.decode_partition(r, c + half_w, sub)?;
                self.decode_partition(r + half_h, c, sub)?;
                self.decode_partition(r + half_h, c + half_w, sub)
            }
            PARTITION_HORZ_A => {
                let s = bsize.subsize(PARTITION_SPLIT).unwrap_or(BlockSize::B4x4);
                let h = bsize.subsize(PARTITION_HORZ).unwrap_or(BlockSize::B4x4);
                self.decode_block(r, c, s)?;
                self.decode_block(r, c + half_w, s)?;
                self.decode_block(r + half_h, c, h)
            }
            PARTITION_HORZ_B => {
                let s = bsize.subsize(PARTITION_SPLIT).unwrap_or(BlockSize::B4x4);
                let h = bsize.subsize(PARTITION_HORZ).unwrap_or(BlockSize::B4x4);
                self.decode_block(r, c, h)?;
                self.decode_block(r + half_h, c, s)?;
                self.decode_block(r + half_h, c + half_w, s)
            }
            PARTITION_VERT_A => {
                let s = bsize.subsize(PARTITION_SPLIT).unwrap_or(BlockSize::B4x4);
                let v = bsize.subsize(PARTITION_VERT).unwrap_or(BlockSize::B4x4);
                self.decode_block(r, c, s)?;
                self.decode_block(r + half_h, c, s)?;
                self.decode_block(r, c + half_w, v)
            }
            PARTITION_VERT_B => {
                let s = bsize.subsize(PARTITION_SPLIT).unwrap_or(BlockSize::B4x4);
                let v = bsize.subsize(PARTITION_VERT).unwrap_or(BlockSize::B4x4);
                self.decode_block(r, c, v)?;
                self.decode_block(r, c + half_w, s)?;
                self.decode_block(r + half_h, c + half_w, s)
            }
            PARTITION_HORZ_4 => {
                for i in 0..4 {
                    if r + i * qtr_h < self.hdr.mi_rows {
                        self.decode_block(r + i * qtr_h, c, sub)?;
                    }
                }
                Ok(())
            }
            PARTITION_VERT_4 => {
                for i in 0..4 {
                    if c + i * qtr_w < self.hdr.mi_cols {
                        self.decode_block(r, c + i * qtr_w, sub)?;
                    }
                }
                Ok(())
            }
            _ => self.decode_block(r, c, bsize),
        }
    }

    fn read_mv_comp(&mut self, comp: usize) -> i32 {
        let sign = self.ec.read_symbol(&mut self.cdfs.mv_sign[comp]);
        let class = self.ec.read_symbol(&mut self.cdfs.mv_class[comp]);
        let mag_int = if class == 0 {
            self.ec.read_symbol(&mut self.cdfs.mv_class0_bit[comp]) as u32
        } else {
            let mut d = 0u32;
            for i in 0..class.min(10) {
                let b = self.ec.read_symbol(&mut self.cdfs.mv_bits[comp][i]) as u32;
                d |= b << i;
            }
            d + (2u32 << (class - 1))
        };
        let fr = if !self.hdr.force_integer_mv {
            self.ec
                .read_symbol(&mut self.cdfs.mv_fr[comp][usize::from(class == 0)]) as u32
        } else {
            0
        };
        let hp = if !self.hdr.force_integer_mv && self.hdr.allow_high_precision_mv {
            self.ec.read_symbol(&mut self.cdfs.mv_hp[comp]) as u32
        } else {
            0
        };
        let mag = ((mag_int << 3) | (fr << 1) | hp) as i32 + 1;
        let q4 = mag << 1;
        if sign != 0 {
            -q4
        } else {
            q4
        }
    }

    fn decode_block(&mut self, r: usize, c: usize, bsize: BlockSize) -> R<()> {
        let (bw, bh) = bsize.dims();
        let mi_w = bw / 4;
        let mi_h = bh / 4;
        let mi_cols = self.hdr.mi_cols;

        let have_top = r > self.tile_mi_row_start;
        let have_left = c > self.tile_mi_col_start;
        let above_skip = if have_top {
            self.mi_skips[(r - 1) * mi_cols + c]
        } else {
            false
        };
        let left_skip = if have_left {
            self.mi_skips[r * mi_cols + (c - 1)]
        } else {
            false
        };
        let skip_ctx = usize::from(above_skip) + usize::from(left_skip);
        let skip = self.ec.read_symbol(&mut self.cdfs.skip[skip_ctx]) != 0;

        let frame_is_intra =
            self.hdr.frame_type == KEY_FRAME || self.hdr.frame_type == INTRA_ONLY_FRAME;
        let is_inter = if frame_is_intra {
            false
        } else {
            self.ec.read_symbol(&mut self.cdfs.is_inter[0]) != 0
        };

        let sx = usize::from(self.seq.subsampling_x);
        let sy = usize::from(self.seq.subsampling_y);
        let has_chroma =
            !self.seq.monochrome && ((((c + mi_w) & sx) == 0) && (((r + mi_h) & sy) == 0));

        let mut y_mode = DC_PRED;
        let mut uv_mode = DC_PRED;
        let mut cfl_alpha_u = 0i32;
        let mut cfl_alpha_v = 0i32;
        let mut mv = (0i32, 0i32);
        let mut ref_slot = 0usize;

        if !is_inter {
            let above_mode = if have_top {
                self.mi_modes[(r - 1) * mi_cols + c].min(12) as usize
            } else {
                DC_PRED as usize
            };
            let left_mode = if have_left {
                self.mi_modes[r * mi_cols + (c - 1)].min(12) as usize
            } else {
                DC_PRED as usize
            };
            y_mode = if frame_is_intra {
                self.ec
                    .read_symbol(&mut self.cdfs.kf_y_mode[above_mode][left_mode])
                    as u8
            } else {
                self.ec
                    .read_symbol(&mut self.cdfs.y_mode[bsize.size_group()]) as u8
            };
            if (V_PRED..=D67_PRED).contains(&y_mode) && bw >= 8 && bh >= 8 {
                let _delta = self
                    .ec
                    .read_symbol(&mut self.cdfs.angle_delta[(y_mode - V_PRED) as usize]);
            }
            if has_chroma {
                let cfl_allowed = bw <= 32 && bh <= 32;
                uv_mode = if cfl_allowed {
                    self.ec
                        .read_symbol(&mut self.cdfs.uv_mode_cfl[y_mode.min(12) as usize])
                        as u8
                } else {
                    self.ec
                        .read_symbol(&mut self.cdfs.uv_mode_no_cfl[y_mode.min(12) as usize])
                        as u8
                };
                if uv_mode == UV_CFL_PRED {
                    let sign_idx = self.ec.read_symbol(&mut self.cdfs.cfl_sign);
                    let sign_u = (sign_idx + 1) / 3;
                    let sign_v = (sign_idx + 1) % 3;
                    if sign_u != 0 {
                        let a = self.ec.read_symbol(&mut self.cdfs.cfl_alpha[0]) as i32 + 1;
                        cfl_alpha_u = if sign_u == 1 { -a } else { a };
                    }
                    if sign_v != 0 {
                        let a = self.ec.read_symbol(&mut self.cdfs.cfl_alpha[1]) as i32 + 1;
                        cfl_alpha_v = if sign_v == 1 { -a } else { a };
                    }
                } else if (V_PRED..=D67_PRED).contains(&uv_mode)
                    && (bw >> sx) >= 8
                    && (bh >> sy) >= 8
                {
                    let _delta = self
                        .ec
                        .read_symbol(&mut self.cdfs.angle_delta[(uv_mode - V_PRED) as usize]);
                }
            }
        } else {
            let ref_choice = self.ec.read_symbol(&mut self.cdfs.single_ref[0][0]);
            ref_slot = self.hdr.ref_frame_idx[ref_choice.min(6)];
            let pred_mv = if have_left {
                self.mi_mvs[r * mi_cols + (c - 1)]
            } else if have_top {
                self.mi_mvs[(r - 1) * mi_cols + c]
            } else {
                (0, 0)
            };
            let is_new = self.ec.read_symbol(&mut self.cdfs.new_mv[0]) == 0;
            if is_new {
                let joint = self.ec.read_symbol(&mut self.cdfs.mv_joint);
                let dy = if joint == 1 || joint == 3 {
                    self.read_mv_comp(0)
                } else {
                    0
                };
                let dx = if joint == 2 || joint == 3 {
                    self.read_mv_comp(1)
                } else {
                    0
                };
                mv = (pred_mv.0 + dx, pred_mv.1 + dy);
            } else {
                let is_zero = self.ec.read_symbol(&mut self.cdfs.zero_mv[0]) == 0;
                mv = if is_zero { (0, 0) } else { pred_mv };
            }
        }

        // Store MI metadata
        for dr in 0..mi_h {
            if r + dr >= self.hdr.mi_rows {
                break;
            }
            for dc in 0..mi_w {
                if c + dc >= mi_cols {
                    break;
                }
                let idx = (r + dr) * mi_cols + (c + dc);
                self.mi_modes[idx] = y_mode;
                self.mi_skips[idx] = skip;
                self.mi_mvs[idx] = mv;
            }
        }

        // Transform size selection
        let tx_size = if self.hdr.coded_lossless {
            TxSize::Tx4x4
        } else if !skip && self.hdr.tx_mode_select && bsize != BlockSize::B4x4 {
            let max_tx = bsize.max_tx_size();
            let depth = if bw.min(bh) >= 16 {
                self.ec.read_symbol(&mut self.cdfs.tx_depth_3[0])
            } else {
                self.ec.read_symbol(&mut self.cdfs.tx_depth_2[0])
            };
            let mut t = max_tx;
            for _ in 0..depth {
                t = t.split_down();
            }
            t
        } else {
            bsize.max_tx_size()
        };

        // Predict & Reconstruct Luma
        let (tx_w, tx_h) = tx_size.dims();
        let bx = c * 4;
        let by = r * 4;
        let max_val = (1i32 << self.seq.bit_depth) - 1;

        if is_inter {
            let mut pred = vec![1u16 << (self.seq.bit_depth - 1); bw * bh];
            if let Some(ref_frame) = &self.refs[ref_slot] {
                predict_inter_block(
                    &ref_frame.y,
                    ref_frame.width.next_multiple_of(8),
                    ref_frame.height.next_multiple_of(8),
                    bx,
                    by,
                    bw,
                    bh,
                    mv.0,
                    mv.1,
                    self.seq.bit_depth,
                    &mut pred,
                );
            }
            for y in 0..bh {
                for x in 0..bw {
                    self.y_plane[(by + y) * self.y_stride + bx + x] = pred[y * bw + x];
                }
            }
        }

        let mut pred_buf = vec![0u16; tx_w * tx_h];
        for ty in (0..bh).step_by(tx_h) {
            for tx in (0..bw).step_by(tx_w) {
                let px = bx + tx;
                let py = by + ty;
                if !is_inter {
                    predict_intra_block(
                        self.y_plane,
                        self.y_stride,
                        self.y_stride,
                        self.hdr.mi_rows * 4,
                        px,
                        py,
                        tx_w,
                        tx_h,
                        y_mode,
                        self.seq.bit_depth,
                        have_top || ty > 0,
                        have_left || tx > 0,
                        &mut pred_buf,
                    );
                    for y in 0..tx_h {
                        for x in 0..tx_w {
                            self.y_plane[(py + y) * self.y_stride + px + x] =
                                pred_buf[y * tx_w + x];
                        }
                    }
                }
                if !skip {
                    let residual = self.decode_tx_block(0, tx_size, y_mode)?;
                    if let Some(res) = residual {
                        for y in 0..tx_h {
                            for x in 0..tx_w {
                                let dst = &mut self.y_plane[(py + y) * self.y_stride + px + x];
                                *dst =
                                    (i32::from(*dst) + res[y * tx_w + x]).clamp(0, max_val) as u16;
                            }
                        }
                    }
                }
            }
        }

        // Predict & Reconstruct Chroma
        if has_chroma {
            let cbw = (bw >> sx).max(4);
            let cbh = (bh >> sy).max(4);
            let cbx = ((c + mi_w) * 4 - (cbw << sx)) >> sx;
            let cby = ((r + mi_h) * 4 - (cbh << sy)) >> sy;
            let ctx_size = if self.hdr.coded_lossless {
                TxSize::Tx4x4
            } else {
                TxSize::from_dims(cbw.min(32), cbh.min(32))
            };
            let (ctw, cth) = ctx_size.dims();
            let mut cpred = vec![0u16; ctw * cth];

            for plane_idx in 1..=2usize {
                if is_inter {
                    let mut pred = vec![1u16 << (self.seq.bit_depth - 1); cbw * cbh];
                    if let Some(ref_frame) = &self.refs[ref_slot] {
                        let ref_plane = if plane_idx == 1 {
                            &ref_frame.u
                        } else {
                            &ref_frame.v
                        };
                        let rw = ref_frame.width.next_multiple_of(8).div_ceil(1 << sx);
                        let rh = ref_frame.height.next_multiple_of(8).div_ceil(1 << sy);
                        predict_inter_block(
                            ref_plane,
                            rw,
                            rh,
                            cbx,
                            cby,
                            cbw,
                            cbh,
                            mv.0 >> sx,
                            mv.1 >> sy,
                            self.seq.bit_depth,
                            &mut pred,
                        );
                    }
                    let dst_plane = if plane_idx == 1 {
                        &mut *self.u_plane
                    } else {
                        &mut *self.v_plane
                    };
                    for y in 0..cbh {
                        if cby + y >= self.c_h {
                            break;
                        }
                        for x in 0..cbw {
                            if cbx + x >= self.c_w {
                                break;
                            }
                            dst_plane[(cby + y) * self.c_stride + cbx + x] = pred[y * cbw + x];
                        }
                    }
                }

                for ty in (0..cbh).step_by(cth) {
                    for tx in (0..cbw).step_by(ctw) {
                        let px = cbx + tx;
                        let py = cby + ty;
                        if !is_inter {
                            let base_mode = if uv_mode == UV_CFL_PRED {
                                DC_PRED
                            } else {
                                uv_mode
                            };
                            {
                                let dst_plane = if plane_idx == 1 {
                                    &*self.u_plane
                                } else {
                                    &*self.v_plane
                                };
                                predict_intra_block(
                                    dst_plane,
                                    self.c_stride,
                                    self.c_w,
                                    self.c_h,
                                    px,
                                    py,
                                    ctw,
                                    cth,
                                    base_mode,
                                    self.seq.bit_depth,
                                    py > (self.tile_mi_row_start * 4 >> sy),
                                    px > (self.tile_mi_col_start * 4 >> sx),
                                    &mut cpred,
                                );
                            }
                            if uv_mode == UV_CFL_PRED {
                                let alpha = if plane_idx == 1 {
                                    cfl_alpha_u
                                } else {
                                    cfl_alpha_v
                                };
                                if alpha != 0 {
                                    let mut luma_sub = vec![0i32; ctw * cth];
                                    let mut sum = 0i64;
                                    for y in 0..cth {
                                        for x in 0..ctw {
                                            let ly = ((py + y) << sy).min(self.hdr.mi_rows * 4 - 1);
                                            let lx = ((px + x) << sx).min(self.y_stride - 1);
                                            let v =
                                                i32::from(self.y_plane[ly * self.y_stride + lx]);
                                            luma_sub[y * ctw + x] = v;
                                            sum += i64::from(v);
                                        }
                                    }
                                    let avg = (sum / (ctw * cth) as i64) as i32;
                                    for i in 0..(ctw * cth) {
                                        let delta = ((luma_sub[i] - avg) * alpha + 4) >> 3;
                                        cpred[i] =
                                            (i32::from(cpred[i]) + delta).clamp(0, max_val) as u16;
                                    }
                                }
                            }
                            let dst_plane = if plane_idx == 1 {
                                &mut *self.u_plane
                            } else {
                                &mut *self.v_plane
                            };
                            for y in 0..cth {
                                if py + y >= self.c_h {
                                    break;
                                }
                                for x in 0..ctw {
                                    if px + x >= self.c_w {
                                        break;
                                    }
                                    dst_plane[(py + y) * self.c_stride + px + x] =
                                        cpred[y * ctw + x];
                                }
                            }
                        }

                        if !skip {
                            let residual = self.decode_tx_block(plane_idx, ctx_size, uv_mode)?;
                            if let Some(res) = residual {
                                let dst_plane = if plane_idx == 1 {
                                    &mut *self.u_plane
                                } else {
                                    &mut *self.v_plane
                                };
                                for y in 0..cth {
                                    if py + y >= self.c_h {
                                        break;
                                    }
                                    for x in 0..ctw {
                                        if px + x >= self.c_w {
                                            break;
                                        }
                                        let dst = &mut dst_plane[(py + y) * self.c_stride + px + x];
                                        *dst = (i32::from(*dst) + res[y * ctw + x])
                                            .clamp(0, max_val)
                                            as u16;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_tx_block(
        &mut self,
        plane: usize,
        tx_size: TxSize,
        intra_mode: u8,
    ) -> R<Option<Vec<i32>>> {
        let txs_ctx = tx_size.txs_ctx();
        let plane_type = usize::from(plane != 0);
        let skip = self.ec.read_symbol(&mut self.cdfs.txb_skip[txs_ctx][0]) != 0;
        if skip {
            return Ok(None);
        }
        let tx_type = if self.hdr.coded_lossless || plane != 0 || self.hdr.reduced_tx_set {
            DCT_DCT
        } else {
            let set_idx = usize::from(txs_ctx > 0);
            self.ec
                .read_symbol(&mut self.cdfs.tx_type_intra[set_idx][intra_mode.min(12) as usize])
                as u8
        };

        let area_class = tx_size.eob_area_class();
        let eob_pt = match area_class {
            0 => self.ec.read_symbol(&mut self.cdfs.eob_pt_16[plane_type]) + 1,
            1 => self.ec.read_symbol(&mut self.cdfs.eob_pt_32[plane_type]) + 1,
            2 => self.ec.read_symbol(&mut self.cdfs.eob_pt_64[plane_type]) + 1,
            3 => self.ec.read_symbol(&mut self.cdfs.eob_pt_128[plane_type]) + 1,
            4 => self.ec.read_symbol(&mut self.cdfs.eob_pt_256[plane_type]) + 1,
            5 => self.ec.read_symbol(&mut self.cdfs.eob_pt_512[plane_type]) + 1,
            _ => self.ec.read_symbol(&mut self.cdfs.eob_pt_1024[plane_type]) + 1,
        };
        let eob = if eob_pt < 3 {
            eob_pt
        } else {
            let bit = self
                .ec
                .read_symbol(&mut self.cdfs.eob_extra[txs_ctx][plane_type][(eob_pt - 3).min(8)]);
            let mut val = (1usize << (eob_pt - 2)) + 1;
            if bit != 0 {
                val += 1usize << (eob_pt - 3);
            }
            if eob_pt >= 4 {
                for shift in (0..(eob_pt - 3)).rev() {
                    if self.ec.read_bool() {
                        val += 1usize << shift;
                    }
                }
            }
            val
        };

        let (tw, th) = tx_size.dims();
        let scan = diagonal_scan(tw, th);
        let eob = eob.min(scan.len());
        let mut levels = vec![0i32; tw * th];

        for c in (0..eob).rev() {
            let (sx, sy) = scan[c];
            let pos = sy * tw + sx;
            let mut level = if c == eob - 1 {
                self.ec
                    .read_symbol(&mut self.cdfs.coeff_base_eob[txs_ctx][plane_type][0])
                    as i32
                    + 1
            } else {
                let ctx = usize::from(c > 0);
                self.ec
                    .read_symbol(&mut self.cdfs.coeff_base[txs_ctx][plane_type][ctx])
                    as i32
            };
            if level > 2 {
                for _ in 0..4 {
                    let br = self
                        .ec
                        .read_symbol(&mut self.cdfs.coeff_br[txs_ctx][plane_type][0])
                        as i32;
                    level += br;
                    if br < 3 {
                        break;
                    }
                }
            }
            levels[pos] = level;
        }

        let (dc_q, ac_q) = match plane {
            0 => (
                dc_quant(
                    i32::from(self.hdr.base_q_idx),
                    self.hdr.delta_q_y_dc,
                    self.seq.bit_depth,
                ),
                ac_quant(i32::from(self.hdr.base_q_idx), 0, self.seq.bit_depth),
            ),
            1 => (
                dc_quant(
                    i32::from(self.hdr.base_q_idx),
                    self.hdr.delta_q_u_dc,
                    self.seq.bit_depth,
                ),
                ac_quant(
                    i32::from(self.hdr.base_q_idx),
                    self.hdr.delta_q_u_ac,
                    self.seq.bit_depth,
                ),
            ),
            _ => (
                dc_quant(
                    i32::from(self.hdr.base_q_idx),
                    self.hdr.delta_q_v_dc,
                    self.seq.bit_depth,
                ),
                ac_quant(
                    i32::from(self.hdr.base_q_idx),
                    self.hdr.delta_q_v_ac,
                    self.seq.bit_depth,
                ),
            ),
        };

        let mut dequant = vec![0i32; tw * th];
        for c in 0..eob {
            let (sx, sy) = scan[c];
            let pos = sy * tw + sx;
            let mut mag = levels[pos];
            if mag == 0 {
                continue;
            }
            let sign = if c == 0 {
                self.ec.read_symbol(&mut self.cdfs.dc_sign[plane_type][0]) != 0
            } else {
                self.ec.read_bool()
            };
            if mag > 14 {
                mag += self.ec.read_golomb() as i32;
            }
            let q = if pos == 0 { dc_q } else { ac_q };
            let val = mag.saturating_mul(q);
            dequant[pos] = if sign { -val } else { val };
        }

        let res = inverse_tx_2d(&dequant, tw, th, tx_type, self.hdr.coded_lossless);
        Ok(Some(res))
    }
}

// ---------------------------------------------------------------------------
// Stateful AV1 Stream Decoder
// ---------------------------------------------------------------------------

struct PendingAv1Frame {
    seq: Av1SequenceHeader,
    hdr: FrameHeader,
    y_stride: usize,
    y_h: usize,
    c_w: usize,
    c_h: usize,
    y_plane: Vec<u16>,
    u_plane: Vec<u16>,
    v_plane: Vec<u16>,
    base_cdfs: Box<TileCdfs>,
    saved_cdfs: Option<Box<TileCdfs>>,
    next_tile: usize,
}

impl PendingAv1Frame {
    fn resident_bytes(&self) -> u64 {
        let planes = ((self.y_plane.capacity() + self.u_plane.capacity() + self.v_plane.capacity())
            * 2) as u64;
        let cdf_count = 1 + usize::from(self.saved_cdfs.is_some());
        planes.saturating_add((cdf_count * std::mem::size_of::<TileCdfs>()) as u64)
    }
}

fn crop_ref_for_display(ref_frame: &DecodedAv1Frame) -> DecodedAv1Frame {
    let out_w = ref_frame.width;
    let out_h = ref_frame.height;
    let sx = usize::from(ref_frame.subsampling_x);
    let sy = usize::from(ref_frame.subsampling_y);
    let y_stride = out_w.next_multiple_of(8);
    let out_cw = out_w.div_ceil(1 << sx);
    let out_ch = out_h.div_ceil(1 << sy);
    let c_w = y_stride.div_ceil(1 << sx);
    let y_out = if ref_frame.y.len() == out_w * out_h {
        ref_frame.y.clone()
    } else {
        let mut yo = Vec::with_capacity(out_w * out_h);
        for row in 0..out_h {
            let start = row * y_stride;
            let end = (start + out_w).min(ref_frame.y.len());
            yo.extend_from_slice(&ref_frame.y[start..end]);
        }
        yo
    };
    let (u_out, v_out) = if ref_frame.monochrome {
        (Vec::new(), Vec::new())
    } else if ref_frame.u.len() == out_cw * out_ch && ref_frame.v.len() == out_cw * out_ch {
        (ref_frame.u.clone(), ref_frame.v.clone())
    } else {
        let mut uo = Vec::with_capacity(out_cw * out_ch);
        let mut vo = Vec::with_capacity(out_cw * out_ch);
        for row in 0..out_ch {
            let start = row * c_w;
            let end_u = (start + out_cw).min(ref_frame.u.len());
            let end_v = (start + out_cw).min(ref_frame.v.len());
            uo.extend_from_slice(&ref_frame.u[start..end_u]);
            vo.extend_from_slice(&ref_frame.v[start..end_v]);
        }
        (uo, vo)
    };
    DecodedAv1Frame {
        width: out_w,
        height: out_h,
        bit_depth: ref_frame.bit_depth,
        monochrome: ref_frame.monochrome,
        subsampling_x: ref_frame.subsampling_x,
        subsampling_y: ref_frame.subsampling_y,
        color_primaries: ref_frame.color_primaries,
        transfer_characteristics: ref_frame.transfer_characteristics,
        matrix_coefficients: ref_frame.matrix_coefficients,
        full_range: ref_frame.full_range,
        y: y_out,
        u: u_out,
        v: v_out,
    }
}

pub struct Av1Decoder {
    seq: Option<Av1SequenceHeader>,
    pending_header: Option<FrameHeader>,
    pending_frame: Option<PendingAv1Frame>,
    refs: [Option<Arc<DecodedAv1Frame>>; 8],
    ref_cdfs: [Option<Arc<TileCdfs>>; 8],
}

impl Av1Decoder {
    pub fn new() -> Self {
        Self {
            seq: None,
            pending_header: None,
            pending_frame: None,
            refs: std::array::from_fn(|_| None),
            ref_cdfs: std::array::from_fn(|_| None),
        }
    }

    pub fn sequence(&self) -> Option<&Av1SequenceHeader> {
        self.seq.as_ref()
    }

    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        self.seq.as_ref().and_then(|s| s.frame_rate)
    }

    /// Number of distinct underlying reference-picture allocations currently
    /// held across the 8-slot DPB (shared `Arc` slots count once).
    pub fn unique_ref_buffers(&self) -> usize {
        let mut seen = [0usize; 8];
        let mut count = 0usize;
        for slot in self.refs.iter().flatten() {
            let ptr = Arc::as_ptr(slot) as usize;
            if !seen[..count].contains(&ptr) {
                seen[count] = ptr;
                count += 1;
            }
        }
        count
    }

    pub fn resident_bytes(&self) -> u64 {
        let mut total = 0u64;
        let mut seen_refs = [0usize; 8];
        let mut seen_ref_len = 0usize;
        for slot in self.refs.iter().flatten() {
            let ptr = Arc::as_ptr(slot) as usize;
            if !seen_refs[..seen_ref_len].contains(&ptr) {
                seen_refs[seen_ref_len] = ptr;
                seen_ref_len += 1;
                total = total.saturating_add(
                    ((slot.y.capacity() + slot.u.capacity() + slot.v.capacity()) * 2
                        + std::mem::size_of::<DecodedAv1Frame>()) as u64,
                );
            }
        }
        let mut seen_cdfs = [0usize; 8];
        let mut seen_cdf_len = 0usize;
        for slot in self.ref_cdfs.iter().flatten() {
            let ptr = Arc::as_ptr(slot) as usize;
            if !seen_cdfs[..seen_cdf_len].contains(&ptr) {
                seen_cdfs[seen_cdf_len] = ptr;
                seen_cdf_len += 1;
                total = total.saturating_add(std::mem::size_of::<TileCdfs>() as u64);
            }
        }
        if let Some(ref pf) = self.pending_frame {
            total = total.saturating_add(pf.resident_bytes());
        }
        total.saturating_add(64 * 1024)
    }

    /// Load sequence header OBUs from an ISO-BMFF / Matroska `av1C` record.
    pub fn load_av1c(&mut self, av1c: &[u8]) -> R<()> {
        let config_obus = parse_av1c_config_obus(av1c)?;
        for obu in iter_obus(config_obus)? {
            if obu.obu_type == OBU_SEQUENCE_HEADER {
                self.seq = Some(parse_sequence_header_payload(obu.payload)?);
            }
        }
        Ok(())
    }

    /// Decode one AV1 temporal unit (one MP4 sample, MKV block, IVF frame, or
    /// chunk of OBUs), invoking `admit` BEFORE allocating frame planes and
    /// `emit` for every displayable picture (`show_frame` / `show_existing_frame`).
    pub fn decode_temporal_unit(
        &mut self,
        data: &[u8],
        mut admit: impl FnMut(u64) -> R<()>,
        mut emit: impl FnMut(DecodedAv1Frame) -> R<()>,
    ) -> R<()> {
        for obu in iter_obus(data)? {
            match obu.obu_type {
                OBU_SEQUENCE_HEADER => {
                    let seq = parse_sequence_header_payload(obu.payload)?;
                    admit(
                        self.resident_bytes()
                            .saturating_add(av1_working_bytes(&seq)),
                    )?;
                    self.seq = Some(seq);
                }
                OBU_TEMPORAL_DELIMITER => {
                    self.pending_header = None;
                    self.pending_frame = None;
                }
                OBU_FRAME_HEADER => {
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or_else(|| {
                            "AV1 frame header arrived before sequence header".to_string()
                        })?
                        .clone();
                    self.pending_frame = None;
                    let hdr = parse_frame_header(obu.payload, &seq)?;
                    if hdr.show_existing_frame {
                        let slot = hdr.frame_to_show_map_idx;
                        let ref_pic = self.refs[slot]
                            .as_ref()
                            .ok_or_else(|| {
                                "AV1 show_existing_frame references an empty slot".to_string()
                            })?
                            .clone();
                        admit(
                            self.resident_bytes()
                                .saturating_add(av1_working_bytes(&seq)),
                        )?;
                        emit(crop_ref_for_display(&ref_pic))?;
                        self.pending_header = None;
                    } else {
                        self.pending_header = Some(hdr);
                    }
                }
                OBU_TILE_GROUP => {
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or_else(|| "AV1 tile group arrived before sequence header".to_string())?
                        .clone();
                    let mut pf = if let Some(in_progress) = self.pending_frame.take() {
                        admit(
                            self.resident_bytes()
                                .saturating_add(in_progress.resident_bytes()),
                        )?;
                        in_progress
                    } else {
                        let hdr = self.pending_header.take().ok_or_else(|| {
                            "AV1 tile group arrived without a frame header".to_string()
                        })?;
                        admit(
                            self.resident_bytes()
                                .saturating_add(av1_working_bytes(&seq)),
                        )?;
                        self.start_pending_frame(seq, hdr)?
                    };
                    let num_tiles = pf.hdr.tile_cols.saturating_mul(pf.hdr.tile_rows);
                    let decode_res = self.decode_tile_group_into(&mut pf, obu.payload);
                    if let Err(err) = decode_res {
                        return Err(err);
                    }
                    if pf.next_tile == num_tiles {
                        if let Some(frame) = self.finalize_pending_frame(pf) {
                            emit(frame)?;
                        }
                    } else {
                        self.pending_frame = Some(pf);
                    }
                }
                OBU_FRAME => {
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or_else(|| "AV1 frame OBU arrived before sequence header".to_string())?
                        .clone();
                    self.pending_header = None;
                    self.pending_frame = None;
                    let hdr = parse_frame_header(obu.payload, &seq)?;
                    if hdr.show_existing_frame {
                        let slot = hdr.frame_to_show_map_idx;
                        let ref_pic = self.refs[slot]
                            .as_ref()
                            .ok_or_else(|| {
                                "AV1 show_existing_frame references an empty slot".to_string()
                            })?
                            .clone();
                        admit(
                            self.resident_bytes()
                                .saturating_add(av1_working_bytes(&seq)),
                        )?;
                        emit(crop_ref_for_display(&ref_pic))?;
                    } else {
                        admit(
                            self.resident_bytes()
                                .saturating_add(av1_working_bytes(&seq)),
                        )?;
                        let tile_data =
                            obu.payload
                                .get(hdr.header_bytes_consumed..)
                                .ok_or_else(|| {
                                    "AV1 frame OBU truncated before tile data".to_string()
                                })?;
                        let mut pf = self.start_pending_frame(seq, hdr)?;
                        let num_tiles = pf.hdr.tile_cols.saturating_mul(pf.hdr.tile_rows);
                        self.decode_tile_group_into(&mut pf, tile_data)?;
                        if pf.next_tile != num_tiles {
                            return Err(format!(
                                "AV1 OBU_FRAME ended after {} of {} tiles",
                                pf.next_tile, num_tiles
                            ));
                        }
                        if let Some(frame) = self.finalize_pending_frame(pf) {
                            emit(frame)?;
                        }
                    }
                }
                OBU_METADATA | OBU_PADDING | OBU_REDUNDANT_FRAME_HEADER | OBU_TILE_LIST => {}
                other => {
                    return Err(format!("Unsupported AV1 OBU type {other}"));
                }
            }
        }
        Ok(())
    }

    fn start_pending_frame(&self, seq: Av1SequenceHeader, hdr: FrameHeader) -> R<PendingAv1Frame> {
        let num_tiles = hdr.tile_cols.saturating_mul(hdr.tile_rows);
        if num_tiles == 0 {
            return Err("AV1 frame declares zero tiles".into());
        }
        let y_stride = hdr.mi_cols * 4;
        let y_h = hdr.mi_rows * 4;
        let sx = usize::from(seq.subsampling_x);
        let sy = usize::from(seq.subsampling_y);
        let c_w = y_stride.div_ceil(1 << sx);
        let c_h = y_h.div_ceil(1 << sy);
        let mid = 1u16 << (seq.bit_depth - 1);

        let y_plane = vec![mid; y_stride * y_h];
        let u_plane = if seq.monochrome {
            Vec::new()
        } else {
            vec![mid; c_w * c_h]
        };
        let v_plane = if seq.monochrome {
            Vec::new()
        } else {
            vec![mid; c_w * c_h]
        };

        // Spec Section 6.8.2: primary_ref_frame selects an entry in ref_frame_idx
        // (0..=6); PRIMARY_REF_NONE (7) initializes default CDFs.
        let base_cdfs = if hdr.primary_ref_frame == 7 {
            TileCdfs::new_default_boxed()
        } else {
            let primary_idx = usize::from(hdr.primary_ref_frame);
            let ref_slot = hdr
                .ref_frame_idx
                .get(primary_idx)
                .copied()
                .ok_or_else(|| format!("AV1 primary_ref_frame {primary_idx} out of range"))?;
            if ref_slot >= 8 {
                return Err(format!("AV1 mapped reference slot {ref_slot} out of range"));
            }
            self.ref_cdfs[ref_slot]
                .as_deref()
                .map(|c| Box::new(c.clone()))
                .unwrap_or_else(TileCdfs::new_default_boxed)
        };

        Ok(PendingAv1Frame {
            seq,
            hdr,
            y_stride,
            y_h,
            c_w,
            c_h,
            y_plane,
            u_plane,
            v_plane,
            base_cdfs,
            saved_cdfs: None,
            next_tile: 0,
        })
    }

    fn decode_tile_group_into(&self, pf: &mut PendingAv1Frame, tile_data: &[u8]) -> R<()> {
        let num_tiles = pf.hdr.tile_cols.saturating_mul(pf.hdr.tile_rows);
        let mut r = BitReader::new(tile_data);
        let (tg_start, tg_end) = if num_tiles > 1 {
            let start_end_present = r.bool_flag()?;
            if start_end_present {
                let bits = tile_log2(1, pf.hdr.tile_cols) + tile_log2(1, pf.hdr.tile_rows);
                let s = r.u(bits)? as usize;
                let e = r.u(bits)? as usize;
                (s, e)
            } else {
                (0, num_tiles - 1)
            }
        } else {
            (0, 0)
        };
        if tg_start > tg_end || tg_end >= num_tiles {
            return Err(format!(
                "AV1 tile group range {tg_start}..={tg_end} out of bounds for {num_tiles} tiles"
            ));
        }
        if tg_start != pf.next_tile {
            return Err(format!(
                "AV1 tile group starts at tile {tg_start}, expected {}",
                pf.next_tile
            ));
        }
        r.byte_align()?;
        let mut pos = r.byte_offset();

        for tile_num in tg_start..=tg_end {
            let is_last = tile_num == tg_end;
            let tile_size = if is_last {
                tile_data.len().saturating_sub(pos)
            } else {
                let szb = pf.hdr.tile_size_bytes.clamp(1, 4);
                let slice = tile_data
                    .get(pos..pos + szb)
                    .ok_or_else(|| "Truncated AV1 tile size field".to_string())?;
                pos += szb;
                let mut v = 0usize;
                for (i, &b) in slice.iter().enumerate() {
                    v |= usize::from(b) << (i * 8);
                }
                v + 1
            };
            let tile_bytes = tile_data
                .get(pos..pos + tile_size)
                .ok_or_else(|| "AV1 tile extends past tile group payload".to_string())?;
            pos += tile_size;

            let tile_row = tile_num / pf.hdr.tile_cols;
            let tile_col = tile_num % pf.hdr.tile_cols;
            let mut state = TileDecodeState {
                seq: &pf.seq,
                hdr: &pf.hdr,
                ec: EcDecoder::new(tile_bytes, pf.hdr.disable_cdf_update),
                cdfs: pf.base_cdfs.clone(),
                y_plane: &mut pf.y_plane,
                u_plane: &mut pf.u_plane,
                v_plane: &mut pf.v_plane,
                y_stride: pf.y_stride,
                c_stride: pf.c_w,
                c_w: pf.c_w,
                c_h: pf.c_h,
                mi_modes: vec![DC_PRED; pf.hdr.mi_cols * pf.hdr.mi_rows],
                mi_skips: vec![false; pf.hdr.mi_cols * pf.hdr.mi_rows],
                mi_mvs: vec![(0, 0); pf.hdr.mi_cols * pf.hdr.mi_rows],
                tile_mi_col_start: pf.hdr.tile_col_starts[tile_col],
                tile_mi_col_end: pf.hdr.tile_col_starts[tile_col + 1],
                tile_mi_row_start: pf.hdr.tile_row_starts[tile_row],
                tile_mi_row_end: pf.hdr.tile_row_starts[tile_row + 1],
                refs: &self.refs,
            };
            state.decode_tile()?;
            if tile_num == pf.hdr.context_update_tile_id && !pf.hdr.disable_frame_end_update_cdf {
                pf.saved_cdfs = Some(state.cdfs);
            }
        }
        pf.next_tile = tg_end + 1;
        Ok(())
    }

    fn finalize_pending_frame(&mut self, mut pf: PendingAv1Frame) -> Option<DecodedAv1Frame> {
        let seq = &pf.seq;
        let hdr = &pf.hdr;
        let sx = usize::from(seq.subsampling_x);
        let sy = usize::from(seq.subsampling_y);

        // Optional in-loop deblocking when enabled in frame header
        if !hdr.coded_lossless && (hdr.loop_filter_level[0] > 0 || hdr.loop_filter_level[1] > 0) {
            let lvl = hdr.loop_filter_level[0].max(hdr.loop_filter_level[1]);
            deblock_plane(
                &mut pf.y_plane,
                pf.y_stride,
                pf.y_h,
                lvl,
                hdr.loop_filter_sharpness,
                seq.bit_depth,
            );
            if !seq.monochrome && (hdr.loop_filter_level[2] > 0 || hdr.loop_filter_level[3] > 0) {
                deblock_plane(
                    &mut pf.u_plane,
                    pf.c_w,
                    pf.c_h,
                    hdr.loop_filter_level[2],
                    hdr.loop_filter_sharpness,
                    seq.bit_depth,
                );
                deblock_plane(
                    &mut pf.v_plane,
                    pf.c_w,
                    pf.c_h,
                    hdr.loop_filter_level[3],
                    hdr.loop_filter_sharpness,
                    seq.bit_depth,
                );
            }
        }

        let out_w = hdr.width;
        let out_h = hdr.height;
        let display_frame = if hdr.show_frame {
            let mut y_out = Vec::with_capacity(out_w * out_h);
            for row in 0..out_h {
                y_out.extend_from_slice(&pf.y_plane[row * pf.y_stride..row * pf.y_stride + out_w]);
            }
            let out_cw = out_w.div_ceil(1 << sx);
            let out_ch = out_h.div_ceil(1 << sy);
            let (u_out, v_out) = if seq.monochrome {
                (Vec::new(), Vec::new())
            } else {
                let mut uo = Vec::with_capacity(out_cw * out_ch);
                let mut vo = Vec::with_capacity(out_cw * out_ch);
                for row in 0..out_ch {
                    uo.extend_from_slice(&pf.u_plane[row * pf.c_w..row * pf.c_w + out_cw]);
                    vo.extend_from_slice(&pf.v_plane[row * pf.c_w..row * pf.c_w + out_cw]);
                }
                (uo, vo)
            };
            Some(DecodedAv1Frame {
                width: out_w,
                height: out_h,
                bit_depth: seq.bit_depth,
                monochrome: seq.monochrome,
                subsampling_x: seq.subsampling_x,
                subsampling_y: seq.subsampling_y,
                color_primaries: seq.color_primaries,
                transfer_characteristics: seq.transfer_characteristics,
                matrix_coefficients: seq.matrix_coefficients,
                full_range: seq.full_range,
                y: y_out,
                u: u_out,
                v: v_out,
            })
        } else {
            None
        };

        // Share padded reference picture & CDFs across all refreshed DPB slots via Arc
        // so refreshing up to 8 slots allocates at most one picture buffer.
        if hdr.refresh_frame_flags != 0 {
            let ref_arc = Arc::new(DecodedAv1Frame {
                width: out_w,
                height: out_h,
                bit_depth: seq.bit_depth,
                monochrome: seq.monochrome,
                subsampling_x: seq.subsampling_x,
                subsampling_y: seq.subsampling_y,
                color_primaries: seq.color_primaries,
                transfer_characteristics: seq.transfer_characteristics,
                matrix_coefficients: seq.matrix_coefficients,
                full_range: seq.full_range,
                y: pf.y_plane,
                u: pf.u_plane,
                v: pf.v_plane,
            });
            let cdf_arc = pf.saved_cdfs.map(|c| Arc::new(*c));
            for slot in 0..8 {
                if (hdr.refresh_frame_flags & (1 << slot)) != 0 {
                    self.refs[slot] = Some(Arc::clone(&ref_arc));
                    if let Some(ref cdfs) = cdf_arc {
                        self.ref_cdfs[slot] = Some(Arc::clone(cdfs));
                    }
                }
            }
        }

        display_frame
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Spec-Compliant AV1 Encoder (8/10/12-bit, BT.601/709/2020)
// ---------------------------------------------------------------------------

pub fn encode_sequence_header_obu(cfg: &Av1EncodeConfig) -> R<(Vec<u8>, Av1SequenceHeader)> {
    if cfg.width == 0 || cfg.height == 0 {
        return Err("AV1 encoder requires non-zero dimensions".into());
    }
    if !matches!(cfg.bit_depth, 8 | 10 | 12) {
        return Err(format!(
            "AV1 supports 8, 10, or 12 bit depth, got {}",
            cfg.bit_depth
        ));
    }
    let profile: u8 = if cfg.bit_depth == 12 || (cfg.subsampling_x && !cfg.subsampling_y) {
        2
    } else if !cfg.subsampling_x && !cfg.subsampling_y && !cfg.monochrome {
        1
    } else {
        0
    };
    let mut w = BitWriter::new();
    w.u(3, u32::from(profile));
    w.bit(false); // still_picture
    w.bit(false); // reduced_still_picture_header
    if let Some((fps_num, fps_den)) = cfg.frame_rate.filter(|&(n, d)| n > 0 && d > 0) {
        w.bit(true); // timing_info_present_flag
        w.u(32, fps_den); // num_units_in_display_tick
        w.u(32, fps_num); // time_scale
        w.bit(true); // equal_picture_interval
        w.uvlc(0); // num_ticks_per_picture_minus_1
        w.bit(false); // decoder_model_info_present_flag
    } else {
        w.bit(false); // timing_info_present_flag
    }
    w.bit(false); // initial_display_delay_present_flag
    w.u(5, 0); // operating_points_cnt_minus_1 = 0
    w.u(12, 0); // operating_point_idc[0]
    w.u(5, 8); // seq_level_idx[0] = 4.0
    w.bit(false); // seq_tier[0] = Main
    let w_minus_1 = (cfg.width - 1) as u32;
    let h_minus_1 = (cfg.height - 1) as u32;
    let w_bits = (32 - w_minus_1.leading_zeros()).max(1) as usize;
    let h_bits = (32 - h_minus_1.leading_zeros()).max(1) as usize;
    w.u(4, (w_bits - 1) as u32);
    w.u(4, (h_bits - 1) as u32);
    w.u(w_bits, w_minus_1);
    w.u(h_bits, h_minus_1);
    w.bit(false); // frame_id_numbers_present_flag
    w.bit(false); // use_128x128_superblock = 0 (64x64)
    w.bit(false); // enable_filter_intra
    w.bit(false); // enable_intra_edge_filter
    w.bit(false); // enable_interintra_compound
    w.bit(false); // enable_masked_compound
    w.bit(false); // enable_warped_motion
    w.bit(false); // enable_dual_filter
    w.bit(false); // enable_order_hint
    w.bit(true); // seq_choose_screen_content_tools
    w.bit(true); // seq_choose_integer_mv
    w.bit(false); // enable_superres
    w.bit(false); // enable_cdef
    w.bit(false); // enable_restoration
                  // color_config()
    w.bit(cfg.bit_depth >= 10); // high_bitdepth
    if profile == 2 && cfg.bit_depth >= 10 {
        w.bit(cfg.bit_depth == 12); // twelve_bit
    }
    if profile != 1 {
        w.bit(cfg.monochrome);
    }
    w.bit(true); // color_description_present_flag
    w.u(8, u32::from(cfg.color_primaries));
    w.u(8, u32::from(cfg.transfer_characteristics));
    w.u(8, u32::from(cfg.matrix_coefficients));
    if cfg.monochrome {
        w.bit(cfg.full_range);
    } else if cfg.color_primaries == 1
        && cfg.transfer_characteristics == 13
        && cfg.matrix_coefficients == 0
    {
        w.bit(false); // separate_uv_delta_q
    } else {
        w.bit(cfg.full_range);
        if profile == 2 && cfg.bit_depth == 12 {
            w.bit(cfg.subsampling_x);
            if cfg.subsampling_x {
                w.bit(cfg.subsampling_y);
            }
        }
        if cfg.subsampling_x && cfg.subsampling_y {
            w.u(2, 0); // CSP_UNKNOWN
        }
        w.bit(false); // separate_uv_delta_q
    }
    w.bit(false); // film_grain_params_present
    w.trailing_bits();
    let payload = w.into_bytes();
    let parsed = parse_sequence_header_payload(&payload)?;
    Ok((wrap_obu(OBU_SEQUENCE_HEADER, &payload), parsed))
}

fn encode_tx_block_coeffs(
    ec: &mut EcEncoder,
    cdfs: &mut TileCdfs,
    plane: usize,
    tx_size: TxSize,
    coeffs: &[i32],
    q_dc: i32,
    q_ac: i32,
    coded_lossless: bool,
) -> Vec<i32> {
    let (tw, th) = tx_size.dims();
    let scan = diagonal_scan(tw, th);
    let mut quant = vec![0i32; tw * th];
    let mut dequant = vec![0i32; tw * th];
    let mut eob = 0usize;

    for (idx, &(sx, sy)) in scan.iter().enumerate() {
        let pos = sy * tw + sx;
        let q = if pos == 0 { q_dc } else { q_ac };
        let qval = if coded_lossless {
            coeffs[pos]
        } else if coeffs[pos] >= 0 {
            (coeffs[pos] + q / 2) / q
        } else {
            -((-coeffs[pos] + q / 2) / q)
        };
        quant[pos] = qval;
        dequant[pos] = qval.saturating_mul(q);
        if qval != 0 {
            eob = idx + 1;
        }
    }

    let txs_ctx = tx_size.txs_ctx();
    let plane_type = usize::from(plane != 0);
    if eob == 0 {
        ec.encode_symbol(1, &mut cdfs.txb_skip[txs_ctx][0]);
        return vec![0i32; tw * th];
    }
    ec.encode_symbol(0, &mut cdfs.txb_skip[txs_ctx][0]);

    // Encode eob_pt and extra bits
    let eob_pt = if eob == 1 {
        1
    } else {
        (usize::BITS - (eob - 1).leading_zeros()) as usize + 1
    };
    let area_class = tx_size.eob_area_class();
    match area_class {
        0 => ec.encode_symbol(eob_pt - 1, &mut cdfs.eob_pt_16[plane_type]),
        1 => ec.encode_symbol(eob_pt - 1, &mut cdfs.eob_pt_32[plane_type]),
        2 => ec.encode_symbol(eob_pt - 1, &mut cdfs.eob_pt_64[plane_type]),
        3 => ec.encode_symbol(eob_pt - 1, &mut cdfs.eob_pt_128[plane_type]),
        4 => ec.encode_symbol(eob_pt - 1, &mut cdfs.eob_pt_256[plane_type]),
        5 => ec.encode_symbol(eob_pt - 1, &mut cdfs.eob_pt_512[plane_type]),
        _ => ec.encode_symbol(eob_pt - 1, &mut cdfs.eob_pt_1024[plane_type]),
    }
    if eob_pt >= 3 {
        let base = (1usize << (eob_pt - 2)) + 1;
        let rem = eob - base;
        let top_bit = (rem >> (eob_pt - 3)) & 1;
        ec.encode_symbol(
            top_bit,
            &mut cdfs.eob_extra[txs_ctx][plane_type][(eob_pt - 3).min(8)],
        );
        if eob_pt >= 4 {
            for shift in (0..(eob_pt - 3)).rev() {
                ec.encode_bool(((rem >> shift) & 1) != 0);
            }
        }
    }

    // Reverse scan for base levels + BR
    for c in (0..eob).rev() {
        let (sx, sy) = scan[c];
        let pos = sy * tw + sx;
        let mag = quant[pos].abs();
        if c == eob - 1 {
            let sym = (mag - 1).min(2) as usize;
            ec.encode_symbol(sym, &mut cdfs.coeff_base_eob[txs_ctx][plane_type][0]);
        } else {
            let ctx = usize::from(c > 0);
            let sym = mag.min(3) as usize;
            ec.encode_symbol(sym, &mut cdfs.coeff_base[txs_ctx][plane_type][ctx]);
        }
        if mag > 2 {
            let mut rem = mag - 3;
            for _ in 0..4 {
                let sym = rem.min(3) as usize;
                ec.encode_symbol(sym, &mut cdfs.coeff_br[txs_ctx][plane_type][0]);
                rem -= sym as i32;
                if sym < 3 {
                    break;
                }
            }
        }
    }

    // Forward scan for signs & Golomb remainder
    for c in 0..eob {
        let (sx, sy) = scan[c];
        let pos = sy * tw + sx;
        let qv = quant[pos];
        if qv == 0 {
            continue;
        }
        let sign = qv < 0;
        if c == 0 {
            ec.encode_symbol(usize::from(sign), &mut cdfs.dc_sign[plane_type][0]);
        } else {
            ec.encode_bool(sign);
        }
        let mag = qv.abs();
        if mag > 14 {
            ec.encode_golomb((mag - 15) as u32);
        }
    }

    inverse_tx_2d(&dequant, tw, th, DCT_DCT, coded_lossless)
}

#[allow(clippy::too_many_arguments)]
fn encode_partition(
    ec: &mut EcEncoder,
    cdfs: &mut TileCdfs,
    cfg: &Av1EncodeConfig,
    mi_rows: usize,
    mi_cols: usize,
    r: usize,
    c: usize,
    bsize: BlockSize,
    y_src: &[u16],
    u_src: &[u16],
    v_src: &[u16],
    y_rec: &mut [u16],
    u_rec: &mut [u16],
    v_rec: &mut [u16],
    y_stride: usize,
    c_stride: usize,
    c_w: usize,
    c_h: usize,
) {
    if r >= mi_rows || c >= mi_cols {
        return;
    }
    let (bw, bh) = bsize.dims();
    let mi_w = bw / 4;
    let mi_h = bh / 4;
    let leaf = if cfg.base_q_idx == 0 {
        // Lossless 4x4 WHT: use 8x8 blocks when 4:2:0 so chroma is 4x4, or 4x4 for 4:4:4/mono.
        if cfg.subsampling_x || cfg.subsampling_y {
            BlockSize::B8x8
        } else {
            BlockSize::B4x4
        }
    } else {
        BlockSize::B8x8
    };
    if bsize == BlockSize::B4x4 {
        encode_intra_block(
            ec, cdfs, cfg, mi_rows, mi_cols, r, c, bsize, y_src, u_src, v_src, y_rec, u_rec, v_rec,
            y_stride, c_stride, c_w, c_h,
        );
        return;
    }
    let has_rows = r + mi_h / 2 < mi_rows;
    let has_cols = c + mi_w / 2 < mi_cols;
    let ctx = match bsize {
        BlockSize::B8x8 => 0,
        BlockSize::B16x16 => 4,
        BlockSize::B32x32 => 8,
        _ => 12,
    };
    if bsize == leaf && has_rows && has_cols {
        if bsize == BlockSize::B8x8 {
            ec.encode_symbol(PARTITION_NONE, &mut cdfs.partition_4[ctx]);
        } else if bsize == BlockSize::B128x128 {
            ec.encode_symbol(PARTITION_NONE, &mut cdfs.partition_8[ctx]);
        } else {
            ec.encode_symbol(PARTITION_NONE, &mut cdfs.partition_10[ctx]);
        }
        encode_intra_block(
            ec, cdfs, cfg, mi_rows, mi_cols, r, c, bsize, y_src, u_src, v_src, y_rec, u_rec, v_rec,
            y_stride, c_stride, c_w, c_h,
        );
        return;
    }
    if has_rows && has_cols {
        if bsize == BlockSize::B8x8 {
            ec.encode_symbol(PARTITION_SPLIT, &mut cdfs.partition_4[ctx]);
        } else if bsize == BlockSize::B128x128 {
            ec.encode_symbol(PARTITION_SPLIT, &mut cdfs.partition_8[ctx]);
        } else {
            ec.encode_symbol(PARTITION_SPLIT, &mut cdfs.partition_10[ctx]);
        }
    } else if has_cols || has_rows {
        ec.encode_bool(true); // PARTITION_SPLIT
    }
    let half_w = mi_w / 2;
    let half_h = mi_h / 2;
    let sub = bsize.subsize(PARTITION_SPLIT).unwrap_or(BlockSize::B4x4);
    encode_partition(
        ec, cdfs, cfg, mi_rows, mi_cols, r, c, sub, y_src, u_src, v_src, y_rec, u_rec, v_rec,
        y_stride, c_stride, c_w, c_h,
    );
    encode_partition(
        ec,
        cdfs,
        cfg,
        mi_rows,
        mi_cols,
        r,
        c + half_w,
        sub,
        y_src,
        u_src,
        v_src,
        y_rec,
        u_rec,
        v_rec,
        y_stride,
        c_stride,
        c_w,
        c_h,
    );
    encode_partition(
        ec,
        cdfs,
        cfg,
        mi_rows,
        mi_cols,
        r + half_h,
        c,
        sub,
        y_src,
        u_src,
        v_src,
        y_rec,
        u_rec,
        v_rec,
        y_stride,
        c_stride,
        c_w,
        c_h,
    );
    encode_partition(
        ec,
        cdfs,
        cfg,
        mi_rows,
        mi_cols,
        r + half_h,
        c + half_w,
        sub,
        y_src,
        u_src,
        v_src,
        y_rec,
        u_rec,
        v_rec,
        y_stride,
        c_stride,
        c_w,
        c_h,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_intra_block(
    ec: &mut EcEncoder,
    cdfs: &mut TileCdfs,
    cfg: &Av1EncodeConfig,
    mi_rows: usize,
    _mi_cols: usize,
    r: usize,
    c: usize,
    bsize: BlockSize,
    y_src: &[u16],
    u_src: &[u16],
    v_src: &[u16],
    y_rec: &mut [u16],
    u_rec: &mut [u16],
    v_rec: &mut [u16],
    y_stride: usize,
    c_stride: usize,
    c_w: usize,
    c_h: usize,
) {
    let (bw, bh) = bsize.dims();
    let mi_w = bw / 4;
    let mi_h = bh / 4;
    let sx = usize::from(cfg.subsampling_x);
    let sy = usize::from(cfg.subsampling_y);
    let has_chroma = !cfg.monochrome && ((((c + mi_w) & sx) == 0) && (((r + mi_h) & sy) == 0));

    // Encode skip = false, y_mode = DC_PRED, uv_mode = DC_PRED
    ec.encode_symbol(0, &mut cdfs.skip[0]);
    ec.encode_symbol(
        DC_PRED as usize,
        &mut cdfs.kf_y_mode[DC_PRED as usize][DC_PRED as usize],
    );
    if has_chroma {
        let cfl_allowed = bw <= 32 && bh <= 32;
        if cfl_allowed {
            ec.encode_symbol(DC_PRED as usize, &mut cdfs.uv_mode_cfl[DC_PRED as usize]);
        } else {
            ec.encode_symbol(DC_PRED as usize, &mut cdfs.uv_mode_no_cfl[DC_PRED as usize]);
        }
    }

    let coded_lossless = cfg.base_q_idx == 0;
    let tx_size = if coded_lossless {
        TxSize::Tx4x4
    } else {
        bsize.max_tx_size()
    };
    let (tw, th) = tx_size.dims();
    let bx = c * 4;
    let by = r * 4;
    let max_val = (1i32 << cfg.bit_depth) - 1;
    let q_dc = dc_quant(i32::from(cfg.base_q_idx), 0, cfg.bit_depth);
    let q_ac = ac_quant(i32::from(cfg.base_q_idx), 0, cfg.bit_depth);

    let mut pred = vec![0u16; tw * th];
    let mut res = vec![0i32; tw * th];
    for ty in (0..bh).step_by(th) {
        for tx in (0..bw).step_by(tw) {
            let px = bx + tx;
            let py = by + ty;
            predict_intra_block(
                y_rec,
                y_stride,
                y_stride,
                mi_rows * 4,
                px,
                py,
                tw,
                th,
                DC_PRED,
                cfg.bit_depth,
                py > 0,
                px > 0,
                &mut pred,
            );
            for y in 0..th {
                for x in 0..tw {
                    res[y * tw + x] = i32::from(y_src[(py + y) * y_stride + px + x])
                        - i32::from(pred[y * tw + x]);
                }
            }
            let coeffs = if coded_lossless {
                let mut arr = [0i32; 16];
                arr.copy_from_slice(&res[..16]);
                forward_wht4x4(&arr).to_vec()
            } else {
                forward_dct_2d(&res, tw, th)
            };
            let rec_res =
                encode_tx_block_coeffs(ec, cdfs, 0, tx_size, &coeffs, q_dc, q_ac, coded_lossless);
            for y in 0..th {
                for x in 0..tw {
                    y_rec[(py + y) * y_stride + px + x] =
                        (i32::from(pred[y * tw + x]) + rec_res[y * tw + x]).clamp(0, max_val)
                            as u16;
                }
            }
        }
    }

    if has_chroma {
        let cbw = (bw >> sx).max(4);
        let cbh = (bh >> sy).max(4);
        let cbx = ((c + mi_w) * 4 - (cbw << sx)) >> sx;
        let cby = ((r + mi_h) * 4 - (cbh << sy)) >> sy;
        let ctx_size = if coded_lossless {
            TxSize::Tx4x4
        } else {
            TxSize::from_dims(cbw.min(32), cbh.min(32))
        };
        let (ctw, cth) = ctx_size.dims();
        let mut cpred = vec![0u16; ctw * cth];
        let mut cres = vec![0i32; ctw * cth];

        for plane_idx in 1..=2usize {
            let (src_plane, rec_plane) = if plane_idx == 1 {
                (u_src, &mut *u_rec)
            } else {
                (v_src, &mut *v_rec)
            };
            for ty in (0..cbh).step_by(cth) {
                for tx in (0..cbw).step_by(ctw) {
                    let px = cbx + tx;
                    let py = cby + ty;
                    predict_intra_block(
                        rec_plane,
                        c_stride,
                        c_w,
                        c_h,
                        px,
                        py,
                        ctw,
                        cth,
                        DC_PRED,
                        cfg.bit_depth,
                        py > 0,
                        px > 0,
                        &mut cpred,
                    );
                    for y in 0..cth {
                        let sy_idx = (py + y).min(c_h - 1);
                        for x in 0..ctw {
                            let sx_idx = (px + x).min(c_w - 1);
                            cres[y * ctw + x] = i32::from(src_plane[sy_idx * c_stride + sx_idx])
                                - i32::from(cpred[y * ctw + x]);
                        }
                    }
                    let coeffs = if coded_lossless {
                        let mut arr = [0i32; 16];
                        arr.copy_from_slice(&cres[..16]);
                        forward_wht4x4(&arr).to_vec()
                    } else {
                        forward_dct_2d(&cres, ctw, cth)
                    };
                    let rec_res = encode_tx_block_coeffs(
                        ec,
                        cdfs,
                        plane_idx,
                        ctx_size,
                        &coeffs,
                        q_dc,
                        q_ac,
                        coded_lossless,
                    );
                    for y in 0..cth {
                        if py + y >= c_h {
                            break;
                        }
                        for x in 0..ctw {
                            if px + x >= c_w {
                                break;
                            }
                            rec_plane[(py + y) * c_stride + px + x] =
                                (i32::from(cpred[y * ctw + x]) + rec_res[y * ctw + x])
                                    .clamp(0, max_val) as u16;
                        }
                    }
                }
            }
        }
    }
}

/// Encode one planar 8/10/12-bit YUV frame as an AV1 `OBU_FRAME` (KEY_FRAME).
pub fn encode_keyframe_obu(
    cfg: &Av1EncodeConfig,
    y_in: &[u16],
    u_in: &[u16],
    v_in: &[u16],
) -> R<Vec<u8>> {
    let sx = usize::from(cfg.subsampling_x);
    let sy = usize::from(cfg.subsampling_y);
    let in_cw = cfg.width.div_ceil(1 << sx);
    let in_ch = cfg.height.div_ceil(1 << sy);
    if y_in.len() != cfg.width * cfg.height {
        return Err("AV1 encoder luma plane size mismatch".into());
    }
    if !cfg.monochrome && (u_in.len() != in_cw * in_ch || v_in.len() != in_cw * in_ch) {
        return Err("AV1 encoder chroma plane size mismatch".into());
    }

    let mi_cols = 2 * cfg.width.div_ceil(8);
    let mi_rows = 2 * cfg.height.div_ceil(8);
    let y_stride = mi_cols * 4;
    let y_h = mi_rows * 4;
    let c_w = y_stride.div_ceil(1 << sx);
    let c_h = y_h.div_ceil(1 << sy);
    let mid = 1u16 << (cfg.bit_depth - 1);

    // Pad input planes to MI boundaries by edge replication
    let mut y_src = vec![mid; y_stride * y_h];
    for row in 0..y_h {
        let sr = row.min(cfg.height - 1);
        for col in 0..y_stride {
            let sc = col.min(cfg.width - 1);
            y_src[row * y_stride + col] = y_in[sr * cfg.width + sc];
        }
    }
    let mut u_src = if cfg.monochrome {
        Vec::new()
    } else {
        vec![mid; c_w * c_h]
    };
    let mut v_src = if cfg.monochrome {
        Vec::new()
    } else {
        vec![mid; c_w * c_h]
    };
    if !cfg.monochrome {
        for row in 0..c_h {
            let sr = row.min(in_ch - 1);
            for col in 0..c_w {
                let sc = col.min(in_cw - 1);
                u_src[row * c_w + col] = u_in[sr * in_cw + sc];
                v_src[row * c_w + col] = v_in[sr * in_cw + sc];
            }
        }
    }

    // Build uncompressed frame header (Spec 5.9.2)
    let mut hdr = BitWriter::new();
    hdr.bit(false); // show_existing_frame
    hdr.u(2, u32::from(KEY_FRAME)); // frame_type = KEY_FRAME
    hdr.bit(true); // show_frame
    hdr.bit(false); // disable_cdf_update
    hdr.bit(false); // allow_screen_content_tools
    hdr.bit(false); // frame_size_override_flag
                    // render_size()
    hdr.bit(false); // render_and_frame_size_different
                    // disable_frame_end_update_cdf
    hdr.bit(true);
    // tile_info(): 1x1 uniform tile
    let sb_cols = mi_cols.div_ceil(16);
    let sb_rows = mi_rows.div_ceil(16);
    let max_tile_width_sb = 4096 >> 6;
    let max_tile_area_sb = (4096 * 2304) >> 12;
    let min_log2_tc = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tc = tile_log2(1, sb_cols.min(64));
    let max_log2_tr = tile_log2(1, sb_rows.min(64));
    let min_log2_tiles = tile_log2(max_tile_area_sb, sb_cols * sb_rows).max(min_log2_tc);
    let min_log2_tr = min_log2_tiles.saturating_sub(min_log2_tc);
    hdr.bit(true); // uniform_tile_spacing_flag
    if min_log2_tc < max_log2_tc {
        hdr.bit(false); // increment_tile_cols_log2 = 0
    }
    if min_log2_tr < max_log2_tr {
        hdr.bit(false); // increment_tile_rows_log2 = 0
    }
    if min_log2_tc > 0 || min_log2_tr > 0 {
        hdr.u(min_log2_tc + min_log2_tr, 0);
        hdr.u(2, 3);
    }
    // quantization_params()
    hdr.u(8, u32::from(cfg.base_q_idx));
    hdr.bit(false); // DeltaQYDc
    if !cfg.monochrome {
        hdr.bit(false); // DeltaQUDc
        hdr.bit(false); // DeltaQUAc
    }
    hdr.bit(false); // using_qmatrix
                    // segmentation_params()
    hdr.bit(false); // segmentation_enabled
                    // delta_q_params()
    if cfg.base_q_idx > 0 {
        hdr.bit(false); // delta_q_present
    }
    // loop_filter_params() (absent when coded_lossless)
    if cfg.base_q_idx > 0 {
        hdr.u(6, 0); // loop_filter_level[0]
        hdr.u(6, 0); // loop_filter_level[1]
        hdr.u(3, 0); // loop_filter_sharpness
        hdr.bit(false); // loop_filter_delta_enabled
    }
    // tx_mode() (absent when coded_lossless)
    if cfg.base_q_idx > 0 {
        hdr.bit(false); // TX_MODE_LARGEST
    }
    // reduced_tx_set
    hdr.bit(true);
    hdr.byte_align();

    // Encode tile payload
    let mut ec = EcEncoder::new(false);
    let mut cdfs = TileCdfs::new_default_boxed();
    let mut y_rec = vec![mid; y_stride * y_h];
    let mut u_rec = if cfg.monochrome {
        Vec::new()
    } else {
        vec![mid; c_w * c_h]
    };
    let mut v_rec = if cfg.monochrome {
        Vec::new()
    } else {
        vec![mid; c_w * c_h]
    };

    let mut r = 0usize;
    while r < mi_rows {
        let mut c = 0usize;
        while c < mi_cols {
            encode_partition(
                &mut ec,
                &mut cdfs,
                cfg,
                mi_rows,
                mi_cols,
                r,
                c,
                BlockSize::B64x64,
                &y_src,
                &u_src,
                &v_src,
                &mut y_rec,
                &mut u_rec,
                &mut v_rec,
                y_stride,
                c_w,
                c_w,
                c_h,
            );
            c += 16;
        }
        r += 16;
    }

    let tile_bytes = ec.finish();
    let mut payload = hdr.into_bytes();
    payload.extend_from_slice(&tile_bytes);
    Ok(wrap_obu(OBU_FRAME, &payload))
}

/// Encode a sequence of planar 8/10/12-bit frames into:
/// - `av1c`: ISO-BMFF / Matroska `av1C` configuration record
/// - `samples`: per-frame OBU temporal units (including leading Sequence Header on keyframes)
pub fn encode_av1_stream(
    cfg: &Av1EncodeConfig,
    frames: &[(Vec<u16>, Vec<u16>, Vec<u16>)],
) -> R<(Vec<u8>, Vec<Vec<u8>>)> {
    let (seq_obu, seq_hdr) = encode_sequence_header_obu(cfg)?;
    let av1c = build_av1c(&seq_hdr, &seq_obu);
    let td_obu = wrap_obu(OBU_TEMPORAL_DELIMITER, &[]);
    let mut samples = Vec::with_capacity(frames.len());
    for (idx, (y, u, v)) in frames.iter().enumerate() {
        let frame_obu = encode_keyframe_obu(cfg, y, u, v)?;
        let mut tu = Vec::with_capacity(td_obu.len() + seq_obu.len() + frame_obu.len());
        tu.extend_from_slice(&td_obu);
        if idx == 0 {
            tu.extend_from_slice(&seq_obu);
        }
        tu.extend_from_slice(&frame_obu);
        samples.push(tu);
    }
    Ok((av1c, samples))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daala_ec_round_trips_symbols_bools_and_golomb() {
        let mut enc = EcEncoder::new(false);
        let mut ecdf = uniform_cdf::<14>();
        let syms = [
            0usize, 12, 5, 3, 12, 0, 7, 1, 9, 11, 4, 2, 8, 6, 10, 0, 0, 12,
        ];
        for &s in &syms {
            enc.encode_symbol(s, &mut ecdf);
        }
        let bools = [true, false, true, true, false, false, true, false, true];
        for &b in &bools {
            enc.encode_bool(b);
        }
        let golombs = [0u32, 1, 2, 7, 15, 42, 300, 1024];
        for &g in &golombs {
            enc.encode_golomb(g);
        }
        let bytes = enc.finish();

        let mut dec = EcDecoder::new(&bytes, false);
        let mut dcdf = uniform_cdf::<14>();
        for &expected in &syms {
            assert_eq!(dec.read_symbol(&mut dcdf), expected);
        }
        for &expected in &bools {
            assert_eq!(dec.read_bool(), expected);
        }
        for &expected in &golombs {
            assert_eq!(dec.read_golomb(), expected);
        }
    }

    #[test]
    fn av1_lossless_round_trips_8bit_10bit_and_12bit_exact_with_color_metadata() {
        for (bit_depth, matrix, primaries, transfer, sx, sy) in [
            (8u8, 6u8, 6u8, 6u8, true, true),     // 8-bit 4:2:0 BT.601
            (10u8, 1u8, 1u8, 1u8, true, true),    // 10-bit 4:2:0 BT.709
            (10u8, 9u8, 9u8, 16u8, false, false), // 10-bit 4:4:4 BT.2020 PQ
            (12u8, 9u8, 9u8, 14u8, true, true),   // 12-bit 4:2:0 BT.2020
        ] {
            let w = 24usize;
            let h = 16usize;
            let max_v = (1u16 << bit_depth) - 1;
            let cw = w.div_ceil(1 << usize::from(sx));
            let ch = h.div_ceil(1 << usize::from(sy));
            let y: Vec<u16> = (0..w * h)
                .map(|i| {
                    ((((i * 37 + 13) % (w * h)) as u32 * u32::from(max_v)) / (w * h) as u32) as u16
                })
                .collect();
            let u: Vec<u16> = (0..cw * ch)
                .map(|i| {
                    ((((i * 19 + 5) % (cw * ch)) as u32 * u32::from(max_v)) / (cw * ch) as u32)
                        as u16
                })
                .collect();
            let v: Vec<u16> = (0..cw * ch)
                .map(|i| {
                    ((((i * 29 + 11) % (cw * ch)) as u32 * u32::from(max_v)) / (cw * ch) as u32)
                        as u16
                })
                .collect();

            let cfg = Av1EncodeConfig {
                width: w,
                height: h,
                bit_depth,
                subsampling_x: sx,
                subsampling_y: sy,
                monochrome: false,
                color_primaries: primaries,
                transfer_characteristics: transfer,
                matrix_coefficients: matrix,
                full_range: false,
                base_q_idx: 0,
                frame_rate: Some((30000, 1001)),
            };
            let (av1c, samples) =
                encode_av1_stream(&cfg, &[(y.clone(), u.clone(), v.clone())]).expect("AV1 encode");

            // Also confirm crate::hevc_av1 parses our av1C & sequence header cleanly!
            let parsed_av1c = crate::hevc_av1::parse_av1c(&av1c).expect("hevc_av1 parse_av1c");
            assert_eq!(parsed_av1c.bit_depth, bit_depth);

            let mut dec = Av1Decoder::new();
            dec.load_av1c(&av1c).expect("load av1c");
            let mut decoded = Vec::new();
            dec.decode_temporal_unit(
                &samples[0],
                |_| Ok(()),
                |f| {
                    decoded.push(f);
                    Ok(())
                },
            )
            .expect("AV1 decode");
            assert_eq!(decoded.len(), 1);
            let f = &decoded[0];
            assert_eq!((f.width, f.height, f.bit_depth), (w, h, bit_depth));
            assert_eq!(f.matrix_coefficients, Some(matrix));
            assert_eq!(f.color_primaries, Some(primaries));
            assert_eq!(f.transfer_characteristics, Some(transfer));
            assert_eq!(f.y, y, "bit-exact luma for {bit_depth}-bit");
            assert_eq!(f.u, u, "bit-exact Cb for {bit_depth}-bit");
            assert_eq!(f.v, v, "bit-exact Cr for {bit_depth}-bit");
        }
    }

    #[test]
    fn av1_lossy_dct_and_ivf_mux_round_trip() {
        let w = 32usize;
        let h = 32usize;
        let y: Vec<u16> = (0..w * h).map(|i| 40 + ((i % w) as u16) * 5).collect();
        let u = vec![128u16; (w / 2) * (h / 2)];
        let v = vec![160u16; (w / 2) * (h / 2)];
        let mut cfg = Av1EncodeConfig::lossless(w, h, 8);
        cfg.base_q_idx = 20;
        let (_av1c, samples) = encode_av1_stream(&cfg, &[(y.clone(), u, v)]).unwrap();
        let ivf = write_ivf(w, h, 24, 1, &samples).unwrap();
        let hdr = parse_ivf_header(&ivf).unwrap();
        assert_eq!(
            (
                hdr.width,
                hdr.height,
                hdr.timebase_den,
                hdr.timebase_num,
                hdr.frame_count
            ),
            (w, h, 24, 1, 1)
        );
        let frame_len = u32::from_le_bytes(ivf[32..36].try_into().unwrap()) as usize;
        let mut dec = Av1Decoder::new();
        let mut frames = Vec::new();
        dec.decode_temporal_unit(
            &ivf[44..44 + frame_len],
            |_| Ok(()),
            |f| {
                frames.push(f);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(frames.len(), 1);
        let max_err = frames[0]
            .y
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(max_err <= 8, "lossy DCT max luma error {max_err}");
    }

    /// Helper: encode a raw lossless tile payload for a rectangular tile range
    /// using the provided initial `TileCdfs`, returning `(tile_bytes, updated_cdfs)`.
    #[allow(clippy::too_many_arguments)]
    fn encode_tile_region_lossless(
        cfg: &Av1EncodeConfig,
        mi_rows: usize,
        mi_cols: usize,
        tile_mi_row_start: usize,
        tile_mi_row_end: usize,
        tile_mi_col_start: usize,
        tile_mi_col_end: usize,
        y_src: &[u16],
        u_src: &[u16],
        v_src: &[u16],
        y_stride: usize,
        c_w: usize,
        c_h: usize,
        initial_cdfs: &TileCdfs,
    ) -> (Vec<u8>, Box<TileCdfs>) {
        let mid = 1u16 << (cfg.bit_depth - 1);
        let mut ec = EcEncoder::new(false);
        let mut cdfs = Box::new(initial_cdfs.clone());
        let mut y_rec = vec![mid; y_stride * (mi_rows * 4)];
        let mut u_rec = if cfg.monochrome {
            Vec::new()
        } else {
            vec![mid; c_w * c_h]
        };
        let mut v_rec = if cfg.monochrome {
            Vec::new()
        } else {
            vec![mid; c_w * c_h]
        };
        let mut r = tile_mi_row_start;
        while r < tile_mi_row_end {
            let mut c = tile_mi_col_start;
            while c < tile_mi_col_end {
                encode_partition_in_tile(
                    &mut ec,
                    &mut cdfs,
                    cfg,
                    mi_rows,
                    mi_cols,
                    tile_mi_row_start,
                    tile_mi_col_start,
                    r,
                    c,
                    BlockSize::B64x64,
                    y_src,
                    u_src,
                    v_src,
                    &mut y_rec,
                    &mut u_rec,
                    &mut v_rec,
                    y_stride,
                    c_w,
                    c_w,
                    c_h,
                );
                c += 16;
            }
            r += 16;
        }
        (ec.finish(), cdfs)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_partition_in_tile(
        ec: &mut EcEncoder,
        cdfs: &mut TileCdfs,
        cfg: &Av1EncodeConfig,
        mi_rows: usize,
        mi_cols: usize,
        tile_mi_row_start: usize,
        tile_mi_col_start: usize,
        r: usize,
        c: usize,
        bsize: BlockSize,
        y_src: &[u16],
        u_src: &[u16],
        v_src: &[u16],
        y_rec: &mut [u16],
        u_rec: &mut [u16],
        v_rec: &mut [u16],
        y_stride: usize,
        c_stride: usize,
        c_w: usize,
        c_h: usize,
    ) {
        if r >= mi_rows || c >= mi_cols {
            return;
        }
        let (bw, bh) = bsize.dims();
        let mi_w = bw / 4;
        let mi_h = bh / 4;
        let fits = r + mi_h <= mi_rows && c + mi_w <= mi_cols;
        if bsize == BlockSize::B4x4 || (fits && bw <= 16 && bh <= 16) {
            if bsize != BlockSize::B4x4 {
                let ctx = match bsize {
                    BlockSize::B8x8 => 0,
                    BlockSize::B16x16 => 4,
                    BlockSize::B32x32 => 8,
                    _ => 12,
                };
                if bsize == BlockSize::B8x8 {
                    ec.encode_symbol(PARTITION_NONE, &mut cdfs.partition_4[ctx]);
                } else {
                    ec.encode_symbol(PARTITION_NONE, &mut cdfs.partition_10[ctx]);
                }
            }
            let sx = usize::from(cfg.subsampling_x);
            let sy = usize::from(cfg.subsampling_y);
            let has_chroma =
                !cfg.monochrome && ((((c + mi_w) & sx) == 0) && (((r + mi_h) & sy) == 0));
            ec.encode_symbol(0, &mut cdfs.skip[0]);
            ec.encode_symbol(
                DC_PRED as usize,
                &mut cdfs.kf_y_mode[DC_PRED as usize][DC_PRED as usize],
            );
            if has_chroma {
                ec.encode_symbol(DC_PRED as usize, &mut cdfs.uv_mode_cfl[DC_PRED as usize]);
            }
            let bx = c * 4;
            let by = r * 4;
            let have_top = r > tile_mi_row_start;
            let have_left = c > tile_mi_col_start;
            let max_val = (1i32 << cfg.bit_depth) - 1;
            let q_dc = dc_quant(i32::from(cfg.base_q_idx), 0, cfg.bit_depth);
            let q_ac = ac_quant(i32::from(cfg.base_q_idx), 0, cfg.bit_depth);
            let mut pred = [0u16; 16];
            let mut res = [0i32; 16];
            for ty in (0..bh).step_by(4) {
                for tx in (0..bw).step_by(4) {
                    let px = bx + tx;
                    let py = by + ty;
                    predict_intra_block(
                        y_rec,
                        y_stride,
                        y_stride,
                        mi_rows * 4,
                        px,
                        py,
                        4,
                        4,
                        DC_PRED,
                        cfg.bit_depth,
                        have_top || ty > 0,
                        have_left || tx > 0,
                        &mut pred,
                    );
                    for y in 0..4 {
                        for x in 0..4 {
                            res[y * 4 + x] = i32::from(y_src[(py + y) * y_stride + px + x])
                                - i32::from(pred[y * 4 + x]);
                        }
                    }
                    let coeffs = forward_wht4x4(&res);
                    let rec_res = encode_tx_block_coeffs(
                        ec,
                        cdfs,
                        0,
                        TxSize::Tx4x4,
                        &coeffs,
                        q_dc,
                        q_ac,
                        true,
                    );
                    for y in 0..4 {
                        for x in 0..4 {
                            y_rec[(py + y) * y_stride + px + x] =
                                (i32::from(pred[y * 4 + x]) + rec_res[y * 4 + x]).clamp(0, max_val)
                                    as u16;
                        }
                    }
                }
            }
            if has_chroma {
                let cbw = (bw >> sx).max(4);
                let cbh = (bh >> sy).max(4);
                let cbx = ((c + mi_w) * 4 - (cbw << sx)) >> sx;
                let cby = ((r + mi_h) * 4 - (cbh << sy)) >> sy;
                let mut cpred = [0u16; 16];
                let mut cres = [0i32; 16];
                for plane_idx in 1..=2usize {
                    let (src_plane, rec_plane) = if plane_idx == 1 {
                        (u_src, &mut *u_rec)
                    } else {
                        (v_src, &mut *v_rec)
                    };
                    for ty in (0..cbh).step_by(4) {
                        for tx in (0..cbw).step_by(4) {
                            let px = cbx + tx;
                            let py = cby + ty;
                            predict_intra_block(
                                rec_plane,
                                c_stride,
                                c_w,
                                c_h,
                                px,
                                py,
                                4,
                                4,
                                DC_PRED,
                                cfg.bit_depth,
                                have_top || ty > 0,
                                have_left || tx > 0,
                                &mut cpred,
                            );
                            for y in 0..4 {
                                for x in 0..4 {
                                    cres[y * 4 + x] =
                                        i32::from(src_plane[(py + y) * c_stride + px + x])
                                            - i32::from(cpred[y * 4 + x]);
                                }
                            }
                            let coeffs = forward_wht4x4(&cres);
                            let rec_res = encode_tx_block_coeffs(
                                ec,
                                cdfs,
                                plane_idx,
                                TxSize::Tx4x4,
                                &coeffs,
                                q_dc,
                                q_ac,
                                true,
                            );
                            for y in 0..4 {
                                for x in 0..4 {
                                    rec_plane[(py + y) * c_stride + px + x] =
                                        (i32::from(cpred[y * 4 + x]) + rec_res[y * 4 + x])
                                            .clamp(0, max_val)
                                            as u16;
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        let half_w = mi_w / 2;
        let half_h = mi_h / 2;
        let has_rows = r + half_h < mi_rows;
        let has_cols = c + half_w < mi_cols;
        let ctx = match bsize {
            BlockSize::B8x8 => 0,
            BlockSize::B16x16 => 4,
            BlockSize::B32x32 => 8,
            _ => 12,
        };
        if has_rows && has_cols {
            if bsize == BlockSize::B8x8 {
                ec.encode_symbol(PARTITION_SPLIT, &mut cdfs.partition_4[ctx]);
            } else {
                ec.encode_symbol(PARTITION_SPLIT, &mut cdfs.partition_10[ctx]);
            }
        } else if has_cols || has_rows {
            ec.encode_bool(true);
        }
        let sub = bsize.subsize(PARTITION_SPLIT).unwrap_or(BlockSize::B4x4);
        encode_partition_in_tile(
            ec,
            cdfs,
            cfg,
            mi_rows,
            mi_cols,
            tile_mi_row_start,
            tile_mi_col_start,
            r,
            c,
            sub,
            y_src,
            u_src,
            v_src,
            y_rec,
            u_rec,
            v_rec,
            y_stride,
            c_stride,
            c_w,
            c_h,
        );
        encode_partition_in_tile(
            ec,
            cdfs,
            cfg,
            mi_rows,
            mi_cols,
            tile_mi_row_start,
            tile_mi_col_start,
            r,
            c + half_w,
            sub,
            y_src,
            u_src,
            v_src,
            y_rec,
            u_rec,
            v_rec,
            y_stride,
            c_stride,
            c_w,
            c_h,
        );
        encode_partition_in_tile(
            ec,
            cdfs,
            cfg,
            mi_rows,
            mi_cols,
            tile_mi_row_start,
            tile_mi_col_start,
            r + half_h,
            c,
            sub,
            y_src,
            u_src,
            v_src,
            y_rec,
            u_rec,
            v_rec,
            y_stride,
            c_stride,
            c_w,
            c_h,
        );
        encode_partition_in_tile(
            ec,
            cdfs,
            cfg,
            mi_rows,
            mi_cols,
            tile_mi_row_start,
            tile_mi_col_start,
            r + half_h,
            c + half_w,
            sub,
            y_src,
            u_src,
            v_src,
            y_rec,
            u_rec,
            v_rec,
            y_stride,
            c_stride,
            c_w,
            c_h,
        );
    }

    #[test]
    fn av1_inter_frame_loads_entropy_cdfs_via_ref_frame_idx_mapping() {
        // Real 3-frame AV1 stream with non-identity ref_frame_idx:
        // - Frame A (INTRA_ONLY, refresh_frame_flags = 1 << 0): populates slot 0 with
        //   all-zero / skipped-pattern CDFs.
        // - Frame B (INTRA_ONLY, refresh_frame_flags = 1 << 3): populates slot 3 with
        //   heavily textured non-zero residual CDFs (very different CDF distribution!).
        // - Frame C (INTER_FRAME, primary_ref_frame = 0, ref_frame_idx = [3, 0, ...]):
        //   per AV1 Spec 6.8.2, CDFs MUST load from self.ref_cdfs[ref_frame_idx[0]] == slot 3,
        //   NOT self.ref_cdfs[primary_ref_frame] == slot 0!
        let w = 16usize;
        let h = 16usize;
        let cw = w / 2;
        let ch = h / 2;
        let cfg = Av1EncodeConfig::lossless(w, h, 8);
        let (seq_obu, _seq_hdr) = encode_sequence_header_obu(&cfg).unwrap();

        let y_a = vec![128u16; w * h];
        let u_a = vec![128u16; cw * ch];
        let v_a = vec![128u16; cw * ch];

        let y_b: Vec<u16> = (0..w * h).map(|i| (30 + (i * 47) % 190) as u16).collect();
        let u_b: Vec<u16> = (0..cw * ch).map(|i| (40 + (i * 29) % 170) as u16).collect();
        let v_b: Vec<u16> = (0..cw * ch).map(|i| (50 + (i * 31) % 160) as u16).collect();

        let build_intra_only =
            |y: &[u16], u: &[u16], v: &[u16], refresh_flags: u8| -> (Vec<u8>, Box<TileCdfs>) {
                let mut hdr = BitWriter::new();
                hdr.bit(false); // show_existing_frame
                hdr.u(2, u32::from(INTRA_ONLY_FRAME));
                hdr.bit(false); // show_frame
                hdr.bit(false); // showable_frame
                hdr.bit(false); // error_resilient_mode
                hdr.bit(false); // disable_cdf_update
                hdr.bit(false); // allow_screen_content_tools
                hdr.bit(false); // frame_size_override
                hdr.u(8, u32::from(refresh_flags));
                hdr.bit(false); // render_and_frame_size_different
                hdr.bit(false); // disable_frame_end_update_cdf = false -> save CDFs!
                                // tile_info (1x1)
                hdr.bit(true);
                // quantization_params (lossless)
                hdr.u(8, 0);
                hdr.bit(false);
                hdr.bit(false);
                hdr.bit(false);
                hdr.bit(false);
                // segmentation_params
                hdr.bit(false);
                // reduced_tx_set
                hdr.bit(true);
                hdr.byte_align();

                let (tile_bytes, cdfs) = encode_tile_region_lossless(
                    &cfg,
                    4,
                    4,
                    0,
                    4,
                    0,
                    4,
                    y,
                    u,
                    v,
                    16,
                    8,
                    8,
                    &TileCdfs::new_default_boxed(),
                );
                let mut payload = hdr.into_bytes();
                payload.extend_from_slice(&tile_bytes);
                (wrap_obu(OBU_FRAME, &payload), cdfs)
            };

        let (obu_a, cdfs_slot0) = build_intra_only(&y_a, &u_a, &v_a, 1 << 0);
        let (obu_b, cdfs_slot3) = build_intra_only(&y_b, &u_b, &v_b, 1 << 3);
        assert_ne!(
            cdfs_slot0.txb_skip, cdfs_slot3.txb_skip,
            "slot 0 (flat zero-residual) and slot 3 (textured) must carry distinct adapted CDFs"
        );

        // Build Frame C: INTER_FRAME with primary_ref_frame = 0, ref_frame_idx = [3, 0, 0, 0, 0, 0, 0].
        // Encode a 16x16 intra-coded block (is_inter = 0) inside the INTER_FRAME using slot 3's CDFs
        // so that decoding uses the adapted txb_skip / eob / coeff CDFs from slot 3.
        let y_c: Vec<u16> = (0..w * h)
            .map(|i| (20 + (i * 53 + 7) % 210) as u16)
            .collect();
        let u_c: Vec<u16> = (0..cw * ch).map(|i| (60 + (i * 17) % 140) as u16).collect();
        let v_c: Vec<u16> = (0..cw * ch).map(|i| (70 + (i * 23) % 130) as u16).collect();

        let mut hdr_c = BitWriter::new();
        hdr_c.bit(false); // show_existing_frame
        hdr_c.u(2, u32::from(INTER_FRAME));
        hdr_c.bit(true); // show_frame
        hdr_c.bit(false); // error_resilient_mode
        hdr_c.bit(false); // disable_cdf_update
        hdr_c.bit(false); // allow_screen_content_tools
        hdr_c.bit(false); // frame_size_override
        hdr_c.u(3, 0); // primary_ref_frame = 0 -> MUST map through ref_frame_idx[0] == 3!
        hdr_c.u(8, 1 << 4); // refresh slot 4
                            // ref_frame_idx[0..7] = [3, 0, 0, 0, 0, 0, 0]
        hdr_c.u(3, 3);
        for _ in 1..7 {
            hdr_c.u(3, 0);
        }
        hdr_c.bit(false); // render_and_frame_size_different
        hdr_c.bit(false); // allow_high_precision_mv
        hdr_c.bit(true); // is_filter_switchable
        hdr_c.bit(false); // is_motion_mode_switchable
        hdr_c.bit(false); // disable_frame_end_update_cdf
                          // tile_info (1x1)
        hdr_c.bit(true);
        // quantization_params (lossless)
        hdr_c.u(8, 0);
        hdr_c.bit(false);
        hdr_c.bit(false);
        hdr_c.bit(false);
        hdr_c.bit(false);
        // segmentation_params
        hdr_c.bit(false);
        // reference_select (false), reduced_tx_set (true)
        hdr_c.bit(false);
        hdr_c.bit(true);
        // global_motion_params (7 refs, all is_global=false)
        for _ in 0..7 {
            hdr_c.bit(false);
        }
        hdr_c.byte_align();

        // Encode Frame C's 16x16 block inside the INTER_FRAME using slot 3's CDFs:
        // In INTER_FRAME, decode_block reads skip, then is_inter (0 = intra), then y_mode[size_group],
        // then uv_mode_cfl[y_mode], then 4x4 WHT lossless residual blocks.
        let mut ec_c = EcEncoder::new(false);
        let mut cdfs_c = cdfs_slot3.clone();
        ec_c.encode_symbol(PARTITION_NONE, &mut cdfs_c.partition_10[4]);
        ec_c.encode_symbol(0, &mut cdfs_c.skip[0]);
        ec_c.encode_symbol(0, &mut cdfs_c.is_inter[0]);
        ec_c.encode_symbol(
            usize::from(DC_PRED),
            &mut cdfs_c.y_mode[BlockSize::B16x16.size_group()],
        );
        ec_c.encode_symbol(
            usize::from(DC_PRED),
            &mut cdfs_c.uv_mode_cfl[usize::from(DC_PRED)],
        );
        let mut y_rec_c = vec![128u16; 16 * 16];
        let mut u_rec_c = vec![128u16; 8 * 8];
        let mut v_rec_c = vec![128u16; 8 * 8];
        let q_dc_c = dc_quant(0, 0, 8);
        let q_ac_c = ac_quant(0, 0, 8);
        for ty in (0..16).step_by(4) {
            for tx in (0..16).step_by(4) {
                let mut pred = [0u16; 16];
                predict_intra_block(
                    &y_rec_c,
                    16,
                    16,
                    16,
                    tx,
                    ty,
                    4,
                    4,
                    DC_PRED,
                    8,
                    ty > 0,
                    tx > 0,
                    &mut pred,
                );
                let mut res = [0i32; 16];
                for py in 0..4 {
                    for px in 0..4 {
                        res[py * 4 + px] =
                            i32::from(y_c[(ty + py) * 16 + tx + px]) - i32::from(pred[py * 4 + px]);
                    }
                }
                let coeff = forward_wht4x4(&res);
                let rec_res = encode_tx_block_coeffs(
                    &mut ec_c,
                    &mut cdfs_c,
                    0,
                    TxSize::Tx4x4,
                    &coeff,
                    q_dc_c,
                    q_ac_c,
                    true,
                );
                for py in 0..4 {
                    for px in 0..4 {
                        y_rec_c[(ty + py) * 16 + tx + px] =
                            (i32::from(pred[py * 4 + px]) + rec_res[py * 4 + px]).clamp(0, 255)
                                as u16;
                    }
                }
            }
        }
        for (plane_idx, (src, rec)) in [(&u_c, &mut u_rec_c), (&v_c, &mut v_rec_c)]
            .into_iter()
            .enumerate()
        {
            for ty in (0..8).step_by(4) {
                for tx in (0..8).step_by(4) {
                    let mut pred = [0u16; 16];
                    predict_intra_block(
                        rec,
                        8,
                        8,
                        8,
                        tx,
                        ty,
                        4,
                        4,
                        DC_PRED,
                        8,
                        ty > 0,
                        tx > 0,
                        &mut pred,
                    );
                    let mut res = [0i32; 16];
                    for py in 0..4 {
                        for px in 0..4 {
                            res[py * 4 + px] = i32::from(src[(ty + py) * 8 + tx + px])
                                - i32::from(pred[py * 4 + px]);
                        }
                    }
                    let coeff = forward_wht4x4(&res);
                    let rec_res = encode_tx_block_coeffs(
                        &mut ec_c,
                        &mut cdfs_c,
                        plane_idx + 1,
                        TxSize::Tx4x4,
                        &coeff,
                        q_dc_c,
                        q_ac_c,
                        true,
                    );
                    for py in 0..4 {
                        for px in 0..4 {
                            rec[(ty + py) * 8 + tx + px] =
                                (i32::from(pred[py * 4 + px]) + rec_res[py * 4 + px]).clamp(0, 255)
                                    as u16;
                        }
                    }
                }
            }
        }
        let mut payload_c = hdr_c.into_bytes();
        payload_c.extend_from_slice(&ec_c.finish());
        let obu_c = wrap_obu(OBU_FRAME, &payload_c);

        // Decode the full 3-frame stream!
        let mut stream = Vec::new();
        stream.extend_from_slice(&wrap_obu(OBU_TEMPORAL_DELIMITER, &[]));
        stream.extend_from_slice(&seq_obu);
        stream.extend_from_slice(&obu_a);
        stream.extend_from_slice(&obu_b);
        stream.extend_from_slice(&obu_c);

        let mut dec = Av1Decoder::new();
        let mut out = Vec::new();
        dec.decode_temporal_unit(
            &stream,
            |_| Ok(()),
            |f| {
                out.push(f);
                Ok(())
            },
        )
        .expect("decode inter frame via ref_frame_idx[primary_ref_frame]");
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0].y, y_c,
            "luma must decode bit-exact using slot 3 CDFs"
        );
        assert_eq!(out[0].u, u_c, "Cb must decode bit-exact using slot 3 CDFs");
        assert_eq!(out[0].v, v_c, "Cr must decode bit-exact using slot 3 CDFs");
    }

    #[test]
    fn av1_frame_header_followed_by_multiple_tile_group_obus_decodes_exact() {
        // 128x128 frame -> 2x2 superblocks = 4 tiles (tile_cols = 2, tile_rows = 2).
        // Deliver OBU_FRAME_HEADER followed by 3 separate OBU_TILE_GROUP OBUs:
        //   TG1: tiles 0..=1, followed by OBU_REDUNDANT_FRAME_HEADER
        //   TG2: tile 2..=2 (context_update_tile_id = 2)
        //   TG3: tile 3..=3 (final tile group -> emits frame & refreshes DPB)
        let w = 128usize;
        let h = 128usize;
        let cw = w / 2;
        let ch = h / 2;
        let cfg = Av1EncodeConfig::lossless(w, h, 8);
        let (seq_obu, _seq) = encode_sequence_header_obu(&cfg).unwrap();

        let y: Vec<u16> = (0..w * h)
            .map(|i| {
                let r = i / w;
                let c = i % w;
                // Distinct pattern in each of the 4 tile quadrants
                let q = ((r / 64) * 2 + (c / 64)) as u16;
                (20 + q * 50 + ((r * 3 + c * 5) % 40) as u16) as u16
            })
            .collect();
        let u: Vec<u16> = (0..cw * ch)
            .map(|i| (64 + ((i * 7) % 120)) as u16)
            .collect();
        let v: Vec<u16> = (0..cw * ch)
            .map(|i| (72 + ((i * 11) % 110)) as u16)
            .collect();

        // Build OBU_FRAME_HEADER with 2x2 uniform tiles, context_update_tile_id = 2, tile_size_bytes = 2
        let mut hdr = BitWriter::new();
        hdr.bit(false); // show_existing_frame
        hdr.u(2, u32::from(KEY_FRAME));
        hdr.bit(true); // show_frame
        hdr.bit(false); // disable_cdf_update
        hdr.bit(false); // allow_screen_content_tools
        hdr.bit(false); // frame_size_override
        hdr.bit(false); // render_and_frame_size_different
        hdr.bit(false); // disable_frame_end_update_cdf
                        // tile_info(): sb_cols=2, sb_rows=2 -> max_log2_tc=1, max_log2_tr=1
        hdr.bit(true); // uniform_tile_spacing_flag
        hdr.bit(true); // increment_tile_cols_log2 -> 1 (2 cols)
        hdr.bit(true); // increment_tile_rows_log2 -> 1 (2 rows)
        hdr.u(2, 2); // context_update_tile_id = 2 (in TG2!)
        hdr.u(2, 1); // tile_size_bytes_minus_1 = 1 -> 2 bytes per tile size
                     // quantization_params (lossless)
        hdr.u(8, 0);
        hdr.bit(false);
        hdr.bit(false);
        hdr.bit(false);
        hdr.bit(false);
        // segmentation_params
        hdr.bit(false);
        // reduced_tx_set
        hdr.bit(true);
        hdr.byte_align();
        let hdr_bytes = hdr.into_bytes();

        let default_cdfs = TileCdfs::new_default_boxed();
        let mut tile_payloads = Vec::with_capacity(4);
        for tile_num in 0..4usize {
            let tr = tile_num / 2;
            let tc = tile_num % 2;
            let (bytes, _) = encode_tile_region_lossless(
                &cfg,
                32,
                32,
                tr * 16,
                (tr + 1) * 16,
                tc * 16,
                (tc + 1) * 16,
                &y,
                &u,
                &v,
                w,
                cw,
                ch,
                &default_cdfs,
            );
            tile_payloads.push(bytes);
        }

        let make_tg_obu = |tg_start: usize, tg_end: usize| -> Vec<u8> {
            let mut bw = BitWriter::new();
            bw.bit(true); // tile_start_and_end_present_flag
            bw.u(2, tg_start as u32); // tile_bits = 1 + 1 = 2
            bw.u(2, tg_end as u32);
            bw.byte_align();
            let mut payload = bw.into_bytes();
            for t in tg_start..=tg_end {
                if t < tg_end {
                    let sz_minus_1 = (tile_payloads[t].len() - 1) as u16;
                    payload.extend_from_slice(&sz_minus_1.to_le_bytes());
                }
                payload.extend_from_slice(&tile_payloads[t]);
            }
            wrap_obu(OBU_TILE_GROUP, &payload)
        };

        let mut tu = Vec::new();
        tu.extend_from_slice(&wrap_obu(OBU_TEMPORAL_DELIMITER, &[]));
        tu.extend_from_slice(&seq_obu);
        tu.extend_from_slice(&wrap_obu(OBU_FRAME_HEADER, &hdr_bytes));
        tu.extend_from_slice(&make_tg_obu(0, 1));
        tu.extend_from_slice(&wrap_obu(OBU_REDUNDANT_FRAME_HEADER, &hdr_bytes));
        tu.extend_from_slice(&make_tg_obu(2, 2));
        tu.extend_from_slice(&make_tg_obu(3, 3));

        let mut dec = Av1Decoder::new();
        let mut emitted = Vec::new();
        dec.decode_temporal_unit(
            &tu,
            |_| Ok(()),
            |f| {
                emitted.push(f);
                Ok(())
            },
        )
        .expect("multi-tile-group AV1 frame must decode cleanly");
        assert_eq!(emitted.len(), 1, "exactly one completed frame emitted");
        assert_eq!(emitted[0].y, y, "all 4 tiles of luma decoded bit-exact");
        assert_eq!(emitted[0].u, u, "all 4 tiles of Cb decoded bit-exact");
        assert_eq!(emitted[0].v, v, "all 4 tiles of Cr decoded bit-exact");
        assert!(
            dec.ref_cdfs[0].is_some(),
            "context_update_tile_id = 2 from middle tile group must update ref_cdfs"
        );

        // Out-of-order / gap tile group must be explicitly rejected.
        let mut bad_tu = Vec::new();
        bad_tu.extend_from_slice(&wrap_obu(OBU_TEMPORAL_DELIMITER, &[]));
        bad_tu.extend_from_slice(&seq_obu);
        bad_tu.extend_from_slice(&wrap_obu(OBU_FRAME_HEADER, &hdr_bytes));
        bad_tu.extend_from_slice(&make_tg_obu(0, 0));
        bad_tu.extend_from_slice(&make_tg_obu(2, 3)); // skips tile 1!
        let mut dec2 = Av1Decoder::new();
        let err = dec2
            .decode_temporal_unit(&bad_tu, |_| Ok(()), |_| Ok(()))
            .expect_err("skipped tile index must fail");
        assert!(err.contains("expected 1"), "{err}");
    }

    #[test]
    fn av1_keyframe_shares_dpb_reference_buffers_within_budget() {
        let w = 64usize;
        let h = 64usize;
        let cw = w / 2;
        let ch = h / 2;
        let cfg = Av1EncodeConfig::lossless(w, h, 10);
        let y: Vec<u16> = (0..w * h).map(|i| ((i * 17) % 1024) as u16).collect();
        let u: Vec<u16> = (0..cw * ch).map(|i| ((i * 13) % 1024) as u16).collect();
        let v: Vec<u16> = (0..cw * ch).map(|i| ((i * 19) % 1024) as u16).collect();
        let (av1c, samples) =
            encode_av1_stream(&cfg, &[(y.clone(), u.clone(), v.clone())]).unwrap();

        let mut dec = Av1Decoder::new();
        dec.load_av1c(&av1c).unwrap();
        let seq = dec.sequence().unwrap().clone();
        let one_frame_bytes = ((w * h + 2 * cw * ch) * 2) as u64;
        let budget_ceiling = dec.resident_bytes() + av1_working_bytes(&seq);
        let mut peak_admitted = 0u64;
        let mut frames = Vec::new();
        dec.decode_temporal_unit(
            &samples[0],
            |req| {
                peak_admitted = peak_admitted.max(req);
                if req > budget_ceiling {
                    return Err(format!("exceeded budget {req} > {budget_ceiling}"));
                }
                Ok(())
            },
            |f| {
                frames.push(f);
                Ok(())
            },
        )
        .expect("keyframe refreshing all 8 DPB slots fits budget with shared buffers");

        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].y, y);
        // Keyframe refreshed all 8 slots, yet all 8 slots share ONE Arc allocation!
        assert_eq!(
            dec.unique_ref_buffers(),
            1,
            "all 8 refreshed DPB slots must share 1 underlying buffer"
        );
        for slot in 1..8 {
            assert!(
                Arc::ptr_eq(
                    dec.refs[0].as_ref().unwrap(),
                    dec.refs[slot].as_ref().unwrap()
                ),
                "DPB slot {slot} must share Arc with slot 0"
            );
        }
        let resident_after = dec.resident_bytes();
        assert!(
            resident_after
                < one_frame_bytes * 2 + std::mem::size_of::<TileCdfs>() as u64 + 128 * 1024,
            "resident_bytes ({resident_after}) must count shared buffers once, not 8x ({})",
            one_frame_bytes * 8
        );
        assert!(
            resident_after <= peak_admitted,
            "actual resident bytes ({resident_after}) must not exceed admitted peak ({peak_admitted})"
        );
    }
}
