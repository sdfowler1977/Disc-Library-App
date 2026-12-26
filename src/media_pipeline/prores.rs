//! SMPTE RDD 36 ProRes 422 intraframe mezzanine codec (encoder + decoder) in pure Rust.
//!
//! Produces Premiere-ingest-ready 10-bit 4:2:2 intraframe streams for all four
//! ProRes 422 profiles (`apco` Proxy, `apcs` LT, `apcn` Standard, `apch` HQ),
//! with standard `icpf` frame headers, neutral encoder identifier (`dl00`),
//! slice index tables, 8x8 DCT quantization, and SMPTE RDD 36 hybrid
//! Golomb-Rice / Exponential-Golomb entropy coding.
//!
//! Zero `unsafe` code and zero external dependencies.

use std::f64::consts::PI;

pub type R<T> = Result<T, String>;

/// Neutral 4-byte encoder identifier carried in the ProRes frame header.
const ENCODER_ID: [u8; 4] = *b"dl00";

/// SMPTE RDD 36 first-DC codebook selector.
const FIRST_DC_CB: u8 = 0xB8;

/// SMPTE RDD 36 subsequent-DC codebook selector table.
const DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];

/// SMPTE RDD 36 AC run-length codebook selector table.
const RUN_TO_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29,
    0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];

/// SMPTE RDD 36 AC level codebook selector table.
const LEV_TO_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

/// SMPTE RDD 36 progressive 8x8 scan order.
const PROGRESSIVE_SCAN: [usize; 64] = [
     0,  1,  8,  9,  2,  3, 10, 11,
    16, 17, 24, 25, 18, 19, 26, 27,
     4,  5, 12, 20, 13,  6,  7, 14,
    21, 28, 29, 22, 15, 23, 30, 31,
    32, 33, 40, 48, 41, 34, 35, 42,
    49, 56, 57, 50, 43, 36, 37, 44,
    51, 58, 59, 52, 45, 38, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Standard SMPTE RDD 36 quantization matrices (raster order, 8x8).
const QMAT_PROXY: [u8; 64] = [
    4,  7,  9, 11, 13, 14, 15, 63,
    7,  7, 11, 12, 14, 15, 63, 63,
    9, 11, 13, 14, 15, 63, 63, 63,
   11, 11, 13, 14, 63, 63, 63, 63,
   11, 13, 14, 63, 63, 63, 63, 63,
   13, 14, 63, 63, 63, 63, 63, 63,
   13, 63, 63, 63, 63, 63, 63, 63,
   63, 63, 63, 63, 63, 63, 63, 63,
];

const QMAT_LT: [u8; 64] = [
    4,  5,  6,  7,  9, 11, 13, 15,
    5,  5,  7,  8, 11, 13, 15, 17,
    6,  7,  9, 11, 13, 15, 15, 17,
    7,  7,  9, 11, 13, 15, 17, 19,
    7,  9, 11, 13, 14, 16, 19, 23,
    9, 11, 13, 14, 16, 19, 23, 29,
    9, 11, 13, 15, 17, 21, 28, 35,
   11, 13, 16, 17, 21, 28, 35, 41,
];

const QMAT_STANDARD: [u8; 64] = [
    4,  4,  5,  5,  6,  7,  7,  9,
    4,  4,  5,  6,  7,  7,  9,  9,
    5,  5,  6,  7,  7,  9,  9, 10,
    5,  5,  6,  7,  7,  9,  9, 10,
    5,  6,  7,  7,  8,  9, 10, 12,
    6,  7,  7,  8,  9, 10, 12, 15,
    6,  7,  7,  9, 10, 11, 14, 17,
    7,  7,  9, 10, 11, 14, 17, 21,
];

const QMAT_HQ: [u8; 64] = [
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  5,
    4,  4,  4,  4,  4,  4,  5,  5,
    4,  4,  4,  4,  4,  5,  5,  6,
    4,  4,  4,  4,  5,  5,  6,  7,
    4,  4,  4,  4,  5,  6,  7,  7,
];

/// The four SMPTE RDD 36 ProRes 422 operating profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResProfile {
    /// ProRes 422 Proxy (`apco`).
    Proxy,
    /// ProRes 422 LT (`apcs`).
    Lt,
    /// ProRes 422 (`apcn`).
    Standard,
    /// ProRes 422 HQ (`apch`).
    Hq,
}

impl ProResProfile {
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Proxy => *b"apco",
            Self::Lt => *b"apcs",
            Self::Standard => *b"apcn",
            Self::Hq => *b"apch",
        }
    }

    pub fn from_fourcc(tag: &[u8; 4]) -> Option<Self> {
        match tag {
            b"apco" => Some(Self::Proxy),
            b"apcs" => Some(Self::Lt),
            b"apcn" => Some(Self::Standard),
            b"apch" => Some(Self::Hq),
            _ => None,
        }
    }

    /// True for any decodable ProRes FourCC (422 family + 4444 / 4444 XQ).
    pub fn is_prores_fourcc(tag: &[u8; 4]) -> bool {
        matches!(tag, b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" | b"ap4x")
    }

    pub const fn compressor_name(self) -> &'static str {
        match self {
            Self::Proxy => "ProRes 422 Proxy",
            Self::Lt => "ProRes 422 LT",
            Self::Standard => "ProRes 422",
            Self::Hq => "ProRes 422 HQ",
        }
    }

    pub const fn key(self) -> &'static str {
        match self {
            Self::Proxy => "prores_proxy",
            Self::Lt => "prores_lt",
            Self::Standard => "prores_422",
            Self::Hq => "prores_hq",
        }
    }

    pub const fn quant_matrix(self) -> &'static [u8; 64] {
        match self {
            Self::Proxy => &QMAT_PROXY,
            Self::Lt => &QMAT_LT,
            Self::Standard => &QMAT_STANDARD,
            Self::Hq => &QMAT_HQ,
        }
    }

    pub const fn default_qidx(self) -> u8 {
        match self {
            Self::Proxy => 16,
            Self::Lt => 10,
            Self::Standard => 6,
            Self::Hq => 3,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prores_proxy" | "prores-proxy" | "apco" => Some(Self::Proxy),
            "prores_lt" | "prores-lt" | "apcs" => Some(Self::Lt),
            "prores" | "prores_422" | "prores-422" | "prores422" | "apcn" => Some(Self::Standard),
            "prores_hq" | "prores-hq" | "prores_422_hq" | "prores422hq" | "apch" => Some(Self::Hq),
            _ => None,
        }
    }
}

/// Colour metadata written into every SMPTE RDD 36 frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProResColorInfo {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub interlace_mode: u8,
}

impl Default for ProResColorInfo {
    fn default() -> Self {
        Self {
            primaries: 1,
            transfer: 1,
            matrix: 1,
            interlace_mode: 0,
        }
    }
}

/// Resolve ITU-T H.273 matrix coefficients `(Kr, Kb)` for ProRes YCbCr conversion.
/// When `matrix == 2` (Unspecified) or `0` (not set in header), uses `fallback_matrix`
/// when provided and specified, otherwise derives BT.709 for HD/UHD (`>= 720p`) or BT.601 for SD.
pub fn resolve_prores_matrix(
    header_matrix: u8,
    fallback_matrix: Option<u8>,
    width: usize,
    height: usize,
) -> u8 {
    if header_matrix != 0 && header_matrix != 2 {
        return header_matrix;
    }
    if let Some(m) = fallback_matrix {
        if m != 0 && m != 2 {
            return m;
        }
    }
    if height >= 720 || width >= 1280 {
        1 // BT.709
    } else {
        6 // BT.601
    }
}

fn matrix_kr_kb(matrix: u8) -> (f64, f64) {
    match matrix {
        1 => (0.2126, 0.0722),  // ITU-R BT.709
        4 => (0.30, 0.11),      // FCC
        5 | 6 => (0.299, 0.114), // ITU-R BT.601 (BT.470BG / SMPTE 170M)
        7 => (0.212, 0.087),    // SMPTE 240M
        9 | 10 => (0.2627, 0.0593), // ITU-R BT.2020
        _ => (0.2126, 0.0722),
    }
}

/// Zero-allocation parsed SMPTE RDD 36 ProRes frame header for pre-decode
/// memory and dimension admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProResFrameHeader {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub bitstream_version: u8,
    pub alpha_channel_type: u8,
    pub color: ProResColorInfo,
    pub declared_size: usize,
}

/// Inspect a ProRes `icpf` frame header without allocating any decode buffers.
pub fn inspect_prores_header(frame: &[u8]) -> R<ProResFrameHeader> {
    if frame.len() < 28 {
        return Err("ProRes frame is too short".into());
    }
    let declared_size = u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize;
    if &frame[4..8] != b"icpf" {
        return Err("ProRes frame missing 'icpf' atom signature".into());
    }
    if declared_size > frame.len() || declared_size < 28 {
        return Err(format!(
            "ProRes frame declared size {declared_size} exceeds buffer {}",
            frame.len()
        ));
    }
    let hdr_size = u16::from_be_bytes(frame[8..10].try_into().unwrap()) as usize;
    if hdr_size < 20 || 8 + hdr_size > declared_size {
        return Err("ProRes frame header size out of bounds".into());
    }
    let bitstream_version = frame[11];
    let w = u16::from_be_bytes(frame[16..18].try_into().unwrap()) as usize;
    let h = u16::from_be_bytes(frame[18..20].try_into().unwrap()) as usize;
    if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
        return Err("ProRes frame has invalid dimensions".into());
    }
    let flags = frame[20];
    let chroma_format = (flags >> 6) & 3;
    if !matches!(chroma_format, 2 | 3) {
        return Err(format!("Unsupported ProRes chroma_format {chroma_format}"));
    }
    let interlace_mode = (flags >> 2) & 3;
    let color = ProResColorInfo {
        primaries: frame[22],
        transfer: frame[23],
        matrix: frame[24],
        interlace_mode,
    };
    let alpha_channel_type = frame[25] & 0x0f;
    Ok(ProResFrameHeader {
        width: w,
        height: h,
        chroma_format,
        bitstream_version,
        alpha_channel_type,
        color,
        declared_size,
    })
}

/// Compute the conservative peak heap bytes required to decode one ProRes frame
/// into 10/12-bit planes plus 16-bit RGBA and 8-bit RGB views.
pub fn prores_decode_working_bytes(hdr: &ProResFrameHeader) -> R<u64> {
    let pixels = (hdr.width as u64)
        .checked_mul(hdr.height as u64)
        .ok_or("ProRes frame dimensions overflow")?;
    let cw = if hdr.chroma_format == 3 {
        hdr.width as u64
    } else {
        (hdr.width / 2) as u64
    };
    let chroma_samples = cw
        .checked_mul(hdr.height as u64)
        .ok_or("ProRes chroma plane dimensions overflow")?;
    // y10 (2 B/px) + cb10 (2 B/ch) + cr10 (2 B/ch) + rgba16 (8 B/px) + rgb24 (3 B/px)
    let y_bytes = pixels.checked_mul(2).ok_or("ProRes luma plane overflow")?;
    let c_bytes = chroma_samples
        .checked_mul(4)
        .ok_or("ProRes chroma planes overflow")?;
    let rgb_bytes = pixels
        .checked_mul(11)
        .ok_or("ProRes RGB output size overflow")?;
    let mb_w = (hdr.width.div_ceil(16)) as u64;
    let mb_h = (hdr.height.div_ceil(16)) as u64;
    let slice_overhead = mb_w
        .saturating_mul(mb_h)
        .saturating_mul(std::mem::size_of::<usize>() as u64)
        .saturating_add(8 * 12 * 64 * 4);
    y_bytes
        .checked_add(c_bytes)
        .and_then(|n| n.checked_add(rgb_bytes))
        .and_then(|n| n.checked_add(slice_overhead))
        .ok_or_else(|| "ProRes working memory size overflows".into())
}

/// Map SMPTE RDD 36 quantization index `1..=224` to linear `qscale`.
pub fn qidx_to_qscale(qidx: u8) -> i32 {
    let idx = i32::from(qidx.clamp(1, 224));
    if idx <= 128 {
        idx
    } else {
        128 + (idx - 128) * 4
    }
}

/// Partition `mb_width` macroblocks into SMPTE RDD 36 slice widths (each a power of two <= `max_slice_mbs`).
fn slice_widths(mb_width: usize, log2_slice_mbs: u8) -> Vec<usize> {
    let max_w = 1usize << log2_slice_mbs.min(3);
    let mut out = Vec::new();
    let mut rem = mb_width;
    while rem >= max_w {
        out.push(max_w);
        rem -= max_w;
    }
    let mut w = max_w >> 1;
    while w > 0 && rem > 0 {
        if rem >= w {
            out.push(w);
            rem -= w;
        }
        w >>= 1;
    }
    out
}

/// Precomputed orthonormal 8x8 DCT-II cosine matrix (`c[k][n]`).
fn dct_cos_table() -> [[f64; 8]; 8] {
    let mut t = [[0.0f64; 8]; 8];
    for k in 0..8 {
        let alpha = if k == 0 {
            (1.0 / 8.0f64).sqrt()
        } else {
            (2.0 / 8.0f64).sqrt()
        };
        for n in 0..8 {
            t[k][n] = alpha * ((PI * (2 * n + 1) as f64 * k as f64) / 16.0).cos();
        }
    }
    t
}

/// Forward 8x8 DCT scaled by 8 (SMPTE RDD 36 10-bit coefficient domain).
fn fdct8x8(block: &[i16; 64], cos: &[[f64; 8]; 8]) -> [i32; 64] {
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for c in 0..8 {
                sum += f64::from(block[r * 8 + c]) * cos[u][c];
            }
            tmp[r * 8 + u] = sum;
        }
    }
    let mut out = [0i32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for r in 0..8 {
                sum += tmp[r * 8 + u] * cos[v][r];
            }
            // Scale by 8.0 so DC of constant `x` is `8 * x`.
            out[v * 8 + u] = (sum * 8.0).round() as i32;
        }
    }
    out
}

/// Inverse 8x8 DCT from the SMPTE RDD 36 coefficient domain back to 10-bit centered samples `[-512..511]`.
fn idct8x8(coeffs: &[i32; 64], cos: &[[f64; 8]; 8]) -> [i16; 64] {
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += f64::from(coeffs[v * 8 + u]) * cos[v][r];
            }
            tmp[r * 8 + u] = sum;
        }
    }
    let mut out = [0i16; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += tmp[r * 8 + u] * cos[u][c];
            }
            out[r * 8 + c] = (sum / 8.0).round().clamp(-512.0, 511.0) as i16;
        }
    }
    out
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    fn put_bit(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.bits_in_cur += 1;
        if self.bits_in_cur == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits_in_cur = 0;
        }
    }

    fn put_bits(&mut self, count: u32, value: u32) {
        for shift in (0..count).rev() {
            self.put_bit(((value >> shift) & 1) != 0);
        }
    }

    fn put_zeros(&mut self, count: u32) {
        for _ in 0..count {
            self.put_bit(false);
        }
    }

    /// Encode a non-negative integer using an SMPTE RDD 36 hybrid Golomb-Rice / Exp-Golomb codebook.
    fn put_codeword(&mut self, val: u32, codebook: u8) {
        let rice_order = u32::from(codebook >> 5);
        let exp_order = u32::from((codebook >> 2) & 7);
        let switch_bits = u32::from(codebook & 3);
        let rice_limit = (switch_bits + 1) << rice_order;
        if val < rice_limit {
            let q = val >> rice_order;
            self.put_zeros(q);
            self.put_bit(true);
            if rice_order > 0 {
                self.put_bits(rice_order, val & ((1 << rice_order) - 1));
            }
        } else {
            let adj = val - rice_limit + (1u32 << exp_order);
            let msb = 31 - adj.leading_zeros();
            let q = switch_bits + 1 + (msb - exp_order);
            self.put_zeros(q);
            self.put_bits(msb + 1, adj);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits_in_cur > 0 {
            self.cur <<= 8 - self.bits_in_cur;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn bits_left(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.bit_pos)
    }

    fn read_bit(&mut self) -> Option<bool> {
        if self.bit_pos >= self.data.len() * 8 {
            return None;
        }
        let byte = self.data[self.bit_pos >> 3];
        let bit = ((byte >> (7 - (self.bit_pos & 7))) & 1) != 0;
        self.bit_pos += 1;
        Some(bit)
    }

    fn read_bits(&mut self, count: u32) -> Option<u32> {
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | u32::from(self.read_bit()?);
        }
        Some(out)
    }

    fn read_codeword(&mut self, codebook: u8) -> Option<u32> {
        let rice_order = u32::from(codebook >> 5);
        let exp_order = u32::from((codebook >> 2) & 7);
        let switch_bits = u32::from(codebook & 3);
        let mut q = 0u32;
        loop {
            let bit = self.read_bit()?;
            if bit {
                break;
            }
            q += 1;
            if q > 30 {
                return None;
            }
        }
        if q <= switch_bits {
            let rem = if rice_order > 0 {
                self.read_bits(rice_order)?
            } else {
                0
            };
            Some((q << rice_order) + rem)
        } else {
            let extra = exp_order + (q - switch_bits - 1);
            let suffix = self.read_bits(extra)?;
            Some(((1u32 << extra) + suffix) - (1u32 << exp_order) + ((switch_bits + 1) << rice_order))
        }
    }
}

#[inline]
fn signed_to_code(v: i32) -> u32 {
    if v >= 0 {
        (v as u32) << 1
    } else {
        ((-v) as u32) * 2 - 1
    }
}

#[inline]
fn code_to_signed(code: u32) -> i32 {
    if code & 1 == 0 {
        (code >> 1) as i32
    } else {
        -(((code + 1) >> 1) as i32)
    }
}

/// Encode quantized blocks of one plane within a slice (DC DPCM + interleaved AC run/level).
fn encode_slice_plane(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let n = blocks.len();
    if n == 0 {
        return Vec::new();
    }

    // 1. DC coefficients (SMPTE RDD 36 §7.1.1.3)
    let first_dc = blocks[0][0];
    bw.put_codeword(signed_to_code(first_dc), FIRST_DC_CB);
    let mut prev_dc = first_dc;
    let mut prev_abs = 3u32;
    let mut sign = 1i32;
    for blk in &blocks[1..] {
        let diff = blk[0] - prev_dc;
        prev_dc = blk[0];
        let pred_diff = diff * sign;
        let code = if diff == 0 {
            0
        } else if pred_diff > 0 {
            (pred_diff as u32) << 1
        } else {
            ((-pred_diff) as u32) * 2 - 1
        };
        let cb = DC_CODEBOOK[(prev_abs as usize).min(6)];
        bw.put_codeword(code, cb);
        if code != 0 && (code & 1) != 0 {
            sign = -sign;
        }
        prev_abs = (code + 1) >> 1;
    }

    // 2. AC coefficients interleaved across all blocks in the slice (SMPTE RDD 36 §7.1.2)
    let mut prev_run = 4u32;
    let mut prev_level = 2u32;
    let mut run = 0u32;
    for &scan_idx in &PROGRESSIVE_SCAN[1..] {
        for blk in blocks {
            let coeff = blk[scan_idx];
            if coeff == 0 {
                run += 1;
            } else {
                let run_cb = RUN_TO_CB[(prev_run as usize).min(15)];
                bw.put_codeword(run, run_cb);
                prev_run = run;
                run = 0;

                let mag = coeff.unsigned_abs();
                let lev_cb = LEV_TO_CB[(prev_level as usize).min(9)];
                bw.put_codeword(mag - 1, lev_cb);
                bw.put_bit(coeff < 0);
                prev_level = mag;
            }
        }
    }

    bw.finish()
}

/// Decode quantized blocks of one plane within a slice.
fn decode_slice_plane(data: &[u8], num_blocks: usize) -> R<Vec<[i32; 64]>> {
    let mut blocks = vec![[0i32; 64]; num_blocks];
    if num_blocks == 0 {
        return Ok(blocks);
    }
    let mut br = BitReader::new(data);

    // 1. DC coefficients
    let first_code = br
        .read_codeword(FIRST_DC_CB)
        .ok_or("ProRes slice truncated in first DC coefficient")?;
    let mut prev_dc = code_to_signed(first_code);
    blocks[0][0] = prev_dc;
    let mut prev_abs = 3u32;
    let mut sign = 1i32;
    for blk in &mut blocks[1..] {
        let cb = DC_CODEBOOK[(prev_abs as usize).min(6)];
        let code = br
            .read_codeword(cb)
            .ok_or("ProRes slice truncated in DC difference")?;
        let diff = if code == 0 {
            0
        } else {
            if (code & 1) != 0 {
                sign = -sign;
            }
            sign * (((code + 1) >> 1) as i32)
        };
        prev_dc += diff;
        blk[0] = prev_dc;
        prev_abs = (code + 1) >> 1;
    }

    // 2. AC coefficients
    let mut prev_run = 4u32;
    let mut prev_level = 2u32;
    let total_ac = 63 * num_blocks;
    let mut pos = 0usize;
    while pos < total_ac && br.bits_left() >= 2 {
        let run_cb = RUN_TO_CB[(prev_run as usize).min(15)];
        let Some(run) = br.read_codeword(run_cb) else {
            break;
        };
        pos += run as usize;
        if pos >= total_ac {
            break;
        }
        let lev_cb = LEV_TO_CB[(prev_level as usize).min(9)];
        let Some(mag_m1) = br.read_codeword(lev_cb) else {
            break;
        };
        let Some(neg) = br.read_bit() else {
            break;
        };
        let mag = (mag_m1 + 1) as i32;
        let coeff = if neg { -mag } else { mag };
        let ac_rank = (pos / num_blocks) + 1;
        let blk_idx = pos % num_blocks;
        blocks[blk_idx][PROGRESSIVE_SCAN[ac_rank]] = coeff;
        prev_run = run;
        prev_level = mag as u32;
        pos += 1;
    }

    Ok(blocks)
}

/// Pure-Rust SMPTE RDD 36 ProRes 422 encoder.
pub struct ProResEncoder {
    pub width: usize,
    pub height: usize,
    pub profile: ProResProfile,
    pub qidx: u8,
    pub color: ProResColorInfo,
    cos: [[f64; 8]; 8],
    last_frame: Option<Vec<u8>>,
}

impl ProResEncoder {
    pub fn new(width: usize, height: usize, profile: ProResProfile) -> Self {
        Self {
            width,
            height,
            profile,
            qidx: profile.default_qidx(),
            color: ProResColorInfo::default(),
            cos: dct_cos_table(),
            last_frame: None,
        }
    }

    pub fn with_color(mut self, color: ProResColorInfo) -> Self {
        self.color = color;
        self
    }

    pub fn fourcc(&self) -> [u8; 4] {
        self.profile.fourcc()
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one 16-bit RGBA frame directly to 10-bit 4:2:2 ProRes without
    /// quantizing through an 8-bit intermediate buffer.
    pub fn encode_rgba16(&mut self, rgba16: &[[u16; 4]]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let expected = w.saturating_mul(h);
        if rgba16.len() < expected {
            return Err(format!(
                "ProRes RGBA16 buffer too short ({} < {expected})",
                rgba16.len()
            ));
        }
        let cw = w / 2;
        let resolved_matrix = resolve_prores_matrix(self.color.matrix, None, w, h);
        let (kr, kb) = matrix_kr_kb(resolved_matrix);
        let kg = 1.0 - kr - kb;
        let cb_div = 2.0 * (1.0 - kb);
        let cr_div = 2.0 * (1.0 - kr);
        let mut y10 = vec![64u16; w * h];
        let mut cb10 = vec![512u16; cw * h];
        let mut cr10 = vec![512u16; cw * h];
        let rgb_to_ycbcr = |r16: u16, g16: u16, b16: u16| -> (f64, f64, f64) {
            let r = f64::from(r16) / 65535.0;
            let g = f64::from(g16) / 65535.0;
            let b = f64::from(b16) / 65535.0;
            let yv = kr * r + kg * g + kb * b;
            let cb_f = (b - yv) / cb_div;
            let cr_f = (r - yv) / cr_div;
            (
                (64.0 + yv * 876.0).clamp(4.0, 1019.0),
                (512.0 + cb_f * 896.0).clamp(4.0, 1019.0),
                (512.0 + cr_f * 896.0).clamp(4.0, 1019.0),
            )
        };
        for row in 0..h {
            let r_off = row * w;
            let c_off = row * cw;
            for pair in 0..cw {
                let p0 = rgba16[r_off + pair * 2];
                let p1 = rgba16[r_off + pair * 2 + 1];
                let (y0, cb0, cr0) = rgb_to_ycbcr(p0[0], p0[1], p0[2]);
                let (y1, cb1, cr1) = rgb_to_ycbcr(p1[0], p1[1], p1[2]);
                y10[r_off + pair * 2] = y0.round() as u16;
                y10[r_off + pair * 2 + 1] = y1.round() as u16;
                cb10[c_off + pair] = ((cb0 + cb1) * 0.5).round() as u16;
                cr10[c_off + pair] = ((cr0 + cr1) * 0.5).round() as u16;
            }
        }
        let frame = self.encode_yuv422_10bit(&y10, &cb10, &cr10);
        self.last_frame = Some(frame.clone());
        Ok(frame)
    }

    /// Encode one 8-bit BGRA frame directly to 10-bit 4:2:2 ProRes.
    pub fn encode_bgra(&mut self, bgra: &[u8]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let expected = w.saturating_mul(h).saturating_mul(4);
        if bgra.len() < expected {
            return Err(format!(
                "ProRes BGRA buffer too short ({} < {expected})",
                bgra.len()
            ));
        }
        let mut rgba16 = Vec::with_capacity(w * h);
        for px in bgra[..expected].chunks_exact(4) {
            let r = u16::from(px[2]) * 257;
            let g = u16::from(px[1]) * 257;
            let b = u16::from(px[0]) * 257;
            let a = u16::from(px[3]) * 257;
            rgba16.push([r, g, b, a]);
        }
        self.encode_rgba16(&rgba16)
    }

    /// Encode one 8-bit planar YUV420p frame into a SMPTE RDD 36 ProRes 422 (`icpf`) frame,
    /// promoting 8-bit samples to 10-bit 4:2:2 cleanly.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        let mut y10 = vec![0u16; w * h];
        let mut cb10 = vec![512u16; cw * h];
        let mut cr10 = vec![512u16; cw * h];
        for i in 0..(w * h) {
            let s = u16::from(y[i]);
            y10[i] = (s << 2) | (s >> 6);
        }
        for row in 0..h {
            let c_row = (row / 2).min(ch.saturating_sub(1));
            for col in 0..cw {
                let u8s = u16::from(u[c_row * cw + col]);
                let v8s = u16::from(v[c_row * cw + col]);
                cb10[row * cw + col] = (u8s << 2) | (u8s >> 6);
                cr10[row * cw + col] = (v8s << 2) | (v8s >> 6);
            }
        }
        let frame = self.encode_yuv422_10bit(&y10, &cb10, &cr10);
        self.last_frame = Some(frame.clone());
        frame
    }

    /// Encode one 10-bit planar YUV422 frame (`y: w*h`, `cb/cr: (w/2)*h`, sample range `0..=1023`).
    pub fn encode_yuv422_10bit(&self, y: &[u16], cb: &[u16], cr: &[u16]) -> Vec<u8> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let log2_slice_mbs: u8 = if mb_w >= 8 { 3 } else if mb_w >= 4 { 2 } else if mb_w >= 2 { 1 } else { 0 };
        let row_slices = slice_widths(mb_w, log2_slice_mbs);
        let total_slices = row_slices.len() * mb_h;
        let qmat = self.profile.quant_matrix();
        let qidx = self.qidx.clamp(1, 224);
        let qscale = qidx_to_qscale(qidx);

        let sample_y = |px: usize, py: usize| -> i16 {
            let sx = px.min(w - 1);
            let sy = py.min(h - 1);
            (y[sy * w + sx].min(1023) as i16) - 512
        };
        let sample_c = |plane: &[u16], px: usize, py: usize| -> i16 {
            let sx = px.min(cw - 1);
            let sy = py.min(h - 1);
            (plane[sy * cw + sx].min(1023) as i16) - 512
        };

        let quantize_block = |raw: &[i16; 64]| -> [i32; 64] {
            let dct = fdct8x8(raw, &self.cos);
            let mut q = [0i32; 64];
            for i in 0..64 {
                let step = (i32::from(qmat[i]) * qscale).max(1);
                let num = dct[i] * 4;
                q[i] = if num >= 0 {
                    (num + step / 2) / step
                } else {
                    (num - step / 2) / step
                };
            }
            q
        };

        let mut encoded_slices: Vec<Vec<u8>> = Vec::with_capacity(total_slices);
        for mb_y in 0..mb_h {
            let mut mb_x = 0usize;
            for &sw in &row_slices {
                let mut y_blocks = Vec::with_capacity(sw * 4);
                let mut cb_blocks = Vec::with_capacity(sw * 2);
                let mut cr_blocks = Vec::with_capacity(sw * 2);

                for dm in 0..sw {
                    let bx = (mb_x + dm) * 16;
                    let by = mb_y * 16;
                    // 4 luma 8x8 blocks per macroblock: TL, TR, BL, BR
                    for &(ox, oy) in &[(0, 0), (8, 0), (0, 8), (8, 8)] {
                        let mut blk = [0i16; 64];
                        for r in 0..8 {
                            for c in 0..8 {
                                blk[r * 8 + c] = sample_y(bx + ox + c, by + oy + r);
                            }
                        }
                        y_blocks.push(quantize_block(&blk));
                    }
                    // 2 chroma 8x8 blocks per macroblock for 4:2:2: Top, Bottom
                    let cbx = (mb_x + dm) * 8;
                    for &oy in &[0usize, 8usize] {
                        let mut blk_u = [0i16; 64];
                        let mut blk_v = [0i16; 64];
                        for r in 0..8 {
                            for c in 0..8 {
                                blk_u[r * 8 + c] = sample_c(cb, cbx + c, by + oy + r);
                                blk_v[r * 8 + c] = sample_c(cr, cbx + c, by + oy + r);
                            }
                        }
                        cb_blocks.push(quantize_block(&blk_u));
                        cr_blocks.push(quantize_block(&blk_v));
                    }
                }

                let y_bytes = encode_slice_plane(&y_blocks);
                let cb_bytes = encode_slice_plane(&cb_blocks);
                let cr_bytes = encode_slice_plane(&cr_blocks);

                let mut slice = Vec::with_capacity(6 + y_bytes.len() + cb_bytes.len() + cr_bytes.len());
                slice.push(6 << 3); // slice_header_size = 6 bytes
                slice.push(qidx);
                slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&(cb_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&y_bytes);
                slice.extend_from_slice(&cb_bytes);
                slice.extend_from_slice(&cr_bytes);
                encoded_slices.push(slice);

                mb_x += sw;
            }
        }

        // Frame header (148 bytes: 20 fixed + 64 luma qmat + 64 chroma qmat)
        let frame_hdr_size: u16 = 148;
        let pic_hdr_size: usize = 8;
        let slice_index_bytes = total_slices * 2;
        let slice_payload_bytes: usize = encoded_slices.iter().map(Vec::len).sum();
        let picture_size = (pic_hdr_size + slice_index_bytes + slice_payload_bytes) as u32;
        let frame_size = (8 + usize::from(frame_hdr_size) + picture_size as usize) as u32;

        let mut out = Vec::with_capacity(frame_size as usize);
        // Frame container atom
        out.extend_from_slice(&frame_size.to_be_bytes());
        out.extend_from_slice(b"icpf");
        // Frame header
        out.extend_from_slice(&frame_hdr_size.to_be_bytes());
        out.push(0); // reserved
        out.push(0); // bitstream_version = 0 (ProRes 422)
        out.extend_from_slice(&ENCODER_ID);
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push((2u8 << 6) | ((self.color.interlace_mode & 3) << 2)); // chroma_format = 4:2:2
        out.push(0); // aspect_ratio / frame_rate code
        out.push(self.color.primaries);
        out.push(self.color.transfer);
        out.push(self.color.matrix);
        out.push(0); // source_format=0, alpha_channel_type=0
        out.push(0); // reserved
        out.push(0x03); // load_luma_quant_matrix=1, load_chroma_quant_matrix=1
        out.extend_from_slice(qmat);
        out.extend_from_slice(qmat);
        // Picture header
        out.push((pic_hdr_size as u8) << 3);
        out.extend_from_slice(&picture_size.to_be_bytes());
        out.extend_from_slice(&(total_slices as u16).to_be_bytes());
        out.push(log2_slice_mbs << 4);
        // Slice index table
        for slice in &encoded_slices {
            out.extend_from_slice(&(slice.len() as u16).to_be_bytes());
        }
        // Slice payloads
        for slice in &encoded_slices {
            out.extend_from_slice(slice);
        }
        out
    }
}

/// Decoded SMPTE RDD 36 ProRes 422 / 4444 frame.
#[derive(Clone, Debug)]
pub struct DecodedProResFrame {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub color: ProResColorInfo,
    pub y10: Vec<u16>,
    pub cb10: Vec<u16>,
    pub cr10: Vec<u16>,
}

impl DecodedProResFrame {
    /// Convert 10-bit 4:2:2 / 4:4:4 decoded planes to 8-bit 4:2:0 for PSNR / comparison tests.
    pub fn to_yuv420p_8bit(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        let src_cw = if self.chroma_format == 3 { w } else { cw };
        let y8: Vec<u8> = self.y10.iter().map(|&v| ((v + 2) >> 2).min(255) as u8).collect();
        let mut u8v = vec![128u8; cw * ch];
        let mut v8v = vec![128u8; cw * ch];
        for r in 0..ch {
            let r0 = (r * 2).min(h - 1);
            let r1 = (r * 2 + 1).min(h - 1);
            for c in 0..cw {
                let sc = if self.chroma_format == 3 { (c * 2).min(w - 1) } else { c };
                let u_avg = (u32::from(self.cb10[r0 * src_cw + sc]) + u32::from(self.cb10[r1 * src_cw + sc]) + 1) / 2;
                let v_avg = (u32::from(self.cr10[r0 * src_cw + sc]) + u32::from(self.cr10[r1 * src_cw + sc]) + 1) / 2;
                u8v[r * cw + c] = ((u_avg + 2) >> 2).min(255) as u8;
                v8v[r * cw + c] = ((v_avg + 2) >> 2).min(255) as u8;
            }
        }
        (y8, u8v, v8v)
    }
}

/// Decoded SMPTE RDD 36 ProRes 422 / 4444 frame preserving full 10-bit/12-bit planes and
/// 16-bit RGBA pixels (alongside an 8-bit RGB preview view).
#[derive(Clone, Debug)]
pub struct DecodedProResFrame16 {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub resolved_matrix: u8,
    pub color: ProResColorInfo,
    pub y10: Vec<u16>,
    pub cb10: Vec<u16>,
    pub cr10: Vec<u16>,
    pub rgb24: Vec<u8>,
    pub rgba16: Vec<[u16; 4]>,
}

/// Decode one SMPTE RDD 36 ProRes 422 / 4444 frame directly into 10-bit planes and
/// 16-bit RGBA without quantizing through an 8-bit intermediate.
pub fn decode_frame_rgba16(data: &[u8]) -> R<DecodedProResFrame16> {
    decode_frame_rgba16_with_color(data, None)
}

/// Decode one SMPTE RDD 36 ProRes frame honoring its frame-header colour matrix
/// (or `fallback_matrix` from container `colr`/`Colour` metadata when header matrix is unspecified).
pub fn decode_frame_rgba16_with_color(
    data: &[u8],
    fallback_matrix: Option<u8>,
) -> R<DecodedProResFrame16> {
    let dec = decode_prores_frame(data)?;
    let w = dec.width;
    let h = dec.height;
    let is_444 = dec.chroma_format == 3;
    let cw = if is_444 { w } else { w / 2 };
    let resolved_matrix = resolve_prores_matrix(dec.color.matrix, fallback_matrix, w, h);
    let (kr, kb) = matrix_kr_kb(resolved_matrix);
    let kg = 1.0 - kr - kb;
    let r_cr = 2.0 * (1.0 - kr);
    let g_cb = 2.0 * kb * (1.0 - kb) / kg;
    let g_cr = 2.0 * kr * (1.0 - kr) / kg;
    let b_cb = 2.0 * (1.0 - kb);
    let mut rgba16 = vec![[0u16, 0, 0, u16::MAX]; w * h];
    let mut rgb24 = vec![0u8; w * h * 3];
    for row in 0..h {
        let r_off = row * w;
        let c_off = row * cw;
        for col in 0..w {
            let y_f = (f64::from(dec.y10[r_off + col]) - 64.0) / 876.0;
            let c_idx = if is_444 {
                col
            } else {
                (col / 2).min(cw.saturating_sub(1))
            };
            let cb_f = (f64::from(dec.cb10[c_off + c_idx]) - 512.0) / 896.0;
            let cr_f = (f64::from(dec.cr10[c_off + c_idx]) - 512.0) / 896.0;
            let (r, g, b) = (
                (y_f + r_cr * cr_f).clamp(0.0, 1.0),
                (y_f - g_cb * cb_f - g_cr * cr_f).clamp(0.0, 1.0),
                (y_f + b_cb * cb_f).clamp(0.0, 1.0),
            );
            let r16 = (r * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let g16 = (g * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let b16 = (b * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let idx = r_off + col;
            rgba16[idx] = [r16, g16, b16, u16::MAX];
            rgb24[idx * 3] = ((u32::from(r16) * 255 + 32768) / 65535) as u8;
            rgb24[idx * 3 + 1] = ((u32::from(g16) * 255 + 32768) / 65535) as u8;
            rgb24[idx * 3 + 2] = ((u32::from(b16) * 255 + 32768) / 65535) as u8;
        }
    }
    Ok(DecodedProResFrame16 {
        width: w,
        height: h,
        chroma_format: dec.chroma_format,
        resolved_matrix,
        color: dec.color,
        y10: dec.y10,
        cb10: dec.cb10,
        cr10: dec.cr10,
        rgb24,
        rgba16,
    })
}

/// Decode one SMPTE RDD 36 ProRes 422 / 4444 frame into an RGB view (and 16-bit RGBA).
pub fn decode_frame_rgb24(data: &[u8]) -> R<DecodedProResFrame16> {
    decode_frame_rgba16(data)
}

/// Pure-Rust SMPTE RDD 36 ProRes 422 / 4444 decoder (verifies frame container, headers, slices, and pixels).
pub fn decode_prores_frame(frame: &[u8]) -> R<DecodedProResFrame> {
    let hdr = inspect_prores_header(frame)?;
    let declared_size = hdr.declared_size;
    let hdr_size = u16::from_be_bytes(frame[8..10].try_into().unwrap()) as usize;
    let w = hdr.width;
    let h = hdr.height;
    let chroma_format = hdr.chroma_format;
    let is_444 = chroma_format == 3;
    let color = hdr.color;
    let qflags = frame[27];
    let mut off = 28usize;
    let luma_qmat: [u8; 64] = if (qflags & 0x02) != 0 {
        if off + 64 > 8 + hdr_size {
            return Err("ProRes frame truncated in luma quantization matrix".into());
        }
        let mut m = [4u8; 64];
        m.copy_from_slice(&frame[off..off + 64]);
        off += 64;
        m
    } else {
        [4u8; 64]
    };
    let chroma_qmat: [u8; 64] = if (qflags & 0x01) != 0 {
        if off + 64 > 8 + hdr_size {
            return Err("ProRes frame truncated in chroma quantization matrix".into());
        }
        let mut m = [4u8; 64];
        m.copy_from_slice(&frame[off..off + 64]);
        m
    } else {
        luma_qmat
    };

    let pic_off = 8 + hdr_size;
    if pic_off + 8 > declared_size {
        return Err("ProRes frame truncated in picture header".into());
    }
    let pic_hdr_size = (frame[pic_off] >> 3) as usize;
    let total_slices = u16::from_be_bytes(frame[pic_off + 5..pic_off + 7].try_into().unwrap()) as usize;
    let log2_slice_mbs = frame[pic_off + 7] >> 4;
    let idx_off = pic_off + pic_hdr_size;
    if idx_off + total_slices * 2 > declared_size {
        return Err("ProRes frame truncated in slice index table".into());
    }
    let mut slice_sizes = Vec::with_capacity(total_slices);
    for i in 0..total_slices {
        let sz = u16::from_be_bytes(frame[idx_off + i * 2..idx_off + i * 2 + 2].try_into().unwrap()) as usize;
        slice_sizes.push(sz);
    }

    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let row_slices = slice_widths(mb_w, log2_slice_mbs);
    if row_slices.len() * mb_h != total_slices {
        return Err("ProRes slice count does not match frame macroblock grid".into());
    }

    let cw = if is_444 { w } else { w / 2 };
    let mut y10 = vec![0u16; w * h];
    let mut cb10 = vec![512u16; cw * h];
    let mut cr10 = vec![512u16; cw * h];
    let cos = dct_cos_table();

    let mut cur = idx_off + total_slices * 2;
    let mut slice_idx = 0usize;
    for mb_y in 0..mb_h {
        let mut mb_x = 0usize;
        for &sw in &row_slices {
            let sz = slice_sizes[slice_idx];
            slice_idx += 1;
            if cur + sz > declared_size || sz < 6 {
                return Err("ProRes slice payload out of bounds".into());
            }
            let s = &frame[cur..cur + sz];
            cur += sz;
            let sh_size = (s[0] >> 3) as usize;
            let qscale = qidx_to_qscale(s[1]);
            let y_len = u16::from_be_bytes(s[2..4].try_into().unwrap()) as usize;
            let cb_len = u16::from_be_bytes(s[4..6].try_into().unwrap()) as usize;
            let cr_len = if sh_size >= 8 {
                u16::from_be_bytes(s[6..8].try_into().unwrap()) as usize
            } else {
                sz.saturating_sub(sh_size + y_len + cb_len)
            };
            if sh_size + y_len + cb_len + cr_len > sz {
                return Err("ProRes slice component sizes overflow slice".into());
            }
            let y_data = &s[sh_size..sh_size + y_len];
            let cb_data = &s[sh_size + y_len..sh_size + y_len + cb_len];
            let cr_data = &s[sh_size + y_len + cb_len..sh_size + y_len + cb_len + cr_len];

            let c_blocks_per_mb = if is_444 { 4 } else { 2 };
            let y_qblocks = decode_slice_plane(y_data, sw * 4)?;
            let cb_qblocks = decode_slice_plane(cb_data, sw * c_blocks_per_mb)?;
            let cr_qblocks = decode_slice_plane(cr_data, sw * c_blocks_per_mb)?;

            let dequant_idct = |qb: &[i32; 64], qmat: &[u8; 64]| -> [i16; 64] {
                let mut dct = [0i32; 64];
                for i in 0..64 {
                    dct[i] = (qb[i] * i32::from(qmat[i]) * qscale) / 4;
                }
                idct8x8(&dct, &cos)
            };

            for dm in 0..sw {
                let bx = (mb_x + dm) * 16;
                let by = mb_y * 16;
                for (bi, &(ox, oy)) in [(0, 0), (8, 0), (0, 8), (8, 8)].iter().enumerate() {
                    let pixels = dequant_idct(&y_qblocks[dm * 4 + bi], &luma_qmat);
                    for r in 0..8 {
                        let py = by + oy + r;
                        if py >= h {
                            continue;
                        }
                        for c in 0..8 {
                            let px = bx + ox + c;
                            if px >= w {
                                continue;
                            }
                            y10[py * w + px] = (pixels[r * 8 + c] + 512).clamp(0, 1023) as u16;
                        }
                    }
                }
                if is_444 {
                    for (bi, &(ox, oy)) in [(0, 0), (8, 0), (0, 8), (8, 8)].iter().enumerate() {
                        let u_px = dequant_idct(&cb_qblocks[dm * 4 + bi], &chroma_qmat);
                        let v_px = dequant_idct(&cr_qblocks[dm * 4 + bi], &chroma_qmat);
                        for r in 0..8 {
                            let py = by + oy + r;
                            if py >= h {
                                continue;
                            }
                            for c in 0..8 {
                                let px = bx + ox + c;
                                if px >= cw {
                                    continue;
                                }
                                cb10[py * cw + px] = (u_px[r * 8 + c] + 512).clamp(0, 1023) as u16;
                                cr10[py * cw + px] = (v_px[r * 8 + c] + 512).clamp(0, 1023) as u16;
                            }
                        }
                    }
                } else {
                    let cbx = (mb_x + dm) * 8;
                    for (bi, &oy) in [0usize, 8usize].iter().enumerate() {
                        let u_px = dequant_idct(&cb_qblocks[dm * 2 + bi], &chroma_qmat);
                        let v_px = dequant_idct(&cr_qblocks[dm * 2 + bi], &chroma_qmat);
                        for r in 0..8 {
                            let py = by + oy + r;
                            if py >= h {
                                continue;
                            }
                            for c in 0..8 {
                                let px = cbx + c;
                                if px >= cw {
                                    continue;
                                }
                                cb10[py * cw + px] = (u_px[r * 8 + c] + 512).clamp(0, 1023) as u16;
                                cr10[py * cw + px] = (v_px[r * 8 + c] + 512).clamp(0, 1023) as u16;
                            }
                        }
                    }
                }
            }
            mb_x += sw;
        }
    }

    Ok(DecodedProResFrame {
        width: w,
        height: h,
        chroma_format,
        color,
        y10,
        cb10,
        cr10,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codeword_round_trips_every_codebook_and_range() {
        let codebooks = [FIRST_DC_CB, 0x04, 0x05, 0x06, 0x0A, 0x28, 0x29, 0x4C, 0x4D, 0x70];
        let values = [0u32, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 63, 128, 511, 2048, 8191];
        for cb in codebooks {
            let mut bw = BitWriter::new();
            for &v in &values {
                bw.put_codeword(v, cb);
            }
            let bytes = bw.finish();
            let mut br = BitReader::new(&bytes);
            for &v in &values {
                assert_eq!(br.read_codeword(cb), Some(v), "cb=0x{cb:02X} val={v}");
            }
        }
    }

    #[test]
    fn prores_422_profiles_encode_and_decode_with_high_fidelity() {
        let (w, h) = (64usize, 48usize);
        let mut y = vec![0u8; w * h];
        let mut u = vec![128u8; (w / 2) * (h / 2)];
        let mut v = vec![128u8; (w / 2) * (h / 2)];
        for r in 0..h {
            for c in 0..w {
                y[r * w + c] = (32 + ((c * 3 + r * 2) % 192)) as u8;
            }
        }
        for r in 0..(h / 2) {
            for c in 0..(w / 2) {
                u[r * (w / 2) + c] = (96 + ((c * 2) % 64)) as u8;
                v[r * (w / 2) + c] = (144 - ((r * 2) % 48)) as u8;
            }
        }

        for profile in [
            ProResProfile::Proxy,
            ProResProfile::Lt,
            ProResProfile::Standard,
            ProResProfile::Hq,
        ] {
            let mut enc = ProResEncoder::new(w, h, profile);
            let packet = enc.encode_yuv420p(&y, &u, &v);
            assert_eq!(&packet[4..8], b"icpf");
            let dec = decode_prores_frame(&packet).expect("prores decode");
            assert_eq!((dec.width, dec.height), (w, h));
            let (dy, _, _) = dec.to_yuv420p_8bit();
            let mse: f64 = y
                .iter()
                .zip(dy.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / (w * h) as f64;
            let psnr = if mse == 0.0 {
                99.0
            } else {
                10.0 * (255.0 * 255.0 / mse).log10()
            };
            let floor = match profile {
                ProResProfile::Hq => 40.0,
                ProResProfile::Standard => 36.0,
                ProResProfile::Lt => 33.0,
                ProResProfile::Proxy => 28.0,
            };
            assert!(
                psnr >= floor,
                "ProRes {:?} PSNR {:.2} dB below {:.1} dB floor",
                profile,
                psnr,
                floor
            );
        }
    }

    #[test]
    fn prores_hq_rgba16_preserves_sub_8bit_10bit_precision() {
        let (w, h) = (32usize, 16usize);
        let mut enc = ProResEncoder::new(w, h, ProResProfile::Hq);
        // Both 32770 and 33020 map to 8-bit 128, but differ by ~3 steps in 10-bit Y.
        let mut frame = vec![[32770u16, 32770, 32770, 65535]; w * h];
        for r in 0..h {
            for c in (w / 2)..w {
                frame[r * w + c] = [33020, 33020, 33020, 65535];
            }
        }
        let au = enc.encode_rgba16(&frame).expect("encode_rgba16");
        let dec = decode_frame_rgba16(&au).expect("decode_frame_rgba16");
        let left_y = dec.y10[4 * w + 4];
        let right_y = dec.y10[4 * w + (w - 4)];
        assert!(
            right_y > left_y,
            "10-bit ProRes HQ must preserve sub-8-bit luminance step: left={left_y}, right={right_y}"
        );
    }

    #[test]
    fn prores_header_inspection_working_bytes_and_bt601_bt709_bt2020_matrices() {
        let (w, h) = (32usize, 16usize);
        // Saturated teal/greenish YUV where BT.601 vs BT.709 vs BT.2020 produce visibly distinct RGB!
        let y = vec![145u8; w * h];
        let u = vec![54u8; (w / 2) * (h / 2)];
        let v = vec![34u8; (w / 2) * (h / 2)];

        let mut packets = Vec::new();
        for (prim, trc, mat) in [(6u8, 6u8, 6u8), (1, 1, 1), (9, 14, 9)] {
            let mut enc = ProResEncoder::new(w, h, ProResProfile::Hq).with_color(ProResColorInfo {
                primaries: prim,
                transfer: trc,
                matrix: mat,
                interlace_mode: 0,
            });
            packets.push((mat, enc.encode_yuv420p(&y, &u, &v)));
        }

        let mut decoded_rgb = Vec::new();
        for (mat, packet) in &packets {
            let hdr = inspect_prores_header(packet).expect("inspect header");
            assert_eq!((hdr.width, hdr.height, hdr.color.matrix), (w, h, *mat));
            let work = prores_decode_working_bytes(&hdr).expect("working bytes");
            assert!(
                work >= (w * h * 15) as u64,
                "working bytes {work} must account for y10/cb10/cr10 + rgb24 + rgba16"
            );
            let dec = decode_frame_rgba16_with_color(packet, None).expect("decode with color");
            assert_eq!(dec.resolved_matrix, *mat);
            let px = dec.rgba16[4 * w + 4];
            decoded_rgb.push((*mat, px));
        }
        // Green channel must differ distinctly across BT.601 vs BT.709 vs BT.2020
        assert_ne!(decoded_rgb[0].1[1], decoded_rgb[1].1[1], "BT.601 vs BT.709 green must differ");
        assert_ne!(decoded_rgb[1].1[1], decoded_rgb[2].1[1], "BT.709 vs BT.2020 green must differ");

        // Unspecified header matrix (2) must honor container fallback matrix (9 = BT.2020).
        let mut enc_unspec =
            ProResEncoder::new(w, h, ProResProfile::Hq).with_color(ProResColorInfo {
                primaries: 2,
                transfer: 2,
                matrix: 2,
                interlace_mode: 0,
            });
        let unspec_pkt = enc_unspec.encode_yuv420p(&y, &u, &v);
        let dec_fallback = decode_frame_rgba16_with_color(&unspec_pkt, Some(9)).unwrap();
        assert_eq!(dec_fallback.resolved_matrix, 9);
        assert_eq!(dec_fallback.rgba16[4 * w + 4], decoded_rgb[2].1);
    }
}
