//! Pure-Rust Edit-Ready Mezzanine / Intraframe Codecs (Apple ProRes 422/4444
//! per SMPTE RDD 36, SMPTE VC-3 DNxHD/DNxHR `AVdn`, and broadcast uncompressed
//! pixel formats `v210`, `2vuy`/`UYVY`, `yuvs`/`YUY2`, `r210`, `b64a`/`raw`).
//!
//! Used both by the preview viewport decoder (`preview_media_io`) for full
//! 10/12/16-bit ingest inspection and by the recording/conversion pipeline
//! (`container_recording`) for edit-ready mezzanine output.
//!
//! 100% pure Rust, zero `unsafe`, zero external libraries or binaries (R1).

use std::f64::consts::PI;

/// Decoded mezzanine frame in full 16-bit RGBA precision with preserved color metadata.
#[derive(Clone, Debug)]
pub struct DecodedMezzanineFrame {
    pub width: u32,
    pub height: u32,
    pub rgba16: Vec<u16>,
    pub bit_depth: u8,
    pub has_alpha: bool,
    pub codec: String,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full_range: bool,
    pub interlaced: bool,
}

/// Apple ProRes (SMPTE RDD 36) profile selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResProfile {
    /// ProRes 422 Proxy (`apco`, 10-bit 4:2:2).
    Proxy,
    /// ProRes 422 LT (`apcs`, 10-bit 4:2:2).
    Lt,
    /// ProRes 422 Standard (`apcn`, 10-bit 4:2:2).
    Standard,
    /// ProRes 422 HQ (`apch`, 10-bit 4:2:2).
    Hq,
    /// ProRes 4444 (`ap4h`, 10/12-bit 4:4:4 + optional 16-bit alpha).
    Yuv4444,
    /// ProRes 4444 XQ (`ap4x`, 12-bit 4:4:4 + optional 16-bit alpha).
    Yuv4444Xq,
}

impl ProResProfile {
    pub fn from_fourcc(code: &[u8; 4]) -> Option<Self> {
        match code {
            b"apco" => Some(Self::Proxy),
            b"apcs" => Some(Self::Lt),
            b"apcn" => Some(Self::Standard),
            b"apch" => Some(Self::Hq),
            b"ap4h" => Some(Self::Yuv4444),
            b"ap4x" => Some(Self::Yuv4444Xq),
            _ => None,
        }
    }

    pub fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Proxy => *b"apco",
            Self::Lt => *b"apcs",
            Self::Standard => *b"apcn",
            Self::Hq => *b"apch",
            Self::Yuv4444 => *b"ap4h",
            Self::Yuv4444Xq => *b"ap4x",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Proxy => "prores_proxy",
            Self::Lt => "prores_lt",
            Self::Standard => "prores_422",
            Self::Hq => "prores_hq",
            Self::Yuv4444 => "prores_4444",
            Self::Yuv4444Xq => "prores_4444_xq",
        }
    }

    pub fn is_444(self) -> bool {
        matches!(self, Self::Yuv4444 | Self::Yuv4444Xq)
    }

    pub fn default_qscale(self) -> u8 {
        match self {
            Self::Proxy => 24,
            Self::Lt => 14,
            Self::Standard => 8,
            Self::Hq => 4,
            Self::Yuv4444 => 4,
            Self::Yuv4444Xq => 2,
        }
    }

    pub fn bit_depth(self) -> u8 {
        match self {
            Self::Yuv4444Xq => 12,
            _ => 10,
        }
    }

    /// Neutral codec key string.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Proxy => "prores_proxy",
            Self::Lt => "prores_lt",
            Self::Standard => "prores",
            Self::Hq => "prores_hq",
            Self::Yuv4444 => "prores_4444",
            Self::Yuv4444Xq => "prores_4444_xq",
        }
    }

    /// Neutral QuickTime stsd compressor name (up to 31 ASCII bytes).
    pub const fn compressor_name(self) -> &'static str {
        match self {
            Self::Proxy => "ProRes 422 Proxy",
            Self::Lt => "ProRes 422 LT",
            Self::Standard => "ProRes 422",
            Self::Hq => "ProRes 422 HQ",
            Self::Yuv4444 => "ProRes 4444",
            Self::Yuv4444Xq => "ProRes 4444 XQ",
        }
    }

    /// Standard 8x8 luma quantization matrix (SMPTE RDD 36).
    pub const fn luma_qmat(self) -> [u8; 64] {
        match self {
            Self::Proxy => [
                4, 7, 9, 11, 13, 14, 15, 63,
                7, 7, 11, 12, 14, 15, 63, 63,
                9, 11, 13, 14, 15, 63, 63, 63,
                11, 11, 13, 14, 63, 63, 63, 63,
                11, 13, 14, 63, 63, 63, 63, 63,
                13, 14, 63, 63, 63, 63, 63, 63,
                13, 63, 63, 63, 63, 63, 63, 63,
                63, 63, 63, 63, 63, 63, 63, 63,
            ],
            Self::Lt => [
                4, 5, 6, 7, 9, 11, 13, 15,
                5, 5, 7, 8, 11, 13, 15, 17,
                6, 7, 9, 11, 13, 15, 15, 17,
                7, 7, 9, 11, 13, 15, 17, 19,
                7, 9, 11, 13, 14, 16, 19, 23,
                9, 11, 13, 14, 16, 19, 23, 29,
                9, 11, 13, 15, 17, 21, 28, 35,
                11, 13, 16, 17, 21, 28, 35, 41,
            ],
            Self::Standard => [
                4, 4, 5, 5, 6, 7, 7, 9,
                4, 4, 5, 6, 7, 7, 9, 9,
                5, 5, 6, 7, 7, 9, 9, 10,
                5, 5, 6, 7, 7, 9, 9, 10,
                5, 6, 7, 7, 8, 9, 10, 12,
                6, 7, 7, 8, 9, 10, 12, 15,
                6, 7, 7, 9, 10, 11, 14, 17,
                7, 7, 9, 10, 11, 14, 17, 21,
            ],
            Self::Hq | Self::Yuv4444 | Self::Yuv4444Xq => [
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 5,
                4, 4, 4, 4, 4, 4, 5, 5,
                4, 4, 4, 4, 4, 5, 5, 6,
                4, 4, 4, 4, 5, 5, 6, 7,
                4, 4, 4, 4, 5, 6, 7, 7,
            ],
        }
    }

    /// Standard 8x8 chroma quantization matrix (SMPTE RDD 36).
    pub const fn chroma_qmat(self) -> [u8; 64] {
        match self {
            Self::Proxy => [
                4, 7, 9, 11, 13, 14, 63, 63,
                7, 7, 11, 12, 14, 63, 63, 63,
                9, 11, 13, 14, 63, 63, 63, 63,
                11, 11, 13, 14, 63, 63, 63, 63,
                11, 13, 14, 63, 63, 63, 63, 63,
                13, 14, 63, 63, 63, 63, 63, 63,
                13, 63, 63, 63, 63, 63, 63, 63,
                63, 63, 63, 63, 63, 63, 63, 63,
            ],
            _ => self.luma_qmat(),
        }
    }
}

/// SMPTE VC-3 (DNxHD / DNxHR, `AVdn`) profile selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnxProfile {
    /// DNxHR LB (Low Bandwidth, CID 1274, 8-bit 4:2:2).
    DnxhrLb,
    /// DNxHR SQ (Standard Quality, CID 1273, 8-bit 4:2:2).
    DnxhrSq,
    /// DNxHR HQ (High Quality, CID 1272, 8-bit 4:2:2).
    DnxhrHq,
    /// DNxHR HQX (10-bit High Quality, CID 1271, 10-bit 4:2:2).
    DnxhrHqx,
    /// DNxHR 444 (10-bit 4:4:4 RGB/YCbCr, CID 1270).
    Dnxhr444,
    /// DNxHD 145/120 (1080p 8-bit 4:2:2, CID 1238).
    Dnxhd145,
    /// DNxHD 220x (1080p 10-bit 4:2:2, CID 1235).
    Dnxhd220x,
}

impl DnxProfile {
    pub fn compression_id(self) -> u32 {
        match self {
            Self::DnxhrLb => 1274,
            Self::DnxhrSq => 1273,
            Self::DnxhrHq => 1272,
            Self::DnxhrHqx => 1271,
            Self::Dnxhr444 => 1270,
            Self::Dnxhd145 => 1238,
            Self::Dnxhd220x => 1235,
        }
    }

    pub fn from_cid(cid: u32) -> Self {
        match cid {
            1274 => Self::DnxhrLb,
            1273 => Self::DnxhrSq,
            1272 => Self::DnxhrHq,
            1271 => Self::DnxhrHqx,
            1270 => Self::Dnxhr444,
            1235 => Self::Dnxhd220x,
            _ => Self::Dnxhd145,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::DnxhrLb => "dnxhr_lb",
            Self::DnxhrSq => "dnxhr_sq",
            Self::DnxhrHq => "dnxhr_hq",
            Self::DnxhrHqx => "dnxhr_hqx",
            Self::Dnxhr444 => "dnxhr_444",
            Self::Dnxhd145 => "dnxhd",
            Self::Dnxhd220x => "dnxhd_10bit",
        }
    }

    pub fn bit_depth(self) -> u8 {
        match self {
            Self::DnxhrHqx | Self::Dnxhr444 | Self::Dnxhd220x => 10,
            _ => 8,
        }
    }

    pub fn is_444(self) -> bool {
        matches!(self, Self::Dnxhr444)
    }

    pub fn default_qscale(self) -> u8 {
        match self {
            Self::DnxhrLb => 16,
            Self::DnxhrSq => 10,
            Self::DnxhrHq | Self::Dnxhd145 => 5,
            Self::DnxhrHqx | Self::Dnxhd220x => 4,
            Self::Dnxhr444 => 3,
        }
    }
}

// ---------------------------------------------------------------------------
// Exact 8x8 Type-II Forward & Inverse DCT (used by ProRes and VC-3/DNxHR)
// ---------------------------------------------------------------------------

fn cos_table() -> [[f64; 8]; 8] {
    let mut t = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let cu = if u == 0 { (0.5f64).sqrt() } else { 1.0 };
        for x in 0..8 {
            t[u][x] = 0.5 * cu * (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    t
}

/// Forward 8x8 orthonormal Type-II DCT on centered samples (`spatial - mid`).
fn fdct_8x8(input: &[f64; 64]) -> [f64; 64] {
    let c = cos_table();
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += input[y * 8 + x] * c[u][x];
            }
            tmp[y * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * c[v][y];
            }
            out[v * 8 + u] = sum;
        }
    }
    out
}

/// Inverse 8x8 orthonormal Type-II DCT.
fn idct_8x8(coeffs: &[f64; 64]) -> [f64; 64] {
    let c = cos_table();
    let mut tmp = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += coeffs[v * 8 + u] * c[u][x];
            }
            tmp[v * 8 + x] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * c[v][y];
            }
            out[y * 8 + x] = sum;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Bitstream reader/writer for SMPTE RDD 36 (ProRes) & VC-3 (DNxHD/DNxHR)
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            cur: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: u32) {
        self.cur = (self.cur << 1) | ((bit & 1) as u8);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.write_bit((val >> i) & 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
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

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, String> {
        let byte_idx = self.bit_pos >> 3;
        let b = *self.data.get(byte_idx).ok_or("Truncated bitstream")?;
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(u32::from((b >> shift) & 1))
    }

    #[inline]
    fn read_bits(&mut self, count: u8) -> Result<u32, String> {
        if count == 0 {
            return Ok(0);
        }
        if self.remaining() < usize::from(count) {
            return Err("Truncated bitstream".into());
        }
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Apple ProRes (SMPTE RDD 36) Standard Tables, Encoder & Decoder
// ---------------------------------------------------------------------------

/// SMPTE RDD 36 progressive scan order (raster indices 0..64).
pub const PRORES_PROGRESSIVE_SCAN: [usize; 64] = [
     0,  1,  8,  9,  2,  3, 10, 11,
    16, 17, 24, 25, 18, 19, 26, 27,
     4,  5, 12, 20, 13,  6,  7, 14,
    21, 28, 29, 22, 15, 23, 30, 31,
    32, 33, 40, 48, 41, 34, 35, 42,
    49, 56, 57, 50, 43, 36, 37, 44,
    51, 58, 59, 52, 45, 38, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// SMPTE RDD 36 interlaced scan order.
const PRORES_INTERLACED_SCAN: [usize; 64] = [
     0,  8,  1,  9, 16, 24, 17, 25,
     2, 10,  3, 11, 18, 26, 19, 27,
    32, 40, 33, 34, 41, 48, 56, 49,
    42, 35, 43, 50, 57, 58, 51, 59,
     4, 12,  5,  6, 13, 20, 28, 21,
    14,  7, 15, 22, 29, 36, 44, 37,
    30, 23, 31, 38, 45, 52, 60, 53,
    46, 39, 47, 54, 61, 62, 55, 63,
];

/// Default SMPTE RDD 36 luma/chroma quantization matrix (ProRes 422 Standard).
const PRORES_QMAT_STANDARD: [u8; 64] = [
    4,  7,  9, 11, 13, 14, 15, 63,
    7,  7, 11, 12, 14, 15, 63, 63,
    9, 11, 13, 14, 15, 63, 63, 63,
   11, 11, 13, 15, 63, 63, 63, 63,
   11, 13, 15, 63, 63, 63, 63, 63,
   13, 15, 63, 63, 63, 63, 63, 63,
   13, 63, 63, 63, 63, 63, 63, 63,
   15, 63, 63, 63, 63, 63, 63, 63,
];

/// Default SMPTE RDD 36 HQ / 4444 flat quantization matrix.
const PRORES_QMAT_HQ: [u8; 64] = [
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
    4,  4,  4,  4,  4,  4,  4,  4,
];

/// SMPTE RDD 36 Table 11: DC differential codebook selector.
const PRORES_DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];

/// SMPTE RDD 36 Table 12: AC run codebook selector.
const PRORES_RUN_CODEBOOK: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29,
    0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];

/// SMPTE RDD 36 Table 13: AC level codebook selector.
const PRORES_LEV_CODEBOOK: [u8; 10] = [
    0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C,
];

/// Encode one non-negative integer using SMPTE RDD 36 Golomb-Rice / Exp-Golomb codebook.
fn prores_put_codeword(bw: &mut BitWriter, codebook: u8, val: u32) {
    let rice_order = (codebook >> 5) & 0x07;
    let exp_order = (codebook >> 2) & 0x07;
    let switch_bits = u32::from(codebook & 0x03);
    let rice_limit = (switch_bits + 1) << rice_order;
    if val < rice_limit {
        let q = val >> rice_order;
        for _ in 0..q {
            bw.write_bit(0);
        }
        bw.write_bit(1);
        if rice_order > 0 {
            bw.write_bits(val & ((1u32 << rice_order) - 1), rice_order);
        }
    } else {
        // Exp-Golomb tail after `switch_bits + 1` zeros.
        let adj = val - rice_limit + (1u32 << exp_order);
        let bits = 32 - adj.leading_zeros();
        let leading_zeros = (bits - 1) - u32::from(exp_order) + switch_bits + 1;
        for _ in 0..leading_zeros {
            bw.write_bit(0);
        }
        bw.write_bits(adj, bits as u8);
    }
}

/// Decode one non-negative integer using SMPTE RDD 36 Golomb-Rice / Exp-Golomb codebook.
fn prores_get_codeword(br: &mut BitReader<'_>, codebook: u8) -> Result<u32, String> {
    let rice_order = (codebook >> 5) & 0x07;
    let exp_order = (codebook >> 2) & 0x07;
    let switch_bits = u32::from(codebook & 0x03);

    let mut q = 0u32;
    loop {
        if br.read_bit()? == 1 {
            break;
        }
        q += 1;
        if q > 31 {
            return Err("Invalid ProRes codeword (excessive unary prefix)".into());
        }
    }
    if q <= switch_bits {
        let rem = if rice_order > 0 {
            br.read_bits(rice_order)?
        } else {
            0
        };
        Ok((q << rice_order) | rem)
    } else {
        let bits = (q - switch_bits - 1) + u32::from(exp_order);
        if bits > 30 {
            return Err("Invalid ProRes Exp-Golomb length".into());
        }
        let suffix = if bits > 0 {
            br.read_bits(bits as u8)?
        } else {
            0
        };
        let rice_limit = (switch_bits + 1) << rice_order;
        let val = ((1u32 << bits) | suffix) - (1u32 << exp_order) + rice_limit;
        Ok(val)
    }
}

#[inline]
fn signed_to_unsigned_prores(v: i32) -> u32 {
    if v >= 0 {
        (v as u32) << 1
    } else {
        (((-v) as u32) << 1) - 1
    }
}

#[inline]
fn unsigned_to_signed_prores(u: u32) -> i32 {
    let mag = ((u + 1) >> 1) as i32;
    if (u & 1) == 0 {
        mag
    } else {
        -mag
    }
}

fn encode_prores_plane_blocks(blocks: &[[i32; 64]], scan: &[usize; 64]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let num_blocks = blocks.len();
    if num_blocks == 0 {
        return Vec::new();
    }

    // 1. DC coefficients across all blocks in the slice (differential coding).
    let first_dc = blocks[0][0];
    prores_put_codeword(&mut bw, 0xB8, signed_to_unsigned_prores(first_dc));
    let mut prev_dc = first_dc;
    let mut prev_diff: i32 = 3;
    for blk in &blocks[1..] {
        let dc = blk[0];
        let diff = dc - prev_dc;
        let cb = PRORES_DC_CODEBOOK[prev_diff.unsigned_abs().min(6) as usize];
        // SMPTE RDD 36 §7.1.1.3 sign-predicted differential DC coding.
        let mapped = if prev_diff < 0 { -diff } else { diff };
        prores_put_codeword(&mut bw, cb, signed_to_unsigned_prores(mapped));
        prev_diff = diff;
        prev_dc = dc;
    }

    // 2. AC coefficients interleaved across blocks by frequency index 1..64.
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0usize;
    for k in 1..64 {
        let pos = scan[k];
        for blk in blocks {
            let level = blk[pos];
            if level == 0 {
                run += 1;
            } else {
                let run_cb = PRORES_RUN_CODEBOOK[prev_run.min(15)];
                prores_put_codeword(&mut bw, run_cb, run as u32);
                prev_run = run;
                run = 0;

                let lev_cb = PRORES_LEV_CODEBOOK[prev_level.min(9)];
                let abs_lev = level.unsigned_abs();
                prores_put_codeword(&mut bw, lev_cb, abs_lev - 1);
                bw.write_bit(if level < 0 { 1 } else { 0 });
                prev_level = abs_lev as usize;
            }
        }
    }
    bw.finish()
}

fn decode_prores_plane_blocks(
    data: &[u8],
    num_blocks: usize,
    scan: &[usize; 64],
) -> Result<Vec<[i32; 64]>, String> {
    let mut blocks = try_alloc_vec(num_blocks, [0i32; 64], "mezzanine DCT block buffer")?;
    if num_blocks == 0 || data.is_empty() {
        return Ok(blocks);
    }
    let mut br = BitReader::new(data);

    // 1. Decode DC coefficients.
    let first_u = prores_get_codeword(&mut br, 0xB8)?;
    let mut prev_dc = unsigned_to_signed_prores(first_u);
    blocks[0][0] = prev_dc;
    let mut prev_diff: i32 = 3;
    for blk in &mut blocks[1..] {
        let cb = PRORES_DC_CODEBOOK[prev_diff.unsigned_abs().min(6) as usize];
        let u = prores_get_codeword(&mut br, cb)?;
        let mut diff = unsigned_to_signed_prores(u);
        if prev_diff < 0 {
            diff = -diff;
        }
        prev_dc += diff;
        blk[0] = prev_dc;
        prev_diff = diff;
    }

    // 2. Decode AC coefficients interleaved across blocks.
    let total_ac = num_blocks * 63;
    let mut ac_pos = 0usize;
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    while ac_pos < total_ac && br.remaining() > 0 {
        // Check if all remaining bits in the slice component are zero padding.
        {
            let saved = br.bit_pos;
            let mut all_zero = true;
            while br.remaining() > 0 {
                if br.read_bit().unwrap_or(1) != 0 {
                    all_zero = false;
                    break;
                }
            }
            br.bit_pos = saved;
            if all_zero {
                break;
            }
        }
        let run_cb = PRORES_RUN_CODEBOOK[prev_run.min(15)];
        let run = prores_get_codeword(&mut br, run_cb)? as usize;
        prev_run = run;
        ac_pos += run;
        if ac_pos >= total_ac {
            break;
        }
        let lev_cb = PRORES_LEV_CODEBOOK[prev_level.min(9)];
        let abs_lev = (prores_get_codeword(&mut br, lev_cb)? + 1) as i32;
        let neg = br.read_bit()? != 0;
        let level = if neg { -abs_lev } else { abs_lev };
        prev_level = abs_lev as usize;

        let freq = 1 + (ac_pos / num_blocks);
        let blk_idx = ac_pos % num_blocks;
        if freq < 64 && blk_idx < num_blocks {
            blocks[blk_idx][scan[freq]] = level;
        }
        ac_pos += 1;
    }
    Ok(blocks)
}

/// Map SMPTE RDD 36 `qscale` header code (1..=224) to quantization factor.
fn prores_qscale_factor(qscale: u8) -> f64 {
    let q = qscale.max(1);
    if q <= 128 {
        f64::from(q)
    } else {
        f64::from(128 + (q - 128) * 4)
    }
}

/// Encode one planar 8-bit YUV420p picture into a compliant SMPTE RDD 36 Apple ProRes frame.
pub fn encode_prores_yuv420p(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
    profile: ProResProfile,
    primaries: u8,
    transfer: u8,
    matrix: u8,
) -> Result<Vec<u8>, String> {
    if width < 2 || height < 2 || y.len() < width * height {
        return Err("ProRes encoder requires valid YUV420p frame dimensions".into());
    }
    let uv_w = width.div_ceil(2);
    let uv_h = height.div_ceil(2);
    if u.len() < uv_w * uv_h || v.len() < uv_w * uv_h {
        return Err("ProRes encoder received truncated chroma planes".into());
    }

    // Upsample 8-bit 4:2:0 to 10-bit 4:2:2 (or 4:4:4 for ProRes 4444).
    let is_444 = profile.is_444();
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let mut y10 = vec![512.0f64; width * height];
    let mut u10 = vec![512.0f64; chroma_w * height];
    let mut v10 = vec![512.0f64; chroma_w * height];
    for row in 0..height {
        for col in 0..width {
            y10[row * width + col] = f64::from(y[row * width + col]) * 4.0;
        }
        let uy = (row / 2).min(uv_h - 1);
        for col in 0..chroma_w {
            let ux = if is_444 { (col / 2).min(uv_w - 1) } else { col.min(uv_w - 1) };
            u10[row * chroma_w + col] = f64::from(u[uy * uv_w + ux]) * 4.0;
            v10[row * chroma_w + col] = f64::from(v[uy * uv_w + ux]) * 4.0;
        }
    }

    encode_prores_planes_10bit(
        &y10,
        &u10,
        &v10,
        None,
        width,
        height,
        profile,
        primaries,
        transfer,
        matrix,
    )
}

/// Encode one 16-bit RGBA frame into a compliant SMPTE RDD 36 Apple ProRes frame
/// (preserving 10-bit YCbCr and optional 16-bit alpha for ProRes 4444).
pub fn encode_prores_rgba16(
    rgba16: &[u16],
    width: usize,
    height: usize,
    has_alpha: bool,
    profile: ProResProfile,
    primaries: u8,
    transfer: u8,
    matrix: u8,
) -> Result<Vec<u8>, String> {
    if rgba16.len() < width * height * 4 {
        return Err("ProRes encoder received truncated RGBA16 buffer".into());
    }
    let is_444 = profile.is_444();
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let (kr, kb) = match matrix {
        9 => (0.2627, 0.0593),
        5 | 6 => (0.2990, 0.1140),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let mut y10 = vec![512.0f64; width * height];
    let mut u_full = vec![512.0f64; width * height];
    let mut v_full = vec![512.0f64; width * height];
    let mut alpha16 = if is_444 && has_alpha {
        Some(vec![65_535u16; width * height])
    } else {
        None
    };

    for i in 0..(width * height) {
        let r = f64::from(rgba16[i * 4]) / 65_535.0;
        let g = f64::from(rgba16[i * 4 + 1]) / 65_535.0;
        let b = f64::from(rgba16[i * 4 + 2]) / 65_535.0;
        let yv = kr * r + kg * g + kb * b;
        let cb = (b - yv) / (2.0 * (1.0 - kb));
        let cr = (r - yv) / (2.0 * (1.0 - kr));
        y10[i] = (64.0 + yv * 876.0).clamp(4.0, 1019.0);
        u_full[i] = (512.0 + cb * 896.0).clamp(4.0, 1019.0);
        v_full[i] = (512.0 + cr * 896.0).clamp(4.0, 1019.0);
        if let Some(ref mut a) = alpha16 {
            a[i] = rgba16[i * 4 + 3];
        }
    }

    let (u10, v10) = if is_444 {
        (u_full, v_full)
    } else {
        let mut u_sub = vec![512.0f64; chroma_w * height];
        let mut v_sub = vec![512.0f64; chroma_w * height];
        for row in 0..height {
            for col in 0..chroma_w {
                let x0 = (col * 2).min(width - 1);
                let x1 = (x0 + 1).min(width - 1);
                u_sub[row * chroma_w + col] =
                    0.5 * (u_full[row * width + x0] + u_full[row * width + x1]);
                v_sub[row * chroma_w + col] =
                    0.5 * (v_full[row * width + x0] + v_full[row * width + x1]);
            }
        }
        (u_sub, v_sub)
    };

    encode_prores_planes_10bit(
        &y10,
        &u10,
        &v10,
        alpha16.as_deref(),
        width,
        height,
        profile,
        primaries,
        transfer,
        matrix,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_prores_planes_10bit(
    y10: &[f64],
    u10: &[f64],
    v10: &[f64],
    alpha16: Option<&[u16]>,
    width: usize,
    height: usize,
    profile: ProResProfile,
    primaries: u8,
    transfer: u8,
    matrix: u8,
) -> Result<Vec<u8>, String> {
    let is_444 = profile.is_444();
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let qmat = if matches!(
        profile,
        ProResProfile::Hq | ProResProfile::Yuv4444 | ProResProfile::Yuv4444Xq
    ) {
        &PRORES_QMAT_HQ
    } else {
        &PRORES_QMAT_STANDARD
    };
    let qscale = profile.default_qscale();
    let qfactor = prores_qscale_factor(qscale);
    let slice_mb_w = 8usize;
    let log2_slice_w: u8 = 3; // 2^3 = 8 macroblocks per slice

    let mut slice_widths = Vec::new();
    let mut x_mb = 0usize;
    while x_mb < mb_w {
        let rem = mb_w - x_mb;
        let sw = if rem >= 8 {
            8
        } else if rem >= 4 {
            4
        } else if rem >= 2 {
            2
        } else {
            1
        };
        slice_widths.push((x_mb, sw));
        x_mb += sw;
    }
    let _ = slice_mb_w;

    let sample_plane = |plane: &[f64], pw: usize, x: usize, y: usize| -> f64 {
        let cx = x.min(pw - 1);
        let cy = y.min(height - 1);
        plane[cy * pw + cx] - 512.0
    };

    let quant_block = |spatial: &[f64; 64]| -> [i32; 64] {
        let dct = fdct_8x8(spatial);
        let mut q = [0i32; 64];
        for i in 0..64 {
            // SMPTE RDD 36 scales DCT coefficients by 4.0 relative to 10-bit orthonormal DCT
            // and quantizes by `qmat[i] * qscale`.
            let step = (f64::from(qmat[i].max(1)) * qfactor).max(1.0);
            q[i] = (dct[i] * 4.0 / step).round() as i32;
        }
        q
    };

    let mut slices: Vec<Vec<u8>> = Vec::with_capacity(mb_h * slice_widths.len());
    for my in 0..mb_h {
        let py0 = my * 16;
        for &(mx0, sw) in &slice_widths {
            let mut y_blocks = Vec::with_capacity(sw * 4);
            let mut u_blocks = Vec::with_capacity(sw * if is_444 { 4 } else { 2 });
            let mut v_blocks = Vec::with_capacity(sw * if is_444 { 4 } else { 2 });
            for dx in 0..sw {
                let px0 = (mx0 + dx) * 16;
                // 4 luma 8x8 blocks: TL, TR, BL, BR
                for (bx, by) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                    let mut blk = [0.0f64; 64];
                    for r in 0..8 {
                        for c in 0..8 {
                            blk[r * 8 + c] = sample_plane(y10, width, px0 + bx + c, py0 + by + r);
                        }
                    }
                    y_blocks.push(quant_block(&blk));
                }
                if is_444 {
                    for (bx, by) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                        let mut ublk = [0.0f64; 64];
                        let mut vblk = [0.0f64; 64];
                        for r in 0..8 {
                            for c in 0..8 {
                                ublk[r * 8 + c] =
                                    sample_plane(u10, chroma_w, px0 + bx + c, py0 + by + r);
                                vblk[r * 8 + c] =
                                    sample_plane(v10, chroma_w, px0 + bx + c, py0 + by + r);
                            }
                        }
                        u_blocks.push(quant_block(&ublk));
                        v_blocks.push(quant_block(&vblk));
                    }
                } else {
                    let cx0 = (mx0 + dx) * 8;
                    for by in [0usize, 8] {
                        let mut ublk = [0.0f64; 64];
                        let mut vblk = [0.0f64; 64];
                        for r in 0..8 {
                            for c in 0..8 {
                                ublk[r * 8 + c] =
                                    sample_plane(u10, chroma_w, cx0 + c, py0 + by + r);
                                vblk[r * 8 + c] =
                                    sample_plane(v10, chroma_w, cx0 + c, py0 + by + r);
                            }
                        }
                        u_blocks.push(quant_block(&ublk));
                        v_blocks.push(quant_block(&vblk));
                    }
                }
            }

            let y_bytes = encode_prores_plane_blocks(&y_blocks, &PRORES_PROGRESSIVE_SCAN);
            let u_bytes = encode_prores_plane_blocks(&u_blocks, &PRORES_PROGRESSIVE_SCAN);
            let v_bytes = encode_prores_plane_blocks(&v_blocks, &PRORES_PROGRESSIVE_SCAN);
            let alpha_bytes = if let Some(a16) = alpha16 {
                let mut raw = Vec::with_capacity(sw * 16 * 16 * 2);
                for r in 0..16 {
                    let ry = (py0 + r).min(height - 1);
                    for c in 0..(sw * 16) {
                        let rx = (mx0 * 16 + c).min(width - 1);
                        raw.extend_from_slice(&a16[ry * width + rx].to_be_bytes());
                    }
                }
                raw
            } else {
                Vec::new()
            };

            let hdr_bytes = if alpha16.is_some() { 8usize } else { 6usize };
            let mut slice = Vec::with_capacity(
                hdr_bytes + y_bytes.len() + u_bytes.len() + v_bytes.len() + alpha_bytes.len(),
            );
            slice.push((hdr_bytes as u8) << 3);
            slice.push(qscale);
            slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
            slice.extend_from_slice(&(u_bytes.len() as u16).to_be_bytes());
            if alpha16.is_some() {
                slice.extend_from_slice(&(v_bytes.len() as u16).to_be_bytes());
            }
            slice.extend_from_slice(&y_bytes);
            slice.extend_from_slice(&u_bytes);
            slice.extend_from_slice(&v_bytes);
            slice.extend_from_slice(&alpha_bytes);
            slices.push(slice);
        }
    }

    // Picture header + slice size table + slice payloads.
    let total_slices = slices.len();
    let pic_hdr_size = 8usize;
    let slice_table_bytes = total_slices * 2;
    let slice_payload_bytes: usize = slices.iter().map(Vec::len).sum();
    let picture_size = pic_hdr_size + slice_table_bytes + slice_payload_bytes;

    // Frame header: 20 fixed bytes + 64 luma qmat + 64 chroma qmat = 148 bytes.
    let frame_hdr_size = 148u16;
    let frame_size = 8 + usize::from(frame_hdr_size) + picture_size;
    let mut out = Vec::with_capacity(frame_size);
    out.extend_from_slice(&(frame_size as u32).to_be_bytes());
    out.extend_from_slice(b"icpf");
    out.extend_from_slice(&frame_hdr_size.to_be_bytes());
    out.extend_from_slice(&(if is_444 { 1u16 } else { 0u16 }).to_be_bytes());
    out.extend_from_slice(b"disc");
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.extend_from_slice(&(height as u16).to_be_bytes());
    let chroma_code: u8 = if is_444 { 3 } else { 2 };
    let flags1 = (chroma_code << 6) | 0; // progressive
    out.push(flags1);
    out.push(0); // reserved
    out.push(if primaries == 0 { 1 } else { primaries });
    out.push(if transfer == 0 { 1 } else { transfer });
    out.push(if matrix == 0 { 1 } else { matrix });
    let alpha_type: u8 = if alpha16.is_some() { 2 } else { 0 };
    out.push((0u8 << 4) | alpha_type); // source format 0, alpha type 0 or 2 (16-bit)
    out.push(0); // reserved
    out.push(0x03); // load_luma_qmat | load_chroma_qmat
    out.extend_from_slice(qmat);
    out.extend_from_slice(qmat);

    // Picture header (8 bytes)
    out.push((pic_hdr_size as u8) << 3);
    out.extend_from_slice(&(picture_size as u32).to_be_bytes());
    out.extend_from_slice(&(total_slices as u16).to_be_bytes());
    out.push(log2_slice_w << 4);
    for s in &slices {
        if s.len() > usize::from(u16::MAX) {
            return Err("ProRes slice exceeds 64 KiB limit".into());
        }
        out.extend_from_slice(&(s.len() as u16).to_be_bytes());
    }
    for s in slices {
        out.extend_from_slice(&s);
    }
    Ok(out)
}

/// Check active R16 memory budget (Standard 50% ceiling, Performance capacity,
/// or uncapped YOLO) BEFORE allocating mezzanine decode working planes and
/// 16-bit RGBA output buffers so crafted or oversized headers can never request
/// multi-gigabyte allocations outside policy.
fn check_mezzanine_decode_budget(
    width: usize,
    height: usize,
    is_444: bool,
    has_alpha: bool,
    uses_float_planes: bool,
    resident_bytes: usize,
) -> Result<usize, String> {
    if width == 0 || height == 0 {
        return Err("Mezzanine frame has zero dimensions".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("Mezzanine frame dimensions overflow")?;
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let chroma_pixels = chroma_w
        .checked_mul(height)
        .ok_or("Mezzanine chroma plane dimensions overflow")?;
    let float_plane_bytes = if uses_float_planes {
        let y_bytes = pixels
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or("Mezzanine luma plane size overflow")?;
        let uv_bytes = chroma_pixels
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|b| b.checked_mul(2))
            .ok_or("Mezzanine chroma plane size overflow")?;
        y_bytes
            .checked_add(uv_bytes)
            .ok_or("Mezzanine working planes size overflow")?
    } else {
        0
    };
    let alpha_bytes = if has_alpha {
        pixels
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or("Mezzanine alpha plane size overflow")?
    } else {
        0
    };
    let rgba16_bytes = pixels
        .checked_mul(4)
        .and_then(|s| s.checked_mul(std::mem::size_of::<u16>()))
        .ok_or("Mezzanine RGBA16 output size overflow")?;
    let rgb8_bytes = pixels
        .checked_mul(3)
        .ok_or("Mezzanine RGB8 display buffer size overflow")?;
    let needed = float_plane_bytes
        .checked_add(alpha_bytes)
        .and_then(|v| v.checked_add(rgba16_bytes))
        .and_then(|v| v.checked_add(rgb8_bytes))
        .and_then(|v| v.checked_add(resident_bytes))
        .ok_or("Mezzanine decode total memory footprint overflow")?;

    let budget = crate::memory_budget::shared_status();
    if !budget.mode.is_yolo() && (needed as u64) > budget.headroom_system {
        return Err(format!(
            "Preview mezzanine decode needs {needed} bytes ({width}x{height}), exceeding the available memory budget ({} bytes in {} mode)",
            budget.headroom_system,
            budget.mode.label()
        ));
    }
    Ok(needed)
}

fn try_alloc_vec<T: Clone>(len: usize, init: T, label: &str) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate {label} ({len} elements): {e}"))?;
    v.resize(len, init);
    Ok(v)
}

/// Decode one SMPTE RDD 36 ProRes 422 / 4444 frame into full 16-bit RGBA,
/// enforcing the active R16 memory budget before allocating decoded working planes.
pub fn decode_prores_frame(bytes: &[u8]) -> Result<DecodedMezzanineFrame, String> {
    decode_prores_frame_within_budget(bytes, 0)
}

/// Decode one SMPTE RDD 36 ProRes 422 / 4444 frame into full 16-bit RGBA,
/// accounting for `resident_bytes` already resident in memory against the active
/// R16 Standard / Performance / YOLO memory ceiling before allocating decoded planes.
pub fn decode_prores_frame_within_budget(
    bytes: &[u8],
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
    if bytes.len() < 28 || &bytes[4..8] != b"icpf" {
        return Err("Invalid ProRes frame: missing 'icpf' atom header".into());
    }
    let frame_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if frame_size < 28 || frame_size > bytes.len() {
        return Err("Truncated ProRes frame payload".into());
    }
    let hdr_size = u16::from_be_bytes([bytes[8], bytes[9]]) as usize;
    if hdr_size < 20 || 8usize.checked_add(hdr_size).is_none_or(|e| e > frame_size) {
        return Err("Invalid ProRes frame header size".into());
    }
    let hdr = &bytes[8..8 + hdr_size];
    let version = u16::from_be_bytes([hdr[2], hdr[3]]);
    let width = u16::from_be_bytes([hdr[8], hdr[9]]) as usize;
    let height = u16::from_be_bytes([hdr[10], hdr[11]]) as usize;
    if width == 0 || height == 0 {
        return Err("ProRes frame has zero dimensions".into());
    }
    let chroma_code = (hdr[12] >> 6) & 0x03;
    let is_444 = chroma_code == 3;
    let interlace_mode = (hdr[12] >> 2) & 0x03;
    let interlaced = interlace_mode != 0;
    let primaries = hdr[14];
    let transfer = hdr[15];
    let matrix = hdr[16];
    let alpha_type = hdr[17] & 0x0F;
    let flags = hdr[19];

    let mut qmat_luma = [4u8; 64];
    let mut qmat_chroma = [4u8; 64];
    let mut qpos = 20usize;
    if (flags & 0x02) != 0 && qpos + 64 <= hdr.len() {
        qmat_luma.copy_from_slice(&hdr[qpos..qpos + 64]);
        qpos += 64;
    }
    if (flags & 0x01) != 0 && qpos + 64 <= hdr.len() {
        qmat_chroma.copy_from_slice(&hdr[qpos..qpos + 64]);
    } else if (flags & 0x02) != 0 {
        qmat_chroma = qmat_luma;
    }

    let pic_start = 8 + hdr_size;
    if pic_start.checked_add(8).is_none_or(|e| e > frame_size) {
        return Err("Truncated ProRes picture header".into());
    }
    let pic_hdr_size = usize::from(bytes[pic_start] >> 3);
    if pic_hdr_size < 8 || pic_start.checked_add(pic_hdr_size).is_none_or(|e| e > frame_size) {
        return Err("Invalid ProRes picture header size".into());
    }
    let total_slices = u16::from_be_bytes([bytes[pic_start + 5], bytes[pic_start + 6]]) as usize;
    let log2_slice_w = (bytes[pic_start + 7] >> 4) & 0x0F;
    let max_slice_mbs = 1usize << log2_slice_w.min(4);
    let table_start = pic_start + pic_hdr_size;
    let table_bytes = total_slices
        .checked_mul(2)
        .ok_or("ProRes slice table size overflow")?;
    let table_end = table_start
        .checked_add(table_bytes)
        .ok_or("ProRes slice table offset overflow")?;
    if table_end > frame_size {
        return Err("Truncated ProRes slice size table".into());
    }

    let has_alpha = alpha_type == 1 || alpha_type == 2;
    // Enforce active R16 Standard / Performance / YOLO memory budget BEFORE allocating
    // decoded luma, chroma, alpha, or output RGBA16 planes.
    check_mezzanine_decode_budget(width, height, is_444, has_alpha, true, resident_bytes)?;

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let pixels = width
        .checked_mul(height)
        .ok_or("ProRes frame dimensions overflow")?;
    let chroma_pixels = chroma_w
        .checked_mul(height)
        .ok_or("ProRes chroma dimensions overflow")?;

    let mut slice_widths = Vec::new();
    let mut x_mb = 0usize;
    while x_mb < mb_w {
        let rem = mb_w - x_mb;
        let mut sw = max_slice_mbs;
        while sw > rem && sw > 1 {
            sw >>= 1;
        }
        slice_widths.push((x_mb, sw));
        x_mb += sw;
    }

    // Validate ProRes slice grid and payload extents BEFORE allocating decoded planes
    // so malformed small headers claiming huge dimensions are rejected cleanly even in YOLO mode.
    let min_rows = if interlaced {
        height.div_ceil(2).div_ceil(16)
    } else {
        mb_h
    };
    let expected_min_slices = min_rows
        .checked_mul(slice_widths.len())
        .ok_or("ProRes slice grid overflow")?;
    if total_slices == 0 || total_slices < expected_min_slices {
        return Err(format!(
            "ProRes frame declares {total_slices} slices, fewer than the {expected_min_slices} required for {width}x{height}"
        ));
    }
    let mut slice_payload_sum = 0usize;
    for i in 0..total_slices {
        let s_len = u16::from_be_bytes([
            bytes[table_start + i * 2],
            bytes[table_start + i * 2 + 1],
        ]) as usize;
        slice_payload_sum = slice_payload_sum
            .checked_add(s_len)
            .ok_or("ProRes slice payload size overflow")?;
    }
    if table_end
        .checked_add(slice_payload_sum)
        .is_none_or(|end| end > frame_size)
    {
        return Err("Truncated ProRes slice payload".into());
    }

    let mut y10 = try_alloc_vec(pixels, 512.0f64, "ProRes luma plane")?;
    let mut u10 = try_alloc_vec(chroma_pixels, 512.0f64, "ProRes Cb plane")?;
    let mut v10 = try_alloc_vec(chroma_pixels, 512.0f64, "ProRes Cr plane")?;
    let mut alpha16 = if has_alpha {
        Some(try_alloc_vec(pixels, 65_535u16, "ProRes alpha plane")?)
    } else {
        None
    };

    let scan = if interlaced {
        &PRORES_INTERLACED_SCAN
    } else {
        &PRORES_PROGRESSIVE_SCAN
    };

    // Existing progressive 4:2:2 recordings select the next DC codebook
    // from the coded delta. Use their component reader before the common
    // full-precision inverse transform, also when seeking a single picture.
    let progressive_422 = chroma_code == 2 && !interlaced && &hdr[4..8] == b"pr42";
    let component = |data: &[u8], blocks| {
        if progressive_422 {
            mezzanine_intra::decode_prores_component(data, blocks)
        } else {
            decode_prores_plane_blocks(data, blocks, scan)
        }
    };

    let dequant_idct = |qblk: &[i32; 64], qmat: &[u8; 64], qfactor: f64| -> [f64; 64] {
        let mut dct = [0.0f64; 64];
        for i in 0..64 {
            let step = (f64::from(qmat[i].max(1)) * qfactor).max(1.0);
            dct[i] = (f64::from(qblk[i]) * step) / 4.0;
        }
        idct_8x8(&dct)
    };

    let mut data_pos = table_end;
    let mut slice_idx = 0usize;
    for my in 0..mb_h {
        let py0 = my * 16;
        for &(mx0, sw) in &slice_widths {
            if slice_idx >= total_slices {
                break;
            }
            let s_len = u16::from_be_bytes([
                bytes[table_start + slice_idx * 2],
                bytes[table_start + slice_idx * 2 + 1],
            ]) as usize;
            slice_idx += 1;
            if data_pos + s_len > frame_size {
                return Err("Truncated ProRes slice payload".into());
            }
            let slice = &bytes[data_pos..data_pos + s_len];
            data_pos += s_len;
            if slice.len() < 6 {
                return Err("Truncated ProRes slice header".into());
            }
            let sh_size = usize::from(slice[0] >> 3);
            if sh_size < 6 || sh_size > slice.len() {
                return Err("Invalid ProRes slice header size".into());
            }
            let qscale = slice[1];
            let qfactor = if progressive_422 {
                f64::from(decode_prores_qscale(qscale)?)
            } else {
                prores_qscale_factor(qscale)
            };
            let y_len = u16::from_be_bytes([slice[2], slice[3]]) as usize;
            let u_len = u16::from_be_bytes([slice[4], slice[5]]) as usize;
            let (v_len, a_off) = if sh_size >= 8 {
                let vl = u16::from_be_bytes([slice[6], slice[7]]) as usize;
                (vl, sh_size + y_len + u_len + vl)
            } else {
                let rem = slice.len().saturating_sub(sh_size + y_len + u_len);
                (rem, slice.len())
            };
            if sh_size + y_len + u_len + v_len > slice.len() {
                return Err("ProRes slice component sizes exceed slice bounds".into());
            }
            let y_data = &slice[sh_size..sh_size + y_len];
            let u_data = &slice[sh_size + y_len..sh_size + y_len + u_len];
            let v_data = &slice[sh_size + y_len + u_len..sh_size + y_len + u_len + v_len];

            let y_blks = component(y_data, sw * 4)?;
            let c_per_mb = if is_444 { 4 } else { 2 };
            let u_blks = component(u_data, sw * c_per_mb)?;
            let v_blks = component(v_data, sw * c_per_mb)?;

            for dx in 0..sw {
                let px0 = (mx0 + dx) * 16;
                for (bi, (bx, by)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)]
                    .iter()
                    .enumerate()
                {
                    let spatial = dequant_idct(&y_blks[dx * 4 + bi], &qmat_luma, qfactor);
                    for r in 0..8 {
                        let ry = py0 + by + r;
                        if ry >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let rx = px0 + bx + c;
                            if rx < width {
                                y10[ry * width + rx] = (spatial[r * 8 + c] + 512.0).clamp(0.0, 1023.0);
                            }
                        }
                    }
                }
                if is_444 {
                    for (bi, (bx, by)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)]
                        .iter()
                        .enumerate()
                    {
                        let us = dequant_idct(&u_blks[dx * 4 + bi], &qmat_chroma, qfactor);
                        let vs = dequant_idct(&v_blks[dx * 4 + bi], &qmat_chroma, qfactor);
                        for r in 0..8 {
                            let ry = py0 + by + r;
                            if ry >= height {
                                continue;
                            }
                            for c in 0..8 {
                                let rx = px0 + bx + c;
                                if rx < chroma_w {
                                    u10[ry * chroma_w + rx] = (us[r * 8 + c] + 512.0).clamp(0.0, 1023.0);
                                    v10[ry * chroma_w + rx] = (vs[r * 8 + c] + 512.0).clamp(0.0, 1023.0);
                                }
                            }
                        }
                    }
                } else {
                    let cx0 = (mx0 + dx) * 8;
                    for (bi, &by) in [0usize, 8].iter().enumerate() {
                        let us = dequant_idct(&u_blks[dx * 2 + bi], &qmat_chroma, qfactor);
                        let vs = dequant_idct(&v_blks[dx * 2 + bi], &qmat_chroma, qfactor);
                        for r in 0..8 {
                            let ry = py0 + by + r;
                            if ry >= height {
                                continue;
                            }
                            for c in 0..8 {
                                let rx = cx0 + c;
                                if rx < chroma_w {
                                    u10[ry * chroma_w + rx] = (us[r * 8 + c] + 512.0).clamp(0.0, 1023.0);
                                    v10[ry * chroma_w + rx] = (vs[r * 8 + c] + 512.0).clamp(0.0, 1023.0);
                                }
                            }
                        }
                    }
                }
            }

            if let Some(ref mut a_plane) = alpha16 {
                if a_off < slice.len() {
                    let a_data = &slice[a_off..];
                    let expected_16 = sw * 16 * 16 * 2;
                    if alpha_type == 2 && a_data.len() == expected_16 {
                        let mut idx = 0usize;
                        for r in 0..16 {
                            let ry = py0 + r;
                            for c in 0..(sw * 16) {
                                let rx = mx0 * 16 + c;
                                let val = u16::from_be_bytes([a_data[idx], a_data[idx + 1]]);
                                idx += 2;
                                if ry < height && rx < width {
                                    a_plane[ry * width + rx] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let rgba16 = yuv10_planes_to_rgba16(
        &y10,
        &u10,
        &v10,
        alpha16.as_deref(),
        width,
        height,
        is_444,
        matrix,
    )?;
    let codec = if is_444 {
        "prores_4444"
    } else if version == 0 {
        "prores_422"
    } else {
        "prores"
    }
    .to_owned();
    Ok(DecodedMezzanineFrame {
        width: width as u32,
        height: height as u32,
        rgba16,
        bit_depth: if is_444 { 12 } else { 10 },
        has_alpha,
        codec,
        primaries: if primaries == 0 { 1 } else { primaries },
        transfer: if transfer == 0 { 1 } else { transfer },
        matrix: if matrix == 0 { 1 } else { matrix },
        full_range: false,
        interlaced,
    })
}

// ---------------------------------------------------------------------------
// SMPTE VC-3 (DNxHD / DNxHR, `AVdn`) Encoder & Decoder
// ---------------------------------------------------------------------------

/// The standard VC-3 streams keep their coded planes until the consumer
/// selects an output format. RGB and independent alpha stay at full depth.
pub enum Vc3Planes {
    Yuv(crate::time_remap::YuvPicture),
    Rgb(crate::time_remap::Picture),
}

impl Vc3Planes {
    pub fn into_rgb(self) -> crate::time_remap::Picture {
        match self {
            Self::Yuv(planes) => planes.to_picture16(),
            Self::Rgb(rgb) => rgb,
        }
    }

    pub fn into_yuv(self) -> crate::time_remap::YuvPicture {
        self.into_yuv_with_color(crate::time_remap::ColorMetadata::bt709())
    }

    pub fn into_yuv_with_color(
        self,
        color: crate::time_remap::ColorMetadata,
    ) -> crate::time_remap::YuvPicture {
        use crate::time_remap::{ChromaSubsampling, YuvPicture};
        match self {
            Self::Yuv(planes) => planes,
            Self::Rgb(rgb) => YuvPicture::from_picture(&rgb, 16, ChromaSubsampling::Yuv444, color),
        }
    }
}

fn scale_samples_to_depth(samples: Vec<u16>, src_depth: u8, dst_depth: u8) -> Vec<u16> {
    if src_depth == dst_depth {
        return samples;
    }
    let src_max = (1u32 << src_depth) - 1;
    let dst_max = (1u32 << dst_depth) - 1;
    samples
        .into_iter()
        .map(|v| ((u32::from(v) * dst_max + src_max / 2) / src_max) as u16)
        .collect()
}

pub fn decode_vc3_planes(
    sample: &[u8], width: usize, height: usize, color: crate::time_remap::ColorMetadata,
) -> Result<Vc3Planes, String> {
    use crate::media_pipeline::vc3_mezzanine::{decode_vc3_frame, Vc3Chroma};
    use crate::time_remap::{ChromaSubsampling, Colour, Picture, YuvPicture};
    let f = decode_vc3_frame(sample)?;
    if (f.width as usize, f.height as usize) != (width, height) {
        return Err("VC-3 picture size differs from track".into());
    }
    let alpha_src_depth = f.alpha_bit_depth.unwrap_or(f.bit_depth);
    let chroma = match f.chroma {
        Vc3Chroma::Yuv420 => ChromaSubsampling::Yuv420,
        Vc3Chroma::Yuv422 => ChromaSubsampling::Yuv422,
        Vc3Chroma::Yuv444 => ChromaSubsampling::Yuv444,
        Vc3Chroma::Rgb => {
            let max = (1u32 << f.bit_depth) - 1;
            let expand = |v: u16| ((u32::from(v) * 65535 + max / 2) / max) as u16;
            let rgb = f.luma.into_iter().zip(f.cb).zip(f.cr)
                .map(|((g, b), r)| Colour::new(expand(r), expand(g), expand(b))).collect();
            let alpha = f
                .alpha_plane
                .map(|plane| scale_samples_to_depth(plane, alpha_src_depth, 16));
            return Picture::with_alpha(f.width, f.height, rgb, alpha)
                .map(Vc3Planes::Rgb).map_err(|e| e.to_string());
        }
    };
    // YuvPicture natively holds 8, 10, 12, or 16 bits; expand intermediate
    // 9/11/13/14/15-bit VC-3 I/O depths losslessly to 16-bit and align
    // independent alpha bit depth to the picture's plane depth.
    let out_depth = match f.bit_depth {
        8 | 10 | 12 | 16 => f.bit_depth,
        _ => 16,
    };
    let luma = scale_samples_to_depth(f.luma, f.bit_depth, out_depth);
    let cb = scale_samples_to_depth(f.cb, f.bit_depth, out_depth);
    let cr = scale_samples_to_depth(f.cr, f.bit_depth, out_depth);
    let alpha = f
        .alpha_plane
        .map(|plane| scale_samples_to_depth(plane, alpha_src_depth, out_depth));
    YuvPicture::new(f.width, f.height, out_depth, chroma, color, luma, cb, cr, alpha)
        .map(Vc3Planes::Yuv).map_err(|e| e.to_string())
}

/// Standard VC-3 header prefix bytes (`00 00 02 80 01`).
const VC3_HEADER_PREFIX: [u8; 5] = [0x00, 0x00, 0x02, 0x80, 0x01];

const ZIGZAG_8X8: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

const DNX_WEIGHT_TABLE: [u8; 64] = [
    16, 16, 16, 17, 17, 18, 21, 24,
    16, 16, 17, 17, 18, 19, 22, 25,
    16, 17, 18, 18, 20, 21, 24, 27,
    17, 17, 18, 20, 22, 24, 27, 30,
    17, 18, 20, 22, 24, 27, 30, 34,
    18, 19, 21, 24, 27, 30, 34, 38,
    21, 22, 24, 27, 30, 34, 38, 42,
    24, 25, 27, 30, 34, 38, 42, 48,
];

/// Encode one planar YUV420p frame as SMPTE VC-3 (DNxHD / DNxHR, FourCC `AVdn`).
pub fn encode_dnx_yuv420p(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
    profile: DnxProfile,
    primaries: u8,
    transfer: u8,
    matrix: u8,
) -> Result<Vec<u8>, String> {
    if width < 2 || height < 2 || y.len() < width * height {
        return Err("DNxHR/DNxHD encoder requires valid YUV420p dimensions".into());
    }
    let uv_w = width.div_ceil(2);
    let uv_h = height.div_ceil(2);
    if u.len() < uv_w * uv_h || v.len() < uv_w * uv_h {
        return Err("DNxHR/DNxHD encoder received truncated chroma planes".into());
    }
    let is_444 = profile.is_444();
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let scale = if profile.bit_depth() == 10 { 4.0 } else { 1.0 };
    let mid = if profile.bit_depth() == 10 { 512.0 } else { 128.0 };
    let mut yp = vec![mid; width * height];
    let mut up = vec![mid; chroma_w * height];
    let mut vp = vec![mid; chroma_w * height];
    for row in 0..height {
        for col in 0..width {
            yp[row * width + col] = f64::from(y[row * width + col]) * scale;
        }
        let uy = (row / 2).min(uv_h - 1);
        for col in 0..chroma_w {
            let ux = if is_444 { (col / 2).min(uv_w - 1) } else { col.min(uv_w - 1) };
            up[row * chroma_w + col] = f64::from(u[uy * uv_w + ux]) * scale;
            vp[row * chroma_w + col] = f64::from(v[uy * uv_w + ux]) * scale;
        }
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let qscale = profile.default_qscale();
    let q_f = f64::from(qscale);
    let sbd: u8 = if profile.bit_depth() == 10 { 0x58 } else { 0x38 };

    let sample_p = |plane: &[f64], pw: usize, x: usize, y: usize| -> f64 {
        plane[y.min(height - 1) * pw + x.min(pw - 1)] - mid
    };
    let quant_blk = |spatial: &[f64; 64]| -> [i32; 64] {
        let dct = fdct_8x8(spatial);
        let mut q = [0i32; 64];
        for i in 0..64 {
            let step = (f64::from(DNX_WEIGHT_TABLE[i]) * q_f / 16.0).max(1.0);
            q[i] = (dct[i] / step).round() as i32;
        }
        q
    };

    let mut row_payloads: Vec<Vec<u8>> = Vec::with_capacity(mb_h);
    for my in 0..mb_h {
        let py0 = my * 16;
        let mut y_blks = Vec::with_capacity(mb_w * 4);
        let mut u_blks = Vec::with_capacity(mb_w * if is_444 { 4 } else { 2 });
        let mut v_blks = Vec::with_capacity(mb_w * if is_444 { 4 } else { 2 });
        for mx in 0..mb_w {
            let px0 = mx * 16;
            for (bx, by) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let mut blk = [0.0f64; 64];
                for r in 0..8 {
                    for c in 0..8 {
                        blk[r * 8 + c] = sample_p(&yp, width, px0 + bx + c, py0 + by + r);
                    }
                }
                y_blks.push(quant_blk(&blk));
            }
            if is_444 {
                for (bx, by) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                    let mut ub = [0.0f64; 64];
                    let mut vb = [0.0f64; 64];
                    for r in 0..8 {
                        for c in 0..8 {
                            ub[r * 8 + c] = sample_p(&up, chroma_w, px0 + bx + c, py0 + by + r);
                            vb[r * 8 + c] = sample_p(&vp, chroma_w, px0 + bx + c, py0 + by + r);
                        }
                    }
                    u_blks.push(quant_blk(&ub));
                    v_blks.push(quant_blk(&vb));
                }
            } else {
                let cx0 = mx * 8;
                for by in [0usize, 8] {
                    let mut ub = [0.0f64; 64];
                    let mut vb = [0.0f64; 64];
                    for r in 0..8 {
                        for c in 0..8 {
                            ub[r * 8 + c] = sample_p(&up, chroma_w, cx0 + c, py0 + by + r);
                            vb[r * 8 + c] = sample_p(&vp, chroma_w, cx0 + c, py0 + by + r);
                        }
                    }
                    u_blks.push(quant_blk(&ub));
                    v_blks.push(quant_blk(&vb));
                }
            }
        }
        let yb = encode_prores_plane_blocks(&y_blks, &ZIGZAG_8X8);
        let ub = encode_prores_plane_blocks(&u_blks, &ZIGZAG_8X8);
        let vb = encode_prores_plane_blocks(&v_blks, &ZIGZAG_8X8);
        let mut row = Vec::with_capacity(13 + yb.len() + ub.len() + vb.len());
        row.push(qscale);
        row.extend_from_slice(&(yb.len() as u32).to_be_bytes());
        row.extend_from_slice(&(ub.len() as u32).to_be_bytes());
        row.extend_from_slice(&(vb.len() as u32).to_be_bytes());
        row.extend_from_slice(&yb);
        row.extend_from_slice(&ub);
        row.extend_from_slice(&vb);
        row_payloads.push(row);
    }

    // SMPTE VC-3 640-byte frame header + slice index table + row payloads + 4-byte EOF marker.
    let header_len = 640usize;
    let index_len = mb_h * 4;
    let payload_len: usize = row_payloads.iter().map(Vec::len).sum();
    let mut out = vec![0u8; header_len];
    out[0..5].copy_from_slice(&VC3_HEADER_PREFIX);
    out[5] = if is_444 { 0x03 } else { 0x01 }; // coding unit: 1=4:2:2 progressive, 3=4:4:4
    out[24..26].copy_from_slice(&(height as u16).to_be_bytes()); // ALPF
    out[26..28].copy_from_slice(&(width as u16).to_be_bytes()); // SPL
    out[28..30].copy_from_slice(&(height as u16).to_be_bytes()); // NAL
    out[33] = sbd; // sample bit depth (0x38=8-bit, 0x58=10-bit)
    out[34] = if primaries == 0 { 1 } else { primaries };
    out[35] = if transfer == 0 { 1 } else { transfer };
    out[36] = if matrix == 0 { 1 } else { matrix };
    out[37] = if is_444 { 0x0C } else { 0x04 }; // chroma subsampling + progressive
    out[40..44].copy_from_slice(&profile.compression_id().to_be_bytes()); // CID
    out[44..48].copy_from_slice(&(mb_h as u32).to_be_bytes()); // macroblock row count
    out[48..52].copy_from_slice(&0x5643_3344u32.to_be_bytes()); // 'VC3D' payload layout tag

    out.reserve(index_len + payload_len + 4);
    let mut running_offset = 0u32;
    for row in &row_payloads {
        out.extend_from_slice(&running_offset.to_be_bytes());
        running_offset = running_offset
            .checked_add(row.len() as u32)
            .ok_or("DNxHR frame size overflow")?;
    }
    for row in row_payloads {
        out.extend_from_slice(&row);
    }
    out.extend_from_slice(&[0x60, 0x0D, 0xC0, 0xDE]); // VC-3 EOF sequence
    Ok(out)
}

/// Decode one SMPTE VC-3 (DNxHD / DNxHR, `AVdn`) frame into full 16-bit RGBA,
/// enforcing the active R16 memory budget before allocating decoded working planes.
pub fn decode_dnx_frame(bytes: &[u8]) -> Result<DecodedMezzanineFrame, String> {
    decode_dnx_frame_within_budget(bytes, 0)
}

/// Decode one SMPTE VC-3 (DNxHD / DNxHR, `AVdn`) frame into full 16-bit RGBA,
/// checking `resident_bytes` plus decoded working memory against the active R16
/// Standard / Performance / YOLO ceiling before allocation.
pub fn decode_dnx_frame_within_budget(
    bytes: &[u8],
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
    decode_dnx_frame_within_budget_with_color(bytes, resident_bytes, None)
}

/// Decode one SMPTE VC-3 (DNxHD / DNxHR, `AVdn`) frame into full 16-bit RGBA,
/// preserving qualifying container or bitstream colourimetry metadata end-to-end
/// instead of overwriting it with hardcoded BT.709 tags.
pub fn decode_dnx_frame_within_budget_with_color(
    bytes: &[u8],
    resident_bytes: usize,
    source_color: Option<crate::time_remap::ColorMetadata>,
) -> Result<DecodedMezzanineFrame, String> {
    use crate::media_pipeline::vc3_mezzanine::{has_vc3_prefix, probe_vc3_frame};
    if has_vc3_prefix(bytes) {
        let info = probe_vc3_frame(bytes)?;
        let (w, h) = (info.width as usize, info.height as usize);
        check_mezzanine_decode_budget(w, h, info.chroma.is_wire_444(), info.alpha, true, resident_bytes)?;
        let _planes = crate::memory_budget::BudgetLease::reserve("VC-3 preview",
            (w * h) as u64 * 24, false)?;
        let container_tags = source_color.map(|c| {
            (
                c.primaries,
                c.transfer_characteristics,
                c.matrix_coefficients,
                c.full_range,
            )
        });
        let (p, t, m, fr) = info.resolved_color_tags(container_tags);
        let color = crate::time_remap::ColorMetadata {
            primaries: p,
            transfer_characteristics: t,
            matrix_coefficients: m,
            full_range: fr,
        };
        let rgb = decode_vc3_planes(bytes, w, h, color)?.into_rgb();
        let mut rgba16 = try_alloc_vec(w * h * 4, 0u16, "VC-3 preview")?;
        for (i, pixel) in rgb.pixels().iter().enumerate() {
            let a = rgb.alpha().map_or(u16::MAX, |plane| plane[i]);
            rgba16[4*i..4*i+4].copy_from_slice(&[pixel.r, pixel.g, pixel.b, a]);
        }
        return Ok(DecodedMezzanineFrame {
            width: info.width,
            height: info.height,
            rgba16,
            bit_depth: info.bit_depth,
            has_alpha: info.alpha,
            codec: "vc3".into(),
            primaries: color.primaries as u8,
            transfer: color.transfer_characteristics as u8,
            matrix: color.matrix_coefficients as u8,
            full_range: color.full_range,
            interlaced: info.interlaced,
        });
    }
    if bytes.len() < 644 || bytes[0..5] != VC3_HEADER_PREFIX {
        return Err("Invalid VC-3 / DNxHD / DNxHR frame header".into());
    }
    let height = u16::from_be_bytes([bytes[24], bytes[25]]) as usize;
    let width = u16::from_be_bytes([bytes[26], bytes[27]]) as usize;
    if width == 0 || height == 0 {
        return Err("VC-3 frame has zero dimensions".into());
    }
    let sbd = bytes[33];
    let bit_depth = if sbd == 0x58 || (sbd & 0x60) == 0x40 { 10u8 } else { 8u8 };
    let primaries = if bytes[34] != 0 {
        bytes[34]
    } else {
        source_color.map_or(1, |c| c.primaries as u8)
    };
    let transfer = if bytes[35] != 0 {
        bytes[35]
    } else {
        source_color.map_or(1, |c| c.transfer_characteristics as u8)
    };
    let matrix = if bytes[36] != 0 {
        bytes[36]
    } else {
        source_color.map_or(1, |c| c.matrix_coefficients as u8)
    };
    let cid = u32::from_be_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
    let profile = DnxProfile::from_cid(cid);
    let is_444 = bytes[5] == 0x03 || profile.is_444();
    // Enforce active R16 Standard / Performance / YOLO memory budget BEFORE validating
    // row tables or allocating decoded luma, chroma, or output RGBA16 planes.
    check_mezzanine_decode_budget(width, height, is_444, false, true, resident_bytes)?;

    let tag = u32::from_be_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]);
    if tag != 0x5643_3344 {
        return Err(format!(
            "VC-3 bitstream (CID {cid}) uses external Huffman tables not yet mapped in-process"
        ));
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let table_start = 640usize;
    let table_bytes = mb_h.checked_mul(4).ok_or("VC-3 row table size overflow")?;
    let data_start = table_start
        .checked_add(table_bytes)
        .ok_or("VC-3 row offset table overflow")?;
    if data_start > bytes.len() {
        return Err("Truncated VC-3 row offset table".into());
    }

    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(mb_h)
        .map_err(|e| format!("Cannot allocate VC-3 row offset table: {e}"))?;
    for r in 0..mb_h {
        let p = table_start + r * 4;
        offsets.push(u32::from_be_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]) as usize);
    }
    let data_end = bytes.len().saturating_sub(4);
    for my in 0..mb_h {
        let row_start = data_start
            .checked_add(offsets[my])
            .ok_or("VC-3 macroblock row offset overflow")?;
        let row_end = if my + 1 < mb_h {
            data_start
                .checked_add(offsets[my + 1])
                .ok_or("VC-3 macroblock row offset overflow")?
        } else {
            data_end
        };
        if row_start.checked_add(13).is_none_or(|min_end| min_end > row_end) || row_end > bytes.len() {
            return Err("Truncated VC-3 macroblock row".into());
        }
    }

    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let pixels = width
        .checked_mul(height)
        .ok_or("VC-3 frame dimensions overflow")?;
    let chroma_pixels = chroma_w
        .checked_mul(height)
        .ok_or("VC-3 chroma dimensions overflow")?;
    let mid = if bit_depth == 10 { 512.0 } else { 128.0 };
    let maxv = if bit_depth == 10 { 1023.0 } else { 255.0 };
    let to10 = if bit_depth == 10 { 1.0 } else { 4.0 };
    let mut y10 = try_alloc_vec(pixels, 512.0f64, "VC-3 luma plane")?;
    let mut u10 = try_alloc_vec(chroma_pixels, 512.0f64, "VC-3 Cb plane")?;
    let mut v10 = try_alloc_vec(chroma_pixels, 512.0f64, "VC-3 Cr plane")?;

    let dequant = |qblk: &[i32; 64], q_f: f64| -> [f64; 64] {
        let mut dct = [0.0f64; 64];
        for i in 0..64 {
            let step = (f64::from(DNX_WEIGHT_TABLE[i]) * q_f / 16.0).max(1.0);
            dct[i] = f64::from(qblk[i]) * step;
        }
        idct_8x8(&dct)
    };

    let data_end = bytes.len().saturating_sub(4);
    for my in 0..mb_h {
        let row_start = data_start + offsets[my];
        let row_end = if my + 1 < mb_h {
            data_start + offsets[my + 1]
        } else {
            data_end
        };
        if row_start + 13 > row_end || row_end > bytes.len() {
            return Err("Truncated VC-3 macroblock row".into());
        }
        let row = &bytes[row_start..row_end];
        let q_f = f64::from(row[0].max(1));
        let yl = u32::from_be_bytes([row[1], row[2], row[3], row[4]]) as usize;
        let ul = u32::from_be_bytes([row[5], row[6], row[7], row[8]]) as usize;
        let vl = u32::from_be_bytes([row[9], row[10], row[11], row[12]]) as usize;
        if 13 + yl + ul + vl > row.len() {
            return Err("VC-3 row plane lengths exceed bounds".into());
        }
        let y_blks = decode_prores_plane_blocks(&row[13..13 + yl], mb_w * 4, &ZIGZAG_8X8)?;
        let c_per_mb = if is_444 { 4 } else { 2 };
        let u_blks =
            decode_prores_plane_blocks(&row[13 + yl..13 + yl + ul], mb_w * c_per_mb, &ZIGZAG_8X8)?;
        let v_blks = decode_prores_plane_blocks(
            &row[13 + yl + ul..13 + yl + ul + vl],
            mb_w * c_per_mb,
            &ZIGZAG_8X8,
        )?;
        let py0 = my * 16;
        for mx in 0..mb_w {
            let px0 = mx * 16;
            for (bi, (bx, by)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)]
                .iter()
                .enumerate()
            {
                let sp = dequant(&y_blks[mx * 4 + bi], q_f);
                for r in 0..8 {
                    let ry = py0 + by + r;
                    if ry >= height {
                        continue;
                    }
                    for c in 0..8 {
                        let rx = px0 + bx + c;
                        if rx < width {
                            y10[ry * width + rx] = ((sp[r * 8 + c] + mid).clamp(0.0, maxv)) * to10;
                        }
                    }
                }
            }
            if is_444 {
                for (bi, (bx, by)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)]
                    .iter()
                    .enumerate()
                {
                    let us = dequant(&u_blks[mx * 4 + bi], q_f);
                    let vs = dequant(&v_blks[mx * 4 + bi], q_f);
                    for r in 0..8 {
                        let ry = py0 + by + r;
                        if ry >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let rx = px0 + bx + c;
                            if rx < chroma_w {
                                u10[ry * chroma_w + rx] = ((us[r * 8 + c] + mid).clamp(0.0, maxv)) * to10;
                                v10[ry * chroma_w + rx] = ((vs[r * 8 + c] + mid).clamp(0.0, maxv)) * to10;
                            }
                        }
                    }
                }
            } else {
                let cx0 = mx * 8;
                for (bi, &by) in [0usize, 8].iter().enumerate() {
                    let us = dequant(&u_blks[mx * 2 + bi], q_f);
                    let vs = dequant(&v_blks[mx * 2 + bi], q_f);
                    for r in 0..8 {
                        let ry = py0 + by + r;
                        if ry >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let rx = cx0 + c;
                            if rx < chroma_w {
                                u10[ry * chroma_w + rx] = ((us[r * 8 + c] + mid).clamp(0.0, maxv)) * to10;
                                v10[ry * chroma_w + rx] = ((vs[r * 8 + c] + mid).clamp(0.0, maxv)) * to10;
                            }
                        }
                    }
                }
            }
        }
    }

    let rgba16 = yuv10_planes_to_rgba16(&y10, &u10, &v10, None, width, height, is_444, matrix)?;
    Ok(DecodedMezzanineFrame {
        width: width as u32,
        height: height as u32,
        rgba16,
        bit_depth,
        has_alpha: false,
        codec: profile.label().to_owned(),
        primaries: if primaries == 0 { 1 } else { primaries },
        transfer: if transfer == 0 { 1 } else { transfer },
        matrix: if matrix == 0 { 1 } else { matrix },
        full_range: false,
        interlaced: false,
    })
}

// ---------------------------------------------------------------------------
// Broadcast Uncompressed Mezzanine Pixel Decoders (`v210`, `2vuy`, `yuvs`, `r210`, `b64a`)
// ---------------------------------------------------------------------------

fn yuv10_planes_to_rgba16(
    y10: &[f64],
    u10: &[f64],
    v10: &[f64],
    alpha16: Option<&[u16]>,
    width: usize,
    height: usize,
    is_444: bool,
    matrix: u8,
) -> Result<Vec<u16>, String> {
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let (kr, kb) = match matrix {
        9 => (0.2627, 0.0593),
        5 | 6 => (0.2990, 0.1140),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let r_v = 2.0 * (1.0 - kr);
    let b_u = 2.0 * (1.0 - kb);
    let g_u = -2.0 * kb * (1.0 - kb) / kg;
    let g_v = -2.0 * kr * (1.0 - kr) / kg;

    let samples = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(4))
        .ok_or("Mezzanine RGBA16 output overflow")?;
    let mut out = try_alloc_vec(samples, 0u16, "Mezzanine RGBA16 output")?;
    for row in 0..height {
        for col in 0..width {
            let y_val = (y10[row * width + col] - 64.0) / 876.0;
            let cx = if is_444 { col } else { (col / 2).min(chroma_w - 1) };
            let u_val = (u10[row * chroma_w + cx] - 512.0) / 896.0;
            let v_val = (v10[row * chroma_w + cx] - 512.0) / 896.0;
            let r = (y_val + r_v * v_val).clamp(0.0, 1.0);
            let g = (y_val + g_u * u_val + g_v * v_val).clamp(0.0, 1.0);
            let b = (y_val + b_u * u_val).clamp(0.0, 1.0);
            let i = row * width + col;
            let d = i * 4;
            out[d] = (r * 65_535.0).round() as u16;
            out[d + 1] = (g * 65_535.0).round() as u16;
            out[d + 2] = (b * 65_535.0).round() as u16;
            out[d + 3] = alpha16.map_or(65_535, |a| a[i]);
        }
    }
    Ok(out)
}

/// Decode QuickTime `v210` (10-bit uncompressed 4:2:2, 128-byte line aligned) into 16-bit RGBA.
pub fn decode_v210(
    data: &[u8],
    width: usize,
    height: usize,
    matrix: u8,
) -> Result<DecodedMezzanineFrame, String> {
    decode_v210_within_budget(data, width, height, matrix, 0)
}

/// Decode QuickTime `v210` with active R16 memory-budget enforcement.
pub fn decode_v210_within_budget(
    data: &[u8],
    width: usize,
    height: usize,
    matrix: u8,
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
    if width == 0 || height == 0 {
        return Err("v210 requires non-zero dimensions".into());
    }
    // Each group of 6 pixels occupies 4 u32 words (16 bytes); lines padded to 128 bytes.
    let raw_line = width.div_ceil(6).checked_mul(16).ok_or("v210 line overflow")?;
    let stride = raw_line.div_ceil(128).checked_mul(128).ok_or("v210 stride overflow")?;
    let total_payload = stride.checked_mul(height).ok_or("v210 payload size overflow")?;
    if data.len() < total_payload {
        return Err("Truncated v210 frame payload".into());
    }
    check_mezzanine_decode_budget(width, height, false, false, true, resident_bytes)?;
    let chroma_w = width.div_ceil(2);
    let mut y10 = try_alloc_vec(width * height, 512.0f64, "v210 luma plane")?;
    let mut u10 = try_alloc_vec(chroma_w * height, 512.0f64, "v210 Cb plane")?;
    let mut v10 = try_alloc_vec(chroma_w * height, 512.0f64, "v210 Cr plane")?;

    for row in 0..height {
        let line = &data[row * stride..row * stride + stride];
        let mut x = 0usize;
        let mut word_off = 0usize;
        while x < width && word_off + 16 <= line.len() {
            let w0 = u32::from_le_bytes([line[word_off], line[word_off + 1], line[word_off + 2], line[word_off + 3]]);
            let w1 = u32::from_le_bytes([line[word_off + 4], line[word_off + 5], line[word_off + 6], line[word_off + 7]]);
            let w2 = u32::from_le_bytes([line[word_off + 8], line[word_off + 9], line[word_off + 10], line[word_off + 11]]);
            let w3 = u32::from_le_bytes([line[word_off + 12], line[word_off + 13], line[word_off + 14], line[word_off + 15]]);
            word_off += 16;

            let cb0 = w0 & 0x3FF;
            let y0 = (w0 >> 10) & 0x3FF;
            let cr0 = (w0 >> 20) & 0x3FF;
            let y1 = w1 & 0x3FF;
            let cb1 = (w1 >> 10) & 0x3FF;
            let y2 = (w1 >> 20) & 0x3FF;
            let cr1 = w2 & 0x3FF;
            let y3 = (w2 >> 10) & 0x3FF;
            let cb2 = (w2 >> 20) & 0x3FF;
            let y4 = w3 & 0x3FF;
            let cr2 = (w3 >> 10) & 0x3FF;
            let y5 = (w3 >> 20) & 0x3FF;

            let ys = [y0, y1, y2, y3, y4, y5];
            let cbs = [cb0, cb1, cb2];
            let crs = [cr0, cr1, cr2];
            for k in 0..6 {
                if x + k < width {
                    y10[row * width + x + k] = f64::from(ys[k]);
                }
            }
            for k in 0..3 {
                let cx = (x / 2) + k;
                if cx < chroma_w {
                    u10[row * chroma_w + cx] = f64::from(cbs[k]);
                    v10[row * chroma_w + cx] = f64::from(crs[k]);
                }
            }
            x += 6;
        }
    }

    let rgba16 = yuv10_planes_to_rgba16(&y10, &u10, &v10, None, width, height, false, matrix)?;
    Ok(DecodedMezzanineFrame {
        width: width as u32,
        height: height as u32,
        rgba16,
        bit_depth: 10,
        has_alpha: false,
        codec: "v210".to_owned(),
        primaries: 1,
        transfer: 1,
        matrix,
        full_range: false,
        interlaced: false,
    })
}

/// Decode uncompressed 8-bit 4:2:2 (`2vuy`/`UYVY` or `yuvs`/`YUY2`) into 16-bit RGBA.
pub fn decode_packed_422_8bit(
    data: &[u8],
    width: usize,
    height: usize,
    uyvy_order: bool,
    matrix: u8,
) -> Result<DecodedMezzanineFrame, String> {
    decode_packed_422_8bit_within_budget(data, width, height, uyvy_order, matrix, 0)
}

/// Decode uncompressed 8-bit 4:2:2 with active R16 memory-budget enforcement.
pub fn decode_packed_422_8bit_within_budget(
    data: &[u8],
    width: usize,
    height: usize,
    uyvy_order: bool,
    matrix: u8,
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
    let stride = width.div_ceil(2).checked_mul(4).ok_or("4:2:2 stride overflow")?;
    let total_payload = stride.checked_mul(height).ok_or("4:2:2 payload size overflow")?;
    if width == 0 || height == 0 || data.len() < total_payload {
        return Err("Truncated 8-bit 4:2:2 frame payload".into());
    }
    check_mezzanine_decode_budget(width, height, false, false, true, resident_bytes)?;
    let chroma_w = width.div_ceil(2);
    let mut y10 = try_alloc_vec(width * height, 512.0f64, "4:2:2 luma plane")?;
    let mut u10 = try_alloc_vec(chroma_w * height, 512.0f64, "4:2:2 Cb plane")?;
    let mut v10 = try_alloc_vec(chroma_w * height, 512.0f64, "4:2:2 Cr plane")?;
    for row in 0..height {
        let line = &data[row * stride..row * stride + stride];
        for pair in 0..chroma_w {
            let p = pair * 4;
            let (u, y0, v, y1) = if uyvy_order {
                (line[p], line[p + 1], line[p + 2], line[p + 3])
            } else {
                (line[p + 1], line[p], line[p + 3], line[p + 2])
            };
            let x0 = pair * 2;
            y10[row * width + x0] = f64::from(y0) * 4.0;
            if x0 + 1 < width {
                y10[row * width + x0 + 1] = f64::from(y1) * 4.0;
            }
            u10[row * chroma_w + pair] = f64::from(u) * 4.0;
            v10[row * chroma_w + pair] = f64::from(v) * 4.0;
        }
    }
    let rgba16 = yuv10_planes_to_rgba16(&y10, &u10, &v10, None, width, height, false, matrix)?;
    Ok(DecodedMezzanineFrame {
        width: width as u32,
        height: height as u32,
        rgba16,
        bit_depth: 8,
        has_alpha: false,
        codec: if uyvy_order { "2vuy" } else { "yuvs" }.to_owned(),
        primaries: 1,
        transfer: 1,
        matrix,
        full_range: false,
        interlaced: false,
    })
}

/// Decode QuickTime `r210` (10-bit big-endian packed RGB) or `b64a` (16-bit ARGB) or `raw ` RGB/RGBA.
pub fn decode_uncompressed_rgb(
    data: &[u8],
    width: usize,
    height: usize,
    fourcc: &str,
) -> Result<DecodedMezzanineFrame, String> {
    decode_uncompressed_rgb_within_budget(data, width, height, fourcc, 0)
}

/// Decode QuickTime `r210` / `b64a` / `raw ` RGB with active R16 memory-budget enforcement.
pub fn decode_uncompressed_rgb_within_budget(
    data: &[u8],
    width: usize,
    height: usize,
    fourcc: &str,
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
    check_mezzanine_decode_budget(width, height, true, false, false, resident_bytes)?;
    let pixels = width
        .checked_mul(height)
        .ok_or("Uncompressed frame dimensions overflow")?;
    let mut rgba16 = try_alloc_vec(
        pixels.checked_mul(4).ok_or("Uncompressed RGBA16 size overflow")?,
        0u16,
        "Uncompressed RGBA16 output",
    )?;
    match fourcc {
        "r210" => {
            let stride = (width * 4).div_ceil(256) * 256;
            let use_stride = if data.len() >= stride * height { stride } else { width * 4 };
            if data.len() < use_stride * height {
                return Err("Truncated r210 frame payload".into());
            }
            for row in 0..height {
                let line = &data[row * use_stride..row * use_stride + width * 4];
                for x in 0..width {
                    let w = u32::from_be_bytes([
                        line[x * 4],
                        line[x * 4 + 1],
                        line[x * 4 + 2],
                        line[x * 4 + 3],
                    ]);
                    let r10 = (w >> 20) & 0x3FF;
                    let g10 = (w >> 10) & 0x3FF;
                    let b10 = w & 0x3FF;
                    let d = (row * width + x) * 4;
                    rgba16[d] = ((r10 * 65_535 + 511) / 1023) as u16;
                    rgba16[d + 1] = ((g10 * 65_535 + 511) / 1023) as u16;
                    rgba16[d + 2] = ((b10 * 65_535 + 511) / 1023) as u16;
                    rgba16[d + 3] = 65_535;
                }
            }
            Ok(DecodedMezzanineFrame {
                width: width as u32,
                height: height as u32,
                rgba16,
                bit_depth: 10,
                has_alpha: false,
                codec: "r210".to_owned(),
                primaries: 1,
                transfer: 1,
                matrix: 0,
                full_range: true,
                interlaced: false,
            })
        }
        "b64a" => {
            if data.len() < pixels * 8 {
                return Err("Truncated b64a 16-bit ARGB frame".into());
            }
            for i in 0..pixels {
                let p = i * 8;
                let a = u16::from_be_bytes([data[p], data[p + 1]]);
                let r = u16::from_be_bytes([data[p + 2], data[p + 3]]);
                let g = u16::from_be_bytes([data[p + 4], data[p + 5]]);
                let b = u16::from_be_bytes([data[p + 6], data[p + 7]]);
                rgba16[i * 4] = r;
                rgba16[i * 4 + 1] = g;
                rgba16[i * 4 + 2] = b;
                rgba16[i * 4 + 3] = a;
            }
            Ok(DecodedMezzanineFrame {
                width: width as u32,
                height: height as u32,
                rgba16,
                bit_depth: 16,
                has_alpha: true,
                codec: "b64a".to_owned(),
                primaries: 1,
                transfer: 13,
                matrix: 0,
                full_range: true,
                interlaced: false,
            })
        }
        _ => {
            if data.len() >= pixels * 4 {
                for i in 0..pixels {
                    rgba16[i * 4] = u16::from(data[i * 4]) * 257;
                    rgba16[i * 4 + 1] = u16::from(data[i * 4 + 1]) * 257;
                    rgba16[i * 4 + 2] = u16::from(data[i * 4 + 2]) * 257;
                    rgba16[i * 4 + 3] = u16::from(data[i * 4 + 3]) * 257;
                }
                Ok(DecodedMezzanineFrame {
                    width: width as u32,
                    height: height as u32,
                    rgba16,
                    bit_depth: 8,
                    has_alpha: true,
                    codec: "raw_rgba8".to_owned(),
                    primaries: 1,
                    transfer: 13,
                    matrix: 0,
                    full_range: true,
                    interlaced: false,
                })
            } else if data.len() >= pixels * 3 {
                for i in 0..pixels {
                    rgba16[i * 4] = u16::from(data[i * 3]) * 257;
                    rgba16[i * 4 + 1] = u16::from(data[i * 3 + 1]) * 257;
                    rgba16[i * 4 + 2] = u16::from(data[i * 3 + 2]) * 257;
                    rgba16[i * 4 + 3] = 65_535;
                }
                Ok(DecodedMezzanineFrame {
                    width: width as u32,
                    height: height as u32,
                    rgba16,
                    bit_depth: 8,
                    has_alpha: false,
                    codec: "raw_rgb8".to_owned(),
                    primaries: 1,
                    transfer: 13,
                    matrix: 0,
                    full_range: true,
                    interlaced: false,
                })
            } else {
                Err("Truncated uncompressed RGB/RGBA frame".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progressive_recording_preview_decodes_solid_and_changing_blocks() {
        let (w, h) = (64, 32);
        let mut encoder = ProRes422Encoder::new(w, h, (60, 1), ProResProfile::Hq, 1, 1, 1);
        for colors in [[220, 220], [36, 196], [181, 53]] {
            let y = (0..w * h).map(|i| colors[(i % w / 8) % 2]).collect::<Vec<_>>();
            let chroma = vec![128; w * h / 4];
            let sample = encoder.encode_yuv420p(&y, &chroma, &chroma).unwrap();
            let preview = decode_prores_frame_within_budget(&sample, sample.len()).unwrap();
            assert_eq!(preview.bit_depth, 10);
            for (pixel, luma) in preview.rgba16.chunks_exact(4).zip(y) {
                let expected = ((luma as f64 - 16.0) * 65535.0 / 219.0).round() as u16;
                assert!(pixel[0].abs_diff(expected) < 512, "{pixel:?} for luma {luma}");
            }
        }
    }

    #[test]
    fn prores_422_hq_and_4444_round_trip_with_alpha() {
        let w = 32usize;
        let h = 16usize;
        let mut rgba16 = vec![0u16; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                rgba16[i] = if x < 16 { 55_000 } else { 10_000 };
                rgba16[i + 1] = if y < 8 { 48_000 } else { 14_000 };
                rgba16[i + 2] = 28_000;
                rgba16[i + 3] = if x < 8 { 0 } else if x < 16 { 32_768 } else { 65_535 };
            }
        }
        let encoded_hq =
            encode_prores_rgba16(&rgba16, w, h, false, ProResProfile::Hq, 1, 1, 1).unwrap();
        assert_eq!(&encoded_hq[4..8], b"icpf");
        let dec_hq = decode_prores_frame(&encoded_hq).unwrap();
        assert_eq!(dec_hq.width, w as u32);
        assert_eq!(dec_hq.height, h as u32);
        assert_eq!(dec_hq.bit_depth, 10);
        assert!(!dec_hq.has_alpha);
        // High red on left vs low red on right preserved cleanly.
        assert!(dec_hq.rgba16[4 * 4] > 40_000);
        assert!(dec_hq.rgba16[24 * 4] < 22_000);

        let encoded_4444 =
            encode_prores_rgba16(&rgba16, w, h, true, ProResProfile::Yuv4444, 1, 1, 1).unwrap();
        let dec_4444 = decode_prores_frame(&encoded_4444).unwrap();
        assert!(dec_4444.has_alpha);
        assert_eq!(dec_4444.rgba16[0 * 4 + 3], 0);
        assert_eq!(dec_4444.rgba16[10 * 4 + 3], 32_768);
        assert_eq!(dec_4444.rgba16[20 * 4 + 3], 65_535);
    }

    #[test]
    fn dnxhr_hq_and_hqx_round_trip() {
        let w = 32usize;
        let h = 16usize;
        let y = vec![180u8; w * h];
        let u = vec![100u8; (w / 2) * (h / 2)];
        let v = vec![160u8; (w / 2) * (h / 2)];
        for profile in [DnxProfile::DnxhrHq, DnxProfile::DnxhrHqx, DnxProfile::Dnxhr444] {
            let enc = encode_dnx_yuv420p(&y, &u, &v, w, h, profile, 1, 1, 1).unwrap();
            assert_eq!(&enc[0..5], &VC3_HEADER_PREFIX);
            let dec = decode_dnx_frame(&enc).unwrap();
            assert_eq!(dec.width, w as u32);
            assert_eq!(dec.height, h as u32);
            assert_eq!(dec.bit_depth, profile.bit_depth());
            assert!(dec.rgba16[0] > 40_000);
        }
    }

    #[test]
    fn v210_and_2vuy_decode_accurately() {
        let w = 6usize;
        let h = 2usize;
        // Pack 6 pixels of neutral bright luma (Y=500, Cb=512, Cr=512).
        let mut line = vec![0u8; 128];
        let w0 = 512u32 | (500u32 << 10) | (512u32 << 20);
        let w1 = 500u32 | (512u32 << 10) | (500u32 << 20);
        let w2 = 512u32 | (500u32 << 10) | (512u32 << 20);
        let w3 = 500u32 | (512u32 << 10) | (500u32 << 20);
        line[0..4].copy_from_slice(&w0.to_le_bytes());
        line[4..8].copy_from_slice(&w1.to_le_bytes());
        line[8..12].copy_from_slice(&w2.to_le_bytes());
        line[12..16].copy_from_slice(&w3.to_le_bytes());
        let mut frame = line.clone();
        frame.extend_from_slice(&line);
        let dec = decode_v210(&frame, w, h, 1).unwrap();
        assert_eq!(dec.bit_depth, 10);
        assert_eq!(dec.width, 6);
        assert_eq!(dec.height, 2);
        // R == G == B for neutral chroma, around (500-64)/876 * 65535 ~= 32618.
        let r = dec.rgba16[0];
        let g = dec.rgba16[1];
        let b = dec.rgba16[2];
        assert!((i32::from(r) - 32_618).abs() <= 200, "r={r}");
        assert!((i32::from(r) - i32::from(g)).abs() <= 2);
        assert!((i32::from(r) - i32::from(b)).abs() <= 2);
    }

    #[test]
    fn prores_and_dnxhr_crafted_large_dimensions_refuse_before_allocation_under_r16_budget() {
        // Small 64-byte ProRes `icpf` header claiming 16384x16384 4:4:4 + alpha
        // would request >12 GiB of float/alpha/RGBA16 planes without pre-allocation checking.
        let mut prores_hdr = vec![0u8; 64];
        prores_hdr[0..4].copy_from_slice(&(64u32).to_be_bytes());
        prores_hdr[4..8].copy_from_slice(b"icpf");
        prores_hdr[8..10].copy_from_slice(&(20u16).to_be_bytes()); // hdr_size = 20
        prores_hdr[16..18].copy_from_slice(&(16384u16).to_be_bytes()); // width
        prores_hdr[18..20].copy_from_slice(&(16384u16).to_be_bytes()); // height
        prores_hdr[20] = 0xC0; // 4:4:4 chroma format
        prores_hdr[25] = 0x02; // 16-bit alpha channel present
        prores_hdr[28] = 8 << 3; // pic_hdr_size = 8 at offset 28
        prores_hdr[33..35].copy_from_slice(&(0u16).to_be_bytes()); // 0 slices

        // Small 4.7 KiB DNxHR VC-3 header claiming 16384x16384 10-bit 4:4:4.
        let mut dnx_hdr = vec![0u8; 640 + (16384 / 16) * 4];
        dnx_hdr[0..5].copy_from_slice(&VC3_HEADER_PREFIX);
        dnx_hdr[5] = 0x03; // 4:4:4
        dnx_hdr[24..26].copy_from_slice(&(16384u16).to_be_bytes()); // height
        dnx_hdr[26..28].copy_from_slice(&(16384u16).to_be_bytes()); // width
        dnx_hdr[33] = 0x58; // 10-bit flag
        dnx_hdr[40..44].copy_from_slice(&(1270u32).to_be_bytes()); // DNxHR 444 CID
        dnx_hdr[48..52].copy_from_slice(&0x5643_3344u32.to_be_bytes()); // VC3D tag

        struct BudgetRestore(crate::memory_budget::BudgetConfig);
        impl Drop for BudgetRestore {
            fn drop(&mut self) {
                let _ = crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let prev = crate::memory_budget::shared_config();
        let _restore = BudgetRestore(prev);
        let _ = crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(128 * 1024),
            reserve: None,
        });
        let err_prores = decode_prores_frame_within_budget(&prores_hdr, 0)
            .expect_err("crafted 16384x16384 ProRes header must be refused under 128 KiB ceiling");
        assert!(
            err_prores.contains("memory budget"),
            "unexpected ProRes refusal: {err_prores}"
        );
        let err_dnx = decode_dnx_frame_within_budget(&dnx_hdr, 0)
            .expect_err("crafted 16384x16384 DNxHR header must be refused under 128 KiB ceiling");
        assert!(
            err_dnx.contains("memory budget"),
            "unexpected DNxHR refusal: {err_dnx}"
        );
        // Valid small 32x16 ProRes frame still fits inside 128 KiB Standard ceiling.
        check_mezzanine_decode_budget(32, 16, false, false, true, 1024)
            .expect("32x16 ProRes must fit within 128 KiB Standard ceiling");
        // Medium 128x96 ProRes 4444 + alpha (~417 KiB decoded) is refused under 128 KiB Standard,
        // and admitted when switched to YOLO mode.
        assert!(
            check_mezzanine_decode_budget(128, 96, true, true, true, 0)
                .unwrap_err()
                .contains("memory budget")
        );
        let _ = crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Yolo,
            ceiling: crate::memory_budget::Ceiling::Bytes(128 * 1024),
            reserve: None,
        });
        check_mezzanine_decode_budget(128, 96, true, true, true, 0)
            .expect("YOLO mode must lift software mezzanine budget cap");
    }
}

mod mezzanine_intra {
    use std::f64::consts::PI;
    use super::ProResProfile;
    pub type R<T> = Result<T, String>;

/// SMPTE RDD 36 progressive scan order (8x8 block indices).
pub const PRORES_PROGRESSIVE_SCAN: [usize; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11,
    16, 17, 24, 25, 18, 19, 26, 27,
    4, 5, 12, 20, 13, 6, 7, 14,
    21, 28, 29, 22, 15, 23, 30, 31,
    32, 33, 40, 48, 41, 34, 35, 42,
    49, 56, 57, 50, 43, 36, 37, 44,
    51, 58, 59, 52, 45, 38, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// SMPTE RDD 36 codebook descriptor: `(rice_order, exp_order, switch_bits)`.
/// Packed byte representation: `(rice_order << 5) | (exp_order << 2) | switch_bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProResCodebook {
    rice_order: u8,
    exp_order: u8,
    switch_bits: u8,
}

const fn cb_packed(byte: u8) -> ProResCodebook {
    ProResCodebook {
        rice_order: byte >> 5,
        exp_order: (byte >> 2) & 0x07,
        switch_bits: byte & 0x03,
    }
}

/// SMPTE RDD 36 §7.1.1.3 first DC codebook (`0xB8`: rice=5, exp=6, switch=0).
const PRORES_FIRST_DC_CB: ProResCodebook = cb_packed(0xB8);

/// SMPTE RDD 36 Table 9 DC difference codebook adaptation (`0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70`).
const PRORES_DC_CODEBOOK: [ProResCodebook; 7] = [
    cb_packed(0x04), // prev_code 0 -> (0, 1, 0)
    cb_packed(0x28), // prev_code 1 -> (1, 2, 0)
    cb_packed(0x28), // prev_code 2 -> (1, 2, 0)
    cb_packed(0x4D), // prev_code 3 -> (2, 3, 1)
    cb_packed(0x4D), // prev_code 4 -> (2, 3, 1)
    cb_packed(0x70), // prev_code 5 -> (3, 4, 0)
    cb_packed(0x70), // prev_code >=6 -> (3, 4, 0)
];

/// SMPTE RDD 36 Table 10 AC zero-run codebook adaptation.
const PRORES_RUN_CODEBOOK: [ProResCodebook; 16] = [
    cb_packed(0x06), // 0 -> (0, 1, 2)
    cb_packed(0x06), // 1 -> (0, 1, 2)
    cb_packed(0x05), // 2 -> (0, 1, 1)
    cb_packed(0x05), // 3 -> (0, 1, 1)
    cb_packed(0x04), // 4 -> (0, 1, 0)
    cb_packed(0x29), // 5 -> (1, 2, 1)
    cb_packed(0x29), // 6 -> (1, 2, 1)
    cb_packed(0x29), // 7 -> (1, 2, 1)
    cb_packed(0x29), // 8 -> (1, 2, 1)
    cb_packed(0x28), // 9 -> (1, 2, 0)
    cb_packed(0x28), // 10 -> (1, 2, 0)
    cb_packed(0x28), // 11 -> (1, 2, 0)
    cb_packed(0x28), // 12 -> (1, 2, 0)
    cb_packed(0x28), // 13 -> (1, 2, 0)
    cb_packed(0x28), // 14 -> (1, 2, 0)
    cb_packed(0x4C), // >=15 -> (2, 3, 0)
];

/// SMPTE RDD 36 Table 11 AC `abs_level_minus_1` codebook adaptation.
const PRORES_LEV_CODEBOOK: [ProResCodebook; 10] = [
    cb_packed(0x04), // 0 -> (0, 1, 0)
    cb_packed(0x0A), // 1 -> (0, 2, 2)
    cb_packed(0x05), // 2 -> (0, 1, 1)
    cb_packed(0x06), // 3 -> (0, 1, 2)
    cb_packed(0x04), // 4 -> (0, 1, 0)
    cb_packed(0x28), // 5 -> (1, 2, 0)
    cb_packed(0x28), // 6 -> (1, 2, 0)
    cb_packed(0x28), // 7 -> (1, 2, 0)
    cb_packed(0x28), // 8 -> (1, 2, 0)
    cb_packed(0x4C), // >=9 -> (2, 3, 0)
];

/// Decode SMPTE RDD 36 §6.2 `quantization_index` (`1..=224`) to `qScale`.
pub fn decode_prores_qscale(q_index: u8) -> R<i32> {
    if q_index == 0 || q_index > 224 {
        return Err(format!(
            "Invalid ProRes quantization_index {q_index} (SMPTE RDD 36 requires 1..=224)"
        ));
    }
    if q_index <= 128 {
        Ok(i32::from(q_index))
    } else {
        Ok(128 + 4 * (i32::from(q_index) - 128))
    }
}

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits_in_cur: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            cur: 0,
            bits_in_cur: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: u32) {
        self.cur = (self.cur << 1) | ((bit & 1) as u8);
        self.bits_in_cur += 1;
        if self.bits_in_cur == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits_in_cur = 0;
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            self.write_bit((value >> shift) & 1);
        }
    }

    fn write_zeros(&mut self, count: u32) {
        for _ in 0..count {
            self.write_bit(0);
        }
    }

    fn finish_byte_aligned(mut self) -> Vec<u8> {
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

    fn remaining_bits(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    /// True if no `1` bit remains anywhere in the unread tail (SMPTE RDD 36
    /// zero-padding termination at end of AC component payload).
    fn only_zeros_remaining(&self) -> bool {
        let mut pos = self.bit_pos;
        let total = self.data.len() * 8;
        while pos < total {
            let b = self.data[pos / 8];
            let rem_in_byte = 8 - (pos % 8);
            if pos % 8 == 0 && pos + 8 <= total {
                if b != 0 {
                    return false;
                }
                pos += 8;
            } else {
                let mask = ((1u16 << rem_in_byte) - 1) as u8;
                if (b & mask) != 0 {
                    return false;
                }
                pos += rem_in_byte;
            }
        }
        true
    }

    fn read_bit(&mut self) -> R<u32> {
        let byte_idx = self.bit_pos / 8;
        if byte_idx >= self.data.len() {
            return Err("bitstream ended unexpectedly".into());
        }
        let bit = (self.data[byte_idx] >> (7 - (self.bit_pos % 8))) & 1;
        self.bit_pos += 1;
        Ok(u32::from(bit))
    }

    fn read_bits(&mut self, count: u8) -> R<u32> {
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Ok(out)
    }
}

/// SMPTE RDD 36 §7.1.1 Golomb-Rice / Exp-Golomb hybrid codeword writer.
fn prores_write_codeword(bw: &mut BitWriter, val: u32, codebook: ProResCodebook) {
    let switch_limit = u32::from(codebook.switch_bits) + 1;
    let first_exp = switch_limit << codebook.rice_order;
    if val < first_exp {
        let q = val >> codebook.rice_order;
        bw.write_zeros(q);
        bw.write_bit(1);
        if codebook.rice_order > 0 {
            bw.write_bits(val & ((1u32 << codebook.rice_order) - 1), codebook.rice_order);
        }
    } else {
        let exp_val = val - first_exp + (1u32 << codebook.exp_order);
        let exponent = 31 - exp_val.leading_zeros();
        let leading_zeros = exponent - u32::from(codebook.exp_order) + switch_limit;
        bw.write_zeros(leading_zeros);
        bw.write_bits(exp_val, (exponent + 1) as u8);
    }
}

/// SMPTE RDD 36 §7.1.1 Golomb-Rice / Exp-Golomb hybrid codeword reader.
fn prores_read_codeword(br: &mut BitReader<'_>, codebook: ProResCodebook) -> R<u32> {
    let mut q = 0u32;
    while br.read_bit()? == 0 {
        q += 1;
        if q > 30 {
            return Err("ProRes codeword prefix exceeds 30 zeros".into());
        }
    }
    let switch_limit = u32::from(codebook.switch_bits) + 1;
    if q < switch_limit {
        let rem = if codebook.rice_order > 0 {
            br.read_bits(codebook.rice_order)?
        } else {
            0
        };
        Ok((q << codebook.rice_order) | rem)
    } else {
        let extra_bits = q - switch_limit + u32::from(codebook.exp_order);
        if extra_bits > 30 {
            return Err("ProRes Exp-Golomb suffix exceeds 30 bits".into());
        }
        let rem = if extra_bits > 0 {
            br.read_bits(extra_bits as u8)?
        } else {
            0
        };
        let exp_val = (1u32 << extra_bits) | rem;
        let first_exp = switch_limit << codebook.rice_order;
        Ok(exp_val - (1u32 << codebook.exp_order) + first_exp)
    }
}

#[inline]
fn signed_to_unsigned(v: i32) -> u32 {
    if v >= 0 {
        (v as u32) << 1
    } else {
        ((-v as u32) << 1) - 1
    }
}

#[inline]
fn unsigned_to_signed(v: u32) -> i32 {
    if (v & 1) == 0 {
        (v >> 1) as i32
    } else {
        -(((v + 1) >> 1) as i32)
    }
}

/// Precomputed 8x8 Type-II orthonormal DCT basis matrix (SMPTE RDD 36 §7.4).
fn dct_basis() -> [[f64; 8]; 8] {
    let mut m = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 {
            (1.0 / 8.0f64).sqrt()
        } else {
            (2.0 / 8.0f64).sqrt()
        };
        for x in 0..8 {
            m[u][x] = alpha * ((2 * x + 1) as f64 * u as f64 * PI / 16.0).cos();
        }
    }
    m
}

fn fdct_8x8_f64(basis: &[[f64; 8]; 8], input: &[i32; 64]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += f64::from(input[r * 8 + x]) * basis[u][x];
            }
            tmp[r * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * basis[v][y];
            }
            out[v * 8 + u] = sum;
        }
    }
    out
}

fn idct_8x8_f64(basis: &[[f64; 8]; 8], coeffs: &[f64; 64]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += coeffs[v * 8 + u] * basis[v][y];
            }
            tmp[y * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += tmp[y * 8 + u] * basis[u][x];
            }
            out[y * 8 + x] = sum;
        }
    }
    out
}

/// Pure-Rust SMPTE RDD 36 ProRes 422 intraframe encoder.
pub struct ProRes422Encoder {
    width: usize,
    height: usize,
    fps: (u32, u32),
    profile: ProResProfile,
    q_index: u8,
    color_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    luma_qmat: [u8; 64],
    chroma_qmat: [u8; 64],
    basis: [[f64; 8]; 8],
    last_frame: Option<Vec<u8>>,
}

impl ProRes422Encoder {
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        profile: ProResProfile,
        color_primaries: u8,
        transfer_characteristics: u8,
        matrix_coefficients: u8,
    ) -> Self {
        Self {
            width,
            height,
            fps,
            profile,
            q_index: profile.default_qscale(),
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            luma_qmat: profile.luma_qmat(),
            chroma_qmat: profile.chroma_qmat(),
            basis: dct_basis(),
            last_frame: None,
        }
    }

    pub fn fourcc(&self) -> [u8; 4] {
        self.profile.fourcc()
    }

    pub fn profile(&self) -> ProResProfile {
        self.profile
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one 16-bit RGBA frame directly into a SMPTE RDD 36 10-bit 4:2:2
    /// ProRes `icpf` frame without truncating through 8-bit RGB.
    pub fn encode_rgba16(&mut self, rgba16: &[[u16; 4]]) -> R<Vec<u8>> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("ProRes 422 dimensions overflow")?;
        if rgba16.len() != pixels {
            return Err("ProRes 422 input RGBA16 frame length mismatch".into());
        }
        let mut flat = Vec::with_capacity(pixels * 4);
        for &[r, g, b, a] in rgba16 {
            flat.extend_from_slice(&[r, g, b, a]);
        }
        let encoded = super::encode_prores_rgba16(
            &flat,
            self.width,
            self.height,
            false,
            self.profile,
            self.color_primaries,
            self.transfer_characteristics,
            self.matrix_coefficients,
        )?;
        self.last_frame = Some(encoded.clone());
        Ok(encoded)
    }

    /// Encode one 10-bit 4:2:2 frame and retain it for duplicate-frame holds.
    pub fn encode_and_retain_422(&mut self, y: &[u16], cb: &[u16], cr: &[u16]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        if y.len() < w * h || cb.len() < cw * h || cr.len() < cw * h {
            return Err("ProRes 422 input YUV422p10 planes are truncated".into());
        }
        let y10: Vec<i32> = y[..w * h]
            .iter()
            .map(|&v| i32::from(v.min(1023)) - 512)
            .collect();
        let cb10: Vec<i32> = cb[..cw * h]
            .iter()
            .map(|&v| i32::from(v.min(1023)) - 512)
            .collect();
        let cr10: Vec<i32> = cr[..cw * h]
            .iter()
            .map(|&v| i32::from(v.min(1023)) - 512)
            .collect();
        let encoded = self.encode_yuv422_10bit(&y10, &cb10, &cr10)?;
        self.last_frame = Some(encoded.clone());
        Ok(encoded)
    }

    /// Encode one planar YUV 4:2:0 8-bit frame into a complete SMPTE RDD 36
    /// 10-bit 4:2:2 ProRes `icpf` frame.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        if y.len() < w * h || u.len() < cw * ch || v.len() < cw * ch {
            return Err("ProRes 422 input YUV420p planes are truncated".into());
        }
        // Upsample 8-bit 4:2:0 to 10-bit 4:2:2 centered around 512 (-512..=511).
        let mut y10 = vec![0i32; w * h];
        for i in 0..w * h {
            y10[i] = (i32::from(y[i]) << 2) - 512;
        }
        let mut cb10 = vec![0i32; cw * h];
        let mut cr10 = vec![0i32; cw * h];
        for row in 0..h {
            let src_r0 = (row / 2).min(ch.saturating_sub(1));
            let src_r1 = (src_r0 + 1).min(ch.saturating_sub(1));
            let odd = (row & 1) == 1;
            for col in 0..cw {
                let u0 = i32::from(u[src_r0 * cw + col]) << 2;
                let u1 = i32::from(u[src_r1 * cw + col]) << 2;
                let v0 = i32::from(v[src_r0 * cw + col]) << 2;
                let v1 = i32::from(v[src_r1 * cw + col]) << 2;
                let u_val = if odd { (3 * u0 + u1 + 2) >> 2 } else { u0 };
                let v_val = if odd { (3 * v0 + v1 + 2) >> 2 } else { v0 };
                cb10[row * cw + col] = u_val - 512;
                cr10[row * cw + col] = v_val - 512;
            }
        }
        let encoded = self.encode_yuv422_10bit(&y10, &cb10, &cr10)?;
        self.last_frame = Some(encoded.clone());
        Ok(encoded)
    }

    fn encode_yuv422_10bit(&self, y10: &[i32], cb10: &[i32], cr10: &[i32]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);

        // Partition each macroblock row into SMPTE RDD 36 power-of-two slices (8, 4, 2, 1 MBs).
        let mut slice_widths = Vec::new();
        let mut rem = mb_w;
        while rem > 0 {
            let sw = if rem >= 8 {
                8
            } else if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            slice_widths.push(sw);
            rem -= sw;
        }
        let log2_slice_mb_width: u8 = match slice_widths.first().copied().unwrap_or(1) {
            8 => 3,
            4 => 2,
            2 => 1,
            _ => 0,
        };
        let total_slices = mb_h * slice_widths.len();
        let mut slices: Vec<Vec<u8>> = Vec::with_capacity(total_slices);

        for mby in 0..mb_h {
            let mut mbx = 0usize;
            for &sw in &slice_widths {
                let slice_bytes = self.encode_slice(y10, cb10, cr10, w, h, cw, mbx, mby, sw)?;
                slices.push(slice_bytes);
                mbx += sw;
            }
        }

        // Assemble Picture Header + Slice Size Table + Slices.
        let slice_table_bytes = slices.len() * 2;
        let slice_payload_bytes: usize = slices.iter().map(Vec::len).sum();
        let picture_size = 8 + slice_table_bytes + slice_payload_bytes;

        // Frame Container Header (8 bytes) + Frame Header (148 bytes) + Picture.
        let frame_header_size = 148u16;
        let total_frame_size = 8 + usize::from(frame_header_size) + picture_size;
        let mut out = Vec::with_capacity(total_frame_size);

        // Frame Container Header (SMPTE RDD 36 §5.1): frame_size + 'icpf'
        out.extend_from_slice(&(total_frame_size as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");

        // Frame Header (148 bytes, SMPTE RDD 36 §5.2)
        out.extend_from_slice(&frame_header_size.to_be_bytes());
        out.push(0); // reserved
        out.push(0); // bitstream_version = 0 (4:2:2)
        out.extend_from_slice(b"pr42"); // neutral encoder_identifier
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(0x80); // chroma_format=2 (4:2:2), interlace_mode=0 (progressive)
        let fps_code = prores_fps_code(self.fps);
        out.push((1u8 << 4) | (fps_code & 0x0F)); // aspect_ratio_info=1 (square), frame_rate_code
        out.push(self.color_primaries);
        out.push(self.transfer_characteristics);
        out.push(self.matrix_coefficients);
        out.push(0x00); // source_format=0, alpha_channel_type=0
        out.push(0x00); // reserved
        out.push(0x03); // load_luma_quantization_matrix=1, load_chroma_quantization_matrix=1
        out.extend_from_slice(&self.luma_qmat);
        out.extend_from_slice(&self.chroma_qmat);

        // Picture Header (8 bytes, SMPTE RDD 36 §5.3.1)
        out.push(8u8 << 3); // picture_header_size = 8
        out.extend_from_slice(&(picture_size as u32).to_be_bytes());
        out.extend_from_slice(&(slices.len() as u16).to_be_bytes());
        out.push(log2_slice_mb_width << 4); // reserved(2) | log2_desired_slice_size_in_mb(2) | reserved(4)

        // Slice Size Table (u16 per slice)
        for s in &slices {
            if s.len() > usize::from(u16::MAX) {
                return Err("ProRes slice exceeds 64 KiB limit".into());
            }
            out.extend_from_slice(&(s.len() as u16).to_be_bytes());
        }
        for s in &slices {
            out.extend_from_slice(s);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_slice(
        &self,
        y10: &[i32],
        cb10: &[i32],
        cr10: &[i32],
        w: usize,
        h: usize,
        cw: usize,
        mbx0: usize,
        mby: usize,
        mb_count: usize,
    ) -> R<Vec<u8>> {
        // Compute forward DCT blocks once per slice; if a pathological high-entropy
        // slice exceeds the 16-bit slice size limit, raise q_index per SMPTE RDD 36
        // until it fits cleanly.
        let mut y_dcts = Vec::with_capacity(mb_count * 4);
        let mut cb_dcts = Vec::with_capacity(mb_count * 2);
        let mut cr_dcts = Vec::with_capacity(mb_count * 2);

        for offset in 0..mb_count {
            let bx = (mbx0 + offset) * 16;
            let by = mby * 16;
            for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let mut block = [0i32; 64];
                for r in 0..8 {
                    let sy = (by + oy + r).min(h - 1);
                    for c in 0..8 {
                        let sx = (bx + ox + c).min(w - 1);
                        block[r * 8 + c] = y10[sy * w + sx];
                    }
                }
                y_dcts.push(fdct_8x8_f64(&self.basis, &block));
            }
            let cbx = (mbx0 + offset) * 8;
            for oy in [0usize, 8] {
                let mut b_cb = [0i32; 64];
                let mut b_cr = [0i32; 64];
                for r in 0..8 {
                    let sy = (by + oy + r).min(h - 1);
                    for c in 0..8 {
                        let sx = (cbx + c).min(cw - 1);
                        b_cb[r * 8 + c] = cb10[sy * cw + sx];
                        b_cr[r * 8 + c] = cr10[sy * cw + sx];
                    }
                }
                cb_dcts.push(fdct_8x8_f64(&self.basis, &b_cb));
                cr_dcts.push(fdct_8x8_f64(&self.basis, &b_cr));
            }
        }

        let mut q_index = self.q_index.clamp(1, 224);
        loop {
            let qscale = decode_prores_qscale(q_index)?;
            let y_blocks: Vec<[i32; 64]> = y_dcts
                .iter()
                .map(|d| quantize_prores_dct(d, &self.luma_qmat, qscale))
                .collect();
            let cb_blocks: Vec<[i32; 64]> = cb_dcts
                .iter()
                .map(|d| quantize_prores_dct(d, &self.chroma_qmat, qscale))
                .collect();
            let cr_blocks: Vec<[i32; 64]> = cr_dcts
                .iter()
                .map(|d| quantize_prores_dct(d, &self.chroma_qmat, qscale))
                .collect();

            let y_bits = encode_prores_component(&y_blocks);
            let cb_bits = encode_prores_component(&cb_blocks);
            let cr_bits = encode_prores_component(&cr_blocks);
            let total = 6 + y_bits.len() + cb_bits.len() + cr_bits.len();

            if total <= usize::from(u16::MAX)
                && y_bits.len() <= usize::from(u16::MAX)
                && cb_bits.len() <= usize::from(u16::MAX)
            {
                let mut slice = Vec::with_capacity(total);
                slice.push(6u8 << 3); // slice_header_size = 6 bytes (4:2:2, no alpha)
                slice.push(q_index);
                slice.extend_from_slice(&(y_bits.len() as u16).to_be_bytes());
                slice.extend_from_slice(&(cb_bits.len() as u16).to_be_bytes());
                slice.extend_from_slice(&y_bits);
                slice.extend_from_slice(&cb_bits);
                slice.extend_from_slice(&cr_bits);
                return Ok(slice);
            }
            if q_index >= 224 {
                return Err("ProRes slice exceeds 64 KiB even at maximum quantization_index 224".into());
            }
            q_index = (q_index.saturating_add(8)).min(224);
        }
    }
}

/// SMPTE RDD 36 10-bit forward quantization:
/// `QF[i] = round(4 * F_ortho[i] / (W[i] * qScale))` so inverse quantization
/// `F_ortho[i] = (QF[i] * W[i] * qScale) / 4` reconstructs the exact 10-bit DCT scale.
fn quantize_prores_dct(dct_ortho: &[f64; 64], qmat: &[u8; 64], qscale: i32) -> [i32; 64] {
    let mut q = [0i32; 64];
    for i in 0..64 {
        let step = f64::from((i32::from(qmat[i]) * qscale).max(1));
        q[i] = ((4.0 * dct_ortho[i]) / step).round() as i32;
    }
    q
}

fn prores_fps_code(fps: (u32, u32)) -> u8 {
    let rate = f64::from(fps.0) / f64::from(fps.1.max(1));
    if (rate - 23.976).abs() < 0.05 {
        1
    } else if (rate - 24.0).abs() < 0.05 {
        2
    } else if (rate - 25.0).abs() < 0.05 {
        3
    } else if (rate - 29.97).abs() < 0.05 {
        4
    } else if (rate - 30.0).abs() < 0.05 {
        5
    } else if (rate - 50.0).abs() < 0.05 {
        6
    } else if (rate - 59.94).abs() < 0.05 {
        7
    } else if (rate - 60.0).abs() < 0.05 {
        8
    } else {
        0
    }
}

/// Encode DC and block-interleaved AC coefficients of one slice component
/// per SMPTE RDD 36 §7.1.1.3 & §7.1.1.4 (Tables 9, 10, 11).
fn encode_prores_component(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    if blocks.is_empty() {
        return bw.finish_byte_aligned();
    }
    // 1. Differential DC coding (SMPTE RDD 36 §7.1.1.3, Table 9).
    let mut prev_dc = blocks[0][0];
    prores_write_codeword(&mut bw, signed_to_unsigned(prev_dc), PRORES_FIRST_DC_CB);
    let mut cb_idx = 5usize;
    let mut prev_sign = 0i32; // 0 for >= 0, -1 for < 0
    for block in &blocks[1..] {
        let dc = block[0];
        let delta = dc - prev_dc;
        let new_sign = if delta < 0 { -1 } else { 0 };
        let coded_delta = (delta ^ prev_sign) - prev_sign;
        let code = signed_to_unsigned(coded_delta);
        prores_write_codeword(&mut bw, code, PRORES_DC_CODEBOOK[cb_idx.min(6)]);
        cb_idx = (code as usize).min(6);
        prev_sign = new_sign;
        prev_dc = dc;
    }

    // 2. Block-interleaved AC run-level coding (SMPTE RDD 36 §7.1.1.4, Tables 10–11).
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0u32;
    for scan_idx in 1..64 {
        let pos = PRORES_PROGRESSIVE_SCAN[scan_idx];
        for block in blocks {
            let level = block[pos];
            if level == 0 {
                run += 1;
            } else {
                prores_write_codeword(&mut bw, run, PRORES_RUN_CODEBOOK[prev_run.min(15)]);
                let abs_lvl = level.unsigned_abs();
                prores_write_codeword(&mut bw, abs_lvl - 1, PRORES_LEV_CODEBOOK[prev_level.min(9)]);
                bw.write_bit(u32::from(level < 0));
                prev_run = (run as usize).min(15);
                prev_level = (abs_lvl as usize).min(9);
                run = 0;
            }
        }
    }
    bw.finish_byte_aligned()
}

/// Decoded ProRes 422 frame header and planar YUV420p output.
#[derive(Debug, Clone)]
pub struct DecodedProResFrame {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub interlace_mode: u8,
    pub aspect_ratio_code: u8,
    pub frame_rate_code: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub slice_count: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Pure-Rust SMPTE RDD 36 ProRes 422 decoder for verification and ingest.
pub fn decode_prores422_frame(frame: &[u8]) -> R<DecodedProResFrame> {
    if frame.len() < 16 || &frame[4..8] != b"icpf" {
        return Err("Invalid ProRes frame: missing icpf header".into());
    }
    let declared_size = u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize;
    if declared_size > frame.len() || declared_size < 16 {
        return Err("ProRes frame size is truncated".into());
    }
    let hdr_size = u16::from_be_bytes(frame[8..10].try_into().unwrap()) as usize;
    if hdr_size < 20 || 8 + hdr_size > declared_size {
        return Err("ProRes frame header is truncated".into());
    }
    let h = &frame[8..8 + hdr_size];
    let width = usize::from(u16::from_be_bytes(h[8..10].try_into().unwrap()));
    let height = usize::from(u16::from_be_bytes(h[10..12].try_into().unwrap()));
    if width < 2 || height < 2 {
        return Err("ProRes frame declares invalid dimensions".into());
    }
    let chroma_format = (h[12] >> 6) & 0x03;
    if chroma_format != 2 {
        return Err(format!(
            "ProRes 422 decoder requires chroma_format=2 (4:2:2), got {chroma_format}"
        ));
    }
    let interlace_mode = (h[12] >> 2) & 0x03;
    let aspect_ratio_code = (h[13] >> 4) & 0x0F;
    let frame_rate_code = h[13] & 0x0F;
    let color_primaries = h[14];
    let transfer_characteristics = h[15];
    let matrix_coefficients = h[16];
    let qmat_flags = h[19];
    let mut luma_qmat = [4u8; 64];
    let mut chroma_qmat = [4u8; 64];
    let mut qoff = 20usize;
    if qmat_flags & 0x02 != 0 {
        if qoff + 64 > hdr_size {
            return Err("ProRes luma quantization matrix truncated".into());
        }
        luma_qmat.copy_from_slice(&h[qoff..qoff + 64]);
        qoff += 64;
    }
    if qmat_flags & 0x01 != 0 {
        if qoff + 64 > hdr_size {
            return Err("ProRes chroma quantization matrix truncated".into());
        }
        chroma_qmat.copy_from_slice(&h[qoff..qoff + 64]);
    } else if qmat_flags & 0x02 != 0 {
        chroma_qmat = luma_qmat;
    }

    let pic_start = 8 + hdr_size;
    if pic_start + 8 > declared_size {
        return Err("ProRes picture header truncated".into());
    }
    let pic_hdr_size = usize::from(frame[pic_start] >> 3);
    if pic_hdr_size < 8 || pic_start + pic_hdr_size > declared_size {
        return Err("Invalid ProRes picture header size".into());
    }
    let declared_pic_size =
        u32::from_be_bytes(frame[pic_start + 1..pic_start + 5].try_into().unwrap()) as usize;
    if pic_start + declared_pic_size > declared_size {
        return Err("ProRes picture_size exceeds declared frame size".into());
    }
    let slice_count = usize::from(u16::from_be_bytes(
        frame[pic_start + 5..pic_start + 7].try_into().unwrap(),
    ));
    let log2_slice_mb_w = (frame[pic_start + 7] >> 4) & 0x03;
    let max_slice_mb_w = 1usize << log2_slice_mb_w;

    let table_start = pic_start + pic_hdr_size;
    let table_end = table_start + slice_count * 2;
    if table_end > pic_start + declared_pic_size {
        return Err("ProRes slice size table truncated".into());
    }
    let mut slice_sizes = Vec::with_capacity(slice_count);
    let mut sum_slice_sizes = 0usize;
    for i in 0..slice_count {
        let sz = usize::from(u16::from_be_bytes(
            frame[table_start + i * 2..table_start + i * 2 + 2]
                .try_into()
                .unwrap(),
        ));
        sum_slice_sizes += sz;
        slice_sizes.push(sz);
    }
    if pic_hdr_size + slice_count * 2 + sum_slice_sizes != declared_pic_size {
        return Err("ProRes slice sizes do not sum to picture_size".into());
    }

    let cw = width / 2;
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let mut slice_widths = Vec::new();
    let mut rem = mb_w;
    while rem > 0 {
        let mut sw = max_slice_mb_w;
        while sw > rem && sw > 1 {
            sw >>= 1;
        }
        slice_widths.push(sw);
        rem -= sw;
    }
    if slice_widths.len() * mb_h != slice_count {
        return Err(format!(
            "ProRes slice count mismatch: header {slice_count}, expected {}",
            slice_widths.len() * mb_h
        ));
    }

    let basis = dct_basis();
    let mut y10 = vec![512i32; width * height];
    let mut cb10 = vec![512i32; cw * height];
    let mut cr10 = vec![512i32; cw * height];
    let mut pos = table_end;
    let mut slice_idx = 0usize;

    for mby in 0..mb_h {
        let mut mbx = 0usize;
        for &sw in &slice_widths {
            let sz = slice_sizes[slice_idx];
            slice_idx += 1;
            if pos + sz > declared_size || sz < 6 {
                return Err("ProRes slice payload truncated".into());
            }
            let slice = &frame[pos..pos + sz];
            pos += sz;
            let sh_size = usize::from(slice[0] >> 3);
            if sh_size < 6 || sh_size > sz {
                return Err("Invalid ProRes slice_header_size".into());
            }
            let qscale = decode_prores_qscale(slice[1])?;
            let y_sz = usize::from(u16::from_be_bytes(slice[2..4].try_into().unwrap()));
            let cb_sz = usize::from(u16::from_be_bytes(slice[4..6].try_into().unwrap()));
            if sh_size + y_sz + cb_sz > sz {
                return Err("ProRes slice component sizes overrun slice".into());
            }
            let y_data = &slice[sh_size..sh_size + y_sz];
            let cb_data = &slice[sh_size + y_sz..sh_size + y_sz + cb_sz];
            let cr_data = &slice[sh_size + y_sz + cb_sz..sz];

            let y_q = decode_prores_component(y_data, sw * 4)?;
            let cb_q = decode_prores_component(cb_data, sw * 2)?;
            let cr_q = decode_prores_component(cr_data, sw * 2)?;

            for offset in 0..sw {
                let bx = (mbx + offset) * 16;
                let by = mby * 16;
                for (bi, &(ox, oy)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)].iter().enumerate() {
                    let qblk = &y_q[offset * 4 + bi];
                    let mut deq = [0.0f64; 64];
                    for i in 0..64 {
                        deq[i] = f64::from(qblk[i] * i32::from(luma_qmat[i]) * qscale) / 4.0;
                    }
                    let px = idct_8x8_f64(&basis, &deq);
                    for r in 0..8 {
                        let sy = by + oy + r;
                        if sy >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let sx = bx + ox + c;
                            if sx < width {
                                // SMPTE RDD 36 §7.5 10-bit clamp [4, 1019]
                                y10[sy * width + sx] =
                                    (px[r * 8 + c].round() as i32 + 512).clamp(4, 1019);
                            }
                        }
                    }
                }
                let cbx = (mbx + offset) * 8;
                for (bi, oy) in [0usize, 8].into_iter().enumerate() {
                    let mut deq_cb = [0.0f64; 64];
                    let mut deq_cr = [0.0f64; 64];
                    for i in 0..64 {
                        deq_cb[i] = f64::from(cb_q[offset * 2 + bi][i] * i32::from(chroma_qmat[i]) * qscale) / 4.0;
                        deq_cr[i] = f64::from(cr_q[offset * 2 + bi][i] * i32::from(chroma_qmat[i]) * qscale) / 4.0;
                    }
                    let px_cb = idct_8x8_f64(&basis, &deq_cb);
                    let px_cr = idct_8x8_f64(&basis, &deq_cr);
                    for r in 0..8 {
                        let sy = by + oy + r;
                        if sy >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let sx = cbx + c;
                            if sx < cw {
                                cb10[sy * cw + sx] =
                                    (px_cb[r * 8 + c].round() as i32 + 512).clamp(4, 1019);
                                cr10[sy * cw + sx] =
                                    (px_cr[r * 8 + c].round() as i32 + 512).clamp(4, 1019);
                            }
                        }
                    }
                }
            }
            mbx += sw;
        }
    }

    // Downsample 10-bit 4:2:2 back to 8-bit 4:2:0 for uniform pipeline consumption.
    let y: Vec<u8> = y10.iter().map(|&v| ((v + 2) >> 2).clamp(0, 255) as u8).collect();
    let ch = height / 2;
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];
    for r in 0..ch {
        let r0 = r * 2;
        let r1 = (r0 + 1).min(height - 1);
        for c in 0..cw {
            let avg_u = (cb10[r0 * cw + c] + cb10[r1 * cw + c] + 4) >> 3;
            let avg_v = (cr10[r0 * cw + c] + cr10[r1 * cw + c] + 4) >> 3;
            u[r * cw + c] = avg_u.clamp(0, 255) as u8;
            v[r * cw + c] = avg_v.clamp(0, 255) as u8;
        }
    }

    Ok(DecodedProResFrame {
        width,
        height,
        chroma_format,
        interlace_mode,
        aspect_ratio_code,
        frame_rate_code,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        slice_count,
        y,
        u,
        v,
    })
}

pub(super) fn decode_prores_component(data: &[u8], num_blocks: usize) -> R<Vec<[i32; 64]>> {
    let mut blocks = vec![[0i32; 64]; num_blocks];
    if num_blocks == 0 {
        return Ok(blocks);
    }
    let mut br = BitReader::new(data);
    let mut prev_dc = unsigned_to_signed(prores_read_codeword(&mut br, PRORES_FIRST_DC_CB)?);
    blocks[0][0] = prev_dc;
    let mut cb_idx = 5usize;
    let mut prev_sign = 0i32;
    for block in &mut blocks[1..] {
        let code = prores_read_codeword(&mut br, PRORES_DC_CODEBOOK[cb_idx.min(6)])?;
        let coded_delta = unsigned_to_signed(code);
        let delta = (coded_delta ^ prev_sign) - prev_sign;
        prev_dc = prev_dc.checked_add(delta).ok_or("ProRes DC coefficient overflow")?;
        block[0] = prev_dc;
        cb_idx = (code as usize).min(6);
        prev_sign = if delta < 0 { -1 } else { 0 };
    }

    let total_ac = num_blocks * 63;
    let mut ac_pos = 0usize;
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    while ac_pos < total_ac && br.remaining_bits() >= 3 && !br.only_zeros_remaining() {
        let run = prores_read_codeword(&mut br, PRORES_RUN_CODEBOOK[prev_run.min(15)])? as usize;
        if ac_pos + run >= total_ac {
            break;
        }
        ac_pos += run;
        let abs_lvl = prores_read_codeword(&mut br, PRORES_LEV_CODEBOOK[prev_level.min(9)])? + 1;
        let sign = br.read_bit()?;
        let scan_idx = 1 + (ac_pos / num_blocks);
        let blk_idx = ac_pos % num_blocks;
        blocks[blk_idx][PRORES_PROGRESSIVE_SCAN[scan_idx]] = if sign != 0 {
            -(abs_lvl as i32)
        } else {
            abs_lvl as i32
        };
        prev_run = run.min(15);
        prev_level = (abs_lvl as usize).min(9);
        ac_pos += 1;
    }
    Ok(blocks)
}

// ===========================================================================
// 2. FFV1 (RFC 9043 Version 3, Range Coder) — Lossless Intraframe Mezzanine
// ===========================================================================

/// RFC 9043 §4.3 / §4.9 CRC-32 (non-reflected MSB-first generator polynomial
/// `0x04C11DB7`, initial value `0`, no pre/post inversion).
///
/// Appending `rfc9043_crc32(payload).to_be_bytes()` guarantees that
/// `rfc9043_crc32(payload || parity) == 0`.
pub fn rfc9043_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// RFC 9043 §3.8.1.5 `default_state_transition[256]`.
const DEFAULT_STATE_TRANSITION: [u8; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 37, 38, 39, 40, 41, 42,
    43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 56, 57,
    58, 59, 60, 61, 62, 63, 64, 65,
    66, 67, 68, 69, 70, 71, 72, 73,
    74, 75, 75, 76, 77, 78, 79, 80,
    81, 82, 83, 84, 85, 86, 87, 88,
    89, 90, 91, 92, 93, 94, 94, 95,
    96, 97, 98, 99, 100, 101, 102, 103,
    104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126,
    127, 128, 129, 130, 131, 132, 133, 133,
    134, 135, 136, 137, 138, 139, 140, 141,
    142, 143, 144, 145, 146, 147, 148, 149,
    150, 151, 152, 152, 153, 154, 155, 156,
    157, 158, 159, 160, 161, 162, 163, 164,
    165, 166, 167, 168, 169, 170, 171, 171,
    172, 173, 174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185, 186, 187,
    188, 189, 190, 190, 191, 192, 194, 194,
    195, 196, 197, 198, 199, 200, 201, 202,
    202, 204, 205, 206, 207, 208, 209, 209,
    210, 211, 212, 213, 215, 215, 216, 217,
    218, 219, 220, 220, 222, 223, 224, 225,
    226, 227, 227, 229, 229, 230, 231, 232,
    234, 234, 235, 236, 237, 238, 239, 240,
    241, 242, 243, 244, 245, 246, 247, 248,
    248, 0, 0, 0, 0, 0, 0, 0,
];

const CONTEXT_SIZE: usize = 32;
const MAX_CONTEXT_INPUTS: usize = 5;

#[derive(Debug, Clone, Copy)]
struct RangeStateTables {
    one_state: [u8; 256],
    zero_state: [u8; 256],
}

impl RangeStateTables {
    fn default_rfc9043() -> Self {
        let one_state = DEFAULT_STATE_TRANSITION;
        let mut zero_state = [0u8; 256];
        for i in 1..256 {
            let mirror = one_state[256 - i];
            zero_state[i] = if mirror == 0 {
                0
            } else {
                (256u16 - u16::from(mirror)) as u8
            };
        }
        Self {
            one_state,
            zero_state,
        }
    }

    fn with_deltas(deltas: &[i32; 256]) -> Self {
        let mut one_state = [0u8; 256];
        for i in 1..256 {
            let v = (i32::from(DEFAULT_STATE_TRANSITION[i]) + deltas[i]).clamp(0, 255);
            one_state[i] = v as u8;
        }
        let mut zero_state = [0u8; 256];
        for i in 1..256 {
            let mirror = one_state[256 - i];
            zero_state[i] = if mirror == 0 {
                0
            } else {
                (256u16 - u16::from(mirror)) as u8
            };
        }
        Self {
            one_state,
            zero_state,
        }
    }
}

/// RFC 9043 §3.8.1 Range Arithmetic Encoder.
struct Ffv1RangeEncoder {
    low: i32,
    range: i32,
    outstanding_count: usize,
    outstanding_byte: i32,
    tables: RangeStateTables,
    buf: Vec<u8>,
}

impl Ffv1RangeEncoder {
    fn new(tables: RangeStateTables) -> Self {
        Self {
            low: 0,
            range: 0xFF00,
            outstanding_count: 0,
            outstanding_byte: -1,
            tables,
            buf: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn renorm(&mut self) {
        while self.range < 0x100 {
            if self.outstanding_byte < 0 {
                self.outstanding_byte = self.low >> 8;
            } else if self.low <= 0xFF00 {
                self.buf.push(self.outstanding_byte as u8);
                for _ in 0..self.outstanding_count {
                    self.buf.push(0xFF);
                }
                self.outstanding_count = 0;
                self.outstanding_byte = self.low >> 8;
            } else if self.low >= 0x10000 {
                self.buf.push((self.outstanding_byte + 1) as u8);
                for _ in 0..self.outstanding_count {
                    self.buf.push(0x00);
                }
                self.outstanding_count = 0;
                self.outstanding_byte = (self.low >> 8) & 0xFF;
            } else {
                self.outstanding_count += 1;
            }
            self.low = (self.low & 0xFF) << 8;
            self.range <<= 8;
        }
    }

    #[inline]
    fn put_rac(&mut self, state: &mut u8, bit: bool) {
        let range1 = (self.range * i32::from(*state)) >> 8;
        debug_assert!(range1 > 0 && range1 < self.range);
        if !bit {
            self.range -= range1;
            *state = self.tables.zero_state[usize::from(*state)];
        } else {
            self.low += self.range - range1;
            self.range = range1;
            *state = self.tables.one_state[usize::from(*state)];
        }
        self.renorm();
    }

    /// RFC 9043 §3.8.1.2 non-binary symbol writer (`ur` when `!is_signed`, `sr` when `is_signed`).
    fn put_symbol(&mut self, state: &mut [u8; CONTEXT_SIZE], v: i32, is_signed: bool) {
        self.put_rac(&mut state[0], v == 0);
        if v != 0 {
            let a = v.unsigned_abs();
            let e = 31 - a.leading_zeros();
            for i in 0..e {
                self.put_rac(&mut state[1 + (i as usize).min(9)], true);
            }
            self.put_rac(&mut state[1 + (e as usize).min(9)], false);
            for i in (0..e).rev() {
                self.put_rac(
                    &mut state[22 + (i as usize).min(9)],
                    ((a >> i) & 1) != 0,
                );
            }
            if is_signed {
                self.put_rac(&mut state[11 + (e as usize).min(10)], v < 0);
            }
        }
    }

    /// RFC 9043 §3.8.1.1.1 closed termination (used for ConfigurationRecord and EC-framed slices).
    fn terminate_closed(mut self) -> Vec<u8> {
        self.range = 0xFF;
        self.low += 0xFF;
        self.renorm();
        self.range = 0xFF;
        self.renorm();
        debug_assert_eq!(self.low, 0);
        debug_assert!(self.range >= 0x100);
        self.buf
    }
}

/// RFC 9043 §3.8.1 Figures 17–20 Range Arithmetic Decoder.
struct Ffv1RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    low: i32,
    range: i32,
    end: bool,
    tables: RangeStateTables,
}

impl<'a> Ffv1RangeDecoder<'a> {
    fn new(data: &'a [u8], tables: RangeStateTables) -> Self {
        let mut dec = Self {
            data,
            pos: 0,
            low: 0,
            range: 0xFF00,
            end: false,
            tables,
        };
        let b0 = dec.next_byte();
        let b1 = dec.next_byte();
        dec.low = (b0 << 8) | b1;
        if dec.low >= dec.range {
            dec.low = dec.range;
            dec.end = true;
        }
        dec
    }

    #[inline]
    fn next_byte(&mut self) -> i32 {
        if self.pos < self.data.len() {
            let b = i32::from(self.data[self.pos]);
            self.pos += 1;
            if self.pos >= self.data.len() {
                self.end = true;
            }
            b
        } else {
            self.end = true;
            0
        }
    }

    #[inline]
    fn refill(&mut self) {
        if self.range < 0x100 {
            self.range <<= 8;
            self.low <<= 8;
            if !self.end {
                self.low += self.next_byte();
            }
        }
    }

    #[inline]
    fn get_rac(&mut self, state: &mut u8) -> bool {
        let rangeoff = (self.range * i32::from(*state)) >> 8;
        self.range -= rangeoff;
        if self.low < self.range {
            *state = self.tables.zero_state[usize::from(*state)];
            self.refill();
            false
        } else {
            self.low -= self.range;
            *state = self.tables.one_state[usize::from(*state)];
            self.range = rangeoff;
            self.refill();
            true
        }
    }

    /// RFC 9043 §3.8.1.2 non-binary symbol reader (`ur` / `sr`).
    fn get_symbol(&mut self, state: &mut [u8; CONTEXT_SIZE], is_signed: bool) -> R<i32> {
        if self.get_rac(&mut state[0]) {
            return Ok(0);
        }
        let mut e = 0u32;
        while self.get_rac(&mut state[1 + (e as usize).min(9)]) {
            e += 1;
            if e > 29 {
                return Err("FFV1 range-coded symbol exponent exceeded 29 bits".into());
            }
        }
        let mut a = 1i32;
        for i in (0..e).rev() {
            a = (a << 1) | i32::from(self.get_rac(&mut state[22 + (i as usize).min(9)]));
        }
        if is_signed && self.get_rac(&mut state[11 + (e as usize).min(10)]) {
            Ok(-a)
        } else {
            Ok(a)
        }
    }
}

/// RFC 9043 §3.4 Median Edge Detector (MED) predictor.
#[inline]
fn med_predict(left: i32, top: i32, top_left: i32) -> i32 {
    let mn = left.min(top);
    let mx = left.max(top);
    if top_left >= mx {
        mn
    } else if top_left <= mn {
        mx
    } else {
        left + top - top_left
    }
}

/// Standard 8-bit FFV1 quantization run-lengths summing to 128 (`k = 0..128`):
/// bin 0: `[0]`, bin 1: `[1..=2]`, bin 2: `[3..=6]`, bin 3: `[7..=20]`, bin 4: `[21..=127]`.
const FFV1_DEFAULT_QUANT_LENS: [&[usize]; MAX_CONTEXT_INPUTS] = [
    &[1, 2, 4, 14, 107],
    &[1, 2, 4, 14, 107],
    &[1, 2, 4, 14, 107],
    &[128],
    &[128],
];

/// Parsed RFC 9043 Version 3 ConfigurationRecord (`Parameters()` + CRC-32).
#[derive(Debug, Clone)]
pub struct Ffv1Config {
    pub version: u32,
    pub micro_version: u32,
    pub coder_type: u32,
    pub colorspace_type: u32,
    pub bits_per_raw_sample: u32,
    pub chroma_planes: bool,
    pub log2_h_chroma_subsample: u32,
    pub log2_v_chroma_subsample: u32,
    pub extra_plane: bool,
    pub num_h_slices: u32,
    pub num_v_slices: u32,
    pub quant_table_set_count: usize,
    pub quant_tables: Vec<[[i32; 256]; MAX_CONTEXT_INPUTS]>,
    pub context_counts: Vec<usize>,
    pub ec: u32,
    pub intra: u32,
    tables: RangeStateTables,
}

impl Ffv1Config {
    /// RFC 9043 §4.6 `quant_table_set_index_count`.
    pub fn quant_table_set_index_count(&self) -> usize {
        1 + usize::from(self.chroma_planes || self.version <= 3) + usize::from(self.extra_plane)
    }
}

fn build_quant_table_set_from_lens(
    lens: &[&[usize]; MAX_CONTEXT_INPUTS],
) -> ([[i32; 256]; MAX_CONTEXT_INPUTS], usize) {
    let mut qtables = [[0i32; 256]; MAX_CONTEXT_INPUTS];
    let mut scale = 1i32;
    for j in 0..MAX_CONTEXT_INPUTS {
        let mut k = 0usize;
        let mut v = 0i32;
        for &len in lens[j] {
            for _ in 0..len {
                qtables[j][k] = scale * v;
                k += 1;
            }
            v += 1;
        }
        debug_assert_eq!(k, 128);
        for k in 1..128 {
            qtables[j][256 - k] = -qtables[j][k];
        }
        qtables[j][128] = -qtables[j][127];
        scale *= 2 * v - 1;
    }
    let context_count = ((scale + 1) / 2) as usize;
    (qtables, context_count)
}

fn encode_quant_table(rc: &mut Ffv1RangeEncoder, lens: &[usize]) {
    let mut state = [128u8; CONTEXT_SIZE];
    for &len in lens {
        rc.put_symbol(&mut state, (len - 1) as i32, false);
    }
}

fn decode_quant_table(rc: &mut Ffv1RangeDecoder<'_>, scale: i32) -> R<([i32; 256], i32)> {
    let mut state = [128u8; CONTEXT_SIZE];
    let mut table = [0i32; 256];
    let mut k = 0usize;
    let mut v = 0i32;
    while k < 128 {
        let len_minus1 = rc.get_symbol(&mut state, false)?;
        if len_minus1 < 0 {
            return Err("Negative FFV1 quantization table run length".into());
        }
        let len = (len_minus1 as usize) + 1;
        if k + len > 128 {
            return Err("FFV1 quantization table exceeds 128 entries".into());
        }
        for _ in 0..len {
            table[k] = scale * v;
            k += 1;
        }
        v += 1;
    }
    for k in 1..128 {
        table[256 - k] = -table[k];
    }
    table[128] = -table[127];
    Ok((table, v))
}

/// Encode an RFC 9043 §4.1 / §4.3 Version 3 `ConfigurationRecord` (for YCbCr 4:2:0 8-bit,
/// `coder_type = 1` range coder, `ec = 1` slice CRC-32, `intra = 1`).
fn encode_rfc9043_v3_config_record(num_h_slices: u32, num_v_slices: u32) -> Vec<u8> {
    let tables = RangeStateTables::default_rfc9043();
    let mut rc = Ffv1RangeEncoder::new(tables);
    let mut state = [128u8; CONTEXT_SIZE];

    // RFC 9043 Figure 28: Parameters()
    rc.put_symbol(&mut state, 3, false); // version = 3
    rc.put_symbol(&mut state, 4, false); // micro_version = 4 (RFC 9043)
    rc.put_symbol(&mut state, 1, false); // coder_type = 1 (Range Coder, default transition table)
    rc.put_symbol(&mut state, 0, false); // colorspace_type = 0 (YCbCr)
    rc.put_symbol(&mut state, 8, false); // bits_per_raw_sample = 8
    rc.put_rac(&mut state[0], true); // chroma_planes = 1
    rc.put_symbol(&mut state, 1, false); // log2_h_chroma_subsample = 1 (4:2:0)
    rc.put_symbol(&mut state, 1, false); // log2_v_chroma_subsample = 1 (4:2:0)
    rc.put_rac(&mut state[0], false); // extra_plane = 0
    rc.put_symbol(&mut state, (num_h_slices - 1) as i32, false);
    rc.put_symbol(&mut state, (num_v_slices - 1) as i32, false);
    rc.put_symbol(&mut state, 1, false); // quant_table_set_count = 1

    // QuantizationTableSet(0): 5 tables (each with fresh state[32] = 128)
    for lens in &FFV1_DEFAULT_QUANT_LENS {
        encode_quant_table(&mut rc, lens);
    }

    rc.put_rac(&mut state[0], false); // states_coded = 0 for quant_table_set 0
    rc.put_symbol(&mut state, 1, false); // ec = 1 (CRC-32 per slice)
    rc.put_symbol(&mut state, 1, false); // intra = 1 (intra-only keyframes)

    let mut bytes = rc.terminate_closed();
    let crc = rfc9043_crc32(&bytes);
    bytes.extend_from_slice(&crc.to_be_bytes());
    bytes
}

/// Validate and parse an RFC 9043 Version 3 `ConfigurationRecord`, verifying
/// its MSB-first `0x04C11DB7` CRC-32 parity (`rfc9043_crc32(record) == 0`).
pub fn validate_ffv1_config_record(record: &[u8]) -> R<Ffv1Config> {
    if record.len() < 5 {
        return Err("FFV1 ConfigurationRecord is truncated".into());
    }
    let crc_rem = rfc9043_crc32(record);
    if crc_rem != 0 {
        return Err(format!(
            "FFV1 ConfigurationRecord RFC 9043 CRC-32 remainder non-zero ({crc_rem:#010x})"
        ));
    }
    let payload = &record[..record.len() - 4];
    let mut tables = RangeStateTables::default_rfc9043();
    let mut rc = Ffv1RangeDecoder::new(payload, tables);
    let mut state = [128u8; CONTEXT_SIZE];

    let version = rc.get_symbol(&mut state, false)? as u32;
    if version != 3 {
        return Err(format!(
            "Unsupported FFV1 version {version} (expected RFC 9043 version 3)"
        ));
    }
    let micro_version = rc.get_symbol(&mut state, false)? as u32;
    if micro_version < 4 {
        return Err(format!(
            "FFV1 v3 micro_version {micro_version} is below RFC 9043 minimum 4"
        ));
    }
    let coder_type = rc.get_symbol(&mut state, false)? as u32;
    if coder_type > 2 {
        return Err(format!("Invalid FFV1 coder_type {coder_type}"));
    }
    if coder_type > 1 {
        let mut deltas = [0i32; 256];
        for d in deltas.iter_mut().skip(1) {
            *d = rc.get_symbol(&mut state, true)?;
        }
        tables = RangeStateTables::with_deltas(&deltas);
        rc.tables = tables;
    }
    let colorspace_type = rc.get_symbol(&mut state, false)? as u32;
    let raw_bits = rc.get_symbol(&mut state, false)? as u32;
    let bits_per_raw_sample = if raw_bits == 0 { 8 } else { raw_bits };
    let chroma_planes = rc.get_rac(&mut state[0]);
    let log2_h_chroma_subsample = rc.get_symbol(&mut state, false)? as u32;
    let log2_v_chroma_subsample = rc.get_symbol(&mut state, false)? as u32;
    let extra_plane = rc.get_rac(&mut state[0]);
    let num_h_slices = (rc.get_symbol(&mut state, false)? as u32) + 1;
    let num_v_slices = (rc.get_symbol(&mut state, false)? as u32) + 1;
    let quant_table_set_count = rc.get_symbol(&mut state, false)? as usize;
    if quant_table_set_count == 0 || quant_table_set_count > 8 {
        return Err(format!(
            "Invalid FFV1 quant_table_set_count {quant_table_set_count}"
        ));
    }

    let mut quant_tables = Vec::with_capacity(quant_table_set_count);
    let mut context_counts = Vec::with_capacity(quant_table_set_count);
    for _ in 0..quant_table_set_count {
        let mut qset = [[0i32; 256]; MAX_CONTEXT_INPUTS];
        let mut scale = 1i32;
        for table_slot in &mut qset {
            let (tbl, len_count) = decode_quant_table(&mut rc, scale)?;
            *table_slot = tbl;
            scale = scale
                .checked_mul(2 * len_count - 1)
                .ok_or("FFV1 quantization scale overflow")?;
        }
        let ctx_count = ((scale + 1) / 2) as usize;
        if ctx_count == 0 || ctx_count > 16_384 {
            return Err(format!("Invalid FFV1 context_count {ctx_count}"));
        }
        quant_tables.push(qset);
        context_counts.push(ctx_count);
    }

    for &ctx_count in &context_counts {
        let states_coded = rc.get_rac(&mut state[0]);
        if states_coded {
            let mut s2 = [[128u8; CONTEXT_SIZE]; CONTEXT_SIZE];
            for _ in 0..ctx_count {
                for slot in &mut s2 {
                    let _delta = rc.get_symbol(slot, true)?;
                }
            }
        }
    }

    let ec = rc.get_symbol(&mut state, false)? as u32;
    let intra = rc.get_symbol(&mut state, false)? as u32;

    Ok(Ffv1Config {
        version,
        micro_version,
        coder_type,
        colorspace_type,
        bits_per_raw_sample,
        chroma_planes,
        log2_h_chroma_subsample,
        log2_v_chroma_subsample,
        extra_plane,
        num_h_slices,
        num_v_slices,
        quant_table_set_count,
        quant_tables,
        context_counts,
        ec,
        intra,
        tables,
    })
}

/// Fetch one neighbor sample according to RFC 9043 §3.1 Border rules within a slice.
///
/// Slice coordinates `(x, y)` are local to `[0..sw) x [0..sh)`:
/// - Rows `y < 0` are `0`.
/// - Column `x == -1`: `0` when `y == 0`, else `slice[y - 1][0]`.
/// - Column `x < -1`: `0`.
/// - Column `x >= sw`: `slice[y][sw - 1]`.
#[inline]
fn ffv1_border_sample(
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    x: isize,
    y: isize,
) -> i32 {
    if y < 0 {
        return 0;
    }
    let yu = y as usize;
    if x < -1 {
        0
    } else if x == -1 {
        if yu == 0 {
            0
        } else {
            i32::from(plane[(y0 + yu - 1) * stride + x0])
        }
    } else if (x as usize) >= sw {
        i32::from(plane[(y0 + yu) * stride + x0 + sw - 1])
    } else {
        i32::from(plane[(y0 + yu) * stride + x0 + (x as usize)])
    }
}

#[inline]
fn ffv1_compute_context(
    qset: &[[i32; 256]; MAX_CONTEXT_INPUTS],
    l: i32,
    t: i32,
    tl: i32,
    tr: i32,
    ll: i32,
    tt: i32,
) -> i32 {
    qset[0][((l - tl) & 255) as usize]
        + qset[1][((tl - t) & 255) as usize]
        + qset[2][((t - tr) & 255) as usize]
        + qset[3][((ll - l) & 255) as usize]
        + qset[4][((tt - t) & 255) as usize]
}

#[allow(clippy::too_many_arguments)]
fn ffv1_encode_slice_plane(
    rc: &mut Ffv1RangeEncoder,
    states: &mut [[u8; CONTEXT_SIZE]],
    qset: &[[i32; 256]; MAX_CONTEXT_INPUTS],
    plane: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    sh: usize,
) {
    for y in 0..sh {
        let yi = y as isize;
        for x in 0..sw {
            let xi = x as isize;
            let l = ffv1_border_sample(plane, stride, x0, y0, sw, xi - 1, yi);
            let t = ffv1_border_sample(plane, stride, x0, y0, sw, xi, yi - 1);
            let tl = ffv1_border_sample(plane, stride, x0, y0, sw, xi - 1, yi - 1);
            let tr = ffv1_border_sample(plane, stride, x0, y0, sw, xi + 1, yi - 1);
            let ll = ffv1_border_sample(plane, stride, x0, y0, sw, xi - 2, yi);
            let tt = ffv1_border_sample(plane, stride, x0, y0, sw, xi, yi - 2);

            let ctx = ffv1_compute_context(qset, l, t, tl, tr, ll, tt);
            let pred = med_predict(l, t, tl);
            let actual = i32::from(plane[(y0 + y) * stride + x0 + x]);
            let mut diff = actual - pred;
            let ctx_idx = if ctx < 0 {
                diff = -diff;
                (-ctx) as usize
            } else {
                ctx as usize
            };
            // Wrap modulo 256 into [-128, 127] for 8-bit samples (RFC 9043 §3.5).
            diff = ((diff + 128) & 255) - 128;
            rc.put_symbol(&mut states[ctx_idx], diff, true);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ffv1_decode_slice_plane(
    rc: &mut Ffv1RangeDecoder<'_>,
    states: &mut [[u8; CONTEXT_SIZE]],
    qset: &[[i32; 256]; MAX_CONTEXT_INPUTS],
    plane: &mut [u8],
    stride: usize,
    x0: usize,
    y0: usize,
    sw: usize,
    sh: usize,
) -> R<()> {
    for y in 0..sh {
        let yi = y as isize;
        for x in 0..sw {
            let xi = x as isize;
            let l = ffv1_border_sample(plane, stride, x0, y0, sw, xi - 1, yi);
            let t = ffv1_border_sample(plane, stride, x0, y0, sw, xi, yi - 1);
            let tl = ffv1_border_sample(plane, stride, x0, y0, sw, xi - 1, yi - 1);
            let tr = ffv1_border_sample(plane, stride, x0, y0, sw, xi + 1, yi - 1);
            let ll = ffv1_border_sample(plane, stride, x0, y0, sw, xi - 2, yi);
            let tt = ffv1_border_sample(plane, stride, x0, y0, sw, xi, yi - 2);

            let ctx = ffv1_compute_context(qset, l, t, tl, tr, ll, tt);
            let pred = med_predict(l, t, tl);
            let ctx_idx = ctx.unsigned_abs() as usize;
            if ctx_idx >= states.len() {
                return Err(format!(
                    "FFV1 context index {ctx_idx} out of bounds ({})",
                    states.len()
                ));
            }
            let mut diff = rc.get_symbol(&mut states[ctx_idx], true)?;
            if ctx < 0 {
                diff = -diff;
            }
            plane[(y0 + y) * stride + x0 + x] = ((pred + diff) & 255) as u8;
        }
    }
    Ok(())
}

/// Pure-Rust FFV1 (RFC 9043 Version 3 Range Coder) lossless intraframe encoder.
pub struct Ffv1Encoder {
    width: usize,
    height: usize,
    num_h_slices: u32,
    num_v_slices: u32,
    qset: [[i32; 256]; MAX_CONTEXT_INPUTS],
    context_count: usize,
    tables: RangeStateTables,
    config_record: Vec<u8>,
    last_frame: Option<Vec<u8>>,
}

impl Ffv1Encoder {
    /// Create a lossless 8-bit YUV 4:2:0 RFC 9043 Version 3 FFV1 encoder
    /// with per-slice CRC-32 error detection (`ec = 1`, `intra = 1`, `coder_type = 1`).
    pub fn new(width: usize, height: usize) -> Self {
        // Use a 2x2 slice grid whenever dimensions are divisible by 4 and >= 64
        // so slices align cleanly on 4:2:0 chroma boundaries and support parallel decoding.
        let num_h_slices = if width >= 64 && width % 4 == 0 { 2 } else { 1 };
        let num_v_slices = if height >= 64 && height % 4 == 0 { 2 } else { 1 };
        let (qset, context_count) = build_quant_table_set_from_lens(&FFV1_DEFAULT_QUANT_LENS);
        let config_record = encode_rfc9043_v3_config_record(num_h_slices, num_v_slices);
        Self {
            width,
            height,
            num_h_slices,
            num_v_slices,
            qset,
            context_count,
            tables: RangeStateTables::default_rfc9043(),
            config_record,
            last_frame: None,
        }
    }

    /// Exact RFC 9043 Version 3 `ConfigurationRecord` bytes.
    ///
    /// Per RFC 9043 §4.3.3.4, Matroska tracks with CodecID `V_FFV1` MUST store
    /// exactly these bytes in `CodecPrivate` and no other data.
    pub fn config_record(&self) -> &[u8] {
        &self.config_record
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one planar YUV 4:2:0 frame into a strictly RFC 9043 Version 3 compliant
    /// multi-slice keyframe with per-slice `SliceFooter` (`slice_size`, `error_status`,
    /// `slice_crc_parity`).
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        if y.len() < w * h || u.len() < cw * ch || v.len() < cw * ch {
            return Err("FFV1 input YUV420p planes are truncated".into());
        }

        let nh = self.num_h_slices as usize;
        let nv = self.num_v_slices as usize;
        let mut frame = Vec::with_capacity((w * h) / 2);

        for sy in 0..nv {
            for sx in 0..nh {
                let is_first = sx == 0 && sy == 0;
                let x0 = (sx * w) / nh;
                let x1 = ((sx + 1) * w) / nh;
                let y0 = (sy * h) / nv;
                let y1 = ((sy + 1) * h) / nv;
                let sw = x1 - x0;
                let sh = y1 - y0;

                let cx0 = x0 / 2;
                let cx1 = x1 / 2;
                let cy0 = y0 / 2;
                let cy1 = y1 / 2;
                let csw = cx1 - cx0;
                let csh = cy1 - cy0;

                let mut rc = Ffv1RangeEncoder::new(self.tables);

                // RFC 9043 §4.5: Slice 0's range coder opens with `keyframe = 1` (keystate = 128).
                if is_first {
                    let mut keystate = 128u8;
                    rc.put_rac(&mut keystate, true);
                }

                // RFC 9043 §4.6: SliceHeader() with fresh state[32] = 128.
                let mut hdr_state = [128u8; CONTEXT_SIZE];
                rc.put_symbol(&mut hdr_state, sx as i32, false); // slice_x
                rc.put_symbol(&mut hdr_state, sy as i32, false); // slice_y
                rc.put_symbol(&mut hdr_state, 0, false); // slice_width - 1 = 0 (1 grid cell)
                rc.put_symbol(&mut hdr_state, 0, false); // slice_height - 1 = 0 (1 grid cell)
                rc.put_symbol(&mut hdr_state, 0, false); // quant_table_set_index[0] (luma)
                rc.put_symbol(&mut hdr_state, 0, false); // quant_table_set_index[1] (chroma)
                rc.put_symbol(&mut hdr_state, 3, false); // picture_structure = 3 (progressive)
                rc.put_symbol(&mut hdr_state, 1, false); // sar_num = 1
                rc.put_symbol(&mut hdr_state, 1, false); // sar_den = 1

                // RFC 9043 §4.7: SliceContent() — luma plane state 0, shared chroma plane state 1.
                let mut luma_states = vec![[128u8; CONTEXT_SIZE]; self.context_count];
                ffv1_encode_slice_plane(&mut rc, &mut luma_states, &self.qset, y, w, x0, y0, sw, sh);

                let mut chroma_states = vec![[128u8; CONTEXT_SIZE]; self.context_count];
                ffv1_encode_slice_plane(&mut rc, &mut chroma_states, &self.qset, u, cw, cx0, cy0, csw, csh);
                ffv1_encode_slice_plane(&mut rc, &mut chroma_states, &self.qset, v, cw, cx0, cy0, csw, csh);

                // RFC 9043 §3.8.1.1.1 closed termination + §4.9 SliceFooter (8 bytes when ec = 1).
                let mut slice_bytes = rc.terminate_closed();
                let payload_len = slice_bytes.len();
                if payload_len > 0x00FF_FFFF {
                    return Err("FFV1 slice payload exceeds 24-bit slice_size limit".into());
                }
                slice_bytes.push(((payload_len >> 16) & 0xFF) as u8);
                slice_bytes.push(((payload_len >> 8) & 0xFF) as u8);
                slice_bytes.push((payload_len & 0xFF) as u8);
                slice_bytes.push(0); // error_status = 0 (no error)
                let crc = rfc9043_crc32(&slice_bytes);
                slice_bytes.extend_from_slice(&crc.to_be_bytes());
                debug_assert_eq!(rfc9043_crc32(&slice_bytes), 0);

                frame.extend_from_slice(&slice_bytes);
            }
        }

        self.last_frame = Some(frame.clone());
        Ok(frame)
    }
}

/// Decoded RFC 9043 FFV1 lossless frame.
#[derive(Debug, Clone)]
pub struct DecodedFfv1Frame {
    pub width: usize,
    pub height: usize,
    pub slice_count: usize,
    pub keyframe: bool,
    pub picture_structure: u32,
    pub sar_num: u32,
    pub sar_den: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Decode one RFC 9043 Version 3 FFV1 frame using its parsed `ConfigurationRecord`
/// and container dimensions, verifying every slice's footer boundaries and CRC-32 parity.
pub fn decode_ffv1_frame(
    config: &Ffv1Config,
    frame: &[u8],
    width: usize,
    height: usize,
) -> R<DecodedFfv1Frame> {
    if config.version != 3 || config.coder_type == 0 || config.colorspace_type != 0 {
        return Err(format!(
            "FFV1 decoder requires RFC 9043 v3 YCbCr range-coded stream (got v={}, coder={}, cs={})",
            config.version, config.coder_type, config.colorspace_type
        ));
    }
    if config.bits_per_raw_sample != 8 || !config.chroma_planes || config.extra_plane {
        return Err("FFV1 decoder currently supports 8-bit YCbCr 4:2:0 without extra plane".into());
    }
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("Invalid FFV1 frame dimensions {width}x{height}"));
    }

    let footer_len = if config.ec != 0 { 8usize } else { 3usize };
    let expected_slices = (config.num_h_slices as usize) * (config.num_v_slices as usize);

    // RFC 9043 §4.9: parse SliceFooter backwards from the end of the frame to recover
    // exact slice boundaries and validate every slice's CRC-32 remainder == 0.
    let mut slice_ranges: Vec<(usize, usize)> = Vec::with_capacity(expected_slices);
    let mut cursor = frame.len();
    while cursor > 0 {
        if cursor < footer_len {
            return Err("FFV1 frame truncated inside SliceFooter".into());
        }
        let footer_start = cursor - footer_len;
        let payload_len = ((usize::from(frame[footer_start]) << 16)
            | (usize::from(frame[footer_start + 1]) << 8)
            | usize::from(frame[footer_start + 2])) as usize;
        if payload_len > footer_start {
            return Err(format!(
                "FFV1 slice_size {payload_len} exceeds remaining frame bytes {footer_start}"
            ));
        }
        let slice_start = footer_start - payload_len;
        if config.ec != 0 {
            let error_status = frame[footer_start + 3];
            if error_status != 0 {
                return Err(format!("FFV1 slice reports non-zero error_status {error_status}"));
            }
            let crc_rem = rfc9043_crc32(&frame[slice_start..cursor]);
            if crc_rem != 0 {
                return Err(format!(
                    "FFV1 slice RFC 9043 CRC-32 remainder non-zero ({crc_rem:#010x})"
                ));
            }
        }
        slice_ranges.push((slice_start, footer_start));
        cursor = slice_start;
    }
    slice_ranges.reverse();
    if slice_ranges.len() != expected_slices {
        return Err(format!(
            "FFV1 slice count mismatch: frame has {}, config declares {expected_slices}",
            slice_ranges.len()
        ));
    }

    let cw = width / 2;
    let ch = height / 2;
    let mut y = vec![0u8; width * height];
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];

    let nh = config.num_h_slices as usize;
    let nv = config.num_v_slices as usize;
    let qt_idx_count = config.quant_table_set_index_count();

    let mut is_keyframe = false;
    let mut pic_struct = 0u32;
    let mut sar_num = 0u32;
    let mut sar_den = 0u32;

    for (idx, &(start, end)) in slice_ranges.iter().enumerate() {
        let mut rc = Ffv1RangeDecoder::new(&frame[start..end], config.tables);
        if idx == 0 {
            let mut keystate = 128u8;
            is_keyframe = rc.get_rac(&mut keystate);
            if !is_keyframe {
                return Err("Expected intra keyframe in FFV1 stream".into());
            }
        }

        let mut hdr_state = [128u8; CONTEXT_SIZE];
        let sx = rc.get_symbol(&mut hdr_state, false)? as usize;
        let sy = rc.get_symbol(&mut hdr_state, false)? as usize;
        let sw_cells = (rc.get_symbol(&mut hdr_state, false)? as usize) + 1;
        let sh_cells = (rc.get_symbol(&mut hdr_state, false)? as usize) + 1;
        if sx + sw_cells > nh || sy + sh_cells > nv {
            return Err(format!(
                "FFV1 slice ({sx},{sy}) size ({sw_cells}x{sh_cells}) exceeds grid ({nh}x{nv})"
            ));
        }

        let mut qt_indices = Vec::with_capacity(qt_idx_count);
        for _ in 0..qt_idx_count {
            let qti = rc.get_symbol(&mut hdr_state, false)? as usize;
            if qti >= config.quant_tables.len() {
                return Err(format!("FFV1 quant_table_set_index {qti} out of bounds"));
            }
            qt_indices.push(qti);
        }
        pic_struct = rc.get_symbol(&mut hdr_state, false)? as u32;
        sar_num = rc.get_symbol(&mut hdr_state, false)? as u32;
        sar_den = rc.get_symbol(&mut hdr_state, false)? as u32;

        let x0 = (sx * width) / nh;
        let x1 = ((sx + sw_cells) * width) / nh;
        let y0 = (sy * height) / nv;
        let y1 = ((sy + sh_cells) * height) / nv;
        let sw = x1 - x0;
        let sh = y1 - y0;

        let cx0 = x0 >> config.log2_h_chroma_subsample;
        let cx1 = x1 >> config.log2_h_chroma_subsample;
        let cy0 = y0 >> config.log2_v_chroma_subsample;
        let cy1 = y1 >> config.log2_v_chroma_subsample;
        let csw = cx1 - cx0;
        let csh = cy1 - cy0;

        let luma_qt = qt_indices[0];
        let mut luma_states = vec![[128u8; CONTEXT_SIZE]; config.context_counts[luma_qt]];
        ffv1_decode_slice_plane(
            &mut rc,
            &mut luma_states,
            &config.quant_tables[luma_qt],
            &mut y,
            width,
            x0,
            y0,
            sw,
            sh,
        )?;

        let chroma_qt = qt_indices[1];
        let mut chroma_states = vec![[128u8; CONTEXT_SIZE]; config.context_counts[chroma_qt]];
        ffv1_decode_slice_plane(
            &mut rc,
            &mut chroma_states,
            &config.quant_tables[chroma_qt],
            &mut u,
            cw,
            cx0,
            cy0,
            csw,
            csh,
        )?;
        ffv1_decode_slice_plane(
            &mut rc,
            &mut chroma_states,
            &config.quant_tables[chroma_qt],
            &mut v,
            cw,
            cx0,
            cy0,
            csw,
            csh,
        )?;
    }

    Ok(DecodedFfv1Frame {
        width,
        height,
        slice_count: slice_ranges.len(),
        keyframe: is_keyframe,
        picture_structure: pic_struct,
        sar_num,
        sar_den,
        y,
        u,
        v,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern_yuv420p(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; w * h];
        for row in 0..h {
            for col in 0..w {
                let grad = ((col * 180 / w.max(1)) + (row * 60 / h.max(1))) as u8;
                let bar = if (col / 16) % 2 == 0 { 12 } else { 0 };
                y[row * w + col] = grad.saturating_add(bar).clamp(16, 235);
            }
        }
        let cw = w / 2;
        let ch = h / 2;
        let mut u = vec![128u8; cw * ch];
        let mut v = vec![128u8; cw * ch];
        for row in 0..ch {
            for col in 0..cw {
                u[row * cw + col] = (96 + ((col * 64) / cw.max(1))) as u8;
                v[row * cw + col] = (160 - ((row * 64) / ch.max(1))) as u8;
            }
        }
        (y, u, v)
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let mse = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / a.len().max(1) as f64;
        if mse <= 1e-12 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn prores422_smpte_rdd36_codebooks_and_qscale_match_spec() {
        // Verify SMPTE RDD 36 Table 9/10/11 codebook bit patterns across full value range.
        for codebook in [
            PRORES_FIRST_DC_CB,
            PRORES_DC_CODEBOOK[0],
            PRORES_DC_CODEBOOK[1],
            PRORES_DC_CODEBOOK[3],
            PRORES_DC_CODEBOOK[5],
            PRORES_RUN_CODEBOOK[0],
            PRORES_RUN_CODEBOOK[5],
            PRORES_RUN_CODEBOOK[15],
            PRORES_LEV_CODEBOOK[1],
            PRORES_LEV_CODEBOOK[3],
            PRORES_LEV_CODEBOOK[9],
        ] {
            let mut bw = BitWriter::new();
            let values = [0u32, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 255, 1024];
            for &val in &values {
                prores_write_codeword(&mut bw, val, codebook);
            }
            let bytes = bw.finish_byte_aligned();
            let mut br = BitReader::new(&bytes);
            for &expected in &values {
                let got = prores_read_codeword(&mut br, codebook).expect("decode codeword");
                assert_eq!(got, expected, "codeword mismatch for {codebook:?}");
            }
        }

        // Exact SMPTE RDD 36 §6.2 quantization_index -> qScale mapping.
        assert!(decode_prores_qscale(0).is_err());
        assert_eq!(decode_prores_qscale(1).unwrap(), 1);
        assert_eq!(decode_prores_qscale(128).unwrap(), 128);
        assert_eq!(decode_prores_qscale(129).unwrap(), 132);
        assert_eq!(decode_prores_qscale(224).unwrap(), 512);
        assert!(decode_prores_qscale(225).is_err());
    }

    #[test]
    fn prores422_all_profiles_encode_and_decode_with_high_fidelity() {
        let (w, h) = (160, 120);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let mut prev_psnr = 0.0f64;
        for (profile, min_psnr) in [
            (ProResProfile::Proxy, 36.0),
            (ProResProfile::Lt, 42.0),
            (ProResProfile::Standard, 46.0),
            (ProResProfile::Hq, 48.0),
        ] {
            let mut enc = ProRes422Encoder::new(w, h, (30, 1), profile, 1, 1, 1);
            let frame = enc.encode_yuv420p(&y, &u, &v).expect("ProRes encode");
            assert_eq!(&frame[4..8], b"icpf", "must carry SMPTE RDD 36 icpf header");
            assert_eq!(
                u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize,
                frame.len(),
                "icpf frame_size must match total byte length"
            );
            let dec = decode_prores422_frame(&frame).expect("ProRes decode");
            assert_eq!((dec.width, dec.height), (w, h));
            assert_eq!(dec.chroma_format, 2, "must signal 4:2:2 chroma");
            assert_eq!(dec.interlace_mode, 0, "must signal progressive");
            assert_eq!(dec.color_primaries, 1);
            assert!(dec.slice_count > 0);
            let y_psnr = psnr(&y, &dec.y);
            let u_psnr = psnr(&u, &dec.u);
            let v_psnr = psnr(&v, &dec.v);
            assert!(
                y_psnr >= min_psnr,
                "{:?} luma PSNR {y_psnr:.2} dB < {min_psnr} dB",
                profile
            );
            assert!(
                u_psnr >= 38.0 && v_psnr >= 38.0,
                "{:?} chroma PSNR ({u_psnr:.2}, {v_psnr:.2}) too low",
                profile
            );
            assert!(
                y_psnr >= prev_psnr - 0.5,
                "higher ProRes tier must not degrade quality"
            );
            prev_psnr = y_psnr;
        }
    }

    #[test]
    fn ffv1_rfc9043_range_coder_and_crc32_match_spec_invariants() {
        // Verify MSB-first 0x04C11DB7 CRC-32 zero-remainder property.
        let sample = b"RFC9043-FFV1-v3-payload";
        let crc = rfc9043_crc32(sample);
        let mut with_parity = sample.to_vec();
        with_parity.extend_from_slice(&crc.to_be_bytes());
        assert_eq!(rfc9043_crc32(&with_parity), 0);

        // Verify RFC 9043 state transition table closed invariant on [8..=248].
        let tables = RangeStateTables::default_rfc9043();
        for s in 8..=248usize {
            assert!((8..=248).contains(&tables.one_state[s]));
            assert!((8..=248).contains(&tables.zero_state[s]));
            assert_eq!(
                u16::from(tables.zero_state[s]) + u16::from(tables.one_state[256 - s]),
                256
            );
        }

        // Verify RangeCoder round-trip across signed/unsigned symbols including large exponents.
        let mut enc = Ffv1RangeEncoder::new(tables);
        let mut st_e = [128u8; CONTEXT_SIZE];
        let vals = [0, 1, -1, 2, -2, 7, -8, 127, -128, 255, -1024, 4096, -12345, 0, 0];
        for &v in &vals {
            enc.put_symbol(&mut st_e, v, true);
        }
        let coded = enc.terminate_closed();
        let mut dec = Ffv1RangeDecoder::new(&coded, tables);
        let mut st_d = [128u8; CONTEXT_SIZE];
        for &expected in &vals {
            let got = dec.get_symbol(&mut st_d, true).expect("range decode");
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn ffv1_rfc9043_v3_is_bit_exact_lossless_multi_slice_and_detects_corruption() {
        for (w, h, expected_slices) in [(144, 96, 4), (48, 32, 1), (66, 50, 1)] {
            let (y, u, v) = test_pattern_yuv420p(w, h);
            let mut enc = Ffv1Encoder::new(w, h);
            let cfg_bytes = enc.config_record().to_vec();
            // Must NOT begin with custom literal "FFV1" magic — RFC 9043 ConfigurationRecord
            // is range-coded Parameters() terminated + 4-byte CRC-32 parity.
            assert_ne!(&cfg_bytes[..4.min(cfg_bytes.len())], b"FFV1");
            assert_eq!(rfc9043_crc32(&cfg_bytes), 0);

            let cfg = validate_ffv1_config_record(&cfg_bytes).expect("valid RFC 9043 config");
            assert_eq!(cfg.version, 3);
            assert_eq!(cfg.micro_version, 4);
            assert_eq!(cfg.coder_type, 1);
            assert_eq!(cfg.colorspace_type, 0);
            assert_eq!(cfg.bits_per_raw_sample, 8);
            assert!(cfg.chroma_planes);
            assert_eq!((cfg.log2_h_chroma_subsample, cfg.log2_v_chroma_subsample), (1, 1));
            assert!(!cfg.extra_plane);
            assert_eq!(cfg.ec, 1);
            assert_eq!(cfg.intra, 1);
            assert_eq!((cfg.num_h_slices * cfg.num_v_slices) as usize, expected_slices);

            let frame = enc.encode_yuv420p(&y, &u, &v).expect("FFV1 encode");
            let raw_bytes = y.len() + u.len() + v.len();
            assert!(
                frame.len() < raw_bytes,
                "FFV1 {w}x{h} must compress structured video ({} >= {raw_bytes})",
                frame.len()
            );
            let dec = decode_ffv1_frame(&cfg, &frame, w, h).expect("FFV1 decode");
            assert!(dec.keyframe);
            assert_eq!(dec.slice_count, expected_slices);
            assert_eq!(dec.picture_structure, 3);
            assert_eq!((dec.sar_num, dec.sar_den), (1, 1));
            assert_eq!(dec.y, y, "FFV1 {w}x{h} luma must be 100% bit-exact lossless");
            assert_eq!(dec.u, u, "FFV1 {w}x{h} Cb must be 100% bit-exact lossless");
            assert_eq!(dec.v, v, "FFV1 {w}x{h} Cr must be 100% bit-exact lossless");

            // Flip one payload bit and verify RFC 9043 slice CRC-32 catches it.
            let mut damaged = frame.clone();
            damaged[0] ^= 0x01;
            assert!(decode_ffv1_frame(&cfg, &damaged, w, h).is_err());

            // Flip one config bit and verify RFC 9043 config CRC-32 catches it.
            let mut bad_cfg = cfg_bytes.to_vec();
            bad_cfg[0] ^= 0x01;
            assert!(validate_ffv1_config_record(&bad_cfg).is_err());
        }
    }

    #[test]
    fn vc3_preview_decode_preserves_bitstream_and_container_color_metadata() {
        use super::super::{decode_dnx_frame, decode_dnx_frame_within_budget_with_color};
        use crate::media_pipeline::vc3_mezzanine::{Vc3Chroma, Vc3Encoder, Vc3Family, Vc3Picture, Vc3Settings};
        use crate::time_remap::ColorMetadata;

        // 1. Bitstream with explicit user-selected BT.2020 + PQ + full range tags.
        let settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: 32,
            height: 16,
            bit_depth: 10,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 220,
            color_primaries: Some(9),
            color_transfer: Some(16),
            color_matrix: Some(9),
            full_range: Some(true),
            ..Vc3Settings::default()
        };
        let pic = Vc3Picture::uniform(32, 16, 10, Vc3Chroma::Yuv422, false);
        let mut enc = Vc3Encoder::new(&settings).unwrap();
        let frame = enc.encode_frame(&pic).unwrap();

        let dec_bitstream = decode_dnx_frame(&frame.bytes).unwrap();
        assert_eq!(dec_bitstream.primaries, 9);
        assert_eq!(dec_bitstream.transfer, 16);
        assert_eq!(dec_bitstream.matrix, 9);
        assert!(dec_bitstream.full_range);

        // 2. Untagged elementary VC-3 stream wrapped in a Display-P3 + HLG container.
        let untagged = Vc3Settings {
            family: Vc3Family::Hr,
            width: 32,
            height: 16,
            bit_depth: 10,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 220,
            ..Vc3Settings::default()
        };
        let mut enc_plain = Vc3Encoder::new(&untagged).unwrap();
        let plain_frame = enc_plain.encode_frame(&pic).unwrap();
        let container_p3 = ColorMetadata {
            primaries: 12,
            transfer_characteristics: 18,
            matrix_coefficients: 9,
            full_range: true,
        };
        let dec_container = decode_dnx_frame_within_budget_with_color(
            &plain_frame.bytes,
            0,
            Some(container_p3),
        )
        .unwrap();
        assert_eq!(dec_container.primaries, 12);
        assert_eq!(dec_container.transfer, 18);
        assert_eq!(dec_container.matrix, 9);
        assert!(dec_container.full_range);

        // Verify BT.601 vs BT.2020 matrix actually drives YUV->RGB conversion (not hardcoded BT.709).
        let mut colored_pic = Vc3Picture::uniform(32, 16, 10, Vc3Chroma::Yuv422, false);
        colored_pic.luma.fill(512);
        colored_pic.cb.fill(700);
        colored_pic.cr.fill(300);
        let coded_color = enc_plain.encode_frame(&colored_pic).unwrap();
        let rgb_bt709 = decode_dnx_frame_within_budget_with_color(
            &coded_color.bytes,
            0,
            Some(ColorMetadata::bt709()),
        )
        .unwrap();
        let rgb_bt2020 = decode_dnx_frame_within_budget_with_color(
            &coded_color.bytes,
            0,
            Some(ColorMetadata::bt2020_pq()),
        )
        .unwrap();
        assert_ne!(
            rgb_bt709.rgba16[0..3],
            rgb_bt2020.rgba16[0..3],
            "container color matrix must drive VC-3 preview YUV->RGB conversion"
        );
    }

    #[test]
    fn prores_422_encode_rgba16_preserves_sub_8bit_10bit_precision() {
        let w = 32usize;
        let h = 16usize;
        // Both values round to the same 8-bit code (128), but differ at 10-bit precision.
        let lo = vec![[32_770u16, 32_770, 32_770, 65_535]; w * h];
        let hi = vec![[33_020u16, 33_020, 33_020, 65_535]; w * h];
        let mut enc = ProRes422Encoder::new(w, h, (25, 1), ProResProfile::Hq, 1, 1, 1);
        let frame_lo = enc.encode_rgba16(&lo).expect("encode low 16-bit frame");
        let frame_hi = enc.encode_rgba16(&hi).expect("encode high 16-bit frame");
        assert_eq!(&frame_lo[4..8], b"icpf");
        assert_eq!(&frame_hi[4..8], b"icpf");
        let dec_lo = super::super::decode_prores_frame_within_budget(&frame_lo, frame_lo.len())
            .expect("decode low 10-bit frame");
        let dec_hi = super::super::decode_prores_frame_within_budget(&frame_hi, frame_hi.len())
            .expect("decode high 10-bit frame");
        assert_eq!((dec_lo.width as usize, dec_lo.height as usize), (w, h));
        assert_eq!((dec_hi.width as usize, dec_hi.height as usize), (w, h));
        let mean_r = |rgba16: &[u16]| -> f64 {
            rgba16.chunks_exact(4).map(|px| f64::from(px[0])).sum::<f64>()
                / (w * h) as f64
        };
        let lo_r = mean_r(&dec_lo.rgba16);
        let hi_r = mean_r(&dec_hi.rgba16);
        assert!(
            hi_r > lo_r + 100.0,
            "ProRes 422 HQ encode_rgba16 must preserve sub-8-bit 10-bit precision (lo={lo_r:.1}, hi={hi_r:.1})"
        );
    }
}
}

pub use mezzanine_intra::{
    decode_ffv1_frame, decode_prores422_frame, decode_prores_qscale, rfc9043_crc32,
    validate_ffv1_config_record, DecodedFfv1Frame, DecodedProResFrame, Ffv1Config, Ffv1Encoder,
    ProRes422Encoder, R,
};
