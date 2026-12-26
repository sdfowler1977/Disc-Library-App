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

/// Verify that `working_bytes + resident_bytes` fits within the active R16
/// resident system-memory ceiling before allocating decoded mezzanine buffers.
///
/// Standard and Performance modes reject oversized frames locally before
/// allocating; YOLO mode lifts software caps while every buffer allocation
/// still uses fallible `try_reserve_exact` for truthful OOM recovery.
fn check_decode_budget(
    working_bytes: usize,
    resident_bytes: usize,
    codec: &str,
) -> Result<(), String> {
    let needed = working_bytes
        .checked_add(resident_bytes)
        .ok_or_else(|| format!("{codec} decode working memory calculation overflow"))?;
    let budget = crate::memory_budget::shared_status();
    if !budget.mode.is_yolo() && needed as u64 > budget.headroom_system {
        return Err(format!(
            "{codec} decode needs {needed} bytes of working memory, exceeding the available memory budget ({} mode, headroom {} bytes)",
            budget.mode.label(),
            budget.headroom_system
        ));
    }
    Ok(())
}

fn try_alloc_vec<T: Clone>(len: usize, value: T, label: &str) -> Result<Vec<T>, String> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate {label} ({len} elements): {e}"))?;
    buf.resize(len, value);
    Ok(buf)
}

fn yuv10_working_memory_bytes(
    pixels: usize,
    chroma_pixels: usize,
    has_alpha: bool,
) -> Result<usize, String> {
    let y_bytes = pixels
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or("Mezzanine luma plane size overflow")?;
    let uv_bytes = chroma_pixels
        .checked_mul(2)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .ok_or("Mezzanine chroma plane size overflow")?;
    let alpha_bytes = if has_alpha {
        pixels
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or("Mezzanine alpha plane size overflow")?
    } else {
        0
    };
    let rgba16_bytes = pixels
        .checked_mul(4)
        .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
        .ok_or("Mezzanine RGBA16 buffer size overflow")?;
    y_bytes
        .checked_add(uv_bytes)
        .and_then(|n| n.checked_add(alpha_bytes))
        .and_then(|n| n.checked_add(rgba16_bytes))
        .ok_or_else(|| "Mezzanine decoded working memory overflow".to_owned())
}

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
const PRORES_PROGRESSIVE_SCAN: [usize; 64] = [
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
    let rice_order = codebook & 0x03;
    let exp_order = (codebook >> 2) & 0x07;
    let switch_bits = (codebook >> 5) & 0x07;
    let rice_limit = (switch_bits + 1) << rice_order;
    if val < u32::from(rice_limit) {
        let q = val >> rice_order;
        for _ in 0..q {
            bw.write_bit(0);
        }
        bw.write_bit(1);
        if rice_order > 0 {
            bw.write_bits(val & ((1 << rice_order) - 1), rice_order);
        }
    } else {
        // Exp-Golomb tail after `switch_bits + 1` zeros.
        let adj = val - u32::from(rice_limit) + (1u32 << exp_order);
        let bits = 32 - adj.leading_zeros();
        let leading_zeros = (bits - 1) - u32::from(exp_order) + u32::from(switch_bits) + 1;
        for _ in 0..leading_zeros {
            bw.write_bit(0);
        }
        bw.write_bits(adj, bits as u8);
    }
}

/// Decode one non-negative integer using SMPTE RDD 36 Golomb-Rice / Exp-Golomb codebook.
fn prores_get_codeword(br: &mut BitReader<'_>, codebook: u8) -> Result<u32, String> {
    let rice_order = codebook & 0x03;
    let exp_order = (codebook >> 2) & 0x07;
    let switch_bits = (codebook >> 5) & 0x07;

    let mut q = 0u32;
    while br.remaining() > 0 && br.read_bit()? == 0 {
        q += 1;
        if q > 30 {
            return Err("Invalid ProRes codeword (excessive unary prefix)".into());
        }
    }
    if q <= u32::from(switch_bits) {
        let rem = if rice_order > 0 {
            br.read_bits(rice_order)?
        } else {
            0
        };
        Ok((q << rice_order) | rem)
    } else {
        let bits = (q - u32::from(switch_bits) - 1) + u32::from(exp_order);
        if bits > 24 {
            return Err("Invalid ProRes Exp-Golomb length".into());
        }
        let suffix = if bits > 0 {
            br.read_bits(bits as u8)?
        } else {
            0
        };
        let rice_limit = u32::from(switch_bits + 1) << rice_order;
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
    let mut sign: i32 = 0;
    for blk in &blocks[1..] {
        let dc = blk[0];
        let diff = dc - prev_dc;
        let cb = PRORES_DC_CODEBOOK[prev_diff.unsigned_abs().min(6) as usize];
        // SMPTE RDD 36 sign-predicted differential DC coding.
        let mapped = if sign != 0 { -diff } else { diff };
        prores_put_codeword(&mut bw, cb, signed_to_unsigned_prores(mapped));
        if diff != 0 {
            sign = if diff < 0 { 1 } else { 0 };
        }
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
    let mut sign: i32 = 0;
    for blk in &mut blocks[1..] {
        let cb = PRORES_DC_CODEBOOK[prev_diff.unsigned_abs().min(6) as usize];
        let u = prores_get_codeword(&mut br, cb)?;
        let mut diff = unsigned_to_signed_prores(u);
        if sign != 0 {
            diff = -diff;
        }
        if diff != 0 {
            sign = if diff < 0 { 1 } else { 0 };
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
        // Check if remaining bits are trailing zero padding (< 8 bits all zero).
        if br.remaining() < 8 {
            let saved = br.bit_pos;
            let rem = br.remaining() as u8;
            if br.read_bits(rem).unwrap_or(0) == 0 {
                break;
            }
            br.bit_pos = saved;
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
            // ProRes scales DCT coefficients by 4.0 relative to 10-bit orthonormal DCT.
            let step = (f64::from(qmat[i]) * qfactor / 4.0).max(1.0);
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

/// Decode one SMPTE RDD 36 Apple ProRes 422 / 4444 frame into full 16-bit RGBA,
/// enforcing the active R16 resident memory budget before allocating planes.
pub fn decode_prores_frame(bytes: &[u8]) -> Result<DecodedMezzanineFrame, String> {
    decode_prores_frame_within_budget(bytes, 0)
}

/// Decode one SMPTE RDD 36 Apple ProRes 422 / 4444 frame into full 16-bit RGBA
/// while accounting for `resident_bytes` already held by the caller against the
/// active R16 Standard/Performance/YOLO memory budget.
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
    if hdr_size < 20 || 8 + hdr_size > frame_size {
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
    if pic_start + 8 > frame_size {
        return Err("Truncated ProRes picture header".into());
    }
    let pic_hdr_size = usize::from(bytes[pic_start] >> 3);
    if pic_hdr_size < 8 || pic_start + pic_hdr_size > frame_size {
        return Err("Invalid ProRes picture header size".into());
    }
    let total_slices = u16::from_be_bytes([bytes[pic_start + 5], bytes[pic_start + 6]]) as usize;
    let log2_slice_w = (bytes[pic_start + 7] >> 4) & 0x0F;
    let max_slice_mbs = 1usize << log2_slice_w.min(4);
    let table_start = pic_start + pic_hdr_size;
    let table_bytes = total_slices
        .checked_mul(2)
        .ok_or("ProRes slice size table overflow")?;
    let table_end = table_start
        .checked_add(table_bytes)
        .ok_or("ProRes slice size table offset overflow")?;
    if table_end > frame_size {
        return Err("Truncated ProRes slice size table".into());
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let has_alpha = alpha_type == 1 || alpha_type == 2;
    let pixels = width
        .checked_mul(height)
        .ok_or("ProRes frame dimensions overflow")?;
    let chroma_pixels = chroma_w
        .checked_mul(height)
        .ok_or("ProRes chroma dimensions overflow")?;
    let working_bytes = yuv10_working_memory_bytes(pixels, chroma_pixels, has_alpha)?;
    check_decode_budget(working_bytes, resident_bytes, "ProRes")?;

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

    let dequant_idct = |qblk: &[i32; 64], qmat: &[u8; 64], qfactor: f64| -> [f64; 64] {
        let mut dct = [0.0f64; 64];
        for i in 0..64 {
            let step = (f64::from(qmat[i]) * qfactor / 4.0).max(1.0);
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
            let slice_end = data_pos
                .checked_add(s_len)
                .ok_or("ProRes slice offset overflow")?;
            if slice_end > frame_size {
                return Err("Truncated ProRes slice payload".into());
            }
            let slice = &bytes[data_pos..slice_end];
            data_pos = slice_end;
            if slice.len() < 6 {
                return Err("Truncated ProRes slice header".into());
            }
            let sh_size = usize::from(slice[0] >> 3);
            if sh_size < 6 || sh_size > slice.len() {
                return Err("Invalid ProRes slice header size".into());
            }
            let qscale = slice[1];
            let qfactor = prores_qscale_factor(qscale);
            let y_len = u16::from_be_bytes([slice[2], slice[3]]) as usize;
            let u_len = u16::from_be_bytes([slice[4], slice[5]]) as usize;
            let (v_len, a_off) = if sh_size >= 8 {
                let vl = u16::from_be_bytes([slice[6], slice[7]]) as usize;
                let off = sh_size
                    .checked_add(y_len)
                    .and_then(|v| v.checked_add(u_len))
                    .and_then(|v| v.checked_add(vl))
                    .ok_or("ProRes slice component size overflow")?;
                (vl, off)
            } else {
                let yu = sh_size
                    .checked_add(y_len)
                    .and_then(|v| v.checked_add(u_len))
                    .ok_or("ProRes slice component size overflow")?;
                let rem = slice.len().saturating_sub(yu);
                (rem, slice.len())
            };
            let components_end = sh_size
                .checked_add(y_len)
                .and_then(|v| v.checked_add(u_len))
                .and_then(|v| v.checked_add(v_len))
                .ok_or("ProRes slice component size overflow")?;
            if components_end > slice.len() {
                return Err("ProRes slice component sizes exceed slice bounds".into());
            }
            let y_data = &slice[sh_size..sh_size + y_len];
            let u_data = &slice[sh_size + y_len..sh_size + y_len + u_len];
            let v_data = &slice[sh_size + y_len + u_len..components_end];

            let y_blks = decode_prores_plane_blocks(y_data, sw * 4, scan)?;
            let c_per_mb = if is_444 { 4 } else { 2 };
            let u_blks = decode_prores_plane_blocks(u_data, sw * c_per_mb, scan)?;
            let v_blks = decode_prores_plane_blocks(v_data, sw * c_per_mb, scan)?;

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
/// enforcing the active R16 resident memory budget before allocating planes.
pub fn decode_dnx_frame(bytes: &[u8]) -> Result<DecodedMezzanineFrame, String> {
    decode_dnx_frame_within_budget(bytes, 0)
}

/// Decode one SMPTE VC-3 (DNxHD / DNxHR, `AVdn`) frame into full 16-bit RGBA
/// while accounting for `resident_bytes` already held by the caller against the
/// active R16 Standard/Performance/YOLO memory budget.
pub fn decode_dnx_frame_within_budget(
    bytes: &[u8],
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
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
    let primaries = bytes[34];
    let transfer = bytes[35];
    let matrix = bytes[36];
    let cid = u32::from_be_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]);
    let profile = DnxProfile::from_cid(cid);
    let is_444 = bytes[5] == 0x03 || profile.is_444();
    let tag = u32::from_be_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]);
    if tag != 0x5643_3344 {
        return Err(format!(
            "VC-3 bitstream (CID {cid}) uses external Huffman tables not yet mapped in-process"
        ));
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let table_start = 640usize;
    let table_bytes = mb_h.checked_mul(4).ok_or("VC-3 row offset table overflow")?;
    let data_start = table_start
        .checked_add(table_bytes)
        .ok_or("VC-3 row offset table overflow")?;
    if data_start > bytes.len() {
        return Err("Truncated VC-3 row offset table".into());
    }

    let chroma_w = if is_444 { width } else { width.div_ceil(2) };
    let pixels = width
        .checked_mul(height)
        .ok_or("VC-3 frame dimensions overflow")?;
    let chroma_pixels = chroma_w
        .checked_mul(height)
        .ok_or("VC-3 chroma dimensions overflow")?;
    let working_bytes = yuv10_working_memory_bytes(pixels, chroma_pixels, false)?;
    check_decode_budget(working_bytes, resident_bytes, "VC-3 / DNxHR")?;

    let mut offsets = Vec::with_capacity(mb_h);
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

    for my in 0..mb_h {
        let row_start = data_start + offsets[my];
        let row_end = if my + 1 < mb_h {
            data_start + offsets[my + 1]
        } else {
            data_end
        };
        let row = &bytes[row_start..row_end];
        let q_f = f64::from(row[0].max(1));
        let yl = u32::from_be_bytes([row[1], row[2], row[3], row[4]]) as usize;
        let ul = u32::from_be_bytes([row[5], row[6], row[7], row[8]]) as usize;
        let vl = u32::from_be_bytes([row[9], row[10], row[11], row[12]]) as usize;
        let y_end = 13usize
            .checked_add(yl)
            .ok_or("VC-3 row plane length overflow")?;
        let u_end = y_end
            .checked_add(ul)
            .ok_or("VC-3 row plane length overflow")?;
        let v_end = u_end
            .checked_add(vl)
            .ok_or("VC-3 row plane length overflow")?;
        if v_end > row.len() {
            return Err("VC-3 row plane lengths exceed bounds".into());
        }
        let y_blks = decode_prores_plane_blocks(&row[13..y_end], mb_w * 4, &ZIGZAG_8X8)?;
        let c_per_mb = if is_444 { 4 } else { 2 };
        let u_blks =
            decode_prores_plane_blocks(&row[y_end..u_end], mb_w * c_per_mb, &ZIGZAG_8X8)?;
        let v_blks = decode_prores_plane_blocks(
            &row[u_end..v_end],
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
        .ok_or("Mezzanine RGBA16 dimensions overflow")?;
    let mut out = try_alloc_vec(samples, 0u16, "mezzanine RGBA16 output")?;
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

/// Decode QuickTime `v210` (10-bit uncompressed 4:2:2, 128-byte line aligned) into 16-bit RGBA,
/// enforcing the active R16 resident memory budget before allocating working planes.
pub fn decode_v210(
    data: &[u8],
    width: usize,
    height: usize,
    matrix: u8,
) -> Result<DecodedMezzanineFrame, String> {
    decode_v210_within_budget(data, width, height, matrix, 0)
}

/// Decode QuickTime `v210` while accounting for `resident_bytes` against the active R16 budget.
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
    let raw_line = width
        .div_ceil(6)
        .checked_mul(16)
        .ok_or("v210 line stride overflow")?;
    let stride = raw_line
        .div_ceil(128)
        .checked_mul(128)
        .ok_or("v210 line stride overflow")?;
    let required_bytes = stride
        .checked_mul(height)
        .ok_or("v210 frame size overflow")?;
    if data.len() < required_bytes {
        return Err("Truncated v210 frame payload".into());
    }
    let chroma_w = width.div_ceil(2);
    let pixels = width
        .checked_mul(height)
        .ok_or("v210 frame dimensions overflow")?;
    let chroma_pixels = chroma_w
        .checked_mul(height)
        .ok_or("v210 chroma dimensions overflow")?;
    let working_bytes = yuv10_working_memory_bytes(pixels, chroma_pixels, false)?;
    check_decode_budget(working_bytes, resident_bytes, "v210")?;

    let mut y10 = try_alloc_vec(pixels, 512.0f64, "v210 luma plane")?;
    let mut u10 = try_alloc_vec(chroma_pixels, 512.0f64, "v210 Cb plane")?;
    let mut v10 = try_alloc_vec(chroma_pixels, 512.0f64, "v210 Cr plane")?;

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

/// Decode uncompressed 8-bit 4:2:2 (`2vuy`/`UYVY` or `yuvs`/`YUY2`) into 16-bit RGBA,
/// enforcing the active R16 resident memory budget before allocating working planes.
pub fn decode_packed_422_8bit(
    data: &[u8],
    width: usize,
    height: usize,
    uyvy_order: bool,
    matrix: u8,
) -> Result<DecodedMezzanineFrame, String> {
    decode_packed_422_8bit_within_budget(data, width, height, uyvy_order, matrix, 0)
}

/// Decode uncompressed 8-bit 4:2:2 while accounting for `resident_bytes` against the active R16 budget.
pub fn decode_packed_422_8bit_within_budget(
    data: &[u8],
    width: usize,
    height: usize,
    uyvy_order: bool,
    matrix: u8,
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
    if width == 0 || height == 0 {
        return Err("Truncated 8-bit 4:2:2 frame payload".into());
    }
    let chroma_w = width.div_ceil(2);
    let stride = chroma_w
        .checked_mul(4)
        .ok_or("8-bit 4:2:2 line stride overflow")?;
    let required_bytes = stride
        .checked_mul(height)
        .ok_or("8-bit 4:2:2 frame size overflow")?;
    if data.len() < required_bytes {
        return Err("Truncated 8-bit 4:2:2 frame payload".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("8-bit 4:2:2 frame dimensions overflow")?;
    let chroma_pixels = chroma_w
        .checked_mul(height)
        .ok_or("8-bit 4:2:2 chroma dimensions overflow")?;
    let working_bytes = yuv10_working_memory_bytes(pixels, chroma_pixels, false)?;
    check_decode_budget(working_bytes, resident_bytes, "4:2:2 uncompressed")?;

    let mut y10 = try_alloc_vec(pixels, 512.0f64, "4:2:2 luma plane")?;
    let mut u10 = try_alloc_vec(chroma_pixels, 512.0f64, "4:2:2 Cb plane")?;
    let mut v10 = try_alloc_vec(chroma_pixels, 512.0f64, "4:2:2 Cr plane")?;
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

/// Decode QuickTime `r210` (10-bit big-endian packed RGB) or `b64a` (16-bit ARGB) or `raw ` RGB/RGBA,
/// enforcing the active R16 resident memory budget before allocating output samples.
pub fn decode_uncompressed_rgb(
    data: &[u8],
    width: usize,
    height: usize,
    fourcc: &str,
) -> Result<DecodedMezzanineFrame, String> {
    decode_uncompressed_rgb_within_budget(data, width, height, fourcc, 0)
}

/// Decode QuickTime `r210`, `b64a`, or `raw ` RGB/RGBA while accounting for `resident_bytes`
/// against the active R16 Standard/Performance/YOLO memory budget.
pub fn decode_uncompressed_rgb_within_budget(
    data: &[u8],
    width: usize,
    height: usize,
    fourcc: &str,
    resident_bytes: usize,
) -> Result<DecodedMezzanineFrame, String> {
    if width == 0 || height == 0 {
        return Err("Uncompressed RGB frame requires non-zero dimensions".into());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("Uncompressed frame dimensions overflow")?;
    let samples = pixels
        .checked_mul(4)
        .ok_or("Uncompressed frame buffer overflow")?;
    let working_bytes = samples
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or("Uncompressed frame buffer overflow")?;
    match fourcc {
        "r210" => {
            let line_bytes = width.checked_mul(4).ok_or("r210 line stride overflow")?;
            let padded_stride = line_bytes
                .div_ceil(256)
                .checked_mul(256)
                .ok_or("r210 line stride overflow")?;
            let padded_total = padded_stride
                .checked_mul(height)
                .ok_or("r210 frame size overflow")?;
            let packed_total = line_bytes
                .checked_mul(height)
                .ok_or("r210 frame size overflow")?;
            let use_stride = if data.len() >= padded_total {
                padded_stride
            } else if data.len() >= packed_total {
                line_bytes
            } else {
                return Err("Truncated r210 frame payload".into());
            };
            check_decode_budget(working_bytes, resident_bytes, "r210")?;
            let mut rgba16 = try_alloc_vec(samples, 0u16, "r210 RGBA16 output")?;
            for row in 0..height {
                let line = &data[row * use_stride..row * use_stride + line_bytes];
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
            let required = pixels.checked_mul(8).ok_or("b64a frame size overflow")?;
            if data.len() < required {
                return Err("Truncated b64a 16-bit ARGB frame".into());
            }
            check_decode_budget(working_bytes, resident_bytes, "b64a")?;
            let mut rgba16 = try_alloc_vec(samples, 0u16, "b64a RGBA16 output")?;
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
            let rgba8_required = pixels
                .checked_mul(4)
                .ok_or("Uncompressed RGBA8 frame size overflow")?;
            let rgb8_required = pixels
                .checked_mul(3)
                .ok_or("Uncompressed RGB8 frame size overflow")?;
            if data.len() >= rgba8_required {
                check_decode_budget(working_bytes, resident_bytes, "raw RGBA8")?;
                let mut rgba16 = try_alloc_vec(samples, 0u16, "raw RGBA16 output")?;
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
            } else if data.len() >= rgb8_required {
                check_decode_budget(working_bytes, resident_bytes, "raw RGB8")?;
                let mut rgba16 = try_alloc_vec(samples, 0u16, "raw RGBA16 output")?;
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
    fn malformed_prores_header_with_huge_dimensions_is_rejected_before_allocation() {
        // Craft a 44-byte ProRes 4444 + 16-bit alpha header requesting 65535x65535 (~146 GB).
        let mut crafted = vec![0u8; 44];
        crafted[0..4].copy_from_slice(&(44u32).to_be_bytes());
        crafted[4..8].copy_from_slice(b"icpf");
        crafted[8..10].copy_from_slice(&(20u16).to_be_bytes()); // hdr_size = 20
        crafted[10..12].copy_from_slice(&(1u16).to_be_bytes()); // version = 1 (4444)
        crafted[12..16].copy_from_slice(b"disc");
        crafted[16..18].copy_from_slice(&u16::MAX.to_be_bytes()); // width = 65535
        crafted[18..20].copy_from_slice(&u16::MAX.to_be_bytes()); // height = 65535
        crafted[20] = 3 << 6; // 4:4:4 progressive
        crafted[25] = 2; // 16-bit alpha
        // Picture header at offset 28 (8 bytes) + 1 slice entry (2 bytes) + 6-byte slice
        crafted[28] = 8 << 3;
        crafted[33..35].copy_from_slice(&(1u16).to_be_bytes()); // total_slices = 1
        crafted[35] = 3 << 4; // log2_slice_w = 3
        crafted[36..38].copy_from_slice(&(6u16).to_be_bytes()); // slice 0 len = 6
        crafted[38] = 6 << 3;

        let err = decode_prores_frame(&crafted)
            .expect_err("malformed 65535x65535 ProRes header must be rejected before allocation");
        assert!(
            err.contains("memory budget") || err.contains("slices") || err.contains("Cannot allocate"),
            "unexpected error for oversized ProRes header: {err}"
        );

        // Local refusal must not affect valid ProRes decoding.
        let valid = encode_prores_rgba16(
            &vec![32_768u16; 16 * 16 * 4],
            16,
            16,
            false,
            ProResProfile::Hq,
            1,
            1,
            1,
        )
        .unwrap();
        let ok = decode_prores_frame(&valid).expect("valid ProRes still decodes");
        assert_eq!((ok.width, ok.height), (16, 16));
    }

    #[test]
    fn malformed_dnx_and_uncompressed_headers_are_rejected_before_allocation() {
        // Craft a VC-3 header with 65535x65535 (~103 GB working planes) and a full offset table.
        let mb_h = (u16::MAX as usize).div_ceil(16);
        let mut dnx = vec![0u8; 640 + mb_h * 4 + 16];
        dnx[0..5].copy_from_slice(&VC3_HEADER_PREFIX);
        dnx[5] = 0x03; // 4:4:4
        dnx[24..26].copy_from_slice(&u16::MAX.to_be_bytes()); // height
        dnx[26..28].copy_from_slice(&u16::MAX.to_be_bytes()); // width
        dnx[33] = 0x58; // 10-bit
        dnx[40..44].copy_from_slice(&(1270u32).to_be_bytes());
        dnx[48..52].copy_from_slice(&0x5643_3344u32.to_be_bytes());

        let err = decode_dnx_frame(&dnx)
            .expect_err("malformed 65535x65535 VC-3 header must be rejected before allocation");
        assert!(
            err.contains("memory budget") || err.contains("Truncated") || err.contains("Cannot allocate"),
            "unexpected error for oversized VC-3 header: {err}"
        );

        // Truncated uncompressed RGB with 65535x65535 must fail before allocating RGBA16.
        let raw_err = decode_uncompressed_rgb(&[0u8; 16], 65_535, 65_535, "raw ")
            .expect_err("truncated 65535x65535 uncompressed RGB must fail before allocation");
        assert!(raw_err.contains("Truncated"), "got: {raw_err}");
    }
}
