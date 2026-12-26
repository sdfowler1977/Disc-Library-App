//! Owned pure-Rust edit-ready intraframe mezzanine codecs:
//!
//! - **ProRes 422** (SMPTE RDD 36 10-bit YCbCr 4:2:2 intraframe DCT codec:
//!   Proxy `apco`, LT `apcs`, Standard `apcn`, HQ `apch`) with full native
//!   10-bit encoder and decoder round-trip verification.
//! - **FFV1** (IETF RFC 9043 Version 3 lossless intraframe Range-Coded codec,
//!   Matroska `V_FFV1` + `ConfigurationRecord` / ISO BMFF `glbl`, IEEE CRC-32
//!   fixity per Configuration Record and per Slice, parallel multi-slice coding,
//!   8/10/12/16-bit YCbCr 4:2:0 / 4:2:2 / 4:4:4) with bit-exact lossless round-trip.
//! - **v210** (SMPTE/QuickTime uncompressed 10-bit 4:2:2 packed mezzanine,
//!   FourCC `v210`, 128-byte aligned scanlines) with bit-exact 10-bit round-trip.
//!
//! Zero external executables, zero dynamic libraries, zero unsafe code.

use std::f64::consts::PI;

type R<T> = Result<T, String>;

/// Edit-ready ProRes 422 mezzanine profile (SMPTE RDD 36).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProResProfile {
    /// ProRes 422 Proxy (`apco`) — lightweight offline editorial proxy.
    Proxy,
    /// ProRes 422 LT (`apcs`) — compact broadcast/editorial mezzanine.
    Lt,
    /// ProRes 422 (`apcn`) — standard 10-bit 4:2:2 editorial mezzanine.
    Standard,
    /// ProRes 422 HQ (`apch`) — mastering-grade 10-bit 4:2:2 mezzanine.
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

    pub const fn key(self) -> &'static str {
        match self {
            Self::Proxy => "prores_proxy",
            Self::Lt => "prores_lt",
            Self::Standard => "prores",
            Self::Hq => "prores_hq",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Proxy => "ProRes 422 Proxy",
            Self::Lt => "ProRes 422 LT",
            Self::Standard => "ProRes 422",
            Self::Hq => "ProRes 422 HQ",
        }
    }

    /// Default quantization scale index (1..=224) matching each profile's quality tier.
    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::Proxy => 12,
            Self::Lt => 7,
            Self::Standard => 4,
            Self::Hq => 2,
        }
    }

    /// Standard SMPTE RDD 36 8x8 quantization matrix for this profile.
    pub const fn quant_matrix(self) -> [u8; 64] {
        match self {
            Self::Hq => [4; 64],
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
            Self::Standard | Self::Proxy => [
                4, 7, 9, 11, 13, 14, 15, 63,
                7, 7, 11, 12, 14, 15, 63, 63,
                9, 11, 13, 14, 15, 63, 63, 63,
                11, 11, 13, 15, 63, 63, 63, 63,
                11, 13, 15, 63, 63, 63, 63, 63,
                13, 15, 63, 63, 63, 63, 63, 63,
                13, 63, 63, 63, 63, 63, 63, 63,
                15, 63, 63, 63, 63, 63, 63, 63,
            ],
        }
    }
}

/// SMPTE RDD 36 progressive 8x8 scan order.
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

/// SMPTE RDD 36 first-DC codebook (`rice=5, exp=6, switch=0`).
const PRORES_FIRST_DC_CB: u8 = 0xB8;
/// SMPTE RDD 36 differential DC codebooks indexed by `min(|prev_diff|, 6)`.
const PRORES_DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
/// SMPTE RDD 36 AC run codebooks indexed by `min(prev_run, 15)`.
const PRORES_RUN_TO_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29,
    0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
/// SMPTE RDD 36 AC level codebooks indexed by `min(prev_level, 9)`.
const PRORES_LEV_TO_CB: [u8; 10] = [
    0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C,
];

/// Map SMPTE RDD 36 `qscale_code` (`1..=224`) to effective quantizer multiplier.
#[inline]
fn prores_qscale_from_code(code: u8) -> i32 {
    let c = code.clamp(1, 224) as i32;
    if c <= 128 {
        c
    } else {
        128 + (c - 128) * 4
    }
}

/// Bitstream writer (MSB-first) used by ProRes and FFV1.
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: u32) {
        for shift in (0..count).rev() {
            self.write_bit(((val >> shift) & 1) != 0);
        }
    }

    #[inline]
    fn write_zeros(&mut self, count: u32) {
        for _ in 0..count {
            self.write_bit(false);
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

/// Bitstream reader (MSB-first) used by ProRes and FFV1 decoders.
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    fn bits_remaining(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bit(&mut self) -> Option<bool> {
        if self.bit_pos >= self.data.len() * 8 {
            return None;
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Some(((byte >> shift) & 1) != 0)
    }

    #[inline]
    fn read_bits(&mut self, count: u32) -> Option<u32> {
        if self.bits_remaining() < count as usize {
            return None;
        }
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | u32::from(self.read_bit()?);
        }
        Some(out)
    }
}

#[inline]
fn prores_encode_codeword(bw: &mut BitWriter, val: u32, codebook: u8) {
    let rice_order = u32::from(codebook >> 5);
    let exp_order = u32::from((codebook >> 2) & 7);
    let switch_bits = u32::from(codebook & 3);
    let threshold = (switch_bits + 1) << rice_order;
    if val < threshold {
        let q = val >> rice_order;
        bw.write_zeros(q);
        bw.write_bit(true);
        if rice_order > 0 {
            bw.write_bits(val & ((1u32 << rice_order) - 1), rice_order);
        }
    } else {
        let rem = val - threshold + (1u32 << exp_order);
        let bit_len = 32 - rem.leading_zeros();
        let zeros = switch_bits + 1 + bit_len.saturating_sub(exp_order + 1);
        bw.write_zeros(zeros);
        bw.write_bits(rem, bit_len);
    }
}

#[inline]
fn prores_decode_codeword(br: &mut BitReader<'_>, codebook: u8) -> Option<u32> {
    let rice_order = u32::from(codebook >> 5);
    let exp_order = u32::from((codebook >> 2) & 7);
    let switch_bits = u32::from(codebook & 3);
    let mut zeros = 0u32;
    while !br.read_bit()? {
        zeros += 1;
        if zeros > 30 {
            return None;
        }
    }
    if zeros <= switch_bits {
        let rem = if rice_order > 0 {
            br.read_bits(rice_order)?
        } else {
            0
        };
        Some((zeros << rice_order) | rem)
    } else {
        let extra = zeros - switch_bits - 1 + exp_order;
        if extra > 30 {
            return None;
        }
        let tail = if extra > 0 { br.read_bits(extra)? } else { 0 };
        let rem = (1u32 << extra) | tail;
        let threshold = (switch_bits + 1) << rice_order;
        rem.checked_sub(1u32 << exp_order)
            .and_then(|d| d.checked_add(threshold))
    }
}

#[inline]
fn signed_to_unsigned(v: i32) -> u32 {
    if v >= 0 {
        (v as u32) << 1
    } else {
        ((-v) as u32) * 2 - 1
    }
}

#[inline]
fn unsigned_to_signed(u: u32) -> i32 {
    if (u & 1) == 0 {
        (u >> 1) as i32
    } else {
        -(((u + 1) >> 1) as i32)
    }
}

/// Precomputed 8x8 Type-II orthonormal DCT basis matrix `basis[u][x]`.
struct DctBasis8 {
    cos: [[f64; 8]; 8],
}

impl DctBasis8 {
    fn new() -> Self {
        let mut cos = [[0.0f64; 8]; 8];
        for u in 0..8 {
            let alpha = if u == 0 {
                (1.0 / 8.0_f64).sqrt()
            } else {
                (2.0 / 8.0_f64).sqrt()
            };
            for x in 0..8 {
                cos[u][x] = alpha * ((2 * x + 1) as f64 * u as f64 * PI / 16.0).cos();
            }
        }
        Self { cos }
    }

    /// Forward 2D 8x8 orthonormal DCT (`in_block` centered around 0).
    fn forward(&self, input: &[f64; 64]) -> [f64; 64] {
        let mut tmp = [0.0f64; 64];
        for y in 0..8 {
            for u in 0..8 {
                let mut sum = 0.0;
                for x in 0..8 {
                    sum += input[y * 8 + x] * self.cos[u][x];
                }
                tmp[y * 8 + u] = sum;
            }
        }
        let mut out = [0.0f64; 64];
        for v in 0..8 {
            for u in 0..8 {
                let mut sum = 0.0;
                for y in 0..8 {
                    sum += tmp[y * 8 + u] * self.cos[v][y];
                }
                out[v * 8 + u] = sum;
            }
        }
        out
    }

    /// Inverse 2D 8x8 orthonormal DCT.
    fn inverse(&self, coeffs: &[f64; 64]) -> [f64; 64] {
        let mut tmp = [0.0f64; 64];
        for v in 0..8 {
            for x in 0..8 {
                let mut sum = 0.0;
                for u in 0..8 {
                    sum += coeffs[v * 8 + u] * self.cos[u][x];
                }
                tmp[v * 8 + x] = sum;
            }
        }
        let mut out = [0.0f64; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut sum = 0.0;
                for v in 0..8 {
                    sum += tmp[v * 8 + x] * self.cos[v][y];
                }
                out[y * 8 + x] = sum;
            }
        }
        out
    }
}

/// Promote 8-bit YUV420p (`[0..255]`) to 10-bit YUV422p (`[0..1023]`) using
/// exact 2-bit shift and vertical linear interpolation on chroma planes.
pub fn yuv420p8_to_yuv422p10(
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("YUV420p to YUV422p10 requires positive even dimensions".into());
    }
    let cw = width / 2;
    let ch = height / 2;
    if y.len() < width * height || u.len() < cw * ch || v.len() < cw * ch {
        return Err("YUV420p input planes are shorter than dimensions require".into());
    }
    let y10: Vec<u16> = y[..width * height]
        .iter()
        .map(|&s| u16::from(s) << 2)
        .collect();
    let mut u10 = vec![512u16; cw * height];
    let mut v10 = vec![512u16; cw * height];
    for row in 0..height {
        let r0 = (row / 2).min(ch - 1);
        let r1 = if row % 2 == 0 {
            r0.saturating_sub(1)
        } else {
            (r0 + 1).min(ch - 1)
        };
        for col in 0..cw {
            let u_interp = (3 * u32::from(u[r0 * cw + col]) + u32::from(u[r1 * cw + col]) + 2) >> 2;
            let v_interp = (3 * u32::from(v[r0 * cw + col]) + u32::from(v[r1 * cw + col]) + 2) >> 2;
            u10[row * cw + col] = (u_interp as u16) << 2;
            v10[row * cw + col] = (v_interp as u16) << 2;
        }
    }
    Ok((y10, u10, v10))
}

/// Convert native 10-bit YUV420p (`[0..1023]`) to 10-bit YUV422p (`[0..1023]`)
/// with vertical linear chroma interpolation, preserving full 10-bit precision
/// with zero 8-bit quantization.
pub fn yuv420p10_to_yuv422p10(
    y10: &[u16],
    u10: &[u16],
    v10: &[u16],
    width: usize,
    height: usize,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("YUV420p10 to YUV422p10 requires positive even dimensions".into());
    }
    let cw = width / 2;
    let ch = height / 2;
    if y10.len() < width * height || u10.len() < cw * ch || v10.len() < cw * ch {
        return Err("YUV420p10 input planes are shorter than dimensions require".into());
    }
    let y_out: Vec<u16> = y10[..width * height].iter().map(|&s| s.min(1023)).collect();
    let mut u_out = vec![512u16; cw * height];
    let mut v_out = vec![512u16; cw * height];
    for row in 0..height {
        let r0 = (row / 2).min(ch - 1);
        let r1 = if row % 2 == 0 {
            r0.saturating_sub(1)
        } else {
            (r0 + 1).min(ch - 1)
        };
        for col in 0..cw {
            let u_interp = (3 * u32::from(u10[r0 * cw + col].min(1023))
                + u32::from(u10[r1 * cw + col].min(1023))
                + 2)
                >> 2;
            let v_interp = (3 * u32::from(v10[r0 * cw + col].min(1023))
                + u32::from(v10[r1 * cw + col].min(1023))
                + 2)
                >> 2;
            u_out[row * cw + col] = u_interp.min(1023) as u16;
            v_out[row * cw + col] = v_interp.min(1023) as u16;
        }
    }
    Ok((y_out, u_out, v_out))
}

/// Convert 10-bit YUV422p back to 8-bit YUV420p for verification or downstream pipelines.
pub fn yuv422p10_to_yuv420p8(
    y10: &[u16],
    u10: &[u16],
    v10: &[u16],
    width: usize,
    height: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let cw = width / 2;
    let ch = height / 2;
    let y: Vec<u8> = y10[..width * height]
        .iter()
        .map(|&s| ((s.min(1023) + 2) >> 2).min(255) as u8)
        .collect();
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];
    for r in 0..ch {
        let r0 = r * 2;
        let r1 = (r * 2 + 1).min(height - 1);
        for c in 0..cw {
            let ua = (u32::from(u10[r0 * cw + c].min(1023))
                + u32::from(u10[r1 * cw + c].min(1023))
                + 4)
                >> 3;
            let va = (u32::from(v10[r0 * cw + c].min(1023))
                + u32::from(v10[r1 * cw + c].min(1023))
                + 4)
                >> 3;
            u[r * cw + c] = ua.min(255) as u8;
            v[r * cw + c] = va.min(255) as u8;
        }
    }
    (y, u, v)
}

/// Decoded 10-bit YUV422p frame returned by mezzanine decoders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedYuv422p10 {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
}

/// Owned pure-Rust SMPTE RDD 36 ProRes 422 encoder.
pub struct ProResEncoder {
    width: usize,
    height: usize,
    profile: ProResProfile,
    qscale_code: u8,
    color_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    dct: DctBasis8,
    last_frame: Option<Vec<u8>>,
}

impl ProResEncoder {
    pub fn new(
        width: usize,
        height: usize,
        profile: ProResProfile,
        color_primaries: u8,
        transfer_characteristics: u8,
        matrix_coefficients: u8,
    ) -> R<Self> {
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 || width > 8192 || height > 4320 {
            return Err("ProRes 422 requires even dimensions between 16x16 and 8192x4320".into());
        }
        Ok(Self {
            width,
            height,
            profile,
            qscale_code: profile.default_qscale(),
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            dct: DctBasis8::new(),
            last_frame: None,
        })
    }

    pub fn profile(&self) -> ProResProfile {
        self.profile
    }

    pub fn fourcc(&self) -> [u8; 4] {
        self.profile.fourcc()
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one 8-bit YUV420p frame by promoting to 10-bit YUV422p and writing
    /// a complete SMPTE RDD 36 `icpf` intraframe picture.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let (y10, u10, v10) = yuv420p8_to_yuv422p10(y, u, v, self.width, self.height)?;
        self.encode_yuv422_10bit(&y10, &u10, &v10)
    }

    /// Encode one 10-bit YUV422p frame (`y: w*h`, `u: (w/2)*h`, `v: (w/2)*h`)
    /// into a complete SMPTE RDD 36 `icpf` intraframe bitstream.
    pub fn encode_yuv422_10bit(&mut self, y10: &[u16], u10: &[u16], v10: &[u16]) -> R<Vec<u8>> {
        let cw = self.width / 2;
        if y10.len() < self.width * self.height
            || u10.len() < cw * self.height
            || v10.len() < cw * self.height
        {
            return Err("YUV422p10 planes are shorter than encoder dimensions".into());
        }
        let qmat = self.profile.quant_matrix();
        let qscale = prores_qscale_from_code(self.qscale_code);
        let mb_w = self.width.div_ceil(16);
        let mb_h = self.height.div_ceil(16);
        let log2_slice_mb_w: u8 = 3; // 8 MBs per standard slice
        let max_slice_mbs = 1usize << log2_slice_mb_w;

        let mut slice_widths = Vec::new();
        let mut rem_mbs = mb_w;
        let mut step = max_slice_mbs;
        while rem_mbs > 0 {
            while step > rem_mbs && step > 1 {
                step >>= 1;
            }
            slice_widths.push(step);
            rem_mbs -= step;
        }
        let slices_per_row = slice_widths.len();
        let total_slices = slices_per_row * mb_h;
        let mut slice_blobs: Vec<Vec<u8>> = Vec::with_capacity(total_slices);

        for mb_y in 0..mb_h {
            let mut mb_x = 0usize;
            for &s_mbs in &slice_widths {
                let y_blocks = self.extract_luma_slice_blocks(y10, mb_x, mb_y, s_mbs);
                let u_blocks = self.extract_chroma_slice_blocks(u10, mb_x, mb_y, s_mbs);
                let v_blocks = self.extract_chroma_slice_blocks(v10, mb_x, mb_y, s_mbs);

                let y_bytes = self.encode_plane_blocks(&y_blocks, &qmat, qscale);
                let u_bytes = self.encode_plane_blocks(&u_blocks, &qmat, qscale);
                let v_bytes = self.encode_plane_blocks(&v_blocks, &qmat, qscale);

                let mut slice = Vec::with_capacity(6 + y_bytes.len() + u_bytes.len() + v_bytes.len());
                slice.push(6u8 << 3); // slice header size = 6 bytes
                slice.push(self.qscale_code);
                slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&(u_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&y_bytes);
                slice.extend_from_slice(&u_bytes);
                slice.extend_from_slice(&v_bytes);
                if slice.len() > usize::from(u16::MAX) {
                    return Err("ProRes slice exceeds 64 KiB SMPTE RDD 36 limit".into());
                }
                slice_blobs.push(slice);
                mb_x += s_mbs;
            }
        }

        // Frame header (148 bytes per SMPTE RDD 36)
        let mut frame_hdr = Vec::with_capacity(148);
        frame_hdr.extend_from_slice(&148u16.to_be_bytes()); // frame header size
        frame_hdr.extend_from_slice(&0u16.to_be_bytes()); // bitstream version 0 (4:2:2)
        frame_hdr.extend_from_slice(b"dlme"); // neutral creator tag
        frame_hdr.extend_from_slice(&(self.width as u16).to_be_bytes());
        frame_hdr.extend_from_slice(&(self.height as u16).to_be_bytes());
        frame_hdr.push(0x80); // chroma_format=2 (4:2:2), interlace_mode=0 (progressive)
        frame_hdr.push(0); // reserved
        frame_hdr.push(self.color_primaries);
        frame_hdr.push(self.transfer_characteristics);
        frame_hdr.push(self.matrix_coefficients);
        frame_hdr.push(0x40); // source_format=4:2:2, alpha_channel_type=0
        frame_hdr.push(0); // reserved
        frame_hdr.push(0x03); // load_luma_quant_matrix | load_chroma_quant_matrix
        frame_hdr.extend_from_slice(&qmat);
        frame_hdr.extend_from_slice(&qmat);
        debug_assert_eq!(frame_hdr.len(), 148);

        let slices_payload_bytes: usize = slice_blobs.iter().map(Vec::len).sum();
        let picture_size = 8 + total_slices * 2 + slices_payload_bytes;
        let frame_size = 8 + frame_hdr.len() + picture_size;

        let mut frame = Vec::with_capacity(frame_size);
        frame.extend_from_slice(&(frame_size as u32).to_be_bytes());
        frame.extend_from_slice(b"icpf");
        frame.extend_from_slice(&frame_hdr);
        // Picture header (8 bytes)
        frame.push(8u8 << 3);
        frame.extend_from_slice(&(picture_size as u32).to_be_bytes());
        frame.extend_from_slice(&(total_slices as u16).to_be_bytes());
        frame.push((log2_slice_mb_w << 4) | 0); // slice_mb_height = 1 (log2 = 0)
        // Slice size table (u16 BE per slice)
        for s in &slice_blobs {
            frame.extend_from_slice(&(s.len() as u16).to_be_bytes());
        }
        // Slice payloads
        for s in &slice_blobs {
            frame.extend_from_slice(s);
        }
        debug_assert_eq!(frame.len(), frame_size);
        self.last_frame = Some(frame.clone());
        Ok(frame)
    }

    fn extract_luma_slice_blocks(
        &self,
        plane: &[u16],
        mb_x: usize,
        mb_y: usize,
        mb_count: usize,
    ) -> Vec<[f64; 64]> {
        let mut blocks = Vec::with_capacity(mb_count * 4);
        for m in 0..mb_count {
            let bx = (mb_x + m) * 16;
            let by = mb_y * 16;
            for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let mut blk = [0.0f64; 64];
                for r in 0..8 {
                    let sy = (by + oy + r).min(self.height - 1);
                    for c in 0..8 {
                        let sx = (bx + ox + c).min(self.width - 1);
                        blk[r * 8 + c] = f64::from(plane[sy * self.width + sx].min(1023)) - 512.0;
                    }
                }
                blocks.push(blk);
            }
        }
        blocks
    }

    fn extract_chroma_slice_blocks(
        &self,
        plane: &[u16],
        mb_x: usize,
        mb_y: usize,
        mb_count: usize,
    ) -> Vec<[f64; 64]> {
        let cw = self.width / 2;
        let mut blocks = Vec::with_capacity(mb_count * 2);
        for m in 0..mb_count {
            let bx = (mb_x + m) * 8;
            let by = mb_y * 16;
            for oy in [0usize, 8usize] {
                let mut blk = [0.0f64; 64];
                for r in 0..8 {
                    let sy = (by + oy + r).min(self.height - 1);
                    for c in 0..8 {
                        let sx = (bx + c).min(cw - 1);
                        blk[r * 8 + c] = f64::from(plane[sy * cw + sx].min(1023)) - 512.0;
                    }
                }
                blocks.push(blk);
            }
        }
        blocks
    }

    fn encode_plane_blocks(&self, blocks: &[[f64; 64]], qmat: &[u8; 64], qscale: i32) -> Vec<u8> {
        let mut qblocks: Vec<[i32; 64]> = Vec::with_capacity(blocks.len());
        for blk in blocks {
            let dct = self.dct.forward(blk);
            let mut qb = [0i32; 64];
            for i in 0..64 {
                let step = f64::from(i32::from(qmat[i]) * qscale).max(1.0);
                qb[i] = (dct[i] / step).round() as i32;
            }
            qblocks.push(qb);
        }

        let mut bw = BitWriter::new();
        // 1. Differential DC coefficients across blocks in slice
        let first_dc = qblocks[0][0];
        prores_encode_codeword(&mut bw, signed_to_unsigned(first_dc), PRORES_FIRST_DC_CB);
        let mut prev_dc = first_dc;
        let mut prev_diff_mag = 5usize;
        let mut prev_sign = 1i32;
        for qb in qblocks.iter().skip(1) {
            let diff = qb[0] - prev_dc;
            let adjusted = diff * prev_sign;
            let code = signed_to_unsigned(adjusted);
            prores_encode_codeword(&mut bw, code, PRORES_DC_CODEBOOK[prev_diff_mag.min(6)]);
            if diff != 0 {
                prev_sign = if diff < 0 { -1 } else { 1 };
            }
            prev_diff_mag = diff.unsigned_abs() as usize;
            prev_dc = qb[0];
        }

        // 2. Interleaved AC coefficients across all blocks at each zigzag position 1..64
        let mut prev_run = 4usize;
        let mut prev_level = 2usize;
        let mut run = 0u32;
        for scan_idx in 1..64 {
            let pos = PRORES_PROGRESSIVE_SCAN[scan_idx];
            for qb in &qblocks {
                let coeff = qb[pos];
                if coeff == 0 {
                    run += 1;
                } else {
                    prores_encode_codeword(&mut bw, run, PRORES_RUN_TO_CB[prev_run.min(15)]);
                    prev_run = run as usize;
                    run = 0;
                    let abs_level = coeff.unsigned_abs();
                    let level_code = abs_level - 1;
                    prores_encode_codeword(&mut bw, level_code, PRORES_LEV_TO_CB[prev_level.min(9)]);
                    bw.write_bit(coeff < 0);
                    prev_level = level_code as usize;
                }
            }
        }
        bw.finish()
    }
}

/// Decode one SMPTE RDD 36 ProRes 422 `icpf` intraframe bitstream back to 10-bit YUV422p.
pub fn decode_prores_frame(frame: &[u8]) -> R<DecodedYuv422p10> {
    if frame.len() < 164 || &frame[4..8] != b"icpf" {
        return Err("Invalid ProRes frame container: missing icpf magic".into());
    }
    let declared_size = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if declared_size != frame.len() {
        return Err(format!(
            "ProRes frame size mismatch: header={declared_size}, actual={}",
            frame.len()
        ));
    }
    let hdr_size = u16::from_be_bytes([frame[8], frame[9]]) as usize;
    if hdr_size < 20 || 8 + hdr_size + 8 > frame.len() {
        return Err("Truncated ProRes frame header".into());
    }
    let width = usize::from(u16::from_be_bytes([frame[16], frame[17]]));
    let height = usize::from(u16::from_be_bytes([frame[18], frame[19]]));
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Invalid ProRes frame dimensions".into());
    }
    let qflags = frame[27];
    let mut q_off = 28usize;
    let mut luma_qmat = [4u8; 64];
    let mut chroma_qmat = [4u8; 64];
    if (qflags & 1) != 0 {
        if q_off + 64 > 8 + hdr_size {
            return Err("Truncated ProRes luma quant matrix".into());
        }
        luma_qmat.copy_from_slice(&frame[q_off..q_off + 64]);
        q_off += 64;
    }
    if (qflags & 2) != 0 {
        if q_off + 64 > 8 + hdr_size {
            return Err("Truncated ProRes chroma quant matrix".into());
        }
        chroma_qmat.copy_from_slice(&frame[q_off..q_off + 64]);
    } else {
        chroma_qmat = luma_qmat;
    }

    let pic_off = 8 + hdr_size;
    let pic_hdr_size = usize::from(frame[pic_off] >> 3);
    if pic_hdr_size < 8 || pic_off + pic_hdr_size > frame.len() {
        return Err("Truncated ProRes picture header".into());
    }
    let slice_count = usize::from(u16::from_be_bytes([frame[pic_off + 5], frame[pic_off + 6]]));
    let log2_slice_mb_w = frame[pic_off + 7] >> 4;
    let max_slice_mbs = 1usize << log2_slice_mb_w;

    let tbl_off = pic_off + pic_hdr_size;
    let mut slice_data_off = tbl_off + slice_count * 2;
    if slice_data_off > frame.len() {
        return Err("Truncated ProRes slice size table".into());
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let mut slice_widths = Vec::new();
    let mut rem_mbs = mb_w;
    let mut step = max_slice_mbs.max(1);
    while rem_mbs > 0 {
        while step > rem_mbs && step > 1 {
            step >>= 1;
        }
        slice_widths.push(step);
        rem_mbs -= step;
    }
    if slice_widths.len() * mb_h != slice_count {
        return Err("ProRes slice count does not match frame macroblock geometry".into());
    }

    let cw = width / 2;
    let mut y10 = vec![512u16; width * height];
    let mut u10 = vec![512u16; cw * height];
    let mut v10 = vec![512u16; cw * height];
    let dct = DctBasis8::new();

    let mut slice_idx = 0usize;
    for mb_y in 0..mb_h {
        let mut mb_x = 0usize;
        for &s_mbs in &slice_widths {
            let s_len = usize::from(u16::from_be_bytes([
                frame[tbl_off + slice_idx * 2],
                frame[tbl_off + slice_idx * 2 + 1],
            ]));
            slice_idx += 1;
            if slice_data_off + s_len > frame.len() || s_len < 6 {
                return Err("Truncated ProRes slice payload".into());
            }
            let slice = &frame[slice_data_off..slice_data_off + s_len];
            slice_data_off += s_len;

            let s_hdr_len = usize::from(slice[0] >> 3);
            if s_hdr_len < 6 || s_hdr_len > slice.len() {
                return Err("Invalid ProRes slice header size".into());
            }
            let qscale = prores_qscale_from_code(slice[1]);
            let y_len = usize::from(u16::from_be_bytes([slice[2], slice[3]]));
            let u_len = usize::from(u16::from_be_bytes([slice[4], slice[5]]));
            if s_hdr_len + y_len + u_len > slice.len() {
                return Err("ProRes slice plane lengths exceed slice size".into());
            }
            let y_slice = &slice[s_hdr_len..s_hdr_len + y_len];
            let u_slice = &slice[s_hdr_len + y_len..s_hdr_len + y_len + u_len];
            let v_slice = &slice[s_hdr_len + y_len + u_len..];

            let y_blocks = decode_prores_plane(y_slice, s_mbs * 4, &luma_qmat, qscale, &dct)?;
            let u_blocks = decode_prores_plane(u_slice, s_mbs * 2, &chroma_qmat, qscale, &dct)?;
            let v_blocks = decode_prores_plane(v_slice, s_mbs * 2, &chroma_qmat, qscale, &dct)?;

            for m in 0..s_mbs {
                let bx = (mb_x + m) * 16;
                let by = mb_y * 16;
                for (bi, &(ox, oy)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)].iter().enumerate() {
                    let blk = &y_blocks[m * 4 + bi];
                    for r in 0..8 {
                        let py = by + oy + r;
                        if py >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let px = bx + ox + c;
                            if px < width {
                                y10[py * width + px] = blk[r * 8 + c];
                            }
                        }
                    }
                }
                let cbx = (mb_x + m) * 8;
                for (bi, oy) in [0usize, 8usize].iter().enumerate() {
                    let ub = &u_blocks[m * 2 + bi];
                    let vb = &v_blocks[m * 2 + bi];
                    for r in 0..8 {
                        let py = by + oy + r;
                        if py >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let px = cbx + c;
                            if px < cw {
                                u10[py * cw + px] = ub[r * 8 + c];
                                v10[py * cw + px] = vb[r * 8 + c];
                            }
                        }
                    }
                }
            }
            mb_x += s_mbs;
        }
    }

    Ok(DecodedYuv422p10 {
        width,
        height,
        y: y10,
        u: u10,
        v: v10,
    })
}

fn decode_prores_plane(
    data: &[u8],
    num_blocks: usize,
    qmat: &[u8; 64],
    qscale: i32,
    dct: &DctBasis8,
) -> R<Vec<[u16; 64]>> {
    let mut br = BitReader::new(data);
    let mut qblocks = vec![[0i32; 64]; num_blocks];

    let first_code = prores_decode_codeword(&mut br, PRORES_FIRST_DC_CB)
        .ok_or("Truncated ProRes first DC codeword")?;
    let mut prev_dc = unsigned_to_signed(first_code);
    qblocks[0][0] = prev_dc;
    let mut prev_diff_mag = 5usize;
    let mut prev_sign = 1i32;
    for qb in qblocks.iter_mut().skip(1) {
        let code = prores_decode_codeword(&mut br, PRORES_DC_CODEBOOK[prev_diff_mag.min(6)])
            .ok_or("Truncated ProRes differential DC codeword")?;
        let adjusted = unsigned_to_signed(code);
        let diff = adjusted * prev_sign;
        if diff != 0 {
            prev_sign = if diff < 0 { -1 } else { 1 };
        }
        prev_diff_mag = diff.unsigned_abs() as usize;
        prev_dc += diff;
        qb[0] = prev_dc;
    }

    let total_ac = num_blocks * 63;
    let mut ac_idx = 0usize;
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    while ac_idx < total_ac && br.bits_remaining() > 0 {
        let Some(run) = prores_decode_codeword(&mut br, PRORES_RUN_TO_CB[prev_run.min(15)]) else {
            break;
        };
        prev_run = run as usize;
        ac_idx += run as usize;
        if ac_idx >= total_ac {
            break;
        }
        let Some(level_code) = prores_decode_codeword(&mut br, PRORES_LEV_TO_CB[prev_level.min(9)]) else {
            break;
        };
        let Some(neg) = br.read_bit() else {
            break;
        };
        prev_level = level_code as usize;
        let mag = (level_code + 1) as i32;
        let coeff = if neg { -mag } else { mag };
        let scan_idx = 1 + (ac_idx / num_blocks);
        let blk_idx = ac_idx % num_blocks;
        qblocks[blk_idx][PRORES_PROGRESSIVE_SCAN[scan_idx]] = coeff;
        ac_idx += 1;
    }

    let mut out = Vec::with_capacity(num_blocks);
    for qb in &qblocks {
        let mut fcoeffs = [0.0f64; 64];
        for i in 0..64 {
            fcoeffs[i] = f64::from(qb[i]) * f64::from(i32::from(qmat[i]) * qscale);
        }
        let spatial = dct.inverse(&fcoeffs);
        let mut pixels = [0u16; 64];
        for i in 0..64 {
            pixels[i] = (spatial[i] + 512.0).round().clamp(0.0, 1023.0) as u16;
        }
        out.push(pixels);
    }
    Ok(out)
}

// ============================================================================
// Uncompressed 10-bit 4:2:2 QuickTime Mezzanine (`v210`)
// ============================================================================

/// Compute the 128-byte aligned scanline stride in bytes for QuickTime `v210`.
pub const fn v210_stride_bytes(width: usize) -> usize {
    let groups = width.div_ceil(6);
    let raw = groups * 16;
    raw.div_ceil(128) * 128
}

/// Owned pure-Rust QuickTime `v210` 10-bit 4:2:2 uncompressed mezzanine encoder.
pub struct V210Encoder {
    width: usize,
    height: usize,
    last_frame: Option<Vec<u8>>,
}

impl V210Encoder {
    pub fn new(width: usize, height: usize) -> R<Self> {
        if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
            return Err("v210 requires positive even dimensions".into());
        }
        Ok(Self {
            width,
            height,
            last_frame: None,
        })
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let (y10, u10, v10) = yuv420p8_to_yuv422p10(y, u, v, self.width, self.height)?;
        self.encode_yuv422_10bit(&y10, &u10, &v10)
    }

    /// Pack 10-bit YUV422p into exact QuickTime `v210` 128-byte-aligned rows.
    pub fn encode_yuv422_10bit(&mut self, y10: &[u16], u10: &[u16], v10: &[u16]) -> R<Vec<u8>> {
        let cw = self.width / 2;
        if y10.len() < self.width * self.height
            || u10.len() < cw * self.height
            || v10.len() < cw * self.height
        {
            return Err("v210 input planes are shorter than encoder dimensions".into());
        }
        let stride = v210_stride_bytes(self.width);
        let mut out = vec![0u8; stride * self.height];
        let pack3 = |a: u16, b: u16, c: u16| -> [u8; 4] {
            let word = u32::from(a & 0x3FF)
                | (u32::from(b & 0x3FF) << 10)
                | (u32::from(c & 0x3FF) << 20);
            word.to_le_bytes()
        };

        for row in 0..self.height {
            let y_row = &y10[row * self.width..(row + 1) * self.width];
            let u_row = &u10[row * cw..(row + 1) * cw];
            let v_row = &v10[row * cw..(row + 1) * cw];
            let dst = &mut out[row * stride..(row + 1) * stride];

            let mut x = 0usize;
            let mut off = 0usize;
            while x < self.width {
                let y0 = y_row[x];
                let y1 = y_row.get(x + 1).copied().unwrap_or(0);
                let y2 = y_row.get(x + 2).copied().unwrap_or(0);
                let y3 = y_row.get(x + 3).copied().unwrap_or(0);
                let y4 = y_row.get(x + 4).copied().unwrap_or(0);
                let y5 = y_row.get(x + 5).copied().unwrap_or(0);

                let cx = x / 2;
                let cb0 = u_row[cx];
                let cr0 = v_row[cx];
                let cb2 = u_row.get(cx + 1).copied().unwrap_or(0);
                let cr2 = v_row.get(cx + 1).copied().unwrap_or(0);
                let cb4 = u_row.get(cx + 2).copied().unwrap_or(0);
                let cr4 = v_row.get(cx + 2).copied().unwrap_or(0);

                dst[off..off + 4].copy_from_slice(&pack3(cb0, y0, cr0));
                dst[off + 4..off + 8].copy_from_slice(&pack3(y1, cb2, y2));
                dst[off + 8..off + 12].copy_from_slice(&pack3(cr2, y3, cb4));
                dst[off + 12..off + 16].copy_from_slice(&pack3(y4, cr4, y5));
                x += 6;
                off += 16;
            }
        }
        self.last_frame = Some(out.clone());
        Ok(out)
    }
}

/// Unpack a QuickTime `v210` frame back into exact 10-bit YUV422p planes.
pub fn decode_v210_frame(data: &[u8], width: usize, height: usize) -> R<DecodedYuv422p10> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("v210 decode requires positive even dimensions".into());
    }
    let stride = v210_stride_bytes(width);
    if data.len() < stride * height {
        return Err("v210 frame payload truncated".into());
    }
    let cw = width / 2;
    let mut y = vec![0u16; width * height];
    let mut u = vec![0u16; cw * height];
    let mut v = vec![0u16; cw * height];
    let unpack3 = |b: &[u8]| -> (u16, u16, u16) {
        let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        ((w & 0x3FF) as u16, ((w >> 10) & 0x3FF) as u16, ((w >> 20) & 0x3FF) as u16)
    };

    for row in 0..height {
        let src = &data[row * stride..(row + 1) * stride];
        let mut x = 0usize;
        let mut off = 0usize;
        while x < width {
            let (cb0, y0, cr0) = unpack3(&src[off..off + 4]);
            let (y1, cb2, y2) = unpack3(&src[off + 4..off + 8]);
            let (cr2, y3, cb4) = unpack3(&src[off + 8..off + 12]);
            let (y4, cr4, y5) = unpack3(&src[off + 12..off + 16]);
            let ys = [y0, y1, y2, y3, y4, y5];
            for (i, &val) in ys.iter().enumerate() {
                if x + i < width {
                    y[row * width + x + i] = val;
                }
            }
            let cx = x / 2;
            let cbs = [cb0, cb2, cb4];
            let crs = [cr0, cr2, cr4];
            for i in 0..3 {
                if cx + i < cw {
                    u[row * cw + cx + i] = cbs[i];
                    v[row * cw + cx + i] = crs[i];
                }
            }
            x += 6;
            off += 16;
        }
    }
    Ok(DecodedYuv422p10 {
        width,
        height,
        y,
        u,
        v,
    })
}

// ============================================================================
// IETF RFC 9043 FFV1 Version 3 Lossless Intraframe Encoder & Decoder (`V_FFV1`)
// ============================================================================

/// RFC 9043 Figure 24: default range coder state transition table (`coder_type = 1`).
const FFV1_DEFAULT_STATE_TRANSITION: [u8; 256] = [
      0,   0,   0,   0,   0,   0,   0,   0,  20,  21,  22,  23,  24,  25,  26,  27,
     28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  37,  38,  39,  40,  41,  42,
     43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,  56,  56,  57,
     58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,  70,  71,  72,  73,
     74,  75,  75,  76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,
     89,  90,  91,  92,  93,  94,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103,
    104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 133,
    134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
    150, 151, 152, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164,
    165, 166, 167, 168, 169, 170, 171, 171, 172, 173, 174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 190, 191, 192, 194, 194,
    195, 196, 197, 198, 199, 200, 201, 202, 202, 204, 205, 206, 207, 208, 209, 209,
    210, 211, 212, 213, 215, 215, 216, 217, 218, 219, 220, 220, 222, 223, 224, 225,
    226, 227, 227, 229, 229, 230, 231, 232, 234, 234, 235, 236, 237, 238, 239, 240,
    241, 242, 243, 244, 245, 246, 247, 248, 248,   0,   0,   0,   0,   0,   0,   0,
];

/// Standard 8-bit 11-level quantization run lengths (`sum = 128`, `len_count = 6`, `2*6-1 = 11`).
const FFV1_QUANT11_RUNS: [usize; 6] = [1, 1, 3, 7, 23, 93];
/// Standard high-bit-depth (>8-bit) 9-level quantization run lengths (`sum = 128`, `len_count = 5`, `2*5-1 = 9`).
const FFV1_QUANT9_10BIT_RUNS: [usize; 5] = [5, 8, 14, 29, 72];
/// Single-level (zeroed) quantization table run length (`sum = 128`, `len_count = 1`).
const FFV1_QUANT_UNUSED_RUNS: [usize; 1] = [128];

/// RFC 9043 §§4.3.2 & 4.9.3: IEEE 802.3 MSB-first CRC-32 (`0x04C11DB7`),
/// initial value `0`, no pre-inversion, no post-inversion.
/// Appending `ffv1_crc32(payload).to_be_bytes()` guarantees `ffv1_crc32(whole) == 0`.
pub fn ffv1_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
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

/// RFC 9043 §3.8.1.4 state transition tables (`one_state`, `zero_state`).
#[derive(Clone, Debug)]
struct Ffv1StateTables {
    one_state: [u8; 256],
    zero_state: [u8; 256],
}

impl Ffv1StateTables {
    fn from_one_state(one: [u8; 256]) -> Self {
        let mut zero = [0u8; 256];
        for i in 1..255 {
            zero[i] = 256u16.saturating_sub(u16::from(one[256 - i])) as u8;
        }
        Self {
            one_state: one,
            zero_state: zero,
        }
    }

    fn default_tables() -> Self {
        Self::from_one_state(FFV1_DEFAULT_STATE_TRANSITION)
    }
}

/// RFC 9043 §3.8.1 binary & nonbinary range encoder.
struct Ffv1RangeEncoder {
    bytes: Vec<u8>,
    low: i32,
    range: i32,
    outstanding_count: usize,
    outstanding_byte: i32,
    tables: Ffv1StateTables,
}

impl Ffv1RangeEncoder {
    fn new(tables: Ffv1StateTables) -> Self {
        Self {
            bytes: Vec::new(),
            low: 0,
            range: 0xFF00,
            outstanding_count: 0,
            outstanding_byte: -1,
            tables,
        }
    }

    #[inline]
    fn renorm(&mut self) {
        if self.range < 0x100 {
            if self.low <= 0xFF00 {
                if self.outstanding_byte >= 0 {
                    self.bytes.push(self.outstanding_byte as u8);
                }
                for _ in 0..self.outstanding_count {
                    self.bytes.push(0xFF);
                }
                self.outstanding_count = 0;
                self.outstanding_byte = self.low >> 8;
            } else if self.low >= 0x10000 {
                if self.outstanding_byte >= 0 {
                    self.bytes.push(((self.outstanding_byte + 1) & 0xFF) as u8);
                }
                for _ in 0..self.outstanding_count {
                    self.bytes.push(0x00);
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
        self.range -= range1;
        if bit {
            self.low += self.range;
            self.range = range1;
            *state = self.tables.one_state[*state as usize];
        } else {
            *state = self.tables.zero_state[*state as usize];
        }
        self.renorm();
    }

    /// RFC 9043 §3.8.1.2 Figure 21: encode scalar unsigned or signed symbol.
    fn put_symbol(&mut self, state: &mut [u8; 32], v: i32, is_signed: bool) {
        if v == 0 {
            self.put_rac(&mut state[0], true);
            return;
        }
        self.put_rac(&mut state[0], false);
        let a = if is_signed { v.unsigned_abs() } else { v as u32 };
        let e = (31 - a.leading_zeros()) as usize;
        for i in 0..e {
            self.put_rac(&mut state[1 + i.min(9)], true);
        }
        self.put_rac(&mut state[1 + e.min(9)], false);
        for i in (0..e).rev() {
            let bit = ((a >> i) & 1) != 0;
            self.put_rac(&mut state[22 + i.min(9)], bit);
        }
        if is_signed {
            self.put_rac(&mut state[11 + e.min(10)], v < 0);
        }
    }

    /// RFC 9043 §3.8.1.1.1: terminate the range-coded bytestream.
    /// `sentinel = false` for Closed mode (`ConfigurationRecord`),
    /// `sentinel = true` for Sentinel mode (Version 3 `Slice` before `SliceFooter`).
    fn terminate(mut self, sentinel: bool) -> Vec<u8> {
        if sentinel {
            let mut s = 129u8;
            self.put_rac(&mut s, false);
        }
        self.range = 0xFF;
        self.low += 0xFF;
        self.renorm();
        self.range = 0xFF;
        self.renorm();
        debug_assert_eq!(self.low, 0);
        debug_assert!(self.range >= 0x100);
        self.bytes
    }
}

/// RFC 9043 §3.8.1 binary & nonbinary range decoder.
struct Ffv1RangeDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
    low: i32,
    range: i32,
    overread: usize,
    tables: Ffv1StateTables,
}

impl<'a> Ffv1RangeDecoder<'a> {
    fn new(data: &'a [u8], tables: Ffv1StateTables) -> R<Self> {
        if data.len() < 2 {
            return Err("Truncated RFC 9043 FFV1 range-coded stream".into());
        }
        let mut low = (i32::from(data[0]) << 8) | i32::from(data[1]);
        let mut end = data.len();
        if low >= 0xFF00 {
            low = 0xFF00;
            end = 2;
        }
        Ok(Self {
            data,
            pos: 2,
            end,
            low,
            range: 0xFF00,
            overread: 0,
            tables,
        })
    }

    #[inline]
    fn refill(&mut self) {
        if self.range < 0x100 {
            self.range <<= 8;
            self.low <<= 8;
            if self.pos < self.end {
                self.low |= i32::from(self.data[self.pos]);
                self.pos += 1;
            } else {
                self.overread += 1;
            }
        }
    }

    #[inline]
    fn get_rac(&mut self, state: &mut u8) -> bool {
        let rangeoff = (self.range * i32::from(*state)) >> 8;
        self.range -= rangeoff;
        if self.low < self.range {
            *state = self.tables.zero_state[*state as usize];
            self.refill();
            false
        } else {
            self.low -= self.range;
            self.range = rangeoff;
            *state = self.tables.one_state[*state as usize];
            self.refill();
            true
        }
    }

    /// RFC 9043 §3.8.1.2 Figure 21: decode scalar unsigned or signed symbol.
    fn get_symbol(&mut self, state: &mut [u8; 32], is_signed: bool) -> R<i32> {
        if self.get_rac(&mut state[0]) {
            return Ok(0);
        }
        let mut e = 0usize;
        while self.get_rac(&mut state[1 + e.min(9)]) {
            e += 1;
            if e > 30 {
                return Err("RFC 9043 FFV1 symbol exponent exceeds 30-bit bound".into());
            }
        }
        let mut a = 1u32;
        for i in (0..e).rev() {
            let bit = u32::from(self.get_rac(&mut state[22 + i.min(9)]));
            a = (a << 1) | bit;
        }
        if !is_signed {
            return Ok(a as i32);
        }
        if self.get_rac(&mut state[11 + e.min(10)]) {
            Ok(-(a as i32))
        } else {
            Ok(a as i32)
        }
    }

    /// Consume the RFC 9043 §3.8.1.1.1 Sentinel symbol (state 129) at the end of a v3 Slice
    /// and verify exact stream alignment before the SliceFooter.
    fn consume_v3_slice_sentinel(&mut self, ec: u32) -> R<()> {
        let mut s = 129u8;
        let _ = self.get_rac(&mut s);
        let expected_tail = 2 + if ec != 0 { 5 } else { 0 };
        let actual_tail = self.end as isize - self.pos as isize - expected_tail as isize;
        if actual_tail != 0 {
            return Err(format!(
                "RFC 9043 FFV1 slice range-coder end mismatch by {actual_tail} byte(s)"
            ));
        }
        Ok(())
    }
}

/// RFC 9043 §3.3 median spatial predictor `MED(left, top, left + top - top_left)`,
/// including the RFC 9043 §3.3.1 signed 16-bit exception for 16-bit YCbCr Range Coding.
#[inline]
fn ffv1_median_pred(left: i32, top: i32, top_left: i32, signed_16bit_exception: bool) -> i32 {
    let (l, t, tl) = if signed_16bit_exception {
        (
            if left >= 32768 { left - 65536 } else { left },
            if top >= 32768 { top - 65536 } else { top },
            if top_left >= 32768 {
                top_left - 65536
            } else {
                top_left
            },
        )
    } else {
        (left, top, top_left)
    };
    let min_lt = l.min(t);
    let max_lt = l.max(t);
    let grad = l + t - tl;
    if tl >= max_lt {
        min_lt
    } else if tl <= min_lt {
        max_lt
    } else {
        grad
    }
}

/// Build one 256-entry symmetric RFC 9043 Quantization Table from run lengths covering `0..128`.
fn build_quant_table(runs: &[usize], scale: i32) -> ([i16; 256], i32) {
    let mut table = [0i16; 256];
    let mut k = 0usize;
    let mut v = 0i32;
    for &len in runs {
        for _ in 0..len {
            if k < 128 {
                table[k] = (scale * v) as i16;
                k += 1;
            }
        }
        v += 1;
    }
    for idx in 1..128 {
        table[256 - idx] = -table[idx];
    }
    table[128] = -table[127];
    (table, v)
}

/// One RFC 9043 §4.1 Quantization Table Set (5 tables + `context_count`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ffv1QuantTableSet {
    pub tables: [[i16; 256]; 5],
    pub context_count: usize,
}

impl Ffv1QuantTableSet {
    fn for_bit_depth(bits_per_raw_sample: u8) -> Self {
        let base_runs: &[usize] = if bits_per_raw_sample <= 8 {
            &FFV1_QUANT11_RUNS
        } else {
            &FFV1_QUANT9_10BIT_RUNS
        };
        let mut tables = [[0i16; 256]; 5];
        let mut scale = 1i32;
        for j in 0..5 {
            let runs = if j < 3 {
                base_runs
            } else {
                &FFV1_QUANT_UNUSED_RUNS
            };
            let (tbl, len_count) = build_quant_table(runs, scale);
            tables[j] = tbl;
            scale *= 2 * len_count - 1;
        }
        let context_count = ((scale + 1) / 2) as usize;
        Self {
            tables,
            context_count,
        }
    }

    fn write(&self, rc: &mut Ffv1RangeEncoder) {
        for j in 0..5 {
            let mut state = [128u8; 32];
            let tbl = &self.tables[j];
            let mut last = 0usize;
            for i in 1..128 {
                if tbl[i] != tbl[i - 1] {
                    rc.put_symbol(&mut state, (i - last - 1) as i32, false);
                    last = i;
                }
            }
            rc.put_symbol(&mut state, (128 - last - 1) as i32, false);
        }
    }

    fn read(rc: &mut Ffv1RangeDecoder<'_>) -> R<Self> {
        let mut tables = [[0i16; 256]; 5];
        let mut scale = 1i32;
        for j in 0..5 {
            let mut state = [128u8; 32];
            let mut v = 0i32;
            let mut k = 0usize;
            while k < 128 {
                let len_minus_1 = rc.get_symbol(&mut state, false)?;
                if len_minus_1 < 0 {
                    return Err("Negative run length in RFC 9043 QuantizationTable".into());
                }
                let len = (len_minus_1 as usize).saturating_add(1);
                if k + len > 128 {
                    return Err("RFC 9043 QuantizationTable exceeds 128 half-table entries".into());
                }
                let val = scale
                    .checked_mul(v)
                    .and_then(|x| i16::try_from(x).ok())
                    .ok_or("RFC 9043 QuantizationTable value overflow")?;
                for _ in 0..len {
                    tables[j][k] = val;
                    k += 1;
                }
                v += 1;
            }
            for idx in 1..128 {
                tables[j][256 - idx] = -tables[j][idx];
            }
            tables[j][128] = -tables[j][127];
            scale = scale
                .checked_mul(2 * v - 1)
                .ok_or("RFC 9043 QuantizationTable scale overflow")?;
            if scale > 65536 {
                return Err("RFC 9043 context_count exceeds 32768 limit".into());
            }
        }
        let context_count = ((scale + 1) / 2) as usize;
        if context_count == 0 || context_count > 32_768 {
            return Err(format!("Invalid RFC 9043 context_count {context_count}"));
        }
        Ok(Self {
            tables,
            context_count,
        })
    }
}

/// Parsed RFC 9043 §4.2–4.3 FFV1 Version 3 Configuration Record (`CodecPrivate` / `glbl`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ffv1ConfigRecord {
    pub version: u32,
    pub micro_version: u32,
    pub coder_type: u32,
    pub state_transition: [u8; 256],
    pub colorspace_type: u32,
    pub bits_per_raw_sample: u8,
    pub chroma_planes: bool,
    pub log2_h_chroma_subsample: u8,
    pub log2_v_chroma_subsample: u8,
    pub extra_plane: bool,
    pub num_h_slices: usize,
    pub num_v_slices: usize,
    pub quant_table_sets: Vec<Ffv1QuantTableSet>,
    pub initial_states: Vec<Vec<[u8; 32]>>,
    pub ec: u32,
    pub intra: u32,
}

impl Ffv1ConfigRecord {
    /// Serialize this Configuration Record into an RFC 9043 §4.3 byte sequence
    /// terminated in Closed mode with trailing 32-bit IEEE CRC-32 parity.
    pub fn to_bytes(&self) -> Vec<u8> {
        let default_tables = Ffv1StateTables::default_tables();
        let mut rc = Ffv1RangeEncoder::new(default_tables.clone());
        let mut state = [128u8; 32];

        rc.put_symbol(&mut state, self.version as i32, false);
        if self.version >= 3 {
            rc.put_symbol(&mut state, self.micro_version as i32, false);
        }
        rc.put_symbol(&mut state, self.coder_type as i32, false);
        if self.coder_type > 1 {
            for i in 1..256 {
                let delta =
                    i32::from(self.state_transition[i]) - i32::from(default_tables.one_state[i]);
                rc.put_symbol(&mut state, delta, true);
            }
        }
        rc.put_symbol(&mut state, self.colorspace_type as i32, false);
        if self.version >= 1 {
            rc.put_symbol(&mut state, i32::from(self.bits_per_raw_sample), false);
        }
        rc.put_rac(&mut state[0], self.chroma_planes);
        rc.put_symbol(&mut state, i32::from(self.log2_h_chroma_subsample), false);
        rc.put_symbol(&mut state, i32::from(self.log2_v_chroma_subsample), false);
        rc.put_rac(&mut state[0], self.extra_plane);
        if self.version >= 3 {
            rc.put_symbol(&mut state, (self.num_h_slices - 1) as i32, false);
            rc.put_symbol(&mut state, (self.num_v_slices - 1) as i32, false);
            rc.put_symbol(&mut state, self.quant_table_sets.len() as i32, false);
        }
        for qts in &self.quant_table_sets {
            qts.write(&mut rc);
        }
        if self.version >= 3 {
            for _ in 0..self.quant_table_sets.len() {
                // states_coded = 0 (all initial states default to 128 per RFC 9043 Table 12)
                rc.put_rac(&mut state[0], false);
            }
            rc.put_symbol(&mut state, self.ec as i32, false);
            rc.put_symbol(&mut state, self.intra as i32, false);
        }

        let mut out = rc.terminate(false);
        let crc = ffv1_crc32(&out);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    /// Parse and CRC-verify an RFC 9043 §4.3 FFV1 Version 3 Configuration Record.
    pub fn parse(data: &[u8]) -> R<Self> {
        if data.len() < 6 {
            return Err("Truncated RFC 9043 FFV1 ConfigurationRecord".into());
        }
        if ffv1_crc32(data) != 0 {
            return Err("RFC 9043 FFV1 ConfigurationRecord CRC-32 parity mismatch".into());
        }
        let body = &data[..data.len() - 4];
        let default_tables = Ffv1StateTables::default_tables();
        let mut rc = Ffv1RangeDecoder::new(body, default_tables.clone())?;
        let mut state = [128u8; 32];

        let version = rc.get_symbol(&mut state, false)? as u32;
        if version != 3 {
            return Err(format!(
                "RFC 9043 ConfigurationRecord requires profile three (got {version})"
            ));
        }
        let micro_version = rc.get_symbol(&mut state, false)? as u32;
        if micro_version < 4 {
            return Err(format!(
                "Unsupported FFV1 v3 micro_version {micro_version} (expected >= 4)"
            ));
        }
        let coder_type = rc.get_symbol(&mut state, false)? as u32;
        if !matches!(coder_type, 1 | 2) {
            return Err(format!(
                "Unsupported FFV1 range coder_type {coder_type} in decoder (expected 1 or 2)"
            ));
        }
        let mut state_transition = default_tables.one_state;
        if coder_type > 1 {
            for i in 1..256 {
                let delta = rc.get_symbol(&mut state, true)?;
                let val = i32::from(default_tables.one_state[i]) + delta;
                if !(0..=255).contains(&val) {
                    return Err("FFV1 state_transition_delta out of range".into());
                }
                state_transition[i] = val as u8;
            }
        }
        let colorspace_type = rc.get_symbol(&mut state, false)? as u32;
        if colorspace_type != 0 {
            return Err(format!(
                "Unsupported FFV1 colorspace_type {colorspace_type} (expected 0 = YCbCr)"
            ));
        }
        let raw_bps = rc.get_symbol(&mut state, false)?;
        let bits_per_raw_sample = if raw_bps == 0 {
            8u8
        } else if (8..=16).contains(&raw_bps) {
            raw_bps as u8
        } else {
            return Err(format!("Unsupported FFV1 bits_per_raw_sample {raw_bps}"));
        };
        let chroma_planes = rc.get_rac(&mut state[0]);
        let log2_h_chroma_subsample = rc.get_symbol(&mut state, false)? as u8;
        let log2_v_chroma_subsample = rc.get_symbol(&mut state, false)? as u8;
        if log2_h_chroma_subsample > 4 || log2_v_chroma_subsample > 4 {
            return Err("Invalid FFV1 chroma subsample shift".into());
        }
        let extra_plane = rc.get_rac(&mut state[0]);
        let num_h_slices = (rc.get_symbol(&mut state, false)? as usize).saturating_add(1);
        let num_v_slices = (rc.get_symbol(&mut state, false)? as usize).saturating_add(1);
        if num_h_slices == 0 || num_v_slices == 0 || num_h_slices * num_v_slices > 1024 {
            return Err("Invalid FFV1 slice grid dimensions".into());
        }
        let quant_table_set_count = rc.get_symbol(&mut state, false)? as usize;
        if quant_table_set_count == 0 || quant_table_set_count > 8 {
            return Err(format!(
                "Invalid FFV1 quant_table_set_count {quant_table_set_count}"
            ));
        }
        let mut quant_table_sets = Vec::with_capacity(quant_table_set_count);
        for _ in 0..quant_table_set_count {
            quant_table_sets.push(Ffv1QuantTableSet::read(&mut rc)?);
        }
        let mut initial_states = Vec::with_capacity(quant_table_set_count);
        let mut state2 = [[128u8; 32]; 32];
        for qts in &quant_table_sets {
            let states_coded = rc.get_rac(&mut state[0]);
            let mut table_states = vec![[128u8; 32]; qts.context_count];
            if states_coded {
                for j in 0..qts.context_count {
                    for k in 0..32 {
                        let pred = if j > 0 { table_states[j - 1][k] } else { 128 };
                        let delta = rc.get_symbol(&mut state2[k], true)?;
                        table_states[j][k] = ((i32::from(pred) + delta) & 0xFF) as u8;
                    }
                }
            }
            initial_states.push(table_states);
        }
        let ec = rc.get_symbol(&mut state, false)? as u32;
        if ec > 1 {
            return Err(format!("Unsupported FFV1 ec mode {ec}"));
        }
        let intra = rc.get_symbol(&mut state, false)? as u32;

        Ok(Self {
            version,
            micro_version,
            coder_type,
            state_transition,
            colorspace_type,
            bits_per_raw_sample,
            chroma_planes,
            log2_h_chroma_subsample,
            log2_v_chroma_subsample,
            extra_plane,
            num_h_slices,
            num_v_slices,
            quant_table_sets,
            initial_states,
            ec,
            intra,
        })
    }
}

/// Choose a valid RFC 9043 §5 slice grid `(num_h_slices, num_v_slices)` aligned to
/// chroma subsampling boundaries (requiring `>= 4` slices when `width * height > 101376`).
fn choose_ffv1_slice_grid(
    width: usize,
    height: usize,
    log2_h: u8,
    log2_v: u8,
) -> (usize, usize) {
    let aligned = |dim: usize, slices: usize, shift: u8| -> bool {
        let step = 1usize << shift;
        if slices == 0 || slices > (dim >> shift).max(1) {
            return false;
        }
        for s in 0..slices {
            let start = (s * dim) / slices;
            if start % step != 0 {
                return false;
            }
        }
        true
    };
    let min_slices = if width.saturating_mul(height) > 101_376 {
        2usize
    } else {
        1usize
    };
    let prefer = if width.saturating_mul(height) >= 1280 * 720 {
        4usize
    } else {
        min_slices
    };
    for target in [prefer, 2, 3, 4, 6, 8, 1] {
        if target < min_slices {
            continue;
        }
        if aligned(width, target, log2_h) && aligned(height, target, log2_v) {
            return (target, target);
        }
    }
    let pick_one = |dim: usize, shift: u8| -> usize {
        for n in [4usize, 2, 3, 6, 8, 1] {
            if n >= min_slices && aligned(dim, n, shift) {
                return n;
            }
        }
        1
    };
    (pick_one(width, log2_h), pick_one(height, log2_v))
}

/// Owned pure-Rust IETF RFC 9043 FFV1 Version 3 lossless intraframe encoder.
///
/// Produces standards-conforming FFV1 v3 (`micro_version = 4`, `coder_type = 1`,
/// `ec = 1` IEEE CRC-32 per Configuration Record and per Slice, `intra = 1`)
/// bitstreams supporting 8-, 10-, 12-, and 16-bit YCbCr 4:2:0 / 4:2:2 / 4:4:4,
/// muxable into Matroska (`V_FFV1` + `CodecPrivate`) and ISO BMFF / QuickTime (`FFV1` + `glbl`).
pub struct Ffv1Encoder {
    width: usize,
    height: usize,
    config: Ffv1ConfigRecord,
    config_bytes: Vec<u8>,
    last_frame: Option<Vec<u8>>,
}

impl Ffv1Encoder {
    /// Construct an 8-bit YUV420p RFC 9043 FFV1 Version 3 encoder.
    pub fn new(width: usize, height: usize) -> R<Self> {
        Self::new_with_format(width, height, 8, 1, 1)
    }

    /// Construct an RFC 9043 FFV1 Version 3 encoder for any supported YCbCr bit
    /// depth (`8`, `10`, `12`, `16`) and chroma subsampling (`log2_h`, `log2_v`:
    /// `(1, 1)` = 4:2:0, `(1, 0)` = 4:2:2, `(0, 0)` = 4:4:4).
    pub fn new_with_format(
        width: usize,
        height: usize,
        bits_per_raw_sample: u8,
        log2_h_chroma_subsample: u8,
        log2_v_chroma_subsample: u8,
    ) -> R<Self> {
        if !matches!(bits_per_raw_sample, 8 | 10 | 12 | 16) {
            return Err(format!(
                "FFV1 supports 8, 10, 12, or 16 bits per raw sample (got {bits_per_raw_sample})"
            ));
        }
        if log2_h_chroma_subsample > 1 || log2_v_chroma_subsample > 1 {
            return Err("FFV1 chroma subsampling shifts must be 0 or 1".into());
        }
        let h_align = 1usize << log2_h_chroma_subsample;
        let v_align = 1usize << log2_v_chroma_subsample;
        if width < h_align.max(2)
            || height < v_align.max(2)
            || width % h_align != 0
            || height % v_align != 0
        {
            return Err("FFV1 dimensions must be positive and aligned to chroma subsampling".into());
        }
        let (num_h_slices, num_v_slices) =
            choose_ffv1_slice_grid(width, height, log2_h_chroma_subsample, log2_v_chroma_subsample);
        let qts = Ffv1QuantTableSet::for_bit_depth(bits_per_raw_sample);
        let initial_states = vec![vec![[128u8; 32]; qts.context_count]];
        let config = Ffv1ConfigRecord {
            version: 3,
            micro_version: 4,
            coder_type: 1,
            state_transition: FFV1_DEFAULT_STATE_TRANSITION,
            colorspace_type: 0,
            bits_per_raw_sample,
            chroma_planes: true,
            log2_h_chroma_subsample,
            log2_v_chroma_subsample,
            extra_plane: false,
            num_h_slices,
            num_v_slices,
            quant_table_sets: vec![qts],
            initial_states,
            ec: 1,
            intra: 1,
        };
        let config_bytes = config.to_bytes();
        Ok(Self {
            width,
            height,
            config,
            config_bytes,
            last_frame: None,
        })
    }

    pub fn bits_per_raw_sample(&self) -> u8 {
        self.config.bits_per_raw_sample
    }

    pub fn log2_chroma_subsample(&self) -> (u8, u8) {
        (
            self.config.log2_h_chroma_subsample,
            self.config.log2_v_chroma_subsample,
        )
    }

    pub fn slice_grid(&self) -> (usize, usize) {
        (self.config.num_h_slices, self.config.num_v_slices)
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Return the RFC 9043 §4.3 FFV1 Version 3 Configuration Record bytes
    /// (for Matroska `V_FFV1` `CodecPrivate` and ISO BMFF / QuickTime `glbl`).
    pub fn configuration_record(&self) -> Vec<u8> {
        self.config_bytes.clone()
    }

    /// Encode one 8-bit YUV420p frame into a complete RFC 9043 FFV1 Version 3 Frame.
    /// If the encoder was configured for >8-bit or 4:2:2, promotes losslessly without
    /// breaking 8-bit callers.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let cw = self.width / 2;
        let ch = self.height / 2;
        if y.len() < self.width * self.height || u.len() < cw * ch || v.len() < cw * ch {
            return Err("FFV1 input planes are shorter than dimensions require".into());
        }
        if self.config.bits_per_raw_sample == 8
            && self.config.log2_h_chroma_subsample == 1
            && self.config.log2_v_chroma_subsample == 1
        {
            let y16: Vec<u16> = y[..self.width * self.height]
                .iter()
                .map(|&s| u16::from(s))
                .collect();
            let u16p: Vec<u16> = u[..cw * ch].iter().map(|&s| u16::from(s)).collect();
            let v16p: Vec<u16> = v[..cw * ch].iter().map(|&s| u16::from(s)).collect();
            return self.encode_yuv_planar16(&y16, &u16p, &v16p);
        }
        if self.config.log2_h_chroma_subsample == 1 && self.config.log2_v_chroma_subsample == 0 {
            let (mut y10, mut u10, mut v10) =
                yuv420p8_to_yuv422p10(y, u, v, self.width, self.height)?;
            if self.config.bits_per_raw_sample > 10 {
                let shift = self.config.bits_per_raw_sample - 10;
                for s in &mut y10 {
                    *s <<= shift;
                }
                for s in &mut u10 {
                    *s <<= shift;
                }
                for s in &mut v10 {
                    *s <<= shift;
                }
            } else if self.config.bits_per_raw_sample == 8 {
                for s in &mut y10 {
                    *s >>= 2;
                }
                for s in &mut u10 {
                    *s >>= 2;
                }
                for s in &mut v10 {
                    *s >>= 2;
                }
            }
            return self.encode_yuv_planar16(&y10, &u10, &v10);
        }
        let shift = self.config.bits_per_raw_sample.saturating_sub(8);
        let y16: Vec<u16> = y[..self.width * self.height]
            .iter()
            .map(|&s| u16::from(s) << shift)
            .collect();
        let u16p: Vec<u16> = u[..cw * ch]
            .iter()
            .map(|&s| u16::from(s) << shift)
            .collect();
        let v16p: Vec<u16> = v[..cw * ch]
            .iter()
            .map(|&s| u16::from(s) << shift)
            .collect();
        self.encode_yuv_planar16(&y16, &u16p, &v16p)
    }

    /// Encode native high-bit-depth (`8`/`10`/`12`/`16`-bit) planar YCbCr (`u16` LSB-aligned)
    /// into a complete RFC 9043 FFV1 Version 3 multi-slice Frame with per-slice IEEE CRC-32.
    pub fn encode_yuv_planar16(&mut self, y: &[u16], u: &[u16], v: &[u16]) -> R<Vec<u8>> {
        let cw = self.width >> self.config.log2_h_chroma_subsample;
        let ch = self.height >> self.config.log2_v_chroma_subsample;
        if y.len() < self.width * self.height || u.len() < cw * ch || v.len() < cw * ch {
            return Err("FFV1 planar16 input planes are shorter than dimensions require".into());
        }
        let max_sample = ((1u32 << self.config.bits_per_raw_sample) - 1) as u16;
        let num_h = self.config.num_h_slices;
        let num_v = self.config.num_v_slices;
        let total_slices = num_h * num_v;
        let cfg = &self.config;
        let width = self.width;
        let height = self.height;

        let encode_one_slice = |slice_idx: usize| -> R<Vec<u8>> {
            let sx = slice_idx % num_h;
            let sy = slice_idx / num_h;
            let tables = Ffv1StateTables::from_one_state(cfg.state_transition);
            let mut rc = Ffv1RangeEncoder::new(tables);

            // RFC 9043 §4.4: Slice 0 opens the Frame with `keyframe` (state 128).
            if slice_idx == 0 {
                let mut keystate = 128u8;
                rc.put_rac(&mut keystate, true);
            }

            // RFC 9043 §4.6: SliceHeader (own initial states = 128).
            let mut hdr_state = [128u8; 32];
            rc.put_symbol(&mut hdr_state, sx as i32, false);
            rc.put_symbol(&mut hdr_state, sy as i32, false);
            rc.put_symbol(&mut hdr_state, 0, false); // slice_width - 1 = 0 -> 1
            rc.put_symbol(&mut hdr_state, 0, false); // slice_height - 1 = 0 -> 1
            // quant_table_set_index_count = 2 for YCbCr with chroma and no extra plane.
            rc.put_symbol(&mut hdr_state, 0, false); // Y plane -> table set 0
            rc.put_symbol(&mut hdr_state, 0, false); // Cb/Cr planes -> table set 0
            rc.put_symbol(&mut hdr_state, 3, false); // picture_structure = 3 (progressive)
            rc.put_symbol(&mut hdr_state, 1, false); // sar_num = 1
            rc.put_symbol(&mut hdr_state, 1, false); // sar_den = 1

            let slice_px = (sx * width) / num_h;
            let slice_pw = ((sx + 1) * width) / num_h - slice_px;
            let slice_py = (sy * height) / num_v;
            let slice_ph = ((sy + 1) * height) / num_v - slice_py;

            let qts = &cfg.quant_table_sets[0];
            let mut y_states = vec![[128u8; 32]; qts.context_count];
            let mut c_states = vec![[128u8; 32]; qts.context_count];

            // Plane 0: Y
            encode_ffv1_v3_plane(
                &mut rc,
                y,
                width,
                slice_px,
                slice_py,
                slice_pw,
                slice_ph,
                cfg.bits_per_raw_sample,
                max_sample,
                qts,
                &mut y_states,
            );

            // Planes 1 & 2: Cb, Cr (RFC 9043 §3.6: Cb and Cr share plane context slot 1)
            let c_px = slice_px >> cfg.log2_h_chroma_subsample;
            let c_py = slice_py >> cfg.log2_v_chroma_subsample;
            let c_pw = slice_pw.div_ceil(1usize << cfg.log2_h_chroma_subsample);
            let c_ph = slice_ph.div_ceil(1usize << cfg.log2_v_chroma_subsample);
            encode_ffv1_v3_plane(
                &mut rc,
                u,
                cw,
                c_px,
                c_py,
                c_pw,
                c_ph,
                cfg.bits_per_raw_sample,
                max_sample,
                qts,
                &mut c_states,
            );
            encode_ffv1_v3_plane(
                &mut rc,
                v,
                cw,
                c_px,
                c_py,
                c_pw,
                c_ph,
                cfg.bits_per_raw_sample,
                max_sample,
                qts,
                &mut c_states,
            );

            // Terminate slice range coder in Sentinel mode (RFC 9043 §3.8.1.1.1).
            let mut slice_bytes = rc.terminate(true);
            let payload_len = slice_bytes.len();
            if payload_len >= (1usize << 24) {
                return Err("RFC 9043 FFV1 slice exceeds 24-bit slice_size limit".into());
            }
            // RFC 9043 §4.9 SliceFooter: u(24) slice_size + u(8) error_status + u(32) slice_crc_parity
            slice_bytes.push(((payload_len >> 16) & 0xFF) as u8);
            slice_bytes.push(((payload_len >> 8) & 0xFF) as u8);
            slice_bytes.push((payload_len & 0xFF) as u8);
            if cfg.ec != 0 {
                slice_bytes.push(0); // error_status = 0 (no error)
                let crc = ffv1_crc32(&slice_bytes);
                slice_bytes.extend_from_slice(&crc.to_be_bytes());
            }
            Ok(slice_bytes)
        };

        let slices: Vec<Vec<u8>> = if total_slices <= 1 {
            vec![encode_one_slice(0)?]
        } else {
            let mut results: Vec<Option<R<Vec<u8>>>> = (0..total_slices).map(|_| None).collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(total_slices);
                for idx in 0..total_slices {
                    handles.push(scope.spawn(move || (idx, encode_one_slice(idx))));
                }
                for h in handles {
                    let (idx, res) = h.join().expect("FFV1 slice worker panicked");
                    results[idx] = Some(res);
                }
            });
            let mut out = Vec::with_capacity(total_slices);
            for slot in results {
                out.push(slot.expect("slice produced")?);
            }
            out
        };

        let total_len: usize = slices.iter().map(Vec::len).sum();
        let mut frame = Vec::with_capacity(total_len);
        for s in slices {
            frame.extend_from_slice(&s);
        }
        self.last_frame = Some(frame.clone());
        Ok(frame)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_ffv1_v3_plane(
    rc: &mut Ffv1RangeEncoder,
    plane: &[u16],
    plane_stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    bits: u8,
    max_sample: u16,
    qts: &Ffv1QuantTableSet,
    states: &mut [[u8; 32]],
) {
    let signed_16bit_exception = bits == 16;
    let half = 1i32 << (bits - 1);
    let mask = (1i32 << bits) - 1;
    // Padded row ring (RFC 9043 §3.1 Figure 2):
    // index `x + 2` is column `x`; index 0 is col -2 (=0), index 1 is col -1 (=prev[0]), index w+2 is col w (=prev[w-1]).
    let row_len = w + 3;
    let mut prev2 = vec![0i32; row_len];
    let mut prev = vec![0i32; row_len];
    let mut cur = vec![0i32; row_len];

    for row in 0..h {
        cur[0] = 0;
        cur[1] = prev[2];
        prev[w + 2] = if w > 0 { prev[w + 1] } else { 0 };
        let src_row = (y0 + row) * plane_stride + x0;
        for col in 0..w {
            let sample = i32::from(plane[src_row + col].min(max_sample));
            let c = col + 2;
            let ll = cur[c - 2];
            let l = cur[c - 1];
            let tl = prev[c - 1];
            let t = prev[c];
            let tr = prev[c + 1];
            let tt = prev2[c];

            let mut ctx = i32::from(qts.tables[0][((l - tl) & 255) as usize])
                + i32::from(qts.tables[1][((tl - t) & 255) as usize])
                + i32::from(qts.tables[2][((t - tr) & 255) as usize])
                + i32::from(qts.tables[3][((ll - l) & 255) as usize])
                + i32::from(qts.tables[4][((tt - t) & 255) as usize]);

            let pred = ffv1_median_pred(l, t, tl, signed_16bit_exception);
            let mut diff = sample - pred;
            if ctx < 0 {
                ctx = -ctx;
                diff = -diff;
            }
            let coded = ((diff + half) & mask) - half;
            rc.put_symbol(&mut states[ctx as usize], coded, true);
            cur[c] = sample;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
    }
}

/// Decoded RFC 9043 FFV1 frame supporting both 8-bit and high-bit-depth (`10`/`12`/`16`-bit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedFfv1Frame {
    pub width: usize,
    pub height: usize,
    pub bits_per_raw_sample: u8,
    pub log2_h_chroma_subsample: u8,
    pub log2_v_chroma_subsample: u8,
    pub slice_count: usize,
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
}

impl DecodedFfv1Frame {
    pub fn y_u8(&self) -> Vec<u8> {
        self.y.iter().map(|&s| s.min(255) as u8).collect()
    }
    pub fn u_u8(&self) -> Vec<u8> {
        self.u.iter().map(|&s| s.min(255) as u8).collect()
    }
    pub fn v_u8(&self) -> Vec<u8> {
        self.v.iter().map(|&s| s.min(255) as u8).collect()
    }
}

/// Decoded 8-bit YUV420p frame convenience struct.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedYuv420p8 {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Decode one RFC 9043 FFV1 Version 3 frame given its container `ConfigurationRecord`
/// and externally supplied frame dimensions `(width, height)`, verifying every
/// ConfigurationRecord and Slice IEEE CRC-32 parity and RangeCoder sentinel alignment.
pub fn decode_ffv1_frame_with_config(
    config_record: &[u8],
    frame_data: &[u8],
    width: usize,
    height: usize,
) -> R<DecodedFfv1Frame> {
    let cfg = Ffv1ConfigRecord::parse(config_record)?;
    if width == 0 || height == 0 {
        return Err("FFV1 decode requires positive frame dimensions".into());
    }
    let trailer = 3 + if cfg.ec != 0 { 5 } else { 0 };
    let expected_slices = cfg.num_h_slices * cfg.num_v_slices;
    // Walk backward from the end of `frame_data` using each SliceFooter's 24-bit `slice_size`
    // (RFC 9043 §4.9.1 & Appendix A).
    let mut slice_ranges: Vec<(usize, usize)> = Vec::with_capacity(expected_slices);
    let mut cursor = frame_data.len();
    while cursor > 0 {
        if cursor < trailer {
            return Err("Truncated RFC 9043 FFV1 SliceFooter".into());
        }
        let footer_start = cursor - trailer;
        let payload_len = (usize::from(frame_data[footer_start]) << 16)
            | (usize::from(frame_data[footer_start + 1]) << 8)
            | usize::from(frame_data[footer_start + 2]);
        let total_slice_len = payload_len + trailer;
        if total_slice_len > cursor {
            return Err("RFC 9043 FFV1 slice_size pointer chain exceeds frame start".into());
        }
        let start = cursor - total_slice_len;
        if cfg.ec != 0 && ffv1_crc32(&frame_data[start..cursor]) != 0 {
            return Err(format!(
                "RFC 9043 FFV1 Slice CRC-32 parity mismatch at byte offset {start}"
            ));
        }
        slice_ranges.push((start, cursor));
        cursor = start;
        if slice_ranges.len() > 1024 {
            return Err("RFC 9043 FFV1 frame slice count exceeds safe bound".into());
        }
    }
    slice_ranges.reverse();
    if slice_ranges.is_empty() {
        return Err("RFC 9043 FFV1 frame contains zero slices".into());
    }

    let cw = width.div_ceil(1usize << cfg.log2_h_chroma_subsample);
    let ch = height.div_ceil(1usize << cfg.log2_v_chroma_subsample);
    let mut y_out = vec![0u16; width * height];
    let mut u_out = vec![0u16; cw * ch];
    let mut v_out = vec![0u16; cw * ch];
    let mut covered_cells = vec![false; expected_slices];

    for (slice_idx, &(start, end)) in slice_ranges.iter().enumerate() {
        let slice_buf = &frame_data[start..end];
        let tables = Ffv1StateTables::from_one_state(cfg.state_transition);
        let mut rc = Ffv1RangeDecoder::new(slice_buf, tables)?;

        if slice_idx == 0 {
            let mut keystate = 128u8;
            let keyframe = rc.get_rac(&mut keystate);
            if !keyframe {
                return Err("Expected RFC 9043 FFV1 intra keyframe".into());
            }
        }

        let mut hdr_state = [128u8; 32];
        let sx = rc.get_symbol(&mut hdr_state, false)? as usize;
        let sy = rc.get_symbol(&mut hdr_state, false)? as usize;
        let sw = (rc.get_symbol(&mut hdr_state, false)? as usize).saturating_add(1);
        let sh = (rc.get_symbol(&mut hdr_state, false)? as usize).saturating_add(1);
        if sx + sw > cfg.num_h_slices || sy + sh > cfg.num_v_slices {
            return Err("RFC 9043 FFV1 SliceHeader coordinates exceed slice grid".into());
        }
        for cy in sy..sy + sh {
            for cx in sx..sx + sw {
                let cell = cy * cfg.num_h_slices + cx;
                if covered_cells[cell] {
                    return Err("RFC 9043 FFV1 overlapping slice coordinates".into());
                }
                covered_cells[cell] = true;
            }
        }
        let qti_count = 1 + usize::from(cfg.chroma_planes || cfg.version <= 3) + usize::from(cfg.extra_plane);
        let mut qti = Vec::with_capacity(qti_count);
        for _ in 0..qti_count {
            let idx = rc.get_symbol(&mut hdr_state, false)? as usize;
            if idx >= cfg.quant_table_sets.len() {
                return Err("RFC 9043 FFV1 quant_table_set_index out of range".into());
            }
            qti.push(idx);
        }
        let _picture_structure = rc.get_symbol(&mut hdr_state, false)?;
        let _sar_num = rc.get_symbol(&mut hdr_state, false)?;
        let _sar_den = rc.get_symbol(&mut hdr_state, false)?;

        let slice_px = (sx * width) / cfg.num_h_slices;
        let slice_pw = ((sx + sw) * width) / cfg.num_h_slices - slice_px;
        let slice_py = (sy * height) / cfg.num_v_slices;
        let slice_ph = ((sy + sh) * height) / cfg.num_v_slices - slice_py;

        let y_qts = &cfg.quant_table_sets[qti[0]];
        let mut y_states = cfg.initial_states[qti[0]].clone();
        decode_ffv1_v3_plane(
            &mut rc,
            &mut y_out,
            width,
            slice_px,
            slice_py,
            slice_pw,
            slice_ph,
            cfg.bits_per_raw_sample,
            y_qts,
            &mut y_states,
        )?;

        if cfg.chroma_planes {
            let c_qts = &cfg.quant_table_sets[qti[1]];
            let mut c_states = cfg.initial_states[qti[1]].clone();
            let c_px = slice_px >> cfg.log2_h_chroma_subsample;
            let c_py = slice_py >> cfg.log2_v_chroma_subsample;
            let c_pw = slice_pw.div_ceil(1usize << cfg.log2_h_chroma_subsample);
            let c_ph = slice_ph.div_ceil(1usize << cfg.log2_v_chroma_subsample);
            decode_ffv1_v3_plane(
                &mut rc,
                &mut u_out,
                cw,
                c_px,
                c_py,
                c_pw,
                c_ph,
                cfg.bits_per_raw_sample,
                c_qts,
                &mut c_states,
            )?;
            decode_ffv1_v3_plane(
                &mut rc,
                &mut v_out,
                cw,
                c_px,
                c_py,
                c_pw,
                c_ph,
                cfg.bits_per_raw_sample,
                c_qts,
                &mut c_states,
            )?;
        }

        rc.consume_v3_slice_sentinel(cfg.ec)?;
    }

    if !covered_cells.iter().all(|&c| c) {
        return Err("RFC 9043 FFV1 frame did not cover every slice raster cell".into());
    }

    Ok(DecodedFfv1Frame {
        width,
        height,
        bits_per_raw_sample: cfg.bits_per_raw_sample,
        log2_h_chroma_subsample: cfg.log2_h_chroma_subsample,
        log2_v_chroma_subsample: cfg.log2_v_chroma_subsample,
        slice_count: slice_ranges.len(),
        y: y_out,
        u: u_out,
        v: v_out,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_ffv1_v3_plane(
    rc: &mut Ffv1RangeDecoder<'_>,
    plane: &mut [u16],
    plane_stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    bits: u8,
    qts: &Ffv1QuantTableSet,
    states: &mut [[u8; 32]],
) -> R<()> {
    let signed_16bit_exception = bits == 16;
    let mask = (1i32 << bits) - 1;
    let row_len = w + 3;
    let mut prev2 = vec![0i32; row_len];
    let mut prev = vec![0i32; row_len];
    let mut cur = vec![0i32; row_len];

    for row in 0..h {
        cur[0] = 0;
        cur[1] = prev[2];
        prev[w + 2] = if w > 0 { prev[w + 1] } else { 0 };
        let dst_row = (y0 + row) * plane_stride + x0;
        for col in 0..w {
            let c = col + 2;
            let ll = cur[c - 2];
            let l = cur[c - 1];
            let tl = prev[c - 1];
            let t = prev[c];
            let tr = prev[c + 1];
            let tt = prev2[c];

            let mut ctx = i32::from(qts.tables[0][((l - tl) & 255) as usize])
                + i32::from(qts.tables[1][((tl - t) & 255) as usize])
                + i32::from(qts.tables[2][((t - tr) & 255) as usize])
                + i32::from(qts.tables[3][((ll - l) & 255) as usize])
                + i32::from(qts.tables[4][((tt - t) & 255) as usize]);

            let pred = ffv1_median_pred(l, t, tl, signed_16bit_exception);
            let neg_ctx = ctx < 0;
            if neg_ctx {
                ctx = -ctx;
            }
            let ctx_idx = ctx as usize;
            if ctx_idx >= states.len() {
                return Err("RFC 9043 FFV1 context index out of range".into());
            }
            let mut diff = rc.get_symbol(&mut states[ctx_idx], true)?;
            if neg_ctx {
                diff = -diff;
            }
            let sample = (pred + diff) & mask;
            cur[c] = sample;
            plane[dst_row + col] = sample as u16;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(())
}

/// Convenience decoder returning 8-bit YUV420p planes for an 8-bit RFC 9043 FFV1 v3 frame.
pub fn decode_ffv1_frame(
    config_record: &[u8],
    frame_data: &[u8],
    width: usize,
    height: usize,
) -> R<DecodedYuv420p8> {
    let decoded = decode_ffv1_frame_with_config(config_record, frame_data, width, height)?;
    if decoded.bits_per_raw_sample != 8
        || decoded.log2_h_chroma_subsample != 1
        || decoded.log2_v_chroma_subsample != 1
    {
        return Err("Expected 8-bit YUV420p FFV1 frame".into());
    }
    Ok(DecodedYuv420p8 {
        width: decoded.width,
        height: decoded.height,
        y: decoded.y_u8(),
        u: decoded.u_u8(),
        v: decoded.v_u8(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern_yuv420p(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; (w / 2) * (h / 2)];
        let mut v = vec![0u8; (w / 2) * (h / 2)];
        for r in 0..h {
            for c in 0..w {
                let grad = ((c * 180 / w.max(1)) + (r * 60 / h.max(1)) + 16).min(235) as u8;
                let bar = if ((c / 16) + (r / 16)) % 2 == 0 { 12 } else { 0 };
                y[r * w + c] = grad.saturating_add(bar).min(235);
            }
        }
        for r in 0..h / 2 {
            for c in 0..w / 2 {
                u[r * (w / 2) + c] = (80 + (c * 90 / (w / 2).max(1))).min(240) as u8;
                v[r * (w / 2) + c] = (180usize.saturating_sub(r * 90 / (h / 2).max(1))).max(16) as u8;
            }
        }
        (y, u, v)
    }

    fn psnr_10bit(a: &[u16], b: &[u16]) -> f64 {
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
            10.0 * (1023.0 * 1023.0 / mse).log10()
        }
    }

    #[test]
    fn prores_422_profiles_round_trip_with_smpte_rdd36_headers_and_high_psnr() {
        let (w, h) = (96, 64);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let (ref_y10, ref_u10, ref_v10) = yuv420p8_to_yuv422p10(&y, &u, &v, w, h).unwrap();

        for (profile, min_psnr) in [
            (ProResProfile::Proxy, 34.0),
            (ProResProfile::Lt, 38.0),
            (ProResProfile::Standard, 40.0),
            (ProResProfile::Hq, 46.0),
        ] {
            let mut enc = ProResEncoder::new(w, h, profile, 1, 1, 1).unwrap();
            let frame = enc.encode_yuv422_10bit(&ref_y10, &ref_u10, &ref_v10).unwrap();
            assert_eq!(&frame[4..8], b"icpf", "ProRes frame must carry icpf container magic");
            let dec = decode_prores_frame(&frame).unwrap();
            assert_eq!((dec.width, dec.height), (w, h));
            let y_psnr = psnr_10bit(&ref_y10, &dec.y);
            let u_psnr = psnr_10bit(&ref_u10, &dec.u);
            let v_psnr = psnr_10bit(&ref_v10, &dec.v);
            assert!(
                y_psnr >= min_psnr && u_psnr >= min_psnr && v_psnr >= min_psnr,
                "{:?} PSNR too low: Y={y_psnr:.2} U={u_psnr:.2} V={v_psnr:.2} (min {min_psnr})",
                profile
            );
        }
    }

    #[test]
    fn ffv1_v3_rfc9043_lossless_round_trip_crc_multislice_and_high_bit_depth() {
        // 1. 8-bit YUV420p single-slice frame (<= CIF)
        let (w, h) = (64, 48);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let mut enc = Ffv1Encoder::new(w, h).unwrap();
        let cfg = enc.configuration_record();
        assert_eq!(ffv1_crc32(&cfg), 0, "RFC 9043 ConfigurationRecord CRC-32 parity must be 0");
        let parsed_cfg = Ffv1ConfigRecord::parse(&cfg).unwrap();
        assert_eq!(parsed_cfg.version, 3);
        assert_eq!(parsed_cfg.micro_version, 4);
        assert_eq!(parsed_cfg.coder_type, 1);
        assert_eq!(parsed_cfg.bits_per_raw_sample, 8);
        assert_eq!(parsed_cfg.ec, 1);
        assert_eq!(parsed_cfg.intra, 1);

        let pkt = enc.encode_yuv420p(&y, &u, &v).unwrap();
        let raw_bytes = y.len() + u.len() + v.len();
        assert!(
            pkt.len() < raw_bytes,
            "FFV1 v3 Range Coder should compress smooth gradient frame: {} >= {}",
            pkt.len(),
            raw_bytes
        );
        let dec = decode_ffv1_frame(&cfg, &pkt, w, h).unwrap();
        assert_eq!(dec.y, y);
        assert_eq!(dec.u, u);
        assert_eq!(dec.v, v);

        // Corrupting 1 bit in the slice payload must be rejected by the RFC 9043 Slice CRC-32.
        let mut bad_pkt = pkt.clone();
        bad_pkt[0] ^= 0x01;
        assert!(decode_ffv1_frame(&cfg, &bad_pkt, w, h).is_err());

        // 2. Multi-slice > CIF (400x300 = 120,000 > 101,376 px per RFC 9043 §5)
        let (mw, mh) = (400, 300);
        let (my, mu, mv) = test_pattern_yuv420p(mw, mh);
        let mut menc = Ffv1Encoder::new(mw, mh).unwrap();
        assert!(menc.slice_grid().0 * menc.slice_grid().1 >= 4, "RFC 9043 §5 requires >=4 slices above CIF");
        let mcfg = menc.configuration_record();
        let mpkt = menc.encode_yuv420p(&my, &mu, &mv).unwrap();
        let mdec = decode_ffv1_frame_with_config(&mcfg, &mpkt, mw, mh).unwrap();
        assert!(mdec.slice_count >= 4);
        assert_eq!(mdec.y_u8(), my);
        assert_eq!(mdec.u_u8(), mu);
        assert_eq!(mdec.v_u8(), mv);

        // 3. Native 10-bit YUV422p lossless round-trip preserving exact odd 10-bit LSBs (0..=1023)
        let (w10, h10) = (64, 32);
        let mut y10 = vec![0u16; w10 * h10];
        let mut u10 = vec![0u16; (w10 / 2) * h10];
        let mut v10 = vec![0u16; (w10 / 2) * h10];
        for r in 0..h10 {
            for c in 0..w10 {
                y10[r * w10 + c] = ((r * 31 + c * 15 + 3) % 1024) as u16;
            }
            for c in 0..w10 / 2 {
                u10[r * (w10 / 2) + c] = ((c * 29 + r * 7 + 1) % 1024) as u16;
                v10[r * (w10 / 2) + c] = (1023 - ((c * 17 + r * 13 + 2) % 1024)) as u16;
            }
        }
        let mut enc10 = Ffv1Encoder::new_with_format(w10, h10, 10, 1, 0).unwrap();
        let cfg10 = enc10.configuration_record();
        let pkt10 = enc10.encode_yuv_planar16(&y10, &u10, &v10).unwrap();
        let dec10 = decode_ffv1_frame_with_config(&cfg10, &pkt10, w10, h10).unwrap();
        assert_eq!(dec10.bits_per_raw_sample, 10);
        assert_eq!(dec10.y, y10);
        assert_eq!(dec10.u, u10);
        assert_eq!(dec10.v, v10);

        // 4. Native 16-bit YUV420p exercising RFC 9043 §3.3.1 signed 16-bit median exception
        let (w16, h16) = (32, 24);
        let y16: Vec<u16> = (0..w16 * h16).map(|i| ((i * 257 + 32700) & 0xFFFF) as u16).collect();
        let u16p: Vec<u16> = (0..(w16 / 2) * (h16 / 2)).map(|i| ((i * 521 + 1000) & 0xFFFF) as u16).collect();
        let v16p: Vec<u16> = (0..(w16 / 2) * (h16 / 2)).map(|i| (65535usize.wrapping_sub(i * 389) & 0xFFFF) as u16).collect();
        let mut enc16 = Ffv1Encoder::new_with_format(w16, h16, 16, 1, 1).unwrap();
        let cfg16 = enc16.configuration_record();
        let pkt16 = enc16.encode_yuv_planar16(&y16, &u16p, &v16p).unwrap();
        let dec16 = decode_ffv1_frame_with_config(&cfg16, &pkt16, w16, h16).unwrap();
        assert_eq!(dec16.bits_per_raw_sample, 16);
        assert_eq!(dec16.y, y16);
        assert_eq!(dec16.u, u16p);
        assert_eq!(dec16.v, v16p);
    }

    #[test]
    fn v210_10bit_422_round_trip_is_bit_exact_with_128_byte_stride() {
        let (w, h) = (50, 16); // non-multiple-of-6 width to exercise padding + 128-byte stride
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let (y10, u10, v10) = yuv420p8_to_yuv422p10(&y, &u, &v, w, h).unwrap();
        let mut enc = V210Encoder::new(w, h).unwrap();
        let packed = enc.encode_yuv422_10bit(&y10, &u10, &v10).unwrap();
        assert_eq!(v210_stride_bytes(w) % 128, 0);
        assert_eq!(packed.len(), v210_stride_bytes(w) * h);
        let dec = decode_v210_frame(&packed, w, h).unwrap();
        assert_eq!(dec.y, y10);
        assert_eq!(dec.u, u10);
        assert_eq!(dec.v, v10);
    }
}
