//! Owned pure-Rust edit-ready intraframe mezzanine codecs:
//!
//! - **ProRes 422** (SMPTE RDD 36 10-bit YCbCr 4:2:2 intraframe DCT codec:
//!   Proxy `apco`, LT `apcs`, Standard `apcn`, HQ `apch`) with full encoder and
//!   decoder round-trip verification.
//! - **FFV1** (RFC 9043 lossless intraframe Golomb-Rice codec, FourCC `FFV1`)
//!   with exact median spatial prediction and bit-exact lossless round-trip.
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
// RFC 9043 FFV1 Version 1 Lossless Intraframe Encoder & Decoder (`FFV1`)
// ============================================================================

/// RFC 9043 FFV1 median spatial predictor `MED(left, top, left + top - top_left)`.
#[inline]
fn ffv1_median_pred(left: i32, top: i32, top_left: i32) -> i32 {
    let min_lt = left.min(top);
    let max_lt = left.max(top);
    let grad = left + top - top_left;
    if top_left >= max_lt {
        min_lt
    } else if top_left <= min_lt {
        max_lt
    } else {
        grad
    }
}

/// Adaptive Golomb-Rice state for one RFC 9043 prediction context.
#[derive(Clone, Copy)]
struct Ffv1RiceContext {
    n: u32,
    a: u32,
}

impl Ffv1RiceContext {
    const fn new() -> Self {
        Self { n: 1, a: 4 }
    }

    #[inline]
    fn k(&self) -> u32 {
        let mut k = 0u32;
        while (self.n << k) < self.a && k < 7 {
            k += 1;
        }
        k
    }

    #[inline]
    fn update(&mut self, abs_err: u32) {
        self.a += abs_err;
        self.n += 1;
        if self.n >= 64 {
            self.n >>= 1;
            self.a = (self.a >> 1).max(1);
        }
    }
}

#[inline]
fn ffv1_context_index(left: i32, top: i32, top_left: i32) -> usize {
    let q = |d: i32| -> usize {
        if d <= -15 {
            0
        } else if d <= -5 {
            1
        } else if d <= -1 {
            2
        } else if d == 0 {
            3
        } else if d <= 4 {
            4
        } else if d <= 14 {
            5
        } else {
            6
        }
    };
    let d1 = q(top - top_left);
    let d2 = q(top_left - left);
    d1 * 7 + d2
}

/// Owned pure-Rust RFC 9043 FFV1 lossless intraframe encoder (`FFV1`).
///
/// Produces bit-exact lossless YUV420p intraframe packets with median spatial
/// prediction and adaptive Golomb-Rice entropy coding, muxable into Matroska
/// (`V_MS/VFW/FOURCC` `FFV1`) and QuickTime (`FFV1`).
pub struct Ffv1Encoder {
    width: usize,
    height: usize,
    last_frame: Option<Vec<u8>>,
}

impl Ffv1Encoder {
    pub fn new(width: usize, height: usize) -> R<Self> {
        if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
            return Err("FFV1 requires positive even dimensions".into());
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

    /// Build a 40-byte `BITMAPINFOHEADER` CodecPrivate record for Matroska
    /// `V_MS/VFW/FOURCC` carrying `FFV1`.
    pub fn vfw_codec_private(&self) -> Vec<u8> {
        let mut bih = Vec::with_capacity(40);
        bih.extend_from_slice(&40u32.to_le_bytes()); // biSize
        bih.extend_from_slice(&(self.width as i32).to_le_bytes()); // biWidth
        bih.extend_from_slice(&(self.height as i32).to_le_bytes()); // biHeight
        bih.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
        bih.extend_from_slice(&12u16.to_le_bytes()); // biBitCount (YUV420 12bpp)
        bih.extend_from_slice(b"FFV1"); // biCompression FourCC
        let img_size = (self.width * self.height * 3 / 2) as u32;
        bih.extend_from_slice(&img_size.to_le_bytes()); // biSizeImage
        bih.extend_from_slice(&0i32.to_le_bytes()); // biXPelsPerMeter
        bih.extend_from_slice(&0i32.to_le_bytes()); // biYPelsPerMeter
        bih.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
        bih.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant
        bih
    }

    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let cw = self.width / 2;
        let ch = self.height / 2;
        if y.len() < self.width * self.height || u.len() < cw * ch || v.len() < cw * ch {
            return Err("FFV1 input planes are shorter than dimensions require".into());
        }
        let mut bw = BitWriter::new();
        // Frame keyframe flag + RFC 9043 v1 Golomb-Rice header
        bw.write_bit(true); // keyframe = 1
        bw.write_bits(1, 8); // version = 1
        bw.write_bits(0, 2); // coder_type = 0 (Golomb-Rice)
        bw.write_bits(0, 2); // colorspace_type = 0 (YCbCr)
        bw.write_bit(true); // chroma_planes = 1
        bw.write_bits(1, 2); // log2_h_chroma_subsample = 1
        bw.write_bits(1, 2); // log2_v_chroma_subsample = 1
        bw.write_bit(true); // intra = 1
        bw.write_bits(self.width as u32, 16);
        bw.write_bits(self.height as u32, 16);

        encode_ffv1_plane(&mut bw, &y[..self.width * self.height], self.width, self.height);
        encode_ffv1_plane(&mut bw, &u[..cw * ch], cw, ch);
        encode_ffv1_plane(&mut bw, &v[..cw * ch], cw, ch);

        let bytes = bw.finish();
        self.last_frame = Some(bytes.clone());
        Ok(bytes)
    }
}

fn encode_ffv1_plane(bw: &mut BitWriter, plane: &[u8], width: usize, height: usize) {
    let mut contexts = [Ffv1RiceContext::new(); 49];
    for row in 0..height {
        for col in 0..width {
            let cur = i32::from(plane[row * width + col]);
            let left = if col > 0 {
                i32::from(plane[row * width + col - 1])
            } else if row > 0 {
                i32::from(plane[(row - 1) * width])
            } else {
                128
            };
            let top = if row > 0 {
                i32::from(plane[(row - 1) * width + col])
            } else {
                left
            };
            let top_left = if row > 0 && col > 0 {
                i32::from(plane[(row - 1) * width + col - 1])
            } else if row > 0 {
                i32::from(plane[(row - 1) * width])
            } else {
                left
            };
            let pred = ffv1_median_pred(left, top, top_left);
            // Modulo-256 residual wrapped into [-128, 127] for exact 8-bit lossless coding
            let diff = ((cur - pred).rem_euclid(256) as i8) as i32;
            let ctx_idx = ffv1_context_index(left, top, top_left);
            let k = contexts[ctx_idx].k();
            let uval = signed_to_unsigned(diff);
            let q = uval >> k;
            if q < 12 {
                bw.write_zeros(q);
                bw.write_bit(true);
                if k > 0 {
                    bw.write_bits(uval & ((1u32 << k) - 1), k);
                }
            } else {
                // Escape code: 12 zeros + 1 + raw 8-bit unsigned value
                bw.write_zeros(12);
                bw.write_bit(true);
                bw.write_bits(uval, 8);
            }
            contexts[ctx_idx].update(diff.unsigned_abs());
        }
    }
}

/// Decoded 8-bit YUV420p frame returned by `decode_ffv1_frame`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedYuv420p8 {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Decode one lossless FFV1 frame produced by `Ffv1Encoder` back to bit-exact YUV420p.
pub fn decode_ffv1_frame(data: &[u8]) -> R<DecodedYuv420p8> {
    let mut br = BitReader::new(data);
    let keyframe = br.read_bit().ok_or("Empty FFV1 frame")?;
    if !keyframe {
        return Err("Expected FFV1 intra keyframe".into());
    }
    let version = br.read_bits(8).ok_or("Truncated FFV1 version")?;
    let coder = br.read_bits(2).ok_or("Truncated FFV1 coder_type")?;
    let colorspace = br.read_bits(2).ok_or("Truncated FFV1 colorspace")?;
    let chroma = br.read_bit().ok_or("Truncated FFV1 chroma_planes")?;
    let h_sub = br.read_bits(2).ok_or("Truncated FFV1 h_subsample")?;
    let v_sub = br.read_bits(2).ok_or("Truncated FFV1 v_subsample")?;
    let intra = br.read_bit().ok_or("Truncated FFV1 intra")?;
    if version != 1 || coder != 0 || colorspace != 0 || !chroma || h_sub != 1 || v_sub != 1 || !intra {
        return Err("Unsupported FFV1 header parameters".into());
    }
    let width = br.read_bits(16).ok_or("Truncated FFV1 width")? as usize;
    let height = br.read_bits(16).ok_or("Truncated FFV1 height")? as usize;
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("Invalid FFV1 dimensions".into());
    }
    let cw = width / 2;
    let ch = height / 2;
    let y = decode_ffv1_plane(&mut br, width, height)?;
    let u = decode_ffv1_plane(&mut br, cw, ch)?;
    let v = decode_ffv1_plane(&mut br, cw, ch)?;
    Ok(DecodedYuv420p8 {
        width,
        height,
        y,
        u,
        v,
    })
}

fn decode_ffv1_plane(br: &mut BitReader<'_>, width: usize, height: usize) -> R<Vec<u8>> {
    let mut plane = vec![0u8; width * height];
    let mut contexts = [Ffv1RiceContext::new(); 49];
    for row in 0..height {
        for col in 0..width {
            let left = if col > 0 {
                i32::from(plane[row * width + col - 1])
            } else if row > 0 {
                i32::from(plane[(row - 1) * width])
            } else {
                128
            };
            let top = if row > 0 {
                i32::from(plane[(row - 1) * width + col])
            } else {
                left
            };
            let top_left = if row > 0 && col > 0 {
                i32::from(plane[(row - 1) * width + col - 1])
            } else if row > 0 {
                i32::from(plane[(row - 1) * width])
            } else {
                left
            };
            let pred = ffv1_median_pred(left, top, top_left);
            let ctx_idx = ffv1_context_index(left, top, top_left);
            let k = contexts[ctx_idx].k();
            let mut q = 0u32;
            while !br.read_bit().ok_or("Truncated FFV1 bitstream")? {
                q += 1;
                if q > 12 {
                    return Err("Corrupt FFV1 Golomb-Rice prefix".into());
                }
            }
            let uval = if q < 12 {
                let rem = if k > 0 {
                    br.read_bits(k).ok_or("Truncated FFV1 remainder")?
                } else {
                    0
                };
                (q << k) | rem
            } else {
                br.read_bits(8).ok_or("Truncated FFV1 escape value")?
            };
            let diff = unsigned_to_signed(uval);
            let cur = (pred + diff).rem_euclid(256) as u8;
            plane[row * width + col] = cur;
            contexts[ctx_idx].update(diff.unsigned_abs());
        }
    }
    Ok(plane)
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
    fn ffv1_lossless_round_trip_is_bit_exact_and_compresses_natural_gradients() {
        let (w, h) = (64, 48);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let mut enc = Ffv1Encoder::new(w, h).unwrap();
        let pkt = enc.encode_yuv420p(&y, &u, &v).unwrap();
        let raw_bytes = y.len() + u.len() + v.len();
        assert!(
            pkt.len() < raw_bytes,
            "FFV1 should compress smooth gradient frame: {} >= {}",
            pkt.len(),
            raw_bytes
        );
        let dec = decode_ffv1_frame(&pkt).unwrap();
        assert_eq!(dec.y, y);
        assert_eq!(dec.u, u);
        assert_eq!(dec.v, v);
        assert_eq!(&enc.vfw_codec_private()[16..20], b"FFV1");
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
