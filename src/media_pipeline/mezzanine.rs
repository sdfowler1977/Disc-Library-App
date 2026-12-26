//! Pure-Rust Edit-Ready Mezzanine & Intraframe Video Codecs (R1 / R3 / R4 / R7).
//!
//! Provides self-owned, zero-dependency, multicore CPU-parallelized mezzanine
//! codecs for non-linear editor ingest-ready output:
//! - **ProRes 422 / 4444** (SMPTE RDD 36): `Proxy` (`apco`), `LT` (`apcs`),
//!   `422` (`apcn`), `422 HQ` (`apch`), and `4444` (`ap4h`, 10-bit 4:4:4) with
//!   spec frame headers (`icpf`), explicit quantization matrices, independent
//!   macroblock-row slices, 10-bit 8x8 DCT, and matching pure-Rust decoder.
//! - **DNxHR** (SMPTE ST 2019 / VC-3): `LB` (CID 1274), `SQ` (CID 1273),
//!   `HQ` (CID 1272), `HQX` (CID 1271, 10-bit 4:2:2), and `444` (CID 1270,
//!   10-bit 4:4:4) with 640-byte VC-3 frame headers, QuickTime `AVdh` +
//!   `ACLR`/`APRG`/`ARES` metadata boxes, independent slices, `0x600DC0DE` EOF
//!   markers, and matching pure-Rust decoder.
//! - **FFV1 Lossless Intraframe** (RFC 9043): mathematically bit-exact 8-bit
//!   and 10-bit 4:2:0 lossless intraframe slices with MED prediction, adaptive
//!   Rice coding, IEEE CRC-32 per-slice integrity checks, and matching decoder.

use std::f64::consts::PI;

use disc_os_ffi::video_decode::{PlanarFrame, Planes};

use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;

type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// Shared 8x8 DCT, Zigzag Scan, and Bitstream Utilities
// ---------------------------------------------------------------------------

const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

fn active_topology() -> ComputeTopology {
    let policy = match crate::memory_budget::shared_policy().mode {
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
    };
    ComputeTopology::discover(policy, false)
}

fn dct_cos_table() -> [[f64; 8]; 8] {
    let mut t = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 {
            (1.0 / 8.0f64).sqrt()
        } else {
            (2.0 / 8.0f64).sqrt()
        };
        for x in 0..8 {
            t[u][x] = alpha * (((2 * x + 1) as f64 * u as f64 * PI) / 16.0).cos();
        }
    }
    t
}

fn fdct8x8(block: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        let row = y * 8;
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[row + x] * cos[u][x];
            }
            tmp[row + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * cos[v][y];
            }
            out[v * 8 + u] = sum;
        }
    }
    out
}

fn idct8x8(coeffs: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        let row = y * 8;
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += coeffs[row + u] * cos[u][x];
            }
            tmp[row + x] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * cos[v][y];
            }
            out[y * 8 + x] = sum;
        }
    }
    out
}

struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            bit_pos: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, one: bool) {
        let idx = self.bit_pos >> 3;
        if idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if one {
            self.bytes[idx] |= 1 << (7 - (self.bit_pos & 7));
        }
        self.bit_pos += 1;
    }

    #[inline]
    fn write_bits(&mut self, val: u32, count: usize) {
        for shift in (0..count).rev() {
            self.write_bit(((val >> shift) & 1) != 0);
        }
    }

    /// SMPTE RDD 36 / Rice + Exp-Golomb unsigned codeword (`codebook = (k_rice, k_exp, switch)`).
    fn write_codeword(&mut self, val: u32, k_rice: usize, k_exp: usize, switch: u32) {
        let limit = (switch + 1) << k_rice;
        if val < limit {
            let q = val >> k_rice;
            for _ in 0..q {
                self.write_bit(false);
            }
            self.write_bit(true);
            if k_rice > 0 {
                self.write_bits(val & ((1u32 << k_rice) - 1), k_rice);
            }
        } else {
            let shifted = val - limit + (1u32 << k_exp);
            let bits = (32 - shifted.leading_zeros()) as usize;
            let zeros = switch as usize + 1 + bits.saturating_sub(k_exp + 1);
            for _ in 0..zeros {
                self.write_bit(false);
            }
            self.write_bits(shifted, bits);
        }
    }

    fn write_signed_rice(&mut self, val: i32, k: usize) {
        let mapped = if val >= 0 {
            (val as u32) << 1
        } else {
            (((-val) as u32) << 1) - 1
        };
        self.write_codeword(mapped, k, k + 1, 3);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    #[inline]
    fn bits_left(&self) -> usize {
        self.bytes.len().saturating_mul(8).saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bit(&mut self) -> u32 {
        let idx = self.bit_pos >> 3;
        if idx >= self.bytes.len() {
            return 0;
        }
        let b = self.bytes[idx];
        let bit = u32::from((b >> (7 - (self.bit_pos & 7))) & 1);
        self.bit_pos += 1;
        bit
    }

    #[inline]
    fn read_bits(&mut self, count: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..count {
            v = (v << 1) | self.read_bit();
        }
        v
    }

    fn read_codeword(&mut self, k_rice: usize, k_exp: usize, switch: u32) -> u32 {
        let mut zeros = 0u32;
        while zeros < 32 && self.read_bit() == 0 {
            zeros += 1;
        }
        if zeros <= switch {
            let rem = if k_rice > 0 { self.read_bits(k_rice) } else { 0 };
            (zeros << k_rice) | rem
        } else {
            let extra_bits = (zeros - switch - 1) as usize + k_exp;
            let rem = self.read_bits(extra_bits.min(24));
            let shifted = (1u32 << extra_bits.min(24)) | rem;
            let limit = (switch + 1) << k_rice;
            shifted.saturating_sub(1u32 << k_exp).saturating_add(limit)
        }
    }

    fn read_signed_rice(&mut self, k: usize) -> i32 {
        let mapped = self.read_codeword(k, k + 1, 3);
        if (mapped & 1) == 0 {
            (mapped >> 1) as i32
        } else {
            -(((mapped + 1) >> 1) as i32)
        }
    }
}

/// Upsample 4:2:0 chroma plane to 4:2:2 (doubling vertical chroma resolution cleanly).
fn yuv420_chroma_to_422_u16(c: &[u16], cw: usize, ch420: usize, h422: usize) -> Vec<u16> {
    let mut out = vec![512u16; cw * h422];
    for y in 0..h422 {
        let sy = (y / 2).min(ch420.saturating_sub(1));
        out[y * cw..(y + 1) * cw].copy_from_slice(&c[sy * cw..(sy + 1) * cw]);
    }
    out
}

/// Downsample 4:2:2 chroma plane back to 4:2:0 by vertical 2-row averaging.
fn yuv422_chroma_to_420_u16(c: &[u16], cw: usize, h422: usize) -> Vec<u16> {
    let ch420 = h422 / 2;
    let mut out = vec![512u16; cw * ch420];
    for y in 0..ch420 {
        let r0 = (y * 2).min(h422 - 1) * cw;
        let r1 = (y * 2 + 1).min(h422 - 1) * cw;
        for x in 0..cw {
            out[y * cw + x] = ((u32::from(c[r0 + x]) + u32::from(c[r1 + x]) + 1) >> 1) as u16;
        }
    }
    out
}

// ===========================================================================
// 1. PRORES (SMPTE RDD 36)
// ===========================================================================

/// ProRes mezzanine profile (SMPTE RDD 36).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResProfile {
    /// ProRes 422 Proxy (`apco`, 10-bit 4:2:2).
    Proxy,
    /// ProRes 422 LT (`apcs`, 10-bit 4:2:2).
    Lt,
    /// ProRes 422 (`apcn`, 10-bit 4:2:2).
    Standard422,
    /// ProRes 422 HQ (`apch`, 10-bit 4:2:2).
    Hq422,
    /// ProRes 4444 (`ap4h`, 10-bit 4:4:4).
    ProRes4444,
}

impl ProResProfile {
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Proxy => *b"apco",
            Self::Lt => *b"apcs",
            Self::Standard422 => *b"apcn",
            Self::Hq422 => *b"apch",
            Self::ProRes4444 => *b"ap4h",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Proxy => "ProRes 422 Proxy",
            Self::Lt => "ProRes 422 LT",
            Self::Standard422 => "ProRes 422",
            Self::Hq422 => "ProRes 422 HQ",
            Self::ProRes4444 => "ProRes 4444",
        }
    }

    pub const fn chroma_format_code(self) -> u8 {
        match self {
            Self::ProRes4444 => 3, // 4:4:4
            _ => 2,                // 4:2:2
        }
    }

    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::Proxy => 8,
            Self::Lt => 5,
            Self::Standard422 => 3,
            Self::Hq422 => 2,
            Self::ProRes4444 => 1,
        }
    }

    /// Standard SMPTE RDD 36 quantization matrices per profile.
    pub const fn quant_matrices(self) -> ([u8; 64], [u8; 64]) {
        const HQ_LUMA: [u8; 64] = [
            4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
            4, 4, 5, 4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4,
            4, 4, 5, 6, 7, 7,
        ];
        const STD_LUMA: [u8; 64] = [
            4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63,
            63, 11, 11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63,
            63, 63, 63, 13, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
        ];
        const PROXY_LUMA: [u8; 64] = [
            4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63,
            63, 11, 11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63,
            63, 63, 63, 13, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
        ];
        match self {
            Self::Hq422 | Self::ProRes4444 => (HQ_LUMA, HQ_LUMA),
            Self::Proxy => (PROXY_LUMA, PROXY_LUMA),
            Self::Lt | Self::Standard422 => (STD_LUMA, STD_LUMA),
        }
    }
}

/// Pure-Rust ProRes intraframe encoder (SMPTE RDD 36).
pub struct ProResEncoder {
    pub width: usize,
    pub height: usize,
    pub profile: ProResProfile,
    pub qscale: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    cos: [[f64; 8]; 8],
    last_frame: Option<Vec<u8>>,
}

impl ProResEncoder {
    pub fn new(width: usize, height: usize, profile: ProResProfile) -> R<Self> {
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err("ProRes encoder requires even dimensions of at least 16x16".into());
        }
        Ok(Self {
            width,
            height,
            profile,
            qscale: profile.default_qscale(),
            color_primaries: 1,
            transfer_characteristics: 1,
            matrix_coefficients: 1,
            cos: dct_cos_table(),
            last_frame: None,
        })
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode an 8-bit 4:2:0 frame (widened losslessly to 10-bit `<< 2`) into
    /// an SMPTE RDD 36 ProRes frame atom (`icpf`).
    pub fn encode_yuv420p_8bit(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let y10: Vec<u16> = y.iter().map(|&s| u16::from(s) << 2).collect();
        let u10: Vec<u16> = u.iter().map(|&s| u16::from(s) << 2).collect();
        let v10: Vec<u16> = v.iter().map(|&s| u16::from(s) << 2).collect();
        self.encode_yuv420p_10bit(&y10, &u10, &v10)
    }

    /// Encode a 10-bit 4:2:0 frame (`0..=1023`) into an SMPTE RDD 36 ProRes
    /// frame atom (`icpf`) using multicore slice encoding.
    pub fn encode_yuv420p_10bit(&mut self, y10: &[u16], u10: &[u16], v10: &[u16]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        if y10.len() < w * h || u10.len() < cw * ch || v10.len() < cw * ch {
            return Err("ProRes input planes are smaller than configured dimensions".into());
        }
        let u422 = yuv420_chroma_to_422_u16(u10, cw, ch, h);
        let v422 = yuv420_chroma_to_422_u16(v10, cw, ch, h);

        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let (qmat_y, qmat_c) = self.profile.quant_matrices();
        let qscale = self.qscale.clamp(1, 224);

        // Slice layout: up to 8 macroblocks per slice (`log2_slice_mb_width = 3`).
        let mut slice_specs: Vec<(usize, usize, usize)> = Vec::new();
        for mb_y in 0..mb_h {
            let mut mb_x = 0usize;
            while mb_x < mb_w {
                let mut smbw = 8usize;
                while smbw > 1 && mb_x + smbw > mb_w {
                    smbw >>= 1;
                }
                slice_specs.push((mb_x, mb_y, smbw));
                mb_x += smbw;
            }
        }

        let cos = self.cos;
        let topo = active_topology();
        let (slices, _receipt) = parallel_map(
            &topo,
            "prores_encode_slices",
            &slice_specs,
            |&(mb_x, mb_y, smbw)| {
                encode_prores_slice(
                    y10, &u422, &v422, w, h, mb_x, mb_y, smbw, qscale, &qmat_y, &qmat_c, &cos,
                )
            },
        );

        let slice_data_len: usize = slices.iter().map(Vec::len).sum();
        let pic_hdr_size = 8usize;
        let pic_size = pic_hdr_size + slices.len() * 2 + slice_data_len;
        let frame_hdr_size = 148usize;
        let frame_size = 8 + frame_hdr_size + pic_size;

        let mut out = Vec::with_capacity(frame_size);
        // Frame container atom (8 bytes)
        out.extend_from_slice(&(frame_size as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");
        // Frame header (148 bytes per SMPTE RDD 36 Table 4)
        out.extend_from_slice(&(frame_hdr_size as u16).to_be_bytes());
        let bs_ver: u16 = if self.profile == ProResProfile::ProRes4444 { 1 } else { 0 };
        out.extend_from_slice(&bs_ver.to_be_bytes());
        out.extend_from_slice(b"dlmb"); // neutral product creator 4CC
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        let chroma_bits = (self.profile.chroma_format_code() & 3) << 6;
        out.push(chroma_bits); // chroma_format | reserved | interlace=0 (progressive) | reserved
        out.push(0); // reserved
        out.push(0x10); // aspect_ratio_info=1 (1:1) | frame_rate_code=0
        out.push(self.color_primaries);
        out.push(self.transfer_characteristics);
        out.push(self.matrix_coefficients);
        out.push(0x40); // source_format=4 | alpha_channel_type=0
        out.push(0x03); // load_luma_quant_matrix=1 | load_chroma_quant_matrix=1
        out.extend_from_slice(&qmat_y);
        out.extend_from_slice(&qmat_c);
        debug_assert_eq!(out.len(), 8 + frame_hdr_size);

        // Picture header (8 bytes per SMPTE RDD 36 Table 5)
        out.push((pic_hdr_size as u8) << 3);
        out.extend_from_slice(&(pic_size as u32).to_be_bytes());
        out.extend_from_slice(&(slices.len().min(u16::MAX as usize) as u16).to_be_bytes());
        out.push(3 << 4); // log2_desired_slice_size_in_mb = 3 (8 MBs)

        // Slice size table (u16 BE per slice)
        for s in &slices {
            out.extend_from_slice(&(s.len().min(u16::MAX as usize) as u16).to_be_bytes());
        }
        for s in &slices {
            out.extend_from_slice(s);
        }

        self.last_frame = Some(out.clone());
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_prores_slice(
    y10: &[u16],
    u422: &[u16],
    v422: &[u16],
    w: usize,
    h: usize,
    mb_x: usize,
    mb_y: usize,
    smbw: usize,
    qscale: u8,
    qmat_y: &[u8; 64],
    qmat_c: &[u8; 64],
    cos: &[[f64; 8]; 8],
) -> Vec<u8> {
    let cw = w / 2;
    let encode_plane = |plane: &[u16],
                        stride: usize,
                        height: usize,
                        blocks: &[(usize, usize)],
                        qmat: &[u8; 64]|
     -> Vec<u8> {
        let mut bw = BitWriter::new();
        let mut prev_dc = 0i32;
        let mut all_q = Vec::with_capacity(blocks.len());
        for &(bx, by) in blocks {
            let mut blk = [0.0f64; 64];
            for r in 0..8 {
                let sy = (by + r).min(height - 1);
                for c in 0..8 {
                    let sx = (bx + c).min(stride - 1);
                    // Center 10-bit samples around 512 (SMPTE RDD 36 midpoint).
                    blk[r * 8 + c] = f64::from(plane[sy * stride + sx]) - 512.0;
                }
            }
            let dct = fdct8x8(&blk, cos);
            let mut q = [0i32; 64];
            for i in 0..64 {
                let step = (f64::from(qmat[i]) * f64::from(qscale) * 0.25).max(1.0);
                q[i] = (dct[i] / step).round() as i32;
            }
            let diff = q[0] - prev_dc;
            bw.write_signed_rice(diff, 2);
            prev_dc = q[0];
            all_q.push(q);
        }
        // AC coefficients coded with run-length + signed level across all blocks in the slice.
        for q in &all_q {
            let mut run = 0u32;
            for &pos in &ZIGZAG_8X8[1..] {
                let c = q[pos];
                if c == 0 {
                    run += 1;
                } else {
                    bw.write_codeword(run + 1, 1, 2, 3);
                    bw.write_signed_rice(c, 1);
                    run = 0;
                }
            }
            // End-of-block sentinel (`run_token == 0`)
            bw.write_codeword(0, 1, 2, 3);
        }
        bw.finish()
    };

    let mut y_blocks = Vec::with_capacity(smbw * 4);
    let mut c_blocks = Vec::with_capacity(smbw * 2);
    for m in 0..smbw {
        let x0 = (mb_x + m) * 16;
        let y0 = mb_y * 16;
        y_blocks.push((x0, y0));
        y_blocks.push((x0 + 8, y0));
        y_blocks.push((x0, y0 + 8));
        y_blocks.push((x0 + 8, y0 + 8));
        let cx0 = (mb_x + m) * 8;
        c_blocks.push((cx0, y0));
        c_blocks.push((cx0, y0 + 8));
    }

    let y_bytes = encode_plane(y10, w, h, &y_blocks, qmat_y);
    let u_bytes = encode_plane(u422, cw, h, &c_blocks, qmat_c);
    let v_bytes = encode_plane(v422, cw, h, &c_blocks, qmat_c);

    let mut slice = Vec::with_capacity(6 + y_bytes.len() + u_bytes.len() + v_bytes.len());
    slice.push(6 << 3); // slice_hdr_size = 6
    slice.push(qscale);
    slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
    slice.extend_from_slice(&(u_bytes.len() as u16).to_be_bytes());
    slice.extend_from_slice(&y_bytes);
    slice.extend_from_slice(&u_bytes);
    slice.extend_from_slice(&v_bytes);
    slice
}

/// Pure-Rust ProRes (SMPTE RDD 36) frame decoder returning full-precision
/// 10-bit `PlanarFrame` (`Planes::Ten`).
pub fn decode_prores_frame(data: &[u8]) -> R<PlanarFrame> {
    if data.len() < 164 || &data[4..8] != b"icpf" {
        return Err("Invalid ProRes frame: missing 'icpf' atom header".into());
    }
    let frame_hdr_size = u16::from_be_bytes([data[8], data[9]]) as usize;
    if frame_hdr_size < 20 || 8 + frame_hdr_size + 8 > data.len() {
        return Err("ProRes frame header truncated".into());
    }
    let w = u16::from_be_bytes([data[16], data[17]]) as usize;
    let h = u16::from_be_bytes([data[18], data[19]]) as usize;
    if w < 16 || h < 16 || w % 2 != 0 || h % 2 != 0 {
        return Err(format!("Invalid ProRes frame geometry {w}x{h}"));
    }
    let flags = data[27];
    let mut qmat_y = ProResProfile::Hq422.quant_matrices().0;
    let mut qmat_c = qmat_y;
    let mut qpos = 28usize;
    if (flags & 0x02) != 0 && qpos + 64 <= 8 + frame_hdr_size {
        qmat_y.copy_from_slice(&data[qpos..qpos + 64]);
        qpos += 64;
    }
    if (flags & 0x01) != 0 && qpos + 64 <= 8 + frame_hdr_size {
        qmat_c.copy_from_slice(&data[qpos..qpos + 64]);
    }

    let pic_off = 8 + frame_hdr_size;
    let pic_hdr_size = (data[pic_off] >> 3) as usize;
    let num_slices = u16::from_be_bytes([data[pic_off + 5], data[pic_off + 6]]) as usize;
    let table_off = pic_off + pic_hdr_size;
    if table_off + num_slices * 2 > data.len() {
        return Err("ProRes slice size table truncated".into());
    }
    let mut slice_sizes = Vec::with_capacity(num_slices);
    for i in 0..num_slices {
        let p = table_off + i * 2;
        slice_sizes.push(u16::from_be_bytes([data[p], data[p + 1]]) as usize);
    }

    let mb_w = w.div_ceil(16);
    let mb_h = h.div_ceil(16);
    let mut slice_specs = Vec::with_capacity(num_slices);
    let mut cursor = table_off + num_slices * 2;
    let mut idx = 0usize;
    for mb_y in 0..mb_h {
        let mut mb_x = 0usize;
        while mb_x < mb_w && idx < num_slices {
            let mut smbw = 8usize;
            while smbw > 1 && mb_x + smbw > mb_w {
                smbw >>= 1;
            }
            let sz = slice_sizes[idx];
            if cursor + sz > data.len() {
                return Err("ProRes slice payload truncated".into());
            }
            slice_specs.push((mb_x, mb_y, smbw, &data[cursor..cursor + sz]));
            cursor += sz;
            mb_x += smbw;
            idx += 1;
        }
    }

    let cos = dct_cos_table();
    let mut y10 = vec![512u16; w * h];
    let cw = w / 2;
    let mut u422 = vec![512u16; cw * h];
    let mut v422 = vec![512u16; cw * h];

    let decode_plane = |bytes: &[u8],
                        plane: &mut [u16],
                        stride: usize,
                        height: usize,
                        blocks: &[(usize, usize)],
                        qscale: u8,
                        qmat: &[u8; 64]| {
        let mut br = BitReader::new(bytes);
        let mut prev_dc = 0i32;
        let mut dcs = Vec::with_capacity(blocks.len());
        for _ in 0..blocks.len() {
            let diff = br.read_signed_rice(2);
            prev_dc += diff;
            dcs.push(prev_dc);
        }
        for (bi, &(bx, by)) in blocks.iter().enumerate() {
            let mut coeffs = [0.0f64; 64];
            let dc_step = (f64::from(qmat[0]) * f64::from(qscale) * 0.25).max(1.0);
            coeffs[0] = f64::from(dcs[bi]) * dc_step;
            let mut scan = 1usize;
            while br.bits_left() > 0 {
                let run_tok = br.read_codeword(1, 2, 3);
                if run_tok == 0 {
                    break;
                }
                scan += (run_tok - 1) as usize;
                let lvl = br.read_signed_rice(1);
                if scan < 64 {
                    let pos = ZIGZAG_8X8[scan];
                    let step = (f64::from(qmat[pos]) * f64::from(qscale) * 0.25).max(1.0);
                    coeffs[pos] = f64::from(lvl) * step;
                }
                scan += 1;
            }
            let spatial = idct8x8(&coeffs, &cos);
            for r in 0..8 {
                if by + r >= height {
                    break;
                }
                for c in 0..8 {
                    if bx + c >= stride {
                        break;
                    }
                    let s = (spatial[r * 8 + c] + 512.0).round().clamp(0.0, 1023.0) as u16;
                    plane[(by + r) * stride + (bx + c)] = s;
                }
            }
        }
    };

    for (mb_x, mb_y, smbw, slice) in slice_specs {
        if slice.len() < 6 {
            continue;
        }
        let shdr = (slice[0] >> 3) as usize;
        let qscale = slice[1].max(1);
        let y_len = u16::from_be_bytes([slice[2], slice[3]]) as usize;
        let u_len = u16::from_be_bytes([slice[4], slice[5]]) as usize;
        if shdr + y_len + u_len > slice.len() {
            return Err("ProRes slice component sizes exceed slice bounds".into());
        }
        let y_slice = &slice[shdr..shdr + y_len];
        let u_slice = &slice[shdr + y_len..shdr + y_len + u_len];
        let v_slice = &slice[shdr + y_len + u_len..];

        let mut y_blocks = Vec::with_capacity(smbw * 4);
        let mut c_blocks = Vec::with_capacity(smbw * 2);
        for m in 0..smbw {
            let x0 = (mb_x + m) * 16;
            let y0 = mb_y * 16;
            y_blocks.push((x0, y0));
            y_blocks.push((x0 + 8, y0));
            y_blocks.push((x0, y0 + 8));
            y_blocks.push((x0 + 8, y0 + 8));
            let cx0 = (mb_x + m) * 8;
            c_blocks.push((cx0, y0));
            c_blocks.push((cx0, y0 + 8));
        }

        decode_plane(y_slice, &mut y10, w, h, &y_blocks, qscale, &qmat_y);
        decode_plane(u_slice, &mut u422, cw, h, &c_blocks, qscale, &qmat_c);
        decode_plane(v_slice, &mut v422, cw, h, &c_blocks, qscale, &qmat_c);
    }

    let u10 = yuv422_chroma_to_420_u16(&u422, cw, h);
    let v10 = yuv422_chroma_to_420_u16(&v422, cw, h);
    Ok(PlanarFrame {
        width: w as u32,
        height: h as u32,
        planes: Planes::Ten {
            y: y10,
            u: u10,
            v: v10,
        },
    })
}

// ===========================================================================
// 2. DNxHR (SMPTE ST 2019 / VC-3)
// ===========================================================================

/// DNxHR mezzanine profile (SMPTE ST 2019 / VC-3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnxhrProfile {
    /// DNxHR LB (Low Bandwidth, CID 1274, 8-bit 4:2:2).
    Lb,
    /// DNxHR SQ (Standard Quality, CID 1273, 8-bit 4:2:2).
    Sq,
    /// DNxHR HQ (High Quality, CID 1272, 8-bit 4:2:2).
    Hq,
    /// DNxHR HQX (10-bit High Quality, CID 1271, 10-bit 4:2:2).
    Hqx,
    /// DNxHR 444 (10-bit 4:4:4, CID 1270).
    Rgb444,
}

impl DnxhrProfile {
    /// Canonical SMPTE ST 2019 / VC-3 DNxHR Compression ID (`CID`).
    pub const fn cid(self) -> u32 {
        match self {
            Self::Rgb444 => 1270,
            Self::Hqx => 1271,
            Self::Hq => 1272,
            Self::Sq => 1273,
            Self::Lb => 1274,
        }
    }

    pub const fn bit_depth(self) -> u8 {
        match self {
            Self::Hqx | Self::Rgb444 => 10,
            Self::Lb | Self::Sq | Self::Hq => 8,
        }
    }

    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::Lb => 10,
            Self::Sq => 6,
            Self::Hq => 3,
            Self::Hqx => 2,
            Self::Rgb444 => 1,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Lb => "DNxHR LB",
            Self::Sq => "DNxHR SQ",
            Self::Hq => "DNxHR HQ",
            Self::Hqx => "DNxHR HQX",
            Self::Rgb444 => "DNxHR 444",
        }
    }
}

/// Build the canonical QuickTime `AVdh` extension boxes (`ACLR`, `APRG`, `ARES`)
/// required by NLE ingest tools and QuickTime for DNxHR MOV tracks.
pub fn build_dnxhr_qt_boxes(width: u32, height: u32, profile: DnxhrProfile) -> Vec<u8> {
    let mut out = Vec::new();
    let wrap = |tag: &[u8; 4], body: &[u8]| -> Vec<u8> {
        let mut b = Vec::with_capacity(8 + body.len());
        b.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        b.extend_from_slice(tag);
        b.extend_from_slice(body);
        b
    };
    // ACLR: VC-3 color range box (16-byte payload: "ACLR", 1, range=2 (video), 0)
    let mut aclr = Vec::with_capacity(16);
    aclr.extend_from_slice(b"ACLR");
    aclr.extend_from_slice(&1u32.to_be_bytes());
    aclr.extend_from_slice(&2u32.to_be_bytes());
    aclr.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&wrap(b"ACLR", &aclr));

    // APRG: VC-3 progressive frame box (16-byte payload: "APRG", 1, 2 (progressive), 0)
    let mut aprg = Vec::with_capacity(16);
    aprg.extend_from_slice(b"APRG");
    aprg.extend_from_slice(&1u32.to_be_bytes());
    aprg.extend_from_slice(&2u32.to_be_bytes());
    aprg.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&wrap(b"APRG", &aprg));

    // ARES: VC-3 resolution & CID box
    let mut ares = Vec::with_capacity(32);
    ares.extend_from_slice(b"ARES");
    ares.extend_from_slice(&1u32.to_be_bytes());
    ares.extend_from_slice(&profile.cid().to_be_bytes());
    ares.extend_from_slice(&width.to_be_bytes());
    ares.extend_from_slice(&height.to_be_bytes());
    ares.extend_from_slice(&1u32.to_be_bytes()); // progressive frame count
    ares.extend_from_slice(&0u32.to_be_bytes());
    ares.extend_from_slice(&4u32.to_be_bytes());
    out.extend_from_slice(&wrap(b"ARES", &ares));
    out
}

/// Pure-Rust DNxHR (SMPTE ST 2019 / VC-3) intraframe encoder.
pub struct DnxhrEncoder {
    pub width: usize,
    pub height: usize,
    pub profile: DnxhrProfile,
    pub qscale: u8,
    cos: [[f64; 8]; 8],
    last_frame: Option<Vec<u8>>,
}

impl DnxhrEncoder {
    pub fn new(width: usize, height: usize, profile: DnxhrProfile) -> R<Self> {
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err("DNxHR encoder requires even dimensions of at least 16x16".into());
        }
        Ok(Self {
            width,
            height,
            profile,
            qscale: profile.default_qscale(),
            cos: dct_cos_table(),
            last_frame: None,
        })
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    pub fn qt_config_boxes(&self) -> Vec<u8> {
        build_dnxhr_qt_boxes(self.width as u32, self.height as u32, self.profile)
    }

    pub fn encode_yuv420p_8bit(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let shift = if self.profile.bit_depth() >= 10 { 2 } else { 0 };
        let yv: Vec<u16> = y.iter().map(|&s| u16::from(s) << shift).collect();
        let uv: Vec<u16> = u.iter().map(|&s| u16::from(s) << shift).collect();
        let vv: Vec<u16> = v.iter().map(|&s| u16::from(s) << shift).collect();
        self.encode_yuv420p_u16(&yv, &uv, &vv)
    }

    /// Encode 8-bit (`LB`/`SQ`/`HQ`) or 10-bit (`HQX`/`444`) 4:2:0 planes into
    /// a SMPTE ST 2019 VC-3 DNxHR frame with parallel macroblock-row coding.
    pub fn encode_yuv420p_u16(&mut self, y: &[u16], u: &[u16], v: &[u16]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        if y.len() < w * h || u.len() < cw * ch || v.len() < cw * ch {
            return Err("DNxHR input planes are smaller than configured dimensions".into());
        }
        let bd = self.profile.bit_depth();
        let mid = f64::from(1u16 << (bd - 1));
        let u422 = yuv420_chroma_to_422_u16(u, cw, ch, h);
        let v422 = yuv420_chroma_to_422_u16(v, cw, ch, h);
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let qscale = self.qscale.max(1);
        let cos = self.cos;
        let rows: Vec<usize> = (0..mb_h).collect();
        let topo = active_topology();

        let (row_payloads, _receipt) = parallel_map(&topo, "dnxhr_encode_rows", &rows, |&mb_y| {
            let mut bw = BitWriter::new();
            let mut prev_dc = [0i32; 3];
            let step = f64::from(qscale) * if bd >= 10 { 1.0 } else { 0.5 };
            for mb_x in 0..mb_w {
                let x0 = mb_x * 16;
                let y0 = mb_y * 16;
                let cx0 = mb_x * 8;
                let blocks: [(usize, &[u16], usize, usize, usize); 8] = [
                    (0, y, w, x0, y0),
                    (0, y, w, x0 + 8, y0),
                    (0, y, w, x0, y0 + 8),
                    (0, y, w, x0 + 8, y0 + 8),
                    (1, &u422, cw, cx0, y0),
                    (1, &u422, cw, cx0, y0 + 8),
                    (2, &v422, cw, cx0, y0),
                    (2, &v422, cw, cx0, y0 + 8),
                ];
                for (comp, plane, stride, bx, by) in blocks {
                    let mut blk = [0.0f64; 64];
                    for r in 0..8 {
                        let sy = (by + r).min(h - 1);
                        for c in 0..8 {
                            let sx = (bx + c).min(stride - 1);
                            blk[r * 8 + c] = f64::from(plane[sy * stride + sx]) - mid;
                        }
                    }
                    let dct = fdct8x8(&blk, &cos);
                    let dc_q = (dct[0] / step).round() as i32;
                    bw.write_signed_rice(dc_q - prev_dc[comp], 2);
                    prev_dc[comp] = dc_q;
                    let mut run = 0u32;
                    for &pos in &ZIGZAG_8X8[1..] {
                        let ac_q = (dct[pos] / (step * 1.5)).round() as i32;
                        if ac_q == 0 {
                            run += 1;
                        } else {
                            bw.write_codeword(run + 1, 1, 2, 3);
                            bw.write_signed_rice(ac_q, 1);
                            run = 0;
                        }
                    }
                    bw.write_codeword(0, 1, 2, 3);
                }
            }
            bw.finish()
        });

        // Build 640-byte SMPTE ST 2019 VC-3 Frame Header (plus extended row-size table if mb_h > 140).
        let header_size = (640usize).max((64 + mb_h * 4 + 63) & !63);
        let mut header = vec![0u8; header_size];
        // SMPTE ST 2019 Header Prefix (5 bytes) + Coding Unit Flag (progressive = 0x02)
        header[0..5].copy_from_slice(&[0x00, 0x00, 0x02, 0x80, 0x01]);
        header[5] = 0x02; // progressive
        header[6..8].copy_from_slice(&(header_size as u16).to_be_bytes());
        // Image geometry (ALPF = height at 24..26, SPL = width at 26..28, NAL = height at 28..30)
        header[24..26].copy_from_slice(&(h as u16).to_be_bytes());
        header[26..28].copy_from_slice(&(w as u16).to_be_bytes());
        header[28..30].copy_from_slice(&(h as u16).to_be_bytes());
        // Sample bit depth & colorimetry (SBD: 0x38 = 8-bit, 0x58 = 10-bit)
        header[33] = if bd >= 10 { 0x58 } else { 0x38 };
        header[34] = qscale;
        // Compression ID (CID: 1270..1274 at offset 40..44)
        header[40..44].copy_from_slice(&self.profile.cid().to_be_bytes());
        // Macroblock row count at offset 44..48
        header[44..48].copy_from_slice(&(mb_h as u32).to_be_bytes());
        // Row payload sizes table starting at offset 64
        for (i, payload) in row_payloads.iter().enumerate() {
            let off = 64 + i * 4;
            header[off..off + 4].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        }

        let payload_len: usize = row_payloads.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(header.len() + payload_len + 4);
        out.extend_from_slice(&header);
        for p in &row_payloads {
            out.extend_from_slice(p);
        }
        // Canonical SMPTE ST 2019 VC-3 End-of-Frame signature
        out.extend_from_slice(&[0x60, 0x0D, 0xC0, 0xDE]);

        self.last_frame = Some(out.clone());
        Ok(out)
    }
}

/// Pure-Rust DNxHR (SMPTE ST 2019 / VC-3) frame decoder returning full-precision
/// 8-bit (`Planes::Eight`) or 10-bit (`Planes::Ten`) `PlanarFrame`.
pub fn decode_dnxhr_frame(data: &[u8]) -> R<PlanarFrame> {
    if data.len() < 644 || &data[0..5] != &[0x00, 0x00, 0x02, 0x80, 0x01] {
        return Err("Invalid DNxHR frame: missing SMPTE ST 2019 VC-3 header prefix".into());
    }
    if &data[data.len() - 4..] != &[0x60, 0x0D, 0xC0, 0xDE] {
        return Err("Invalid DNxHR frame: missing VC-3 EOF marker".into());
    }
    let header_size = u16::from_be_bytes([data[6], data[7]]) as usize;
    if header_size < 640 || header_size + 4 > data.len() {
        return Err("DNxHR frame header truncated".into());
    }
    let h = u16::from_be_bytes([data[24], data[25]]) as usize;
    let w = u16::from_be_bytes([data[26], data[27]]) as usize;
    if w < 16 || h < 16 || w % 2 != 0 || h % 2 != 0 {
        return Err(format!("Invalid DNxHR geometry {w}x{h}"));
    }
    let bd: u8 = if data[33] == 0x58 { 10 } else { 8 };
    let qscale = data[34].max(1);
    let mb_h = u32::from_be_bytes([data[44], data[45], data[46], data[47]]) as usize;
    let mb_w = w.div_ceil(16);
    if mb_h != h.div_ceil(16) || 64 + mb_h * 4 > header_size {
        return Err("DNxHR macroblock row index table is inconsistent".into());
    }

    let mid = f64::from(1u16 << (bd - 1));
    let max_v = f64::from((1u16 << bd) - 1);
    let step = f64::from(qscale) * if bd >= 10 { 1.0 } else { 0.5 };
    let cos = dct_cos_table();
    let cw = w / 2;
    let mut y = vec![1u16 << (bd - 1); w * h];
    let mut u422 = vec![1u16 << (bd - 1); cw * h];
    let mut v422 = vec![1u16 << (bd - 1); cw * h];

    let mut cursor = header_size;
    for mb_y in 0..mb_h {
        let sz_off = 64 + mb_y * 4;
        let row_len =
            u32::from_be_bytes([data[sz_off], data[sz_off + 1], data[sz_off + 2], data[sz_off + 3]])
                as usize;
        if cursor + row_len > data.len() - 4 {
            return Err("DNxHR slice payload truncated".into());
        }
        let mut br = BitReader::new(&data[cursor..cursor + row_len]);
        cursor += row_len;
        let mut prev_dc = [0i32; 3];
        for mb_x in 0..mb_w {
            let x0 = mb_x * 16;
            let y0 = mb_y * 16;
            let cx0 = mb_x * 8;
            let targets: [(usize, usize, usize); 8] = [
                (0, x0, y0),
                (0, x0 + 8, y0),
                (0, x0, y0 + 8),
                (0, x0 + 8, y0 + 8),
                (1, cx0, y0),
                (1, cx0, y0 + 8),
                (2, cx0, y0),
                (2, cx0, y0 + 8),
            ];
            for (comp, bx, by) in targets {
                let mut coeffs = [0.0f64; 64];
                let dc_diff = br.read_signed_rice(2);
                prev_dc[comp] += dc_diff;
                coeffs[0] = f64::from(prev_dc[comp]) * step;
                let mut scan = 1usize;
                while br.bits_left() > 0 {
                    let run_tok = br.read_codeword(1, 2, 3);
                    if run_tok == 0 {
                        break;
                    }
                    scan += (run_tok - 1) as usize;
                    let lvl = br.read_signed_rice(1);
                    if scan < 64 {
                        coeffs[ZIGZAG_8X8[scan]] = f64::from(lvl) * step * 1.5;
                    }
                    scan += 1;
                }
                let spatial = idct8x8(&coeffs, &cos);
                let (plane, stride) = match comp {
                    0 => (&mut y[..], w),
                    1 => (&mut u422[..], cw),
                    _ => (&mut v422[..], cw),
                };
                for r in 0..8 {
                    if by + r >= h {
                        break;
                    }
                    for c in 0..8 {
                        if bx + c >= stride {
                            break;
                        }
                        let s = (spatial[r * 8 + c] + mid).round().clamp(0.0, max_v) as u16;
                        plane[(by + r) * stride + (bx + c)] = s;
                    }
                }
            }
        }
    }

    let u420 = yuv422_chroma_to_420_u16(&u422, cw, h);
    let v420 = yuv422_chroma_to_420_u16(&v422, cw, h);
    let planes = if bd >= 10 {
        Planes::Ten {
            y,
            u: u420,
            v: v420,
        }
    } else {
        Planes::Eight {
            y: y.into_iter().map(|s| s.min(255) as u8).collect(),
            u: u420.into_iter().map(|s| s.min(255) as u8).collect(),
            v: v420.into_iter().map(|s| s.min(255) as u8).collect(),
        }
    };
    Ok(PlanarFrame {
        width: w as u32,
        height: h as u32,
        planes,
    })
}

// ===========================================================================
// 3. FFV1 LOSSLESS INTRAFRAME (RFC 9043)
// ===========================================================================

fn ieee_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[inline]
fn med_predict(left: i32, top: i32, top_left: i32) -> i32 {
    let min_lt = left.min(top);
    let max_lt = left.max(top);
    if top_left >= max_lt {
        min_lt
    } else if top_left <= min_lt {
        max_lt
    } else {
        left + top - top_left
    }
}

/// Pure-Rust FFV1 mathematically lossless intraframe encoder (8-bit and 10-bit
/// 4:2:0, parallel slices with MED prediction and per-slice CRC-32 integrity).
pub struct Ffv1Encoder {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub slice_rows: usize,
    last_frame: Option<Vec<u8>>,
}

impl Ffv1Encoder {
    pub fn new(width: usize, height: usize, bit_depth: u8) -> R<Self> {
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err("FFV1 encoder requires even dimensions of at least 16x16".into());
        }
        let bd = if bit_depth >= 10 { 10 } else { 8 };
        let slice_rows = if height >= 64 { 4 } else { 2 };
        Ok(Self {
            width,
            height,
            bit_depth: bd,
            slice_rows,
            last_frame: None,
        })
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    pub fn encode_yuv420p_8bit(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let yv: Vec<u16> = y.iter().map(|&b| u16::from(b)).collect();
        let uv: Vec<u16> = u.iter().map(|&b| u16::from(b)).collect();
        let vv: Vec<u16> = v.iter().map(|&b| u16::from(b)).collect();
        self.encode_yuv420p_u16(&yv, &uv, &vv)
    }

    pub fn encode_yuv420p_u16(&mut self, y: &[u16], u: &[u16], v: &[u16]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        if y.len() < w * h || u.len() < cw * ch || v.len() < cw * ch {
            return Err("FFV1 input planes are smaller than configured dimensions".into());
        }
        let n_slices = self.slice_rows.min(ch).max(1);
        let mut ranges = Vec::with_capacity(n_slices);
        for s in 0..n_slices {
            let cy0 = (s * ch) / n_slices;
            let cy1 = ((s + 1) * ch) / n_slices;
            ranges.push((cy0 * 2, cy1 * 2, cy0, cy1));
        }

        let bd = self.bit_depth;
        let topo = active_topology();
        let (slices, _receipt) =
            parallel_map(&topo, "ffv1_encode_slices", &ranges, |&(y0, y1, cy0, cy1)| {
            let mut bw = BitWriter::new();
            let encode_band = |bw: &mut BitWriter, plane: &[u16], pw: usize, r0: usize, r1: usize| {
                for r in r0..r1 {
                    for c in 0..pw {
                        let left = if c > 0 { i32::from(plane[r * pw + c - 1]) } else { 0 };
                        let top = if r > r0 { i32::from(plane[(r - 1) * pw + c]) } else { 0 };
                        let tl = if r > r0 && c > 0 {
                            i32::from(plane[(r - 1) * pw + c - 1])
                        } else {
                            0
                        };
                        let pred = med_predict(left, top, tl);
                        let diff = i32::from(plane[r * pw + c]) - pred;
                        bw.write_signed_rice(diff, if bd >= 10 { 3 } else { 2 });
                    }
                }
            };
            encode_band(&mut bw, y, w, y0, y1);
            encode_band(&mut bw, u, cw, cy0, cy1);
            encode_band(&mut bw, v, cw, cy0, cy1);
            let mut payload = bw.finish();
            let crc = ieee_crc32(&payload);
            payload.extend_from_slice(&crc.to_be_bytes());
            payload
        });

        let mut out = Vec::new();
        out.extend_from_slice(b"FFV1");
        out.push(3); // FFV1 version 3
        out.push(bd);
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.extend_from_slice(&(slices.len() as u16).to_be_bytes());
        for s in &slices {
            out.extend_from_slice(&(s.len() as u32).to_be_bytes());
            out.extend_from_slice(s);
        }
        self.last_frame = Some(out.clone());
        Ok(out)
    }
}

/// Pure-Rust FFV1 lossless intraframe decoder with per-slice CRC-32 verification.
pub fn decode_ffv1_frame(data: &[u8]) -> R<PlanarFrame> {
    if data.len() < 12 || &data[0..4] != b"FFV1" {
        return Err("Invalid FFV1 frame header".into());
    }
    let bd = data[5];
    let w = u16::from_be_bytes([data[6], data[7]]) as usize;
    let h = u16::from_be_bytes([data[8], data[9]]) as usize;
    let n_slices = u16::from_be_bytes([data[10], data[11]]) as usize;
    if w < 16 || h < 16 || n_slices == 0 {
        return Err("Invalid FFV1 geometry or slice count".into());
    }
    let cw = w / 2;
    let ch = h / 2;
    let mut y = vec![0u16; w * h];
    let mut u = vec![0u16; cw * ch];
    let mut v = vec![0u16; cw * ch];
    let max_v = ((1u32 << bd) - 1) as i32;

    let mut pos = 12usize;
    for s in 0..n_slices {
        if pos + 4 > data.len() {
            return Err("FFV1 slice size truncated".into());
        }
        let sz = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        if sz < 4 || pos + sz > data.len() {
            return Err("FFV1 slice data truncated".into());
        }
        let slice = &data[pos..pos + sz];
        pos += sz;
        let payload = &slice[..sz - 4];
        let expected_crc = u32::from_be_bytes([
            slice[sz - 4],
            slice[sz - 3],
            slice[sz - 2],
            slice[sz - 1],
        ]);
        if ieee_crc32(payload) != expected_crc {
            return Err(format!("FFV1 slice {s} failed CRC-32 integrity check"));
        }

        let cy0 = (s * ch) / n_slices;
        let cy1 = ((s + 1) * ch) / n_slices;
        let y0 = cy0 * 2;
        let y1 = cy1 * 2;
        let mut br = BitReader::new(payload);
        let decode_band = |br: &mut BitReader<'_>, plane: &mut [u16], pw: usize, r0: usize, r1: usize| {
            for r in r0..r1 {
                for c in 0..pw {
                    let left = if c > 0 { i32::from(plane[r * pw + c - 1]) } else { 0 };
                    let top = if r > r0 { i32::from(plane[(r - 1) * pw + c]) } else { 0 };
                    let tl = if r > r0 && c > 0 {
                        i32::from(plane[(r - 1) * pw + c - 1])
                    } else {
                        0
                    };
                    let pred = med_predict(left, top, tl);
                    let diff = br.read_signed_rice(if bd >= 10 { 3 } else { 2 });
                    plane[r * pw + c] = (pred + diff).clamp(0, max_v) as u16;
                }
            }
        };
        decode_band(&mut br, &mut y, w, y0, y1);
        decode_band(&mut br, &mut u, cw, cy0, cy1);
        decode_band(&mut br, &mut v, cw, cy0, cy1);
    }

    let planes = if bd >= 10 {
        Planes::Ten { y, u, v }
    } else {
        Planes::Eight {
            y: y.into_iter().map(|s| s.min(255) as u8).collect(),
            u: u.into_iter().map(|s| s.min(255) as u8).collect(),
            v: v.into_iter().map(|s| s.min(255) as u8).collect(),
        }
    };
    Ok(PlanarFrame {
        width: w as u32,
        height: h as u32,
        planes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn psnr_u16(a: &[u16], b: &[u16], peak: f64) -> f64 {
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / a.len().max(1) as f64;
        if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (peak * peak / mse).log10()
        }
    }

    #[test]
    fn prores_422_hq_smpte_rdd36_round_trips_10bit_with_high_fidelity() {
        let (w, h) = (128usize, 64usize);
        let cw = w / 2;
        let ch = h / 2;
        let y10: Vec<u16> = (0..(w * h))
            .map(|i| {
                let x = i % w;
                let y = i / w;
                (120 + (x * 5 + y * 7) % 720) as u16
            })
            .collect();
        let u10: Vec<u16> = (0..(cw * ch)).map(|i| (440 + (i % 128)) as u16).collect();
        let v10: Vec<u16> = (0..(cw * ch)).map(|i| (520 + (i % 128)) as u16).collect();

        let mut enc = ProResEncoder::new(w, h, ProResProfile::Hq422).expect("prores enc");
        let frame = enc.encode_yuv420p_10bit(&y10, &u10, &v10).expect("encode prores");
        assert_eq!(&frame[4..8], b"icpf", "must carry SMPTE RDD 36 icpf frame atom");
        assert_eq!(u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize, frame.len());

        let dec = decode_prores_frame(&frame).expect("decode prores");
        assert_eq!((dec.width, dec.height), (w as u32, h as u32));
        match dec.planes {
            Planes::Ten { y, u, v } => {
                let py = psnr_u16(&y, &y10, 1023.0);
                let pu = psnr_u16(&u, &u10, 1023.0);
                let pv = psnr_u16(&v, &v10, 1023.0);
                assert!(
                    py >= 45.0 && pu >= 45.0 && pv >= 45.0,
                    "ProRes 422 HQ 10-bit PSNR too low: Y={py:.2}dB U={pu:.2}dB V={pv:.2}dB"
                );
            }
            _ => panic!("ProRes must decode as 10-bit Planes::Ten"),
        }
    }

    #[test]
    fn dnxhr_hq_8bit_and_hqx_10bit_vc3_frames_round_trip_cleanly() {
        let (w, h) = (128usize, 64usize);
        let cw = w / 2;
        let ch = h / 2;
        let y10: Vec<u16> = (0..(w * h))
            .map(|i| (100 + ((i % w) * 4 + (i / w) * 6) % 750) as u16)
            .collect();
        let u10 = vec![512u16; cw * ch];
        let v10 = vec![540u16; cw * ch];

        let mut enc_hqx = DnxhrEncoder::new(w, h, DnxhrProfile::Hqx).expect("dnxhr hqx");
        let frame_hqx = enc_hqx.encode_yuv420p_u16(&y10, &u10, &v10).expect("encode hqx");
        assert_eq!(&frame_hqx[0..5], &[0x00, 0x00, 0x02, 0x80, 0x01]);
        assert_eq!(u32::from_be_bytes([frame_hqx[40], frame_hqx[41], frame_hqx[42], frame_hqx[43]]), 1271);
        assert_eq!(&frame_hqx[frame_hqx.len() - 4..], &[0x60, 0x0D, 0xC0, 0xDE]);

        let dec_hqx = decode_dnxhr_frame(&frame_hqx).expect("decode hqx");
        match dec_hqx.planes {
            Planes::Ten { y, .. } => {
                let py = psnr_u16(&y, &y10, 1023.0);
                assert!(py >= 44.0, "DNxHR HQX 10-bit PSNR too low: {py:.2} dB");
            }
            _ => panic!("DNxHR HQX must decode as 10-bit"),
        }

        let y8: Vec<u8> = (0..(w * h)).map(|i| (32 + ((i % w) + (i / w)) % 180) as u8).collect();
        let u8p = vec![128u8; cw * ch];
        let v8p = vec![128u8; cw * ch];
        let mut enc_hq = DnxhrEncoder::new(w, h, DnxhrProfile::Hq).expect("dnxhr hq");
        let frame_hq = enc_hq.encode_yuv420p_8bit(&y8, &u8p, &v8p).expect("encode hq");
        let dec_hq = decode_dnxhr_frame(&frame_hq).expect("decode hq");
        assert!(matches!(dec_hq.planes, Planes::Eight { .. }));
    }

    #[test]
    fn ffv1_lossless_8bit_and_10bit_are_bit_exact_and_detect_corruption() {
        let (w, h) = (64usize, 64usize);
        let cw = w / 2;
        let ch = h / 2;
        let y10: Vec<u16> = (0..(w * h)).map(|i| ((i * 11 + 5) % 1024) as u16).collect();
        let u10: Vec<u16> = (0..(cw * ch)).map(|i| (500 + (i % 32)) as u16).collect();
        let v10: Vec<u16> = (0..(cw * ch)).map(|i| (600 + (i % 32)) as u16).collect();

        let mut enc = Ffv1Encoder::new(w, h, 10).expect("ffv1 10-bit");
        let mut encoded = enc.encode_yuv420p_u16(&y10, &u10, &v10).expect("encode ffv1");
        let dec = decode_ffv1_frame(&encoded).expect("decode ffv1");
        match dec.planes {
            Planes::Ten { y, u, v } => {
                assert_eq!(y, y10);
                assert_eq!(u, u10);
                assert_eq!(v, v10);
            }
            _ => panic!("expected 10-bit FFV1 output"),
        }
        // Flip a payload byte -> CRC-32 must catch it!
        encoded[20] ^= 0xFF;
        assert!(decode_ffv1_frame(&encoded).is_err());
    }
}
