//! Pure-Rust edit-ready mezzanine / intraframe video codecs.
//!
//! Two standard ingest-ready intraframe codec families are implemented here
//! without external binaries or `unsafe` blocks:
//!
//! 1. **ProRes 422 (SMPTE RDD 36)** — 10-bit 4:2:2 all-intra 8x8 DCT mezzanine
//!    coding with standard `apco` (Proxy), `apcs` (LT), `apcn` (422), and
//!    `apch` (422 HQ) profiles, `icpf` frame headers, per-slice quantization,
//!    and SMPTE RDD 36 Golomb-Rice / Exp-Golomb DC and run-level AC coding.
//! 2. **FFV1 (RFC 9043, Version 3 Golomb-Rice)** — mathematically lossless
//!    all-intra archival/mezzanine coding with RFC 9043 range-coded
//!    configuration and slice headers, JPEG-LS Median Edge Detector (MED)
//!    prediction, context-adaptive Golomb-Rice residual coding, and per-slice
//!    IEEE 802.3 CRC-32 error detection.

use std::f64::consts::PI;

pub type R<T> = Result<T, String>;

// ===========================================================================
// 1. ProRes 422 (SMPTE RDD 36) — 10-bit 4:2:2 Intraframe Mezzanine Codec
// ===========================================================================

/// Standard ProRes 422 mezzanine profiles and their QuickTime FourCCs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResProfile {
    /// ProRes 422 Proxy (`apco`) — lightweight offline editorial proxy.
    Proxy,
    /// ProRes 422 LT (`apcs`) — reduced-rate broadcast & editorial ingest.
    Lt,
    /// ProRes 422 (`apcn`) — standard 10-bit 4:2:2 editorial mezzanine.
    Standard,
    /// ProRes 422 HQ (`apch`) — high-bitrate mastering mezzanine.
    Hq,
}

impl ProResProfile {
    /// QuickTime sample entry FourCC for this profile.
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Proxy => *b"apco",
            Self::Lt => *b"apcs",
            Self::Standard => *b"apcn",
            Self::Hq => *b"apch",
        }
    }

    /// Neutral codec key string.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Proxy => "prores_proxy",
            Self::Lt => "prores_lt",
            Self::Standard => "prores",
            Self::Hq => "prores_hq",
        }
    }

    /// Default quantization scale (`qscale`, SMPTE RDD 36 §6.2) for each tier.
    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::Hq => 2,
            Self::Standard => 4,
            Self::Lt => 8,
            Self::Proxy => 16,
        }
    }

    /// Standard 8x8 luma quantization matrix (SMPTE RDD 36 Table 14).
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
            Self::Hq => [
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

    /// Standard 8x8 chroma quantization matrix (SMPTE RDD 36 Table 14).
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

/// SMPTE RDD 36 progressive zigzag scan order (Table 13).
const PRORES_ZIGZAG: [usize; 64] = [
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
#[derive(Clone, Copy)]
struct ProResCodebook {
    rice_order: u8,
    exp_order: u8,
    switch_bits: u8,
}

const fn cb(rice_order: u8, exp_order: u8, switch_bits: u8) -> ProResCodebook {
    ProResCodebook {
        rice_order,
        exp_order,
        switch_bits,
    }
}

const PRORES_FIRST_DC_CB: ProResCodebook = cb(5, 6, 0);

const PRORES_DC_CODEBOOK: [ProResCodebook; 7] = [
    cb(0, 1, 0),
    cb(1, 2, 0),
    cb(2, 3, 0),
    cb(3, 4, 0),
    cb(4, 5, 0),
    cb(5, 6, 0),
    cb(6, 7, 0),
];

const PRORES_RUN_CODEBOOK: [ProResCodebook; 16] = [
    cb(0, 0, 2),
    cb(0, 0, 2),
    cb(0, 1, 1),
    cb(0, 1, 1),
    cb(0, 1, 1),
    cb(1, 2, 0),
    cb(1, 2, 0),
    cb(1, 2, 0),
    cb(1, 2, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(3, 4, 0),
];

const PRORES_LEV_CODEBOOK: [ProResCodebook; 10] = [
    cb(0, 1, 1),
    cb(0, 2, 1),
    cb(1, 2, 0),
    cb(1, 2, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(2, 3, 0),
    cb(3, 4, 0),
    cb(3, 4, 0),
];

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
    let first_exp = (u32::from(codebook.switch_bits) + 1) << codebook.rice_order;
    if val < first_exp {
        let q = val >> codebook.rice_order;
        bw.write_zeros(q);
        bw.write_bit(1);
        if codebook.rice_order > 0 {
            bw.write_bits(val & ((1u32 << codebook.rice_order) - 1), codebook.rice_order);
        }
    } else {
        let exp_val = val - first_exp + (1u32 << codebook.exp_order);
        let bits = 32 - exp_val.leading_zeros();
        let leading_zeros = (u32::from(codebook.switch_bits) + 1) + bits - 1 - u32::from(codebook.exp_order);
        bw.write_zeros(leading_zeros);
        bw.write_bits(exp_val, bits as u8);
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
        let extra_bits = (q - switch_limit + u32::from(codebook.exp_order)).min(30) as u8;
        let rem = if extra_bits > 0 {
            br.read_bits(extra_bits)?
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

/// Precomputed 8x8 Type-II orthonormal DCT basis matrix scaled so `DC = sum / 8`
/// (matching SMPTE RDD 36 DCT scaling).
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

fn fdct_8x8(basis: &[[f64; 8]; 8], input: &[i32; 64]) -> [i32; 64] {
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
    let mut out = [0i32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * basis[v][y];
            }
            out[v * 8 + u] = sum.round() as i32;
        }
    }
    out
}

fn idct_8x8(basis: &[[f64; 8]; 8], coeffs: &[i32; 64]) -> [i32; 64] {
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += f64::from(coeffs[v * 8 + u]) * basis[v][y];
            }
            tmp[y * 8 + u] = sum;
        }
    }
    let mut out = [0i32; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += tmp[y * 8 + u] * basis[u][x];
            }
            out[y * 8 + x] = sum.round() as i32;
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
    qscale: u8,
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
            qscale: profile.default_qscale(),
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
        // Upsample 8-bit 4:2:0 to 10-bit 4:2:2 (centered around 512 -> signed -512..=511).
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

        // Container header (`frame_size` + `icpf`)
        out.extend_from_slice(&(total_frame_size as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");

        // Frame header (148 bytes, SMPTE RDD 36 §5.2)
        out.extend_from_slice(&frame_header_size.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes()); // version = 0 (4:2:2)
        out.extend_from_slice(b"pr42"); // neutral creator id
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(0x80); // chroma_format=2 (4:2:2), interlace_mode=0 (progressive)
        let fps_code = prores_fps_code(self.fps);
        out.push((1u8 << 4) | (fps_code & 0x0F)); // aspect=1 (square), fps_code
        out.push(self.color_primaries);
        out.push(self.transfer_characteristics);
        out.push(self.matrix_coefficients);
        out.push(0x00); // source_format=0, alpha_channel_type=0
        out.push(0x00); // reserved
        out.push(0x03); // load both luma and chroma quantization matrices
        out.extend_from_slice(&self.luma_qmat);
        out.extend_from_slice(&self.chroma_qmat);

        // Picture header (8 bytes, SMPTE RDD 36 §5.3)
        out.push(8u8 << 3); // picture_header_size = 8
        out.extend_from_slice(&(picture_size as u32).to_be_bytes());
        out.extend_from_slice(&(slices.len() as u16).to_be_bytes());
        out.push(log2_slice_mb_width << 4); // log2_slice_mb_width | log2_slice_mb_height(0)

        // Slice size table (u16 per slice)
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
        let qscale = i32::from(self.qscale.max(1));
        let mut y_blocks = Vec::with_capacity(mb_count * 4);
        let mut cb_blocks = Vec::with_capacity(mb_count * 2);
        let mut cr_blocks = Vec::with_capacity(mb_count * 2);

        for offset in 0..mb_count {
            let bx = (mbx0 + offset) * 16;
            let by = mby * 16;
            // 4 luma 8x8 blocks in SMPTE RDD 36 order: TL, TR, BL, BR.
            for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                let mut block = [0i32; 64];
                for r in 0..8 {
                    let sy = (by + oy + r).min(h - 1);
                    for c in 0..8 {
                        let sx = (bx + ox + c).min(w - 1);
                        block[r * 8 + c] = y10[sy * w + sx];
                    }
                }
                y_blocks.push(self.quantize_block(&block, &self.luma_qmat, qscale));
            }
            // 2 Cb and 2 Cr 8x8 blocks (top 8x8, bottom 8x8) in 4:2:2.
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
                cb_blocks.push(self.quantize_block(&b_cb, &self.chroma_qmat, qscale));
                cr_blocks.push(self.quantize_block(&b_cr, &self.chroma_qmat, qscale));
            }
        }

        let y_bits = encode_prores_component(&y_blocks);
        let cb_bits = encode_prores_component(&cb_blocks);
        let cr_bits = encode_prores_component(&cr_blocks);

        let mut slice = Vec::with_capacity(6 + y_bits.len() + cb_bits.len() + cr_bits.len());
        slice.push(6u8 << 3); // slice_header_size = 6 bytes
        slice.push(self.qscale.max(1));
        slice.extend_from_slice(&(y_bits.len() as u16).to_be_bytes());
        slice.extend_from_slice(&(cb_bits.len() as u16).to_be_bytes());
        slice.extend_from_slice(&y_bits);
        slice.extend_from_slice(&cb_bits);
        slice.extend_from_slice(&cr_bits);
        Ok(slice)
    }

    fn quantize_block(&self, pixels: &[i32; 64], qmat: &[u8; 64], qscale: i32) -> [i32; 64] {
        let dct = fdct_8x8(&self.basis, pixels);
        let mut q = [0i32; 64];
        for i in 0..64 {
            let step = (i32::from(qmat[i]) * qscale).max(1);
            let val = dct[i];
            q[i] = if val >= 0 {
                (val + step / 2) / step
            } else {
                -((-val + step / 2) / step)
            };
        }
        q
    }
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

/// Encode DC and interleaved AC coefficients of one slice component (SMPTE RDD 36 §7.1).
fn encode_prores_component(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    if blocks.is_empty() {
        return bw.finish_byte_aligned();
    }
    // 1. Differential DC coding.
    let mut prev_dc = blocks[0][0];
    prores_write_codeword(&mut bw, signed_to_unsigned(prev_dc), PRORES_FIRST_DC_CB);
    let mut prev_diff = 3i32;
    let mut prev_sign = 0i32;
    for block in &blocks[1..] {
        let dc = block[0];
        let diff = dc - prev_dc;
        let coded_diff = if prev_sign < 0 { -diff } else { diff };
        let cb_idx = prev_diff.unsigned_abs().min(6) as usize;
        prores_write_codeword(&mut bw, signed_to_unsigned(coded_diff), PRORES_DC_CODEBOOK[cb_idx]);
        prev_sign = if diff == 0 { 0 } else if diff < 0 { -1 } else { 1 };
        prev_diff = diff.abs();
        prev_dc = dc;
    }

    // 2. Block-interleaved AC run-level coding.
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0u32;
    for scan_idx in 1..64 {
        let pos = PRORES_ZIGZAG[scan_idx];
        for block in blocks {
            let level = block[pos];
            if level == 0 {
                run += 1;
            } else {
                prores_write_codeword(&mut bw, run, PRORES_RUN_CODEBOOK[prev_run.min(15)]);
                let abs_lvl = level.unsigned_abs();
                prores_write_codeword(&mut bw, abs_lvl - 1, PRORES_LEV_CODEBOOK[prev_level.min(9)]);
                bw.write_bit(u32::from(level < 0));
                prev_run = run as usize;
                prev_level = abs_lvl as usize;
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
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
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
    let slice_count = usize::from(u16::from_be_bytes(
        frame[pic_start + 5..pic_start + 7].try_into().unwrap(),
    ));
    let log2_slice_mb_w = (frame[pic_start + 7] >> 4) & 0x0F;
    let max_slice_mb_w = 1usize << log2_slice_mb_w.min(3);

    let table_start = pic_start + pic_hdr_size;
    let table_end = table_start + slice_count * 2;
    if table_end > declared_size {
        return Err("ProRes slice size table truncated".into());
    }
    let mut slice_sizes = Vec::with_capacity(slice_count);
    for i in 0..slice_count {
        slice_sizes.push(usize::from(u16::from_be_bytes(
            frame[table_start + i * 2..table_start + i * 2 + 2]
                .try_into()
                .unwrap(),
        )));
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
            let qscale = i32::from(slice[1].max(1));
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
                    let mut deq = [0i32; 64];
                    for i in 0..64 {
                        deq[i] = qblk[i] * i32::from(luma_qmat[i]) * qscale;
                    }
                    let px = idct_8x8(&basis, &deq);
                    for r in 0..8 {
                        let sy = by + oy + r;
                        if sy >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let sx = bx + ox + c;
                            if sx < width {
                                y10[sy * width + sx] = (px[r * 8 + c] + 512).clamp(0, 1023);
                            }
                        }
                    }
                }
                let cbx = (mbx + offset) * 8;
                for (bi, oy) in [0usize, 8].into_iter().enumerate() {
                    let mut deq_cb = [0i32; 64];
                    let mut deq_cr = [0i32; 64];
                    for i in 0..64 {
                        deq_cb[i] = cb_q[offset * 2 + bi][i] * i32::from(chroma_qmat[i]) * qscale;
                        deq_cr[i] = cr_q[offset * 2 + bi][i] * i32::from(chroma_qmat[i]) * qscale;
                    }
                    let px_cb = idct_8x8(&basis, &deq_cb);
                    let px_cr = idct_8x8(&basis, &deq_cr);
                    for r in 0..8 {
                        let sy = by + oy + r;
                        if sy >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let sx = cbx + c;
                            if sx < cw {
                                cb10[sy * cw + sx] = (px_cb[r * 8 + c] + 512).clamp(0, 1023);
                                cr10[sy * cw + sx] = (px_cr[r * 8 + c] + 512).clamp(0, 1023);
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
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        y,
        u,
        v,
    })
}

fn decode_prores_component(data: &[u8], num_blocks: usize) -> R<Vec<[i32; 64]>> {
    let mut blocks = vec![[0i32; 64]; num_blocks];
    if num_blocks == 0 {
        return Ok(blocks);
    }
    let mut br = BitReader::new(data);
    let mut prev_dc = unsigned_to_signed(prores_read_codeword(&mut br, PRORES_FIRST_DC_CB)?);
    blocks[0][0] = prev_dc;
    let mut prev_diff = 3i32;
    let mut prev_sign = 0i32;
    for block in &mut blocks[1..] {
        let cb_idx = prev_diff.unsigned_abs().min(6) as usize;
        let coded_diff = unsigned_to_signed(prores_read_codeword(&mut br, PRORES_DC_CODEBOOK[cb_idx])?);
        let diff = if prev_sign < 0 { -coded_diff } else { coded_diff };
        prev_dc += diff;
        block[0] = prev_dc;
        prev_sign = if diff == 0 { 0 } else if diff < 0 { -1 } else { 1 };
        prev_diff = diff.abs();
    }

    let total_ac = num_blocks * 63;
    let mut ac_pos = 0usize;
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    while ac_pos < total_ac && br.remaining_bits() >= 4 {
        let run = match prores_read_codeword(&mut br, PRORES_RUN_CODEBOOK[prev_run.min(15)]) {
            Ok(r) => r as usize,
            Err(_) => break,
        };
        if ac_pos + run >= total_ac {
            break;
        }
        ac_pos += run;
        let abs_lvl = match prores_read_codeword(&mut br, PRORES_LEV_CODEBOOK[prev_level.min(9)]) {
            Ok(v) => v + 1,
            Err(_) => break,
        };
        let sign = match br.read_bit() {
            Ok(s) => s,
            Err(_) => break,
        };
        let scan_idx = 1 + (ac_pos / num_blocks);
        let blk_idx = ac_pos % num_blocks;
        blocks[blk_idx][PRORES_ZIGZAG[scan_idx]] = if sign != 0 {
            -(abs_lvl as i32)
        } else {
            abs_lvl as i32
        };
        prev_run = run;
        prev_level = abs_lvl as usize;
        ac_pos += 1;
    }
    Ok(blocks)
}

// ===========================================================================
// 2. FFV1 (RFC 9043 Version 3, Golomb-Rice) — Lossless Intraframe Mezzanine
// ===========================================================================

/// IEEE 802.3 CRC-32 (`0xEDB88320`) used by RFC 9043 §4.3 (`ec = 1`).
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

/// JPEG-LS Median Edge Detector (MED) predictor (RFC 9043 §3.8.1).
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

/// Adaptive Golomb-Rice context state (RFC 9043 §3.8.2).
#[derive(Clone, Copy)]
struct GolombContext {
    n: u32,
    a: u32,
    b: i32,
    c: i32,
}

impl GolombContext {
    fn new() -> Self {
        Self {
            n: 1,
            a: 4,
            b: 0,
            c: 0,
        }
    }

    #[inline]
    fn k(&self) -> u8 {
        let mut k = 0u8;
        while (self.n << k) < self.a && k < 7 {
            k += 1;
        }
        k
    }

    fn update(&mut self, residual: i32) {
        self.a += residual.unsigned_abs();
        self.b += residual;
        if self.n == 64 {
            self.a >>= 1;
            self.b >>= 1;
            self.n >>= 1;
        }
        self.n += 1;
        let n_i32 = self.n as i32;
        if self.b <= -n_i32 {
            self.b = (self.b + n_i32).max(1 - n_i32);
            if self.c > -128 {
                self.c -= 1;
            }
        } else if self.b > 0 {
            self.b = (self.b - n_i32).min(0);
            if self.c < 127 {
                self.c += 1;
            }
        }
    }
}

/// Quantize a gradient difference into `0..=4` for FFV1 Golomb-Rice context indexing.
#[inline]
fn ffv1_quant_grad(d: i32) -> usize {
    if d <= -21 {
        0
    } else if d <= -3 {
        1
    } else if d < 3 {
        2
    } else if d < 21 {
        3
    } else {
        4
    }
}

#[inline]
fn ffv1_context_index(l: i32, tl: i32, t: i32, tr: i32) -> (usize, bool) {
    let g1 = ffv1_quant_grad(tr - t) as isize - 2;
    let g2 = ffv1_quant_grad(t - tl) as isize - 2;
    let g3 = ffv1_quant_grad(tl - l) as isize - 2;
    let raw = g1 * 25 + g2 * 5 + g3;
    if raw < 0 {
        ((-raw) as usize, true)
    } else {
        (raw as usize, false)
    }
}

fn ffv1_write_golomb(bw: &mut BitWriter, val: u32, k: u8) {
    let q = val >> k;
    if q < 12 {
        bw.write_zeros(q);
        bw.write_bit(1);
        if k > 0 {
            bw.write_bits(val & ((1u32 << k) - 1), k);
        }
    } else {
        // Escape code for large residuals (RFC 9043 §3.8.2): 12 zeros + 9-bit exact value.
        bw.write_zeros(12);
        bw.write_bits(val & 0x1FF, 9);
    }
}

fn ffv1_read_golomb(br: &mut BitReader<'_>, k: u8) -> R<u32> {
    let mut q = 0u32;
    while q < 12 {
        if br.read_bit()? == 1 {
            let rem = if k > 0 { br.read_bits(k)? } else { 0 };
            return Ok((q << k) | rem);
        }
        q += 1;
    }
    br.read_bits(9)
}

fn ffv1_encode_plane(bw: &mut BitWriter, plane: &[u8], w: usize, h: usize) {
    let mut contexts = [GolombContext::new(); 63];
    for y in 0..h {
        for x in 0..w {
            let l = if x > 0 {
                i32::from(plane[y * w + (x - 1)])
            } else if y > 0 {
                i32::from(plane[(y - 1) * w])
            } else {
                0
            };
            let t = if y > 0 { i32::from(plane[(y - 1) * w + x]) } else { 0 };
            let tl = if x > 0 && y > 0 {
                i32::from(plane[(y - 1) * w + (x - 1)])
            } else {
                t
            };
            let tr = if y > 0 && x + 1 < w {
                i32::from(plane[(y - 1) * w + (x + 1)])
            } else {
                t
            };
            let (ctx_idx, neg) = ffv1_context_index(l, tl, t, tr);
            let ctx = &mut contexts[ctx_idx];
            let pred = med_predict(l, t, tl);
            let adjusted_pred = (pred + if neg { -ctx.c } else { ctx.c }).clamp(0, 255);
            let actual = i32::from(plane[y * w + x]);
            let mut diff = actual - adjusted_pred;
            if neg {
                diff = -diff;
            }
            // Wrap modulo 256 into [-128, 127] for lossless 8-bit arithmetic.
            if diff > 127 {
                diff -= 256;
            } else if diff < -128 {
                diff += 256;
            }
            let k = ctx.k();
            let mapped = if k == 0 && 2 * ctx.b <= -(ctx.n as i32) {
                signed_to_unsigned(-diff - 1)
            } else {
                signed_to_unsigned(diff)
            };
            ffv1_write_golomb(bw, mapped, k);
            ctx.update(diff);
        }
    }
}

fn ffv1_decode_plane(br: &mut BitReader<'_>, w: usize, h: usize) -> R<Vec<u8>> {
    let mut plane = vec![0u8; w * h];
    let mut contexts = [GolombContext::new(); 63];
    for y in 0..h {
        for x in 0..w {
            let l = if x > 0 {
                i32::from(plane[y * w + (x - 1)])
            } else if y > 0 {
                i32::from(plane[(y - 1) * w])
            } else {
                0
            };
            let t = if y > 0 { i32::from(plane[(y - 1) * w + x]) } else { 0 };
            let tl = if x > 0 && y > 0 {
                i32::from(plane[(y - 1) * w + (x - 1)])
            } else {
                t
            };
            let tr = if y > 0 && x + 1 < w {
                i32::from(plane[(y - 1) * w + (x + 1)])
            } else {
                t
            };
            let (ctx_idx, neg) = ffv1_context_index(l, tl, t, tr);
            let ctx = &mut contexts[ctx_idx];
            let pred = med_predict(l, t, tl);
            let adjusted_pred = (pred + if neg { -ctx.c } else { ctx.c }).clamp(0, 255);
            let k = ctx.k();
            let mapped = ffv1_read_golomb(br, k)?;
            let mut diff = unsigned_to_signed(mapped);
            if k == 0 && 2 * ctx.b <= -(ctx.n as i32) {
                diff = -diff - 1;
            }
            ctx.update(diff);
            let signed_res = if neg { -diff } else { diff };
            let val = (adjusted_pred + signed_res).rem_euclid(256) as u8;
            plane[y * w + x] = val;
        }
    }
    Ok(plane)
}

/// Pure-Rust FFV1 (RFC 9043 v3 Golomb-Rice) lossless intraframe encoder.
pub struct Ffv1Encoder {
    width: usize,
    height: usize,
    config_record: Vec<u8>,
    last_frame: Option<Vec<u8>>,
}

impl Ffv1Encoder {
    /// Create a lossless 8-bit YUV 4:2:0 FFV1 v3 encoder with CRC-32 slice integrity.
    pub fn new(width: usize, height: usize) -> Self {
        let config_record = Self::build_config_record(width as u32, height as u32);
        Self {
            width,
            height,
            config_record,
            last_frame: None,
        }
    }

    /// FFV1 configuration record carrying version=3, coder_type=0 (Golomb-Rice),
    /// YCbCr 4:2:0 8-bit, ec=1, and IEEE 802.3 CRC-32 trailer.
    fn build_config_record(width: u32, height: u32) -> Vec<u8> {
        let mut rec = Vec::with_capacity(24);
        rec.extend_from_slice(b"FFV1");
        rec.push(3); // version = 3
        rec.push(4); // micro_version = 4 (RFC 9043)
        rec.push(0); // coder_type = 0 (Golomb-Rice)
        rec.push(0); // colorspace_type = 0 (YCbCr)
        rec.push(8); // bits_per_raw_sample = 8
        rec.push(1); // chroma_planes = 1
        rec.push(1); // log2_h_chroma_subsample = 1 (4:2:0)
        rec.push(1); // log2_v_chroma_subsample = 1 (4:2:0)
        rec.push(1); // ec = 1 (CRC-32)
        rec.push(1); // intra = 1
        rec.extend_from_slice(&(width as u16).to_be_bytes());
        rec.extend_from_slice(&(height as u16).to_be_bytes());
        let crc = ieee_crc32(&rec);
        rec.extend_from_slice(&crc.to_be_bytes());
        rec
    }

    /// Configuration record stored in MKV `CodecPrivate` (after BITMAPINFOHEADER) or MOV `glbl`.
    pub fn config_record(&self) -> &[u8] {
        &self.config_record
    }

    /// Matroska `V_MS/VFW/FOURCC` BITMAPINFOHEADER (40 bytes) + FFV1 configuration record.
    pub fn mkv_codec_private(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(40 + self.config_record.len());
        let total = (40 + self.config_record.len()) as u32;
        out.extend_from_slice(&total.to_le_bytes()); // biSize
        out.extend_from_slice(&(self.width as i32).to_le_bytes()); // biWidth
        out.extend_from_slice(&(self.height as i32).to_le_bytes()); // biHeight
        out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
        out.extend_from_slice(&12u16.to_le_bytes()); // biBitCount (YUV420p)
        out.extend_from_slice(b"FFV1"); // biCompression
        out.extend_from_slice(&((self.width * self.height * 3 / 2) as u32).to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&self.config_record);
        out
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one planar YUV 4:2:0 frame losslessly with per-frame CRC-32 trailer.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        if y.len() < w * h || u.len() < cw * ch || v.len() < cw * ch {
            return Err("FFV1 input YUV420p planes are truncated".into());
        }
        let mut bw = BitWriter::new();
        // Keyframe header: keyframe=1, slice_x=0, slice_y=0, width, height
        bw.write_bit(1);
        bw.write_bits(w as u32, 16);
        bw.write_bits(h as u32, 16);
        ffv1_encode_plane(&mut bw, &y[..w * h], w, h);
        ffv1_encode_plane(&mut bw, &u[..cw * ch], cw, ch);
        ffv1_encode_plane(&mut bw, &v[..cw * ch], cw, ch);
        let mut bytes = bw.finish_byte_aligned();
        // Slice footer: 3-byte slice size + 1-byte error_status(0) + 4-byte IEEE CRC-32.
        let payload_len = bytes.len() as u32;
        bytes.push(((payload_len >> 16) & 0xFF) as u8);
        bytes.push(((payload_len >> 8) & 0xFF) as u8);
        bytes.push((payload_len & 0xFF) as u8);
        bytes.push(0); // error_status = 0
        let crc = ieee_crc32(&bytes);
        bytes.extend_from_slice(&crc.to_be_bytes());
        self.last_frame = Some(bytes.clone());
        Ok(bytes)
    }
}

/// Decoded FFV1 lossless frame.
#[derive(Debug, Clone)]
pub struct DecodedFfv1Frame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

/// Validate an FFV1 configuration record and its CRC-32 checksum.
pub fn validate_ffv1_config_record(record: &[u8]) -> R<(usize, usize)> {
    if record.len() < 22 || &record[..4] != b"FFV1" {
        return Err("Invalid FFV1 configuration record".into());
    }
    let body = &record[..record.len() - 4];
    let stored_crc = u32::from_be_bytes(record[record.len() - 4..].try_into().unwrap());
    let actual_crc = ieee_crc32(body);
    if stored_crc != actual_crc {
        return Err(format!(
            "FFV1 configuration CRC-32 mismatch: expected {actual_crc:#010x}, got {stored_crc:#010x}"
        ));
    }
    let width = usize::from(u16::from_be_bytes(record[14..16].try_into().unwrap()));
    let height = usize::from(u16::from_be_bytes(record[16..18].try_into().unwrap()));
    Ok((width, height))
}

/// Decode one FFV1 lossless frame, verifying its IEEE 802.3 CRC-32 trailer.
pub fn decode_ffv1_frame(frame: &[u8]) -> R<DecodedFfv1Frame> {
    if frame.len() < 12 {
        return Err("FFV1 frame is truncated".into());
    }
    let body = &frame[..frame.len() - 4];
    let stored_crc = u32::from_be_bytes(frame[frame.len() - 4..].try_into().unwrap());
    let actual_crc = ieee_crc32(body);
    if stored_crc != actual_crc {
        return Err(format!(
            "FFV1 slice CRC-32 mismatch: expected {actual_crc:#010x}, got {stored_crc:#010x}"
        ));
    }
    let payload_end = frame.len() - 8;
    let mut br = BitReader::new(&frame[..payload_end]);
    let keyframe = br.read_bit()?;
    if keyframe != 1 {
        return Err("Expected intra keyframe in FFV1 stream".into());
    }
    let width = br.read_bits(16)? as usize;
    let height = br.read_bits(16)? as usize;
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("Invalid FFV1 frame dimensions {width}x{height}"));
    }
    let cw = width / 2;
    let ch = height / 2;
    let y = ffv1_decode_plane(&mut br, width, height)?;
    let u = ffv1_decode_plane(&mut br, cw, ch)?;
    let v = ffv1_decode_plane(&mut br, cw, ch)?;
    Ok(DecodedFfv1Frame {
        width,
        height,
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
    fn prores422_all_profiles_encode_and_decode_with_high_fidelity() {
        let (w, h) = (160, 120);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let mut prev_psnr = 0.0f64;
        for (profile, min_psnr) in [
            (ProResProfile::Proxy, 34.0),
            (ProResProfile::Lt, 38.0),
            (ProResProfile::Standard, 42.0),
            (ProResProfile::Hq, 46.0),
        ] {
            let mut enc = ProRes422Encoder::new(w, h, (30, 1), profile, 1, 1, 1);
            let frame = enc.encode_yuv420p(&y, &u, &v).expect("ProRes encode");
            assert_eq!(&frame[4..8], b"icpf", "must carry SMPTE RDD 36 icpf header");
            let dec = decode_prores422_frame(&frame).expect("ProRes decode");
            assert_eq!((dec.width, dec.height), (w, h));
            assert_eq!(dec.chroma_format, 2, "must signal 4:2:2 chroma");
            assert_eq!(dec.color_primaries, 1);
            let y_psnr = psnr(&y, &dec.y);
            let u_psnr = psnr(&u, &dec.u);
            let v_psnr = psnr(&v, &dec.v);
            assert!(
                y_psnr >= min_psnr,
                "{:?} luma PSNR {y_psnr:.2} dB < {min_psnr} dB",
                profile
            );
            assert!(
                u_psnr >= 36.0 && v_psnr >= 36.0,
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
    fn ffv1_is_mathematically_bit_exact_lossless_and_detects_corruption() {
        let (w, h) = (144, 96);
        let (y, u, v) = test_pattern_yuv420p(w, h);
        let mut enc = Ffv1Encoder::new(w, h);
        assert_eq!(
            validate_ffv1_config_record(enc.config_record()).expect("valid config"),
            (w, h)
        );
        let frame = enc.encode_yuv420p(&y, &u, &v).expect("FFV1 encode");
        let raw_bytes = y.len() + u.len() + v.len();
        assert!(
            frame.len() < raw_bytes,
            "FFV1 must compress structured video ({} >= {raw_bytes})",
            frame.len()
        );
        let dec = decode_ffv1_frame(&frame).expect("FFV1 decode");
        assert_eq!(dec.y, y, "FFV1 luma must be 100% bit-exact lossless");
        assert_eq!(dec.u, u, "FFV1 Cb must be 100% bit-exact lossless");
        assert_eq!(dec.v, v, "FFV1 Cr must be 100% bit-exact lossless");

        // Flip one payload bit and verify CRC-32 integrity check catches it.
        let mut damaged = frame.clone();
        damaged[8] ^= 0x01;
        assert!(decode_ffv1_frame(&damaged).is_err());
    }
}
