//! Pure-Rust edit-ready mezzanine / intraframe video codecs.
//!
//! Two standard ingest-ready intraframe codec families are implemented here
//! without external binaries or `unsafe` blocks:
//!
//! 1. **ProRes 422 (SMPTE RDD 36)** — 10-bit 4:2:2 all-intra 8x8 DCT mezzanine
//!    coding with standard `apco` (Proxy), `apcs` (LT), `apcn` (422), and
//!    `apch` (422 HQ) profiles, `icpf` frame headers, SMPTE RDD 36 Tables 9–11
//!    adaptive Golomb-Rice / Exp-Golomb DC and run-level AC codebooks, exact
//!    10-bit DCT/quantization scaling, and per-slice quantization rate control.
//! 2. **FFV1 (RFC 9043, Version 3 Range Coder)** — mathematically lossless
//!    all-intra archival/mezzanine coding conforming strictly to RFC 9043:
//!    range-coded `ConfigurationRecord` (`Parameters()` + `QuantizationTableSet`
//!    + MSB-first `0x04C11DB7` CRC-32 parity), `Frame()` with `keyframe` bit,
//!    multi-slice `SliceHeader()` / `SliceContent()` / `SliceFooter()`
//!    (`slice_size`, `error_status`, `slice_crc_parity`), §3.1 virtual border
//!    rules, §3.3 5-table gradient contexts, and §3.4 MED prediction.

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

    /// Neutral QuickTime `stsd` compressor name (up to 31 ASCII bytes).
    pub const fn compressor_name(self) -> &'static str {
        match self {
            Self::Proxy => "ProRes 422 Proxy",
            Self::Lt => "ProRes 422 LT",
            Self::Standard => "ProRes 422",
            Self::Hq => "ProRes 422 HQ",
        }
    }

    /// Default quantization index (`1..=224`, SMPTE RDD 36 §5.3.2 / §6.2) for each tier.
    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::Hq => 4,
            Self::Standard => 6,
            Self::Lt => 10,
            Self::Proxy => 18,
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

fn decode_prores_component(data: &[u8], num_blocks: usize) -> R<Vec<[i32; 64]>> {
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
        prev_dc += delta;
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
}
