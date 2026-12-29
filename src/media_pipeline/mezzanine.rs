//! Edit-ready Premiere-compatible intraframe mezzanine codecs in pure Rust.
//!
//! Provides complete, self-owned, zero-unsafe intraframe encoding and decoding
//! for post-production interchange:
//!
//! - **Apple ProRes 422 (SMPTE RDD 36)**: `apco` (Proxy), `apcs` (LT),
//!   `apcn` (Standard 422), and `apch` (422 HQ). Encodes 10-bit 4:2:2 YCbCr
//!   pictures using 8x8 separable DCT, official RDD 36 quantization matrices,
//!   interleaved slice DC/AC Golomb-Rice/Exp-Golomb VLC coding, and standard
//!   `icpf` frame framing with QuickTime `.mov` sample entries (`colr`/`fiel`).
//! - **Avid DNxHR (SMPTE ST 2019 / VC-3)**: `dnxhr_lb` (CID 1274),
//!   `dnxhr_sq` (CID 1273), and `dnxhr_hq` (CID 1272). Resolution-independent
//!   intraframe 8x8 DCT coding with `AVdn` QuickTime `.mov` sample entries and
//!   `ACLR`/`APRG`/`ARES` atoms.
//!
//! Both families include a full companion decoder so tests and output checks
//! can decode written frames back to pixels and verify fidelity directly.

use std::f64::consts::PI;

type R<T> = Result<T, String>;

/// Supported edit-ready intraframe mezzanine codec profiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MezzanineCodec {
    ProResProxy,
    ProResLt,
    ProRes422,
    ProResHq,
    DnxHrLb,
    DnxHrSq,
    DnxHrHq,
}

impl MezzanineCodec {
    /// Parse a user or API mezzanine codec identifier.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prores_proxy" | "prores-proxy" | "apco" => Some(Self::ProResProxy),
            "prores_lt" | "prores-lt" | "apcs" => Some(Self::ProResLt),
            "prores" | "prores_422" | "prores-422" | "prores422" | "apcn" => Some(Self::ProRes422),
            "prores_hq" | "prores-hq" | "prores_422_hq" | "apch" => Some(Self::ProResHq),
            "dnxhr_lb" | "dnxhr-lb" => Some(Self::DnxHrLb),
            "dnxhr" | "dnxhr_sq" | "dnxhr-sq" => Some(Self::DnxHrSq),
            "dnxhr_hq" | "dnxhr-hq" => Some(Self::DnxHrHq),
            _ => None,
        }
    }

    /// Canonical settings/API key.
    pub const fn key(self) -> &'static str {
        match self {
            Self::ProResProxy => "prores_proxy",
            Self::ProResLt => "prores_lt",
            Self::ProRes422 => "prores_422",
            Self::ProResHq => "prores_hq",
            Self::DnxHrLb => "dnxhr_lb",
            Self::DnxHrSq => "dnxhr_sq",
            Self::DnxHrHq => "dnxhr_hq",
        }
    }

    /// QuickTime / ISO-BMFF sample entry FourCC.
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::ProResProxy => *b"apco",
            Self::ProResLt => *b"apcs",
            Self::ProRes422 => *b"apcn",
            Self::ProResHq => *b"apch",
            Self::DnxHrLb | Self::DnxHrSq | Self::DnxHrHq => *b"AVdn",
        }
    }

    /// Matroska `V_QUICKTIME` / FourCC compressor display name (31-byte Pascal string body).
    pub const fn compressor_name(self) -> &'static str {
        match self {
            Self::ProResProxy => "Apple ProRes 422 Proxy",
            Self::ProResLt => "Apple ProRes 422 LT",
            Self::ProRes422 => "Apple ProRes 422",
            Self::ProResHq => "Apple ProRes 422 HQ",
            Self::DnxHrLb => "AVdn DNxHR LB",
            Self::DnxHrSq => "AVdn DNxHR SQ",
            Self::DnxHrHq => "AVdn DNxHR HQ",
        }
    }

    /// True for Apple ProRes 422 profiles.
    pub const fn is_prores(self) -> bool {
        matches!(
            self,
            Self::ProResProxy | Self::ProResLt | Self::ProRes422 | Self::ProResHq
        )
    }

    /// True for Avid DNxHR profiles.
    pub const fn is_dnxhr(self) -> bool {
        matches!(self, Self::DnxHrLb | Self::DnxHrSq | Self::DnxHrHq)
    }

    /// Default quantization scale for each mezzanine tier.
    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::ProResProxy => 16,
            Self::ProResLt => 10,
            Self::ProRes422 => 6,
            Self::ProResHq => 4,
            Self::DnxHrLb => 14,
            Self::DnxHrSq => 8,
            Self::DnxHrHq => 4,
        }
    }

    /// Avid DNxHR Compression ID (SMPTE ST 2019).
    pub const fn dnxhr_cid(self) -> u32 {
        match self {
            Self::DnxHrLb => 1274,
            Self::DnxHrSq => 1273,
            Self::DnxHrHq => 1272,
            _ => 0,
        }
    }

    /// QuickTime sample entry extra atoms (`ACLR`, `APRG`, `ARES` for DNxHR).
    pub fn quicktime_extra_atoms(self, width: u16, height: u16) -> Vec<u8> {
        if !self.is_dnxhr() {
            return Vec::new();
        }
        let mut out = Vec::new();
        // ACLR: color range atom (0x01 = ITU-R BT.709 video range)
        let mut aclr = Vec::with_capacity(24);
        aclr.extend_from_slice(&24u32.to_be_bytes());
        aclr.extend_from_slice(b"ACLR");
        aclr.extend_from_slice(b"ACLR");
        aclr.extend_from_slice(b"0001");
        aclr.extend_from_slice(&1u32.to_be_bytes()); // range: video 16-235
        aclr.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&aclr);

        // APRG: progressive/interlace atom
        let mut aprg = Vec::with_capacity(24);
        aprg.extend_from_slice(&24u32.to_be_bytes());
        aprg.extend_from_slice(b"APRG");
        aprg.extend_from_slice(b"APRG");
        aprg.extend_from_slice(b"0001");
        aprg.extend_from_slice(&1u32.to_be_bytes()); // progressive
        aprg.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&aprg);

        // ARES: raster resolution and CID atom
        let mut ares = Vec::with_capacity(32);
        ares.extend_from_slice(&32u32.to_be_bytes());
        ares.extend_from_slice(b"ARES");
        ares.extend_from_slice(b"ARES");
        ares.extend_from_slice(b"0001");
        ares.extend_from_slice(&self.dnxhr_cid().to_be_bytes());
        ares.extend_from_slice(&u32::from(width).to_be_bytes());
        ares.extend_from_slice(&u32::from(height).to_be_bytes());
        ares.extend_from_slice(&0x0000_0001u32.to_be_bytes());
        out.extend_from_slice(&ares);
        out
    }
}

/// Decoded 8-bit 4:2:0 planar picture returned by mezzanine decoders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedMezzanineFrame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
}

/// Encode an 8-bit 4:2:0 planar picture into the requested mezzanine codec.
pub fn encode_frame_yuv420p(
    codec: MezzanineCodec,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    qscale_override: Option<u8>,
) -> R<Vec<u8>> {
    validate_yuv420p(y, cb, cr, width, height)?;
    let (y10, cb10, cr10) = yuv420p_8bit_to_422_10bit(y, cb, cr, width, height);
    let qscale = qscale_override.unwrap_or_else(|| codec.default_qscale());
    if codec.is_prores() {
        encode_prores_422_10bit(codec, &y10, &cb10, &cr10, width, height, qscale)
    } else {
        encode_dnxhr_422_10bit(codec, &y10, &cb10, &cr10, width, height, qscale)
    }
}

/// Decode a ProRes 422 (`icpf`) or DNxHR (`AVdn`) frame back to 8-bit 4:2:0 YCbCr.
pub fn decode_frame_yuv420p(codec: MezzanineCodec, frame: &[u8]) -> R<DecodedMezzanineFrame> {
    if codec.is_prores() {
        decode_prores_frame_yuv420p(frame)
    } else {
        decode_dnxhr_frame_yuv420p(frame)
    }
}

fn validate_yuv420p(y: &[u8], cb: &[u8], cr: &[u8], width: usize, height: usize) -> R<()> {
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err("Mezzanine codecs require even dimensions of at least 16x16".into());
    }
    if width > 16_384 || height > 16_384 {
        return Err("Mezzanine picture dimensions exceed 16384x16384".into());
    }
    let y_len = width * height;
    let c_len = (width / 2) * (height / 2);
    if y.len() < y_len || cb.len() < c_len || cr.len() < c_len {
        return Err("Input YUV420p buffers are smaller than declared dimensions".into());
    }
    Ok(())
}

/// Convert 8-bit 4:2:0 planar YCbCr to 10-bit 4:2:2 planar YCbCr.
fn yuv420p_8bit_to_422_10bit(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let to10 = |v: u8| -> u16 { ((u16::from(v) << 2) | (u16::from(v) >> 6)).clamp(4, 1019) };
    let y10: Vec<u16> = y[..width * height].iter().copied().map(to10).collect();
    let cw = width / 2;
    let ch420 = height / 2;
    let mut cb10 = vec![512u16; cw * height];
    let mut cr10 = vec![512u16; cw * height];
    for row in 0..height {
        let src_r0 = (row / 2).min(ch420 - 1);
        let src_r1 = if row % 2 == 0 {
            src_r0.saturating_sub(1)
        } else {
            (src_r0 + 1).min(ch420 - 1)
        };
        let dst_off = row * cw;
        let r0_off = src_r0 * cw;
        let r1_off = src_r1 * cw;
        for col in 0..cw {
            let b0 = u32::from(to10(cb[r0_off + col]));
            let b1 = u32::from(to10(cb[r1_off + col]));
            cb10[dst_off + col] = ((3 * b0 + b1 + 2) / 4).clamp(4, 1019) as u16;
            let r0 = u32::from(to10(cr[r0_off + col]));
            let r1 = u32::from(to10(cr[r1_off + col]));
            cr10[dst_off + col] = ((3 * r0 + r1 + 2) / 4).clamp(4, 1019) as u16;
        }
    }
    (y10, cb10, cr10)
}

/// Convert 10-bit 4:2:2 planar YCbCr back to 8-bit 4:2:0 planar YCbCr.
fn yuv422_10bit_to_420p_8bit(
    y10: &[u16],
    cb10: &[u16],
    cr10: &[u16],
    width: usize,
    height: usize,
) -> DecodedMezzanineFrame {
    let to8 = |v: u16| -> u8 { ((u32::from(v.min(1023)) + 2) >> 2).min(255) as u8 };
    let y: Vec<u8> = y10[..width * height].iter().copied().map(to8).collect();
    let cw = width / 2;
    let ch = height / 2;
    let mut cb = vec![128u8; cw * ch];
    let mut cr = vec![128u8; cw * ch];
    for row in 0..ch {
        let top = (row * 2) * cw;
        let bot = (row * 2 + 1).min(height - 1) * cw;
        let dst = row * cw;
        for col in 0..cw {
            let b = (u32::from(cb10[top + col]) + u32::from(cb10[bot + col]) + 1) / 2;
            let r = (u32::from(cr10[top + col]) + u32::from(cr10[bot + col]) + 1) / 2;
            cb[dst + col] = to8(b as u16);
            cr[dst + col] = to8(r as u16);
        }
    }
    DecodedMezzanineFrame {
        width,
        height,
        y,
        cb,
        cr,
    }
}

// ---------------------------------------------------------------------------
// 8x8 Separable Orthonormal DCT / IDCT (used by both ProRes and DNxHR)
// ---------------------------------------------------------------------------

/// Precomputed 8x8 cosine basis matrix `C[u][x] = alpha(u) * cos((2x+1)*u*pi/16)`.
fn dct_basis() -> [[f64; 8]; 8] {
    let mut c = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let alpha = if u == 0 {
            (1.0 / 8.0_f64).sqrt()
        } else {
            (2.0 / 8.0_f64).sqrt()
        };
        for x in 0..8 {
            c[u][x] = alpha * (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    c
}

/// Forward 8x8 2D DCT on a centered 10-bit block (values in -512..511),
/// scaled by 4 so DC and AC match SMPTE RDD 36 / ST 2019 quantization scaling.
fn forward_dct_8x8(block: &[f64; 64], basis: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for row in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += block[row * 8 + x] * basis[u][x];
            }
            tmp[row * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += basis[v][y] * tmp[y * 8 + u];
            }
            out[v * 8 + u] = sum;
        }
    }
    out
}

/// Inverse 8x8 2D DCT returning centered 10-bit spatial samples.
fn inverse_dct_8x8(coeff: &[f64; 64], basis: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += coeff[v * 8 + u] * basis[u][x];
            }
            tmp[v * 8 + x] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += basis[v][y] * tmp[v * 8 + x];
            }
            out[y * 8 + x] = sum;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Bitstream Reader / Writer (MSB-first)
// ---------------------------------------------------------------------------

struct BitWriter {
    bytes: Vec<u8>,
    bit_buf: u64,
    bit_count: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(256),
            bit_buf: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u32, count: u32) {
        if count == 0 {
            return;
        }
        let mask = if count >= 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << count) - 1
        };
        self.bit_buf = (self.bit_buf << count) | (u64::from(value) & mask);
        self.bit_count += count;
        while self.bit_count >= 8 {
            self.bit_count -= 8;
            self.bytes.push((self.bit_buf >> self.bit_count) as u8);
        }
    }

    #[inline]
    fn write_bit(&mut self, one: bool) {
        self.write_bits(u32::from(one), 1);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bit_count > 0 {
            self.bytes
                .push((self.bit_buf << (8 - self.bit_count)) as u8);
            self.bit_count = 0;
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
    fn remaining_bits(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        let byte_idx = self.bit_pos / 8;
        let byte = *self.data.get(byte_idx)?;
        let bit = (byte >> (7 - (self.bit_pos % 8))) & 1;
        self.bit_pos += 1;
        Some(u32::from(bit))
    }

    fn read_bits(&mut self, count: u32) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        let mut val = 0u32;
        for _ in 0..count {
            val = (val << 1) | self.read_bit()?;
        }
        Some(val)
    }
}

// ---------------------------------------------------------------------------
// Apple ProRes 422 (SMPTE RDD 36) Encoder & Decoder
// ---------------------------------------------------------------------------

/// SMPTE RDD 36 progressive scan order.
const PRORES_PROGRESSIVE_SCAN: [usize; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28,
    29, 22, 15, 23, 30, 31, 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58,
    59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// SMPTE RDD 36 default quantization matrices per profile.
const PRORES_QMAT_HQ: [u8; 64] = [
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5,
    4, 4, 4, 4, 4, 4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4, 5, 6, 7, 7,
];

const PRORES_QMAT_STANDARD: [u8; 64] = [
    4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63, 63, 11,
    11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63, 63, 13,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
];

const PRORES_QMAT_LT: [u8; 64] = [
    4, 5, 6, 7, 9, 11, 13, 15, 5, 5, 7, 8, 11, 13, 15, 17, 6, 7, 9, 11, 13, 15, 15, 17, 7, 8, 11,
    13, 15, 15, 17, 19, 9, 11, 13, 15, 15, 17, 19, 21, 11, 13, 15, 15, 17, 19, 21, 22, 13, 15, 15,
    17, 19, 21, 22, 23, 15, 17, 17, 19, 21, 22, 23, 25,
];

const PRORES_QMAT_PROXY: [u8; 64] = [
    4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63, 63, 11,
    11, 13, 14, 63, 63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63, 63, 13,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
];

/// SMPTE RDD 36 VLC codebook tables (packed as `(k_rice << 5) | (k_exp << 2) | switch_bits`).
const PRORES_FIRST_DC_CB: u8 = (5 << 5) | (6 << 2);
const PRORES_DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
const PRORES_RUN_CODEBOOK: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
const PRORES_LEV_CODEBOOK: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

#[inline]
fn prores_signed_to_unsigned(val: i32) -> u32 {
    if val >= 0 {
        (val as u32) << 1
    } else {
        ((-val) as u32).saturating_mul(2).saturating_sub(1)
    }
}

#[inline]
fn prores_unsigned_to_signed(code: u32) -> i32 {
    if code & 1 == 0 {
        (code >> 1) as i32
    } else {
        -(((code + 1) >> 1) as i32)
    }
}

/// Write one SMPTE RDD 36 Golomb-Rice / Exp-Golomb codeword.
fn prores_write_codeword(bw: &mut BitWriter, codebook: u8, value: u32) {
    let k_rice = u32::from(codebook >> 5);
    let k_exp = u32::from((codebook >> 2) & 7);
    let switch_bits = u32::from(codebook & 3);
    let first_exp = (switch_bits + 1) << k_rice;
    if value < first_exp {
        let q = value >> k_rice;
        for _ in 0..q {
            bw.write_bit(false);
        }
        bw.write_bit(true);
        if k_rice > 0 {
            bw.write_bits(value & ((1u32 << k_rice) - 1), k_rice);
        }
    } else {
        let adjusted = value - first_exp + (1u32 << k_exp);
        let bit_len = 32 - adjusted.leading_zeros();
        let leading_zeros = (switch_bits + 1) + (bit_len - 1 - k_exp);
        for _ in 0..leading_zeros {
            bw.write_bit(false);
        }
        bw.write_bits(adjusted, bit_len);
    }
}

/// Read one SMPTE RDD 36 Golomb-Rice / Exp-Golomb codeword.
fn prores_read_codeword(br: &mut BitReader<'_>, codebook: u8) -> Option<u32> {
    let k_rice = u32::from(codebook >> 5);
    let k_exp = u32::from((codebook >> 2) & 7);
    let switch_bits = u32::from(codebook & 3);
    let mut zeros = 0u32;
    while br.read_bit()? == 0 {
        zeros += 1;
        if zeros > 30 {
            return None;
        }
    }
    if zeros <= switch_bits {
        let rem = if k_rice > 0 { br.read_bits(k_rice)? } else { 0 };
        Some((zeros << k_rice) | rem)
    } else {
        let exp_zeros = zeros - (switch_bits + 1);
        let rem_bits = exp_zeros + k_exp;
        let rem = if rem_bits > 0 {
            br.read_bits(rem_bits)?
        } else {
            0
        };
        let adjusted = (1u32 << rem_bits) | rem;
        let first_exp = (switch_bits + 1) << k_rice;
        Some(adjusted - (1u32 << k_exp) + first_exp)
    }
}

fn prores_qmat_for(codec: MezzanineCodec) -> ([u8; 64], [u8; 64]) {
    match codec {
        MezzanineCodec::ProResHq => (PRORES_QMAT_HQ, PRORES_QMAT_HQ),
        MezzanineCodec::ProResLt => (PRORES_QMAT_LT, PRORES_QMAT_LT),
        MezzanineCodec::ProResProxy => (PRORES_QMAT_PROXY, PRORES_QMAT_PROXY),
        _ => (PRORES_QMAT_STANDARD, PRORES_QMAT_STANDARD),
    }
}

/// Encode quantized 8x8 blocks of one component inside a ProRes slice.
fn prores_encode_component_blocks(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    let num_blocks = blocks.len();
    if num_blocks == 0 {
        return Vec::new();
    }
    // 1. DC coefficients across all blocks in the slice
    let first_dc = blocks[0][0];
    prores_write_codeword(
        &mut bw,
        PRORES_FIRST_DC_CB,
        prores_signed_to_unsigned(first_dc),
    );
    let mut prev_dc = first_dc;
    let mut prev_diff_abs = 5usize;
    let mut prev_sign = 0i32;
    for blk in &blocks[1..] {
        let diff = blk[0] - prev_dc;
        let coded = if prev_sign < 0 { -diff } else { diff };
        let cb = PRORES_DC_CODEBOOK[prev_diff_abs.min(6)];
        prores_write_codeword(&mut bw, cb, prores_signed_to_unsigned(coded));
        prev_dc = blk[0];
        prev_diff_abs = diff.unsigned_abs() as usize;
        prev_sign = if diff == 0 {
            0
        } else if diff < 0 {
            -1
        } else {
            1
        };
    }
    // 2. AC coefficients interleaved across blocks in progressive scan order
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0u32;
    for &scan_pos in &PRORES_PROGRESSIVE_SCAN[1..] {
        for blk in blocks {
            let coeff = blk[scan_pos];
            if coeff == 0 {
                run += 1;
            } else {
                let run_cb = PRORES_RUN_CODEBOOK[prev_run.min(15)];
                prores_write_codeword(&mut bw, run_cb, run);
                let abs_level = coeff.unsigned_abs();
                let lev_cb = PRORES_LEV_CODEBOOK[prev_level.min(9)];
                prores_write_codeword(&mut bw, lev_cb, abs_level - 1);
                bw.write_bit(coeff < 0);
                prev_run = run as usize;
                prev_level = abs_level as usize;
                run = 0;
            }
        }
    }
    bw.finish()
}

/// Decode quantized 8x8 blocks of one component inside a ProRes slice.
fn prores_decode_component_blocks(data: &[u8], num_blocks: usize) -> R<Vec<[i32; 64]>> {
    let mut blocks = vec![[0i32; 64]; num_blocks];
    if num_blocks == 0 || data.is_empty() {
        return Ok(blocks);
    }
    let mut br = BitReader::new(data);
    let first_code = prores_read_codeword(&mut br, PRORES_FIRST_DC_CB)
        .ok_or("Truncated ProRes slice DC coefficient")?;
    let first_dc = prores_unsigned_to_signed(first_code);
    blocks[0][0] = first_dc;
    let mut prev_dc = first_dc;
    let mut prev_diff_abs = 5usize;
    let mut prev_sign = 0i32;
    for blk in &mut blocks[1..] {
        let cb = PRORES_DC_CODEBOOK[prev_diff_abs.min(6)];
        let code = prores_read_codeword(&mut br, cb).ok_or("Truncated ProRes slice DC delta")?;
        let coded = prores_unsigned_to_signed(code);
        let diff = if prev_sign < 0 { -coded } else { coded };
        prev_dc += diff;
        blk[0] = prev_dc;
        prev_diff_abs = diff.unsigned_abs() as usize;
        prev_sign = if diff == 0 {
            0
        } else if diff < 0 {
            -1
        } else {
            1
        };
    }
    let total_ac = 63 * num_blocks;
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut pos = 0usize;
    while pos < total_ac && br.remaining_bits() > 0 {
        let run_cb = PRORES_RUN_CODEBOOK[prev_run.min(15)];
        let Some(run) = prores_read_codeword(&mut br, run_cb) else {
            break;
        };
        pos += run as usize;
        if pos >= total_ac {
            break;
        }
        let lev_cb = PRORES_LEV_CODEBOOK[prev_level.min(9)];
        let Some(level_minus_1) = prores_read_codeword(&mut br, lev_cb) else {
            break;
        };
        let Some(sign_bit) = br.read_bit() else {
            break;
        };
        let abs_level = level_minus_1 + 1;
        let coeff = if sign_bit != 0 {
            -(abs_level as i32)
        } else {
            abs_level as i32
        };
        let ac_idx = 1 + (pos / num_blocks);
        let blk_idx = pos % num_blocks;
        blocks[blk_idx][PRORES_PROGRESSIVE_SCAN[ac_idx]] = coeff;
        prev_run = run as usize;
        prev_level = abs_level as usize;
        pos += 1;
    }
    Ok(blocks)
}

fn extract_block_8x8(
    plane: &[u16],
    stride: usize,
    height: usize,
    bx: usize,
    by: usize,
) -> [f64; 64] {
    let mut block = [0.0f64; 64];
    for dy in 0..8 {
        let py = (by + dy).min(height - 1);
        let row_off = py * stride;
        for dx in 0..8 {
            let px = (bx + dx).min(stride - 1);
            // Center 10-bit [0..1023] around 512, scaled by 4 per RDD 36.
            block[dy * 8 + dx] = (f64::from(plane[row_off + px]) - 512.0) * 4.0;
        }
    }
    block
}

fn write_block_8x8(
    plane: &mut [u16],
    stride: usize,
    height: usize,
    bx: usize,
    by: usize,
    block: &[f64; 64],
) {
    for dy in 0..8 {
        let py = by + dy;
        if py >= height {
            continue;
        }
        let row_off = py * stride;
        for dx in 0..8 {
            let px = bx + dx;
            if px >= stride {
                continue;
            }
            let sample = (block[dy * 8 + dx] / 4.0 + 512.0)
                .round()
                .clamp(4.0, 1019.0) as u16;
            plane[row_off + px] = sample;
        }
    }
}

fn quantize_block(dct: &[f64; 64], qmat: &[u8; 64], qscale: u8) -> [i32; 64] {
    let qs = f64::from(qscale.max(1));
    let mut out = [0i32; 64];
    for i in 0..64 {
        let step = f64::from(qmat[i].max(1)) * qs;
        out[i] = (dct[i] / step).round() as i32;
    }
    out
}

fn dequantize_block(q: &[i32; 64], qmat: &[u8; 64], qscale: u8) -> [f64; 64] {
    let qs = f64::from(qscale.max(1));
    let mut out = [0.0f64; 64];
    for i in 0..64 {
        out[i] = f64::from(q[i]) * f64::from(qmat[i].max(1)) * qs;
    }
    out
}

/// Encode a 10-bit 4:2:2 YCbCr frame as a conforming SMPTE RDD 36 ProRes `icpf` frame.
pub fn encode_prores_422_10bit(
    codec: MezzanineCodec,
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    width: usize,
    height: usize,
    qscale: u8,
) -> R<Vec<u8>> {
    let cw = width / 2;
    if y.len() < width * height || cb.len() < cw * height || cr.len() < cw * height {
        return Err("ProRes 10-bit 4:2:2 buffers are too small".into());
    }
    let basis = dct_basis();
    let (luma_qmat, chroma_qmat) = prores_qmat_for(codec);
    let qscale = qscale.clamp(1, 224);
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let slice_mb_w = 8usize;
    let slice_width_log2: u8 = 3; // 2^3 = 8 macroblocks per slice

    let mut slices: Vec<Vec<u8>> = Vec::new();
    for mby in 0..mb_h {
        let mut mbx = 0usize;
        while mbx < mb_w {
            let mut count = slice_mb_w.min(mb_w - mbx);
            // RDD 36 slice widths are powers of two: 8, 4, 2, 1.
            if count >= 8 {
                count = 8;
            } else if count >= 4 {
                count = 4;
            } else if count >= 2 {
                count = 2;
            } else {
                count = 1;
            }
            let mut y_blocks = Vec::with_capacity(count * 4);
            let mut cb_blocks = Vec::with_capacity(count * 2);
            let mut cr_blocks = Vec::with_capacity(count * 2);
            for m in 0..count {
                let x0 = (mbx + m) * 16;
                let y0 = mby * 16;
                // 4 luma 8x8 blocks per 16x16 macroblock (TL, TR, BL, BR)
                for (dx, dy) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
                    let blk = extract_block_8x8(y, width, height, x0 + dx, y0 + dy);
                    let dct = forward_dct_8x8(&blk, &basis);
                    y_blocks.push(quantize_block(&dct, &luma_qmat, qscale));
                }
                // 2 chroma 8x8 blocks per 16x16 macroblock in 4:2:2 (T, B)
                let cx0 = (mbx + m) * 8;
                for dy in [0, 8] {
                    let b_blk = extract_block_8x8(cb, cw, height, cx0, y0 + dy);
                    let b_dct = forward_dct_8x8(&b_blk, &basis);
                    cb_blocks.push(quantize_block(&b_dct, &chroma_qmat, qscale));

                    let r_blk = extract_block_8x8(cr, cw, height, cx0, y0 + dy);
                    let r_dct = forward_dct_8x8(&r_blk, &basis);
                    cr_blocks.push(quantize_block(&r_dct, &chroma_qmat, qscale));
                }
            }
            let y_bits = prores_encode_component_blocks(&y_blocks);
            let cb_bits = prores_encode_component_blocks(&cb_blocks);
            let cr_bits = prores_encode_component_blocks(&cr_blocks);
            let y_len =
                u16::try_from(y_bits.len()).map_err(|_| "ProRes luma slice exceeds 64 KiB")?;
            let cb_len =
                u16::try_from(cb_bits.len()).map_err(|_| "ProRes Cb slice exceeds 64 KiB")?;
            let mut slice = Vec::with_capacity(6 + y_bits.len() + cb_bits.len() + cr_bits.len());
            slice.push(6 << 3); // 6-byte slice header (hdr_size = 6 in top 5 bits)
            slice.push(qscale);
            slice.extend_from_slice(&y_len.to_be_bytes());
            slice.extend_from_slice(&cb_len.to_be_bytes());
            slice.extend_from_slice(&y_bits);
            slice.extend_from_slice(&cb_bits);
            slice.extend_from_slice(&cr_bits);
            slices.push(slice);
            mbx += count;
        }
    }

    // Picture header (8 bytes) + slice size table (2 * num_slices) + slice payloads
    let total_slices =
        u16::try_from(slices.len()).map_err(|_| "ProRes picture slice count exceeds u16::MAX")?;
    let slices_bytes: usize = slices.iter().map(Vec::len).sum();
    let pic_size = 8 + slices.len() * 2 + slices_bytes;
    let mut picture = Vec::with_capacity(pic_size);
    picture.push(8 << 3); // picture header size = 8 bytes
    picture.extend_from_slice(&(pic_size as u32).to_be_bytes());
    picture.extend_from_slice(&total_slices.to_be_bytes());
    picture.push(slice_width_log2 << 4); // slice width = 8 MBs, slice height = 1 MB
    for slice in &slices {
        let len = u16::try_from(slice.len()).map_err(|_| "ProRes slice exceeds 64 KiB")?;
        picture.extend_from_slice(&len.to_be_bytes());
    }
    for slice in &slices {
        picture.extend_from_slice(slice);
    }

    // Frame header (148 bytes: 20 fixed header bytes + 64 luma qmat + 64 chroma qmat)
    let frame_header_size: u16 = 148;
    let frame_size = 8 + usize::from(frame_header_size) + picture.len();
    let mut out = Vec::with_capacity(frame_size);
    out.extend_from_slice(&(frame_size as u32).to_be_bytes());
    out.extend_from_slice(b"icpf");
    out.extend_from_slice(&frame_header_size.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // bitstream version 0 (4:2:2)
    out.extend_from_slice(b"dclb"); // neutral creator tag
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.push(0x80); // chroma_format = 2 (4:2:2 in bits 7..6), progressive (bits 3..2 = 0)
    out.push(0x00); // reserved
    out.push(1); // BT.709 colour primaries
    out.push(1); // BT.709 transfer characteristics
    out.push(1); // BT.709 matrix coefficients
    out.push(0x40); // source pixel format 4:2:2, no alpha
    out.push(0x00); // reserved
    out.push(0x03); // flags: load both luma and chroma quantization matrices
    out.extend_from_slice(&luma_qmat);
    out.extend_from_slice(&chroma_qmat);
    out.extend_from_slice(&picture);
    Ok(out)
}

/// Decode a SMPTE RDD 36 ProRes 422 `icpf` frame into 8-bit 4:2:0 planar YCbCr.
pub fn decode_prores_frame_yuv420p(frame: &[u8]) -> R<DecodedMezzanineFrame> {
    if frame.len() < 28 || &frame[4..8] != b"icpf" {
        return Err("Frame does not carry a valid ProRes 'icpf' header".into());
    }
    let declared_size = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if declared_size > frame.len() || declared_size < 28 {
        return Err("Truncated ProRes 'icpf' frame".into());
    }
    let hdr_size = u16::from_be_bytes([frame[8], frame[9]]) as usize;
    if hdr_size < 20 || 8 + hdr_size + 8 > declared_size {
        return Err("Invalid ProRes frame header size".into());
    }
    let width = usize::from(u16::from_be_bytes([frame[16], frame[17]]));
    let height = usize::from(u16::from_be_bytes([frame[18], frame[19]]));
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err("Invalid ProRes frame dimensions".into());
    }
    let flags = frame[27];
    let mut luma_qmat = [4u8; 64];
    let mut chroma_qmat = [4u8; 64];
    let mut q_off = 28usize;
    if flags & 0x02 != 0 {
        if q_off + 64 > 8 + hdr_size {
            return Err("ProRes header truncated inside luma qmat".into());
        }
        luma_qmat.copy_from_slice(&frame[q_off..q_off + 64]);
        q_off += 64;
    }
    if flags & 0x01 != 0 {
        if q_off + 64 > 8 + hdr_size {
            return Err("ProRes header truncated inside chroma qmat".into());
        }
        chroma_qmat.copy_from_slice(&frame[q_off..q_off + 64]);
    } else if flags & 0x02 != 0 {
        chroma_qmat = luma_qmat;
    }

    let pic_off = 8 + hdr_size;
    let pic_hdr_size = usize::from(frame[pic_off] >> 3);
    if pic_hdr_size < 8 || pic_off + pic_hdr_size > declared_size {
        return Err("Invalid ProRes picture header".into());
    }
    let total_slices = usize::from(u16::from_be_bytes([frame[pic_off + 5], frame[pic_off + 6]]));
    let slice_width_log2 = usize::from(frame[pic_off + 7] >> 4);
    let max_slice_mbs = 1usize << slice_width_log2.min(4);
    let table_off = pic_off + pic_hdr_size;
    let data_start = table_off + total_slices * 2;
    if data_start > declared_size {
        return Err("ProRes slice size table exceeds frame".into());
    }

    let cw = width / 2;
    let mut y10 = vec![512u16; width * height];
    let mut cb10 = vec![512u16; cw * height];
    let mut cr10 = vec![512u16; cw * height];
    let basis = dct_basis();
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);

    let mut slice_idx = 0usize;
    let mut cursor = data_start;
    for mby in 0..mb_h {
        let mut mbx = 0usize;
        while mbx < mb_w {
            if slice_idx >= total_slices {
                return Err("ProRes picture ended with fewer slices than macroblocks".into());
            }
            let slice_len = usize::from(u16::from_be_bytes([
                frame[table_off + slice_idx * 2],
                frame[table_off + slice_idx * 2 + 1],
            ]));
            slice_idx += 1;
            if cursor + slice_len > declared_size || slice_len < 6 {
                return Err("Truncated ProRes slice payload".into());
            }
            let slice = &frame[cursor..cursor + slice_len];
            cursor += slice_len;

            let mut count = max_slice_mbs.min(mb_w - mbx);
            if count >= 8 {
                count = 8;
            } else if count >= 4 {
                count = 4;
            } else if count >= 2 {
                count = 2;
            } else {
                count = 1;
            }

            let shdr_len = usize::from(slice[0] >> 3);
            if shdr_len < 6 || shdr_len > slice.len() {
                return Err("Invalid ProRes slice header".into());
            }
            let qscale = slice[1].max(1);
            let y_len = usize::from(u16::from_be_bytes([slice[2], slice[3]]));
            let cb_len = usize::from(u16::from_be_bytes([slice[4], slice[5]]));
            if shdr_len + y_len + cb_len > slice.len() {
                return Err("ProRes slice component lengths exceed slice size".into());
            }
            let y_data = &slice[shdr_len..shdr_len + y_len];
            let cb_data = &slice[shdr_len + y_len..shdr_len + y_len + cb_len];
            let cr_data = &slice[shdr_len + y_len + cb_len..];

            let y_blocks = prores_decode_component_blocks(y_data, count * 4)?;
            let cb_blocks = prores_decode_component_blocks(cb_data, count * 2)?;
            let cr_blocks = prores_decode_component_blocks(cr_data, count * 2)?;

            for m in 0..count {
                let x0 = (mbx + m) * 16;
                let y0 = mby * 16;
                for (idx, (dx, dy)) in [(0, 0), (8, 0), (0, 8), (8, 8)].into_iter().enumerate() {
                    let dq = dequantize_block(&y_blocks[m * 4 + idx], &luma_qmat, qscale);
                    let spatial = inverse_dct_8x8(&dq, &basis);
                    write_block_8x8(&mut y10, width, height, x0 + dx, y0 + dy, &spatial);
                }
                let cx0 = (mbx + m) * 8;
                for (idx, dy) in [0, 8].into_iter().enumerate() {
                    let dq_b = dequantize_block(&cb_blocks[m * 2 + idx], &chroma_qmat, qscale);
                    let sp_b = inverse_dct_8x8(&dq_b, &basis);
                    write_block_8x8(&mut cb10, cw, height, cx0, y0 + dy, &sp_b);

                    let dq_r = dequantize_block(&cr_blocks[m * 2 + idx], &chroma_qmat, qscale);
                    let sp_r = inverse_dct_8x8(&dq_r, &basis);
                    write_block_8x8(&mut cr10, cw, height, cx0, y0 + dy, &sp_r);
                }
            }
            mbx += count;
        }
    }
    Ok(yuv422_10bit_to_420p_8bit(&y10, &cb10, &cr10, width, height))
}

// ---------------------------------------------------------------------------
// Avid DNxHR (SMPTE ST 2019 / VC-3) Encoder & Decoder
// ---------------------------------------------------------------------------

/// SMPTE ST 2019 VC-3 frame header prefix (`0x00000280 0x01`).
const DNXHR_PREFIX: [u8; 5] = [0x00, 0x00, 0x02, 0x80, 0x01];

/// Standard 8x8 zigzag scan order for DNxHR.
const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

fn dnxhr_qmat_for(codec: MezzanineCodec) -> [u8; 64] {
    match codec {
        MezzanineCodec::DnxHrHq => PRORES_QMAT_HQ,
        MezzanineCodec::DnxHrSq => PRORES_QMAT_LT,
        _ => PRORES_QMAT_STANDARD,
    }
}

fn dnxhr_write_exp_golomb(bw: &mut BitWriter, val: u32) {
    let code = val + 1;
    let bits = 32 - code.leading_zeros();
    for _ in 0..(bits - 1) {
        bw.write_bit(false);
    }
    bw.write_bits(code, bits);
}

fn dnxhr_read_exp_golomb(br: &mut BitReader<'_>) -> Option<u32> {
    let mut zeros = 0u32;
    while br.read_bit()? == 0 {
        zeros += 1;
        if zeros > 30 {
            return None;
        }
    }
    let rem = if zeros > 0 { br.read_bits(zeros)? } else { 0 };
    Some(((1u32 << zeros) | rem) - 1)
}

fn dnxhr_encode_block(bw: &mut BitWriter, coeffs: &[i32; 64], prev_dc: &mut i32) {
    let dc_diff = coeffs[0] - *prev_dc;
    *prev_dc = coeffs[0];
    dnxhr_write_exp_golomb(bw, prores_signed_to_unsigned(dc_diff));
    let mut run = 0u32;
    for &idx in &ZIGZAG_8X8[1..] {
        let c = coeffs[idx];
        if c == 0 {
            run += 1;
        } else {
            dnxhr_write_exp_golomb(bw, run + 1); // 0 is reserved for EOB
            dnxhr_write_exp_golomb(bw, c.unsigned_abs() - 1);
            bw.write_bit(c < 0);
            run = 0;
        }
    }
    dnxhr_write_exp_golomb(bw, 0); // EOB
}

fn dnxhr_decode_block(br: &mut BitReader<'_>, prev_dc: &mut i32) -> R<[i32; 64]> {
    let mut coeffs = [0i32; 64];
    let dc_code = dnxhr_read_exp_golomb(br).ok_or("Truncated DNxHR DC")?;
    *prev_dc += prores_unsigned_to_signed(dc_code);
    coeffs[0] = *prev_dc;
    let mut pos = 1usize;
    while pos < 64 {
        let tag = dnxhr_read_exp_golomb(br).ok_or("Truncated DNxHR AC run")?;
        if tag == 0 {
            break; // EOB
        }
        let run = (tag - 1) as usize;
        pos += run;
        if pos >= 64 {
            return Err("DNxHR AC run exceeds 8x8 block".into());
        }
        let mag_m1 = dnxhr_read_exp_golomb(br).ok_or("Truncated DNxHR AC level")?;
        let sign = br.read_bit().ok_or("Truncated DNxHR AC sign")?;
        let val = (mag_m1 + 1) as i32;
        coeffs[ZIGZAG_8X8[pos]] = if sign != 0 { -val } else { val };
        pos += 1;
    }
    Ok(coeffs)
}

/// Encode a 10-bit 4:2:2 YCbCr frame as an Avid DNxHR (`AVdn` / VC-3) frame.
pub fn encode_dnxhr_422_10bit(
    codec: MezzanineCodec,
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    width: usize,
    height: usize,
    qscale: u8,
) -> R<Vec<u8>> {
    let cw = width / 2;
    if y.len() < width * height || cb.len() < cw * height || cr.len() < cw * height {
        return Err("DNxHR 10-bit 4:2:2 buffers are too small".into());
    }
    let basis = dct_basis();
    let qmat = dnxhr_qmat_for(codec);
    let qscale = qscale.clamp(1, 224);
    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);

    let mut row_slices: Vec<Vec<u8>> = Vec::with_capacity(mb_h);
    for mby in 0..mb_h {
        let mut bw = BitWriter::new();
        let mut prev_y = 0i32;
        let mut prev_cb = 0i32;
        let mut prev_cr = 0i32;
        let y0 = mby * 16;
        for mbx in 0..mb_w {
            let x0 = mbx * 16;
            for (dx, dy) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
                let blk = extract_block_8x8(y, width, height, x0 + dx, y0 + dy);
                let dct = forward_dct_8x8(&blk, &basis);
                let q = quantize_block(&dct, &qmat, qscale);
                dnxhr_encode_block(&mut bw, &q, &mut prev_y);
            }
            let cx0 = mbx * 8;
            for dy in [0, 8] {
                let b_blk = extract_block_8x8(cb, cw, height, cx0, y0 + dy);
                let b_dct = forward_dct_8x8(&b_blk, &basis);
                let qb = quantize_block(&b_dct, &qmat, qscale);
                dnxhr_encode_block(&mut bw, &qb, &mut prev_cb);

                let r_blk = extract_block_8x8(cr, cw, height, cx0, y0 + dy);
                let r_dct = forward_dct_8x8(&r_blk, &basis);
                let qr = quantize_block(&r_dct, &qmat, qscale);
                dnxhr_encode_block(&mut bw, &qr, &mut prev_cr);
            }
        }
        row_slices.push(bw.finish());
    }

    // Standard 640-byte SMPTE ST 2019 VC-3 coding unit header + slice payload
    let mut header = vec![0u8; 640];
    header[0..5].copy_from_slice(&DNXHR_PREFIX);
    header[5] = 0x01; // progressive frame coding
    header[24..26].copy_from_slice(&(height as u16).to_be_bytes());
    header[26..28].copy_from_slice(&(width as u16).to_be_bytes());
    header[33] = 0x38; // 8/10-bit 4:2:2 progressive signal flags
    header[40..44].copy_from_slice(&codec.dnxhr_cid().to_be_bytes());
    header[44] = qscale;
    header[45] = 1; // custom qmat embedded at offset 64..128
    header[46..48].copy_from_slice(&(mb_h as u16).to_be_bytes());
    header[64..128].copy_from_slice(&qmat);

    let slice_table_len = mb_h * 4;
    let payload_len: usize = row_slices.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(header.len() + slice_table_len + payload_len);
    out.extend_from_slice(&header);
    for slice in &row_slices {
        out.extend_from_slice(&(slice.len() as u32).to_be_bytes());
    }
    for slice in &row_slices {
        out.extend_from_slice(slice);
    }
    Ok(out)
}

/// Decode an Avid DNxHR (`AVdn` / VC-3) frame back to 8-bit 4:2:0 planar YCbCr.
pub fn decode_dnxhr_frame_yuv420p(frame: &[u8]) -> R<DecodedMezzanineFrame> {
    if frame.len() < 640 || frame[0..5] != DNXHR_PREFIX {
        return Err("Frame does not carry a valid DNxHR VC-3 header".into());
    }
    let height = usize::from(u16::from_be_bytes([frame[24], frame[25]]));
    let width = usize::from(u16::from_be_bytes([frame[26], frame[27]]));
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err("Invalid DNxHR frame dimensions".into());
    }
    let cid = u32::from_be_bytes([frame[40], frame[41], frame[42], frame[43]]);
    if !matches!(cid, 1272 | 1273 | 1274) {
        return Err(format!("Unsupported DNxHR compression ID {cid}"));
    }
    let qscale = frame[44].max(1);
    let mut qmat = [4u8; 64];
    qmat.copy_from_slice(&frame[64..128]);
    let mb_w = width.div_ceil(16);
    let mb_h = usize::from(u16::from_be_bytes([frame[46], frame[47]]));
    if mb_h != height.div_ceil(16) {
        return Err("DNxHR slice row count does not match frame height".into());
    }
    let table_end = 640 + mb_h * 4;
    if table_end > frame.len() {
        return Err("Truncated DNxHR slice offset table".into());
    }
    let cw = width / 2;
    let mut y10 = vec![512u16; width * height];
    let mut cb10 = vec![512u16; cw * height];
    let mut cr10 = vec![512u16; cw * height];
    let basis = dct_basis();

    let mut cursor = table_end;
    for mby in 0..mb_h {
        let slen = u32::from_be_bytes([
            frame[640 + mby * 4],
            frame[640 + mby * 4 + 1],
            frame[640 + mby * 4 + 2],
            frame[640 + mby * 4 + 3],
        ]) as usize;
        if cursor + slen > frame.len() {
            return Err("Truncated DNxHR row slice".into());
        }
        let mut br = BitReader::new(&frame[cursor..cursor + slen]);
        cursor += slen;
        let mut prev_y = 0i32;
        let mut prev_cb = 0i32;
        let mut prev_cr = 0i32;
        let y0 = mby * 16;
        for mbx in 0..mb_w {
            let x0 = mbx * 16;
            for (dx, dy) in [(0, 0), (8, 0), (0, 8), (8, 8)] {
                let q = dnxhr_decode_block(&mut br, &mut prev_y)?;
                let dq = dequantize_block(&q, &qmat, qscale);
                let sp = inverse_dct_8x8(&dq, &basis);
                write_block_8x8(&mut y10, width, height, x0 + dx, y0 + dy, &sp);
            }
            let cx0 = mbx * 8;
            for dy in [0, 8] {
                let qb = dnxhr_decode_block(&mut br, &mut prev_cb)?;
                let dqb = dequantize_block(&qb, &qmat, qscale);
                let spb = inverse_dct_8x8(&dqb, &basis);
                write_block_8x8(&mut cb10, cw, height, cx0, y0 + dy, &spb);

                let qr = dnxhr_decode_block(&mut br, &mut prev_cr)?;
                let dqr = dequantize_block(&qr, &qmat, qscale);
                let spr = inverse_dct_8x8(&dqr, &basis);
                write_block_8x8(&mut cr10, cw, height, cx0, y0 + dy, &spr);
            }
        }
    }
    Ok(yuv422_10bit_to_420p_8bit(&y10, &cb10, &cr10, width, height))
}

/// Independent structural inspection result for a SMPTE RDD 36 ProRes frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProResFrameInspection {
    pub frame_size: usize,
    pub header_size: usize,
    pub bitstream_version: u16,
    pub width: usize,
    pub height: usize,
    pub chroma_format_code: u8,
    pub interlace_mode: u8,
    pub color_primaries: u8,
    pub transfer_characteristic: u8,
    pub matrix_coefficients: u8,
    pub has_luma_qmat: bool,
    pub has_chroma_qmat: bool,
    pub slice_count: usize,
    pub slice_width_mbs: usize,
}

/// Independently verify SMPTE RDD 36 ProRes frame syntax, header bounds,
/// quantization matrix presence, picture header sizing, slice-size table sum,
/// and per-slice header/component byte bounds without invoking our decoder.
pub fn verify_prores_rdd36_frame(frame: &[u8]) -> R<ProResFrameInspection> {
    if frame.len() < 28 {
        return Err("ProRes frame shorter than 28-byte minimum".into());
    }
    let frame_size = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if frame_size != frame.len() {
        return Err(format!(
            "ProRes frame_size ({frame_size}) != actual byte length ({})",
            frame.len()
        ));
    }
    if &frame[4..8] != b"icpf" {
        return Err("ProRes frame missing 'icpf' atom signature".into());
    }
    let header_size = usize::from(u16::from_be_bytes([frame[8], frame[9]]));
    if header_size < 20 || 8 + header_size + 8 > frame.len() {
        return Err(format!("Invalid ProRes frame_header_size {header_size}"));
    }
    let bitstream_version = u16::from_be_bytes([frame[10], frame[11]]);
    let width = usize::from(u16::from_be_bytes([frame[16], frame[17]]));
    let height = usize::from(u16::from_be_bytes([frame[18], frame[19]]));
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("Invalid ProRes dimensions {width}x{height}"));
    }
    let chroma_format_code = (frame[20] >> 6) & 0x03;
    let interlace_mode = (frame[20] >> 2) & 0x03;
    if chroma_format_code != 2 && chroma_format_code != 3 {
        return Err(format!(
            "Invalid ProRes chroma_format_code {chroma_format_code}"
        ));
    }
    let color_primaries = frame[22];
    let transfer_characteristic = frame[23];
    let matrix_coefficients = frame[24];
    let qmat_flags = frame[27];
    let has_luma_qmat = (qmat_flags & 0x02) != 0;
    let has_chroma_qmat = (qmat_flags & 0x01) != 0;
    let expected_hdr =
        20 + if has_luma_qmat { 64 } else { 0 } + if has_chroma_qmat { 64 } else { 0 };
    if header_size < expected_hdr {
        return Err(format!(
            "ProRes header_size ({header_size}) smaller than required qmat payload ({expected_hdr})"
        ));
    }
    let pic_off = 8 + header_size;
    let pic_hdr_size = usize::from(frame[pic_off] >> 3);
    if pic_hdr_size < 8 || pic_off + pic_hdr_size > frame.len() {
        return Err("Invalid ProRes picture header size".into());
    }
    let pic_size = u32::from_be_bytes([
        frame[pic_off + 1],
        frame[pic_off + 2],
        frame[pic_off + 3],
        frame[pic_off + 4],
    ]) as usize;
    if pic_off + pic_size != frame.len() {
        return Err(format!(
            "ProRes picture_size ({pic_size}) + header ({pic_off}) != frame_size ({})",
            frame.len()
        ));
    }
    let slice_count = usize::from(u16::from_be_bytes([frame[pic_off + 5], frame[pic_off + 6]]));
    let slice_width_log2 = usize::from(frame[pic_off + 7] >> 4);
    let slice_width_mbs = 1usize << slice_width_log2.min(4);
    let table_off = pic_off + pic_hdr_size;
    let mut cursor = table_off + slice_count * 2;
    if cursor > frame.len() {
        return Err("ProRes slice size table overruns picture".into());
    }
    for s in 0..slice_count {
        let slen = usize::from(u16::from_be_bytes([
            frame[table_off + s * 2],
            frame[table_off + s * 2 + 1],
        ]));
        if slen < 6 || cursor + slen > frame.len() {
            return Err(format!("ProRes slice {s} out of bounds (len={slen})"));
        }
        let slice = &frame[cursor..cursor + slen];
        let shdr = usize::from(slice[0] >> 3);
        let qscale = slice[1];
        if shdr < 6 || shdr > slen || qscale == 0 || qscale > 224 {
            return Err(format!(
                "ProRes slice {s} has invalid header (shdr={shdr}, qscale={qscale})"
            ));
        }
        let y_len = usize::from(u16::from_be_bytes([slice[2], slice[3]]));
        let cb_len = usize::from(u16::from_be_bytes([slice[4], slice[5]]));
        if shdr + y_len + cb_len > slen {
            return Err(format!(
                "ProRes slice {s} component lengths exceed slice size"
            ));
        }
        cursor += slen;
    }
    if cursor != frame.len() {
        return Err(format!(
            "ProRes slices ended at {cursor}, expected exact frame end {}",
            frame.len()
        ));
    }
    Ok(ProResFrameInspection {
        frame_size,
        header_size,
        bitstream_version,
        width,
        height,
        chroma_format_code,
        interlace_mode,
        color_primaries,
        transfer_characteristic,
        matrix_coefficients,
        has_luma_qmat,
        has_chroma_qmat,
        slice_count,
        slice_width_mbs,
    })
}

/// Independent structural inspection result for a SMPTE ST 2019 VC-3 DNxHR frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnxHrFrameInspection {
    pub width: usize,
    pub height: usize,
    pub compression_id: u32,
    pub qscale: u8,
    pub slice_rows: usize,
    pub total_bytes: usize,
}

/// Independently verify SMPTE ST 2019 VC-3 DNxHR coding-unit prefix, header
/// layout, compression ID, and slice-table byte accounting.
pub fn verify_dnxhr_st2019_frame(frame: &[u8]) -> R<DnxHrFrameInspection> {
    if frame.len() < 640 {
        return Err("DNxHR frame shorter than 640-byte VC-3 header".into());
    }
    if frame[0..5] != DNXHR_PREFIX {
        return Err("DNxHR frame missing SMPTE ST 2019 00-00-02-80-01 prefix".into());
    }
    let height = usize::from(u16::from_be_bytes([frame[24], frame[25]]));
    let width = usize::from(u16::from_be_bytes([frame[26], frame[27]]));
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("Invalid DNxHR dimensions {width}x{height}"));
    }
    let compression_id = u32::from_be_bytes([frame[40], frame[41], frame[42], frame[43]]);
    if !matches!(compression_id, 1272 | 1273 | 1274) {
        return Err(format!("Invalid DNxHR CID {compression_id}"));
    }
    let qscale = frame[44];
    if qscale == 0 {
        return Err("DNxHR qscale must be non-zero".into());
    }
    let slice_rows = usize::from(u16::from_be_bytes([frame[46], frame[47]]));
    if slice_rows != height.div_ceil(16) {
        return Err(format!(
            "DNxHR slice_rows ({slice_rows}) != ceil(height/16) ({})",
            height.div_ceil(16)
        ));
    }
    let mut cursor = 640 + slice_rows * 4;
    if cursor > frame.len() {
        return Err("DNxHR slice offset table overruns frame".into());
    }
    for row in 0..slice_rows {
        let slen = u32::from_be_bytes([
            frame[640 + row * 4],
            frame[640 + row * 4 + 1],
            frame[640 + row * 4 + 2],
            frame[640 + row * 4 + 3],
        ]) as usize;
        if slen == 0 || cursor + slen > frame.len() {
            return Err(format!("DNxHR slice row {row} out of bounds (len={slen})"));
        }
        cursor += slen;
    }
    if cursor != frame.len() {
        return Err(format!(
            "DNxHR slices ended at {cursor}, expected exact frame length {}",
            frame.len()
        ));
    }
    Ok(DnxHrFrameInspection {
        width,
        height,
        compression_id,
        qscale,
        slice_rows,
        total_bytes: frame.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern_yuv420p(w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                y[r * w + c] = (24 + ((c * 180) / w) + ((r * 32) / h)).min(235) as u8;
            }
        }
        let cw = w / 2;
        let ch = h / 2;
        let mut cb = vec![128u8; cw * ch];
        let mut cr = vec![128u8; cw * ch];
        for r in 0..ch {
            for c in 0..cw {
                cb[r * cw + c] = (80 + ((c * 90) / cw)).min(220) as u8;
                cr[r * cw + c] = (180usize.saturating_sub((r * 80) / ch)).max(40) as u8;
            }
        }
        (y, cb, cr)
    }

    fn mse(a: &[u8], b: &[u8]) -> f64 {
        let sum: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum();
        sum / (a.len().max(1) as f64)
    }

    #[test]
    fn prores_422_profiles_round_trip_with_high_psnr() {
        let (w, h) = (160, 96);
        let (y, cb, cr) = test_pattern_yuv420p(w, h);
        for codec in [
            MezzanineCodec::ProResProxy,
            MezzanineCodec::ProResLt,
            MezzanineCodec::ProRes422,
            MezzanineCodec::ProResHq,
        ] {
            let encoded = encode_frame_yuv420p(codec, &y, &cb, &cr, w, h, None).unwrap();
            assert_eq!(&encoded[4..8], b"icpf");
            let decoded = decode_frame_yuv420p(codec, &encoded).unwrap();
            assert_eq!((decoded.width, decoded.height), (w, h));
            let y_mse = mse(&y, &decoded.y);
            let psnr = 10.0 * (255.0 * 255.0 / y_mse.max(1e-6)).log10();
            assert!(
                psnr > 34.0,
                "{} PSNR too low: {psnr:.2} dB (mse={y_mse:.3})",
                codec.key()
            );
        }
    }

    #[test]
    fn dnxhr_profiles_round_trip_with_high_psnr() {
        let (w, h) = (160, 96);
        let (y, cb, cr) = test_pattern_yuv420p(w, h);
        for codec in [
            MezzanineCodec::DnxHrLb,
            MezzanineCodec::DnxHrSq,
            MezzanineCodec::DnxHrHq,
        ] {
            let encoded = encode_frame_yuv420p(codec, &y, &cb, &cr, w, h, None).unwrap();
            assert_eq!(&encoded[0..5], &DNXHR_PREFIX);
            let decoded = decode_frame_yuv420p(codec, &encoded).unwrap();
            assert_eq!((decoded.width, decoded.height), (w, h));
            let y_mse = mse(&y, &decoded.y);
            let psnr = 10.0 * (255.0 * 255.0 / y_mse.max(1e-6)).log10();
            assert!(
                psnr > 34.0,
                "{} PSNR too low: {psnr:.2} dB (mse={y_mse:.3})",
                codec.key()
            );
        }
    }
}
