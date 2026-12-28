//! Owned pure-Rust SMPTE RDD 36 10-bit intraframe mezzanine encoder and
//! decoder for edit-ready NLE ingest.
//!
//! Supports the four standard 4:2:2 profiles (`apco` Proxy, `apcs` LT, `apcn`
//! Standard, `apch` HQ) and the full-resolution chroma profiles (`ap4h` 4444,
//! `ap4x` 4444 XQ), writes spec-compliant `icpf` frame containers with
//! 148-byte frame headers, quantization matrices, progressive 8x8 DCT,
//! Golomb-Rice / Exp-Golomb DC and AC slice coding, SMPTE RDD 36 lossless
//! differential/RLE alpha coding (8-bit or 16-bit), and includes a matching
//! full bitstream decoder for end-to-end verification.
//!
//! A 4:4:4 frame codes Cb and Cr at full picture resolution in SMPTE RDD 36
//! Figure 8 column-major macroblock order beside luma. A 4:4:4:4 frame adds a
//! lossless coded alpha plane (up to 16 bits per sample); the frame header
//! signals its bit depth (`alpha_channel_type` = 1 or 2) and the 8-byte slice
//! header carries the Cr byte length with the alpha payload as the remainder.

use std::f64::consts::PI;

pub type R<T> = Result<T, String>;

/// SMPTE RDD 36 intraframe mezzanine profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProResProfile {
    /// SMPTE RDD 36 422 Proxy (`apco`) — lightweight offline proxy editing.
    Proxy,
    /// SMPTE RDD 36 422 LT (`apcs`) — broadcast / compact mezzanine.
    Lt,
    /// SMPTE RDD 36 422 (`apcn`) — standard edit-ready mezzanine.
    Standard,
    /// SMPTE RDD 36 422 HQ (`apch`) — high-bitrate mastering mezzanine.
    Hq,
    /// SMPTE RDD 36 4444 (`ap4h`) — full-resolution 4:4:4 chroma mezzanine.
    Yuv4444,
    /// SMPTE RDD 36 4444 XQ (`ap4x`) — extended-quality 4:4:4 mezzanine.
    Yuv4444Xq,
}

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

impl ProResProfile {
    /// QuickTime sample entry FourCC.
    pub const fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Proxy => *b"apco",
            Self::Lt => *b"apcs",
            Self::Standard => *b"apcn",
            Self::Hq => *b"apch",
            Self::Yuv4444 => *b"ap4h",
            Self::Yuv4444Xq => *b"ap4x",
        }
    }

    /// Canonical settings identifier.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Proxy => "prores_proxy",
            Self::Lt => "prores_lt",
            Self::Standard => "prores_422",
            Self::Hq => "prores_422_hq",
            Self::Yuv4444 => "prores_4444",
            Self::Yuv4444Xq => "prores_4444_xq",
        }
    }

    /// QuickTime `stsd` 32-byte Pascal compressor name.
    pub fn compressor_name(self) -> [u8; 32] {
        let text = match self {
            Self::Proxy => "SMPTE RDD 36 422 Proxy",
            Self::Lt => "SMPTE RDD 36 422 LT",
            Self::Standard => "SMPTE RDD 36 422",
            Self::Hq => "SMPTE RDD 36 422 HQ",
            Self::Yuv4444 => "SMPTE RDD 36 4444",
            Self::Yuv4444Xq => "SMPTE RDD 36 4444 XQ",
        };
        let mut out = [0u8; 32];
        let len = text.len().min(31);
        out[0] = len as u8;
        out[1..1 + len].copy_from_slice(&text.as_bytes()[..len]);
        out
    }

    /// Default quantization scale (`1..=224`) matching each profile's quality tier.
    pub const fn default_qscale(self) -> u8 {
        match self {
            Self::Proxy => 16,
            Self::Lt => 10,
            Self::Standard => 6,
            Self::Hq => 3,
            Self::Yuv4444 => 4,
            Self::Yuv4444Xq => 2,
        }
    }

    /// Alias matching SMPTE RDD 36 quantization index naming.
    pub const fn default_qidx(self) -> u8 {
        self.default_qscale()
    }

    /// Picture chroma format code: `2` is 4:2:2, `3` is 4:4:4.
    pub const fn chroma_format(self) -> u8 {
        match self {
            Self::Proxy | Self::Lt | Self::Standard | Self::Hq => 2,
            Self::Yuv4444 | Self::Yuv4444Xq => 3,
        }
    }

    /// True when the profile codes chroma at full picture resolution.
    pub const fn is_444(self) -> bool {
        matches!(self, Self::Yuv4444 | Self::Yuv4444Xq)
    }

    /// Luma matrix for the original single-matrix encoder API.
    pub const fn quant_matrix(self) -> &'static [u8; 64] {
        match self {
            Self::Proxy => &QMAT_PROXY,
            Self::Lt => &QMAT_LT,
            Self::Standard => &QMAT_STANDARD,
            Self::Hq | Self::Yuv4444 | Self::Yuv4444Xq => &QMAT_HQ,
        }
    }
    /// Parse a profile name or QuickTime FourCC.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prores_proxy" | "prores-proxy" | "apco" => Some(Self::Proxy),
            "prores_lt" | "prores-lt" | "apcs" => Some(Self::Lt),
            "prores" | "prores_422" | "prores-422" | "prores422" | "apcn" => Some(Self::Standard),
            "prores_hq" | "prores-hq" | "prores_422_hq" | "prores422hq" | "apch" => Some(Self::Hq),
            "prores_4444" | "prores-4444" | "prores4444" | "ap4h" => Some(Self::Yuv4444),
            "prores_4444_xq" | "prores-4444-xq" | "prores4444xq" | "ap4x" => Some(Self::Yuv4444Xq),
            _ => None,
        }
    }

    /// Standard SMPTE RDD 36 8x8 luma quantization matrix in raster order.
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

    /// Standard SMPTE RDD 36 8x8 chroma quantization matrix in raster order.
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

    pub fn from_fourcc(fourcc: [u8; 4]) -> Option<Self> {
        match &fourcc {
            b"apco" => Some(Self::Proxy),
            b"apcs" => Some(Self::Lt),
            b"apcn" => Some(Self::Standard),
            b"apch" => Some(Self::Hq),
            b"ap4h" => Some(Self::Yuv4444),
            b"ap4x" => Some(Self::Yuv4444Xq),
            _ => None,
        }
    }
}

/// SMPTE RDD 36 Figure 6 row-major 8x8 block offsets within a 16x16 luma macroblock.
const LUMA_BLOCK_OFFSETS: [(usize, usize); 4] = [(0, 0), (8, 0), (0, 8), (8, 8)];

/// SMPTE RDD 36 Figure 8 column-major 8x8 block offsets within a 16x16 4:4:4 chroma macroblock.
const CHROMA_444_BLOCK_OFFSETS: [(usize, usize); 4] = [(0, 0), (0, 8), (8, 0), (8, 8)];

/// SMPTE RDD 36 progressive 8x8 zigzag scan order (Table 12).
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

/// SMPTE RDD 36 DC difference codebook table (Table 11).
const DC_CODEBOOK: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
const FIRST_DC_CODEBOOK: u8 = 0xB8;

/// SMPTE RDD 36 AC run codebook table (Table 12).
const RUN_CODEBOOK: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29,
    0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];

/// SMPTE RDD 36 AC level codebook table (Table 13).
const LEVEL_CODEBOOK: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];

/// Color signaling metadata written into the SMPTE RDD 36 frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProResColorInfo {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub interlace_mode: u8,
}

pub type ProResColor = ProResColorInfo;

impl Default for ProResColorInfo {
    fn default() -> Self {
        Self {
            primaries: 1, // BT.709
            transfer: 1,  // BT.709
            matrix: 1,    // BT.709
            interlace_mode: 0,
        }
    }
}

/// Map SMPTE RDD 36 quantization index `1..=224` to linear `qscale`.
pub fn qidx_to_qscale(qidx: u8) -> i32 {
    decode_qscale(qidx.clamp(1, 224))
}

/// Decoded 10-bit picture (`y`: `w * h`, `cb`/`cr`: chroma width times `h`)
/// with optional full-precision lossless alpha (`alpha16`: `w * h`).
///
/// A 4:2:2 frame carries half-width chroma planes; a 4:4:4 frame carries
/// full-width chroma planes. A 4:4:4:4 frame adds a lossless alpha plane
/// decoded from SMPTE RDD 36 Section 7.2 8-bit or 16-bit alpha data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedProResFrame {
    pub width: usize,
    pub height: usize,
    pub frame_rate_code: u8,
    pub color: ProResColorInfo,
    /// Picture chroma format code: `2` is 4:2:2, `3` is 4:4:4.
    pub chroma_format: u8,
    pub y10: Vec<u16>,
    pub cb10: Vec<u16>,
    pub cr10: Vec<u16>,
    /// Coded lossless alpha plane of a 4:4:4:4 frame in 16-bit precision
    /// (8-bit source alpha expanded via `(a << 8) | a`, 16-bit source alpha
    /// preserved bit-for-bit); absent when `alpha_channel_type == 0`.
    pub alpha16: Option<Vec<u16>>,
    /// Source alpha precision declared in the frame header (`0`, `8`, or `16`).
    pub alpha_bits: u8,
}

impl DecodedProResFrame {
    /// Width of one chroma plane in samples.
    pub fn chroma_width(&self) -> usize {
        if self.chroma_format == 3 {
            self.width
        } else {
            self.width / 2
        }
    }

    /// Downsample decoded 10-bit planes back to 8-bit planar YUV420p.
    pub fn to_yuv420p_8bit(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = self
            .y10
            .iter()
            .map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8)
            .collect();
        let cw = self.chroma_width();
        let ch = self.height / 2;
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for row in 0..ch {
            let r0 = (row * 2).min(self.height.saturating_sub(1));
            let r1 = (row * 2 + 1).min(self.height.saturating_sub(1));
            for x in 0..cw {
                let c0 = u32::from(self.cb10[r0 * cw + x]);
                let c1 = u32::from(self.cb10[r1 * cw + x]);
                let avg_c = ((c0 + c1 + 4) >> 3).min(255) as u8;
                u.push(avg_c);
                let d0 = u32::from(self.cr10[r0 * cw + x]);
                let d1 = u32::from(self.cr10[r1 * cw + x]);
                let avg_d = ((d0 + d1 + 4) >> 3).min(255) as u8;
                v.push(avg_d);
            }
        }
        (y, u, v)
    }
}

/// SMPTE RDD 36 4:2:2 intraframe mezzanine encoder.
#[derive(Clone, Debug)]
pub struct ProResEncoder {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub profile: ProResProfile,
    pub qscale: u8,
    /// Quantization index used by callers of the original encoder.
    pub qidx: u8,
    pub color: ProResColorInfo,
    dct_cos: [[f64; 8]; 8],
    last_frame_bytes: Option<Vec<u8>>,
}

impl ProResEncoder {
    pub fn new(width: usize, height: usize, profile: ProResProfile) -> Self {
        Self {
            width,
            height,
            fps: (30, 1),
            profile,
            qscale: profile.default_qscale(),
            qidx: profile.default_qidx(),
            color: ProResColorInfo::default(),
            dct_cos: build_dct_cos_table(),
            last_frame_bytes: None,
        }
    }

    pub fn encode_yuv422_10bit(&self, y: &[u16], cb: &[u16], cr: &[u16]) -> Vec<u8> {
        self.encode_yuv422p10(y, cb, cr).unwrap_or_default()
    }

    pub fn with_color(mut self, color: ProResColorInfo) -> Self {
        self.color = color;
        self
    }

    pub fn with_fps(mut self, fps: (u32, u32)) -> Self {
        self.fps = (fps.0.max(1), fps.1.max(1));
        self
    }

    pub fn fourcc(&self) -> [u8; 4] {
        self.profile.fourcc()
    }

    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame_bytes.as_deref()
    }

    /// Encode one 8-bit planar YUV420p frame into a complete SMPTE RDD 36
    /// intraframe and retain the last encoded frame for container writers.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let frame = self.encode_yuv420p_checked(y, u, v).unwrap_or_default();
        self.last_frame_bytes = Some(frame.clone());
        frame
    }

    /// Encode one 10-bit planar YUV422p10 frame into a complete SMPTE RDD 36
    /// `icpf` frame atom.
    pub fn encode_yuv422p10(&self, y10: &[u16], cb10: &[u16], cr10: &[u16]) -> R<Vec<u8>> {
        self.encode_planes(y10, cb10, cr10, None, 0, 2)
    }

    /// Encode one 10-bit planar YUV 4:4:4 frame into a complete SMPTE RDD 36
    /// `icpf` frame atom with chroma at full picture resolution.
    pub fn encode_yuv444p10(&self, y10: &[u16], cb10: &[u16], cr10: &[u16]) -> R<Vec<u8>> {
        self.encode_planes(y10, cb10, cr10, None, 0, 3)
    }

    /// Encode one 10-bit planar YUV 4:4:4:4 frame with a lossless 16-bit alpha
    /// plane (`alpha_channel_type = 2`) into a complete SMPTE RDD 36 `icpf`
    /// frame atom.
    pub fn encode_yuv4444_alpha16(
        &self,
        y10: &[u16],
        cb10: &[u16],
        cr10: &[u16],
        alpha16: &[u16],
    ) -> R<Vec<u8>> {
        self.encode_planes(y10, cb10, cr10, Some(alpha16), 16, 3)
    }

    /// Encode one 10-bit planar YUV 4:4:4:4 frame with a lossless 8-bit alpha
    /// plane (`alpha_channel_type = 1`) into a complete SMPTE RDD 36 `icpf`
    /// frame atom.
    pub fn encode_yuv4444_alpha8(
        &self,
        y10: &[u16],
        cb10: &[u16],
        cr10: &[u16],
        alpha8: &[u8],
    ) -> R<Vec<u8>> {
        let alpha_u16: Vec<u16> = alpha8.iter().map(|&a| u16::from(a)).collect();
        self.encode_planes(y10, cb10, cr10, Some(&alpha_u16), 8, 3)
    }

    /// Encode one 10-bit planar YUV 4:4:4:4 frame with a 10-bit alpha plane
    /// expanded losslessly into 16-bit SMPTE RDD 36 alpha (`alpha_channel_type = 2`).
    pub fn encode_yuv4444p10(
        &self,
        y10: &[u16],
        cb10: &[u16],
        cr10: &[u16],
        alpha10: &[u16],
    ) -> R<Vec<u8>> {
        let alpha16 = alpha10_to_16bit(alpha10);
        self.encode_yuv4444_alpha16(y10, cb10, cr10, &alpha16)
    }

    /// Encode one 8-bit planar YUV420p frame by upsampling cleanly to 10-bit
    /// 4:2:2 or 4:4:4 (`y << 2`, chroma interpolated to the coded resolution)
    /// and coding a full SMPTE RDD 36 intraframe.
    pub fn encode_yuv420p_checked(&self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        if w < 16 || h < 16 || w % 2 != 0 || h % 2 != 0 {
            return Err("ProRes requires even dimensions of at least 16x16".into());
        }
        let y_len = w * h;
        let cw = w / 2;
        let ch420 = h / 2;
        if y.len() < y_len || u.len() < cw * ch420 || v.len() < cw * ch420 {
            return Err("ProRes input YUV420p planes truncated".into());
        }
        let mut y10 = Vec::with_capacity(y_len);
        for &px in &y[..y_len] {
            y10.push(u16::from(px) << 2);
        }
        if self.profile.is_444() {
            let mut cb10 = vec![512u16; w * h];
            let mut cr10 = vec![512u16; w * h];
            for row in 0..h {
                let src_r0 = (row / 2).min(ch420 - 1);
                let src_r1 = (src_r0 + 1).min(ch420 - 1);
                let odd = (row & 1) == 1;
                for x in 0..w {
                    let src_x = (x / 2).min(cw - 1);
                    let u0 = u16::from(u[src_r0 * cw + src_x]) << 2;
                    let u1 = u16::from(u[src_r1 * cw + src_x]) << 2;
                    let v0 = u16::from(v[src_r0 * cw + src_x]) << 2;
                    let v1 = u16::from(v[src_r1 * cw + src_x]) << 2;
                    cb10[row * w + x] = if odd { (u0 + 3 * u1 + 2) / 4 } else { (3 * u0 + u1 + 2) / 4 };
                    cr10[row * w + x] = if odd { (v0 + 3 * v1 + 2) / 4 } else { (3 * v0 + v1 + 2) / 4 };
                }
            }
            return self.encode_yuv444p10(&y10, &cb10, &cr10);
        }
        let mut cb10 = vec![512u16; cw * h];
        let mut cr10 = vec![512u16; cw * h];
        for row in 0..h {
            let src_r0 = (row / 2).min(ch420 - 1);
            let src_r1 = (src_r0 + 1).min(ch420 - 1);
            let odd = (row & 1) == 1;
            for x in 0..cw {
                let u0 = u16::from(u[src_r0 * cw + x]) << 2;
                let u1 = u16::from(u[src_r1 * cw + x]) << 2;
                let v0 = u16::from(v[src_r0 * cw + x]) << 2;
                let v1 = u16::from(v[src_r1 * cw + x]) << 2;
                cb10[row * cw + x] = if odd { (u0 + 3 * u1 + 2) / 4 } else { (3 * u0 + u1 + 2) / 4 };
                cr10[row * cw + x] = if odd { (v0 + 3 * v1 + 2) / 4 } else { (3 * v0 + v1 + 2) / 4 };
            }
        }
        self.encode_yuv422p10(&y10, &cb10, &cr10)
    }

    /// The profile this encoder writes.
    pub fn profile(&self) -> ProResProfile {
        self.profile
    }

    /// Set the quantization scale used by later encodes (`1..=224`).
    ///
    /// The scale is a runtime parameter: a lower scale codes finer detail at a
    /// higher bitrate, a higher scale codes a smaller frame.
    pub fn with_quality(mut self, qscale: u8) -> Self {
        self.qscale = qscale.clamp(1, 224);
        self
    }

    /// Encode one 10-bit planar picture (plus optional 8-bit or 16-bit lossless
    /// alpha plane) into a complete SMPTE RDD 36 `icpf` frame atom.
    ///
    /// `chroma_format` is `2` for 4:2:2 and `3` for 4:4:4; `alpha_plane` adds a
    /// lossless SMPTE RDD 36 Section 7.2 alpha plane and is only accepted with
    /// 4:4:4 chroma and `alpha_bits` equal to `8` or `16`.
    fn encode_planes(
        &self,
        y10: &[u16],
        cb10: &[u16],
        cr10: &[u16],
        alpha_plane: Option<&[u16]>,
        alpha_bits: u8,
        chroma_format: u8,
    ) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = if chroma_format == 3 { w } else { w / 2 };
        if y10.len() < w * h || cb10.len() < cw * h || cr10.len() < cw * h {
            return Err("ProRes input YUV planes truncated".into());
        }
        let alpha_channel_type: u8 = if let Some(alpha) = alpha_plane {
            if chroma_format != 3 {
                return Err("ProRes alpha plane requires 4:4:4 chroma".into());
            }
            if alpha.len() < w * h {
                return Err("ProRes input alpha plane truncated".into());
            }
            match alpha_bits {
                8 => 1,
                16 => 2,
                other => {
                    return Err(format!(
                        "ProRes alpha bit depth must be 8 or 16 (got {other})"
                    ));
                }
            }
        } else {
            0
        };
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let log2_slice_mb_w = 3u8; // up to 8 MBs (128 px) per slice
        let max_slice_mbs = 1usize << log2_slice_mb_w;

        // Partition each macroblock row into power-of-2 slice widths (8, 4, 2, 1).
        let row_slices = partition_row_slices(mb_w, max_slice_mbs);
        let slice_count = row_slices.len() * mb_h;
        if slice_count > usize::from(u16::MAX) {
            return Err("ProRes slice count exceeds 16-bit header field".into());
        }

        let luma_qmat = self.profile.luma_qmat();
        let chroma_qmat = self.profile.chroma_qmat();
        let qscale_code = if self.qscale == self.profile.default_qscale() {
            self.qidx
        } else {
            self.qscale
        }.clamp(1, 224);
        let qscale_val = decode_qscale(qscale_code);

        // Encode slices (each slice is fully independent; parallelize across CPU cores per R4).
        let mut slice_specs: Vec<(usize, usize, usize)> = Vec::with_capacity(slice_count);
        for mb_y in 0..mb_h {
            let mut mb_x = 0usize;
            for &count in &row_slices {
                slice_specs.push((mb_y, mb_x, count));
                mb_x += count;
            }
        }

        let encoded_slices: Vec<Vec<u8>> = encode_slices_parallel(
            &slice_specs,
            w,
            h,
            y10,
            cb10,
            cr10,
            alpha_plane,
            alpha_bits,
            chroma_format,
            &luma_qmat,
            &chroma_qmat,
            qscale_code,
            qscale_val,
            &self.dct_cos,
        )?;

        let mut slice_table = Vec::with_capacity(slice_count * 2);
        let mut total_slice_bytes = 0usize;
        for sl in &encoded_slices {
            let sl_len = u16::try_from(sl.len())
                .map_err(|_| "ProRes slice exceeds 65535-byte limit".to_string())?;
            slice_table.extend_from_slice(&sl_len.to_be_bytes());
            total_slice_bytes += sl.len();
        }

        let picture_size = 8 + slice_table.len() + total_slice_bytes;
        let frame_header_size: u16 = 20 + 64 + 64; // 148 bytes
        let total_frame_size = 8 + usize::from(frame_header_size) + picture_size;

        let mut out = Vec::with_capacity(total_frame_size);
        // Frame container atom
        out.extend_from_slice(&(total_frame_size as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");
        // Frame header (148 bytes)
        out.extend_from_slice(&frame_header_size.to_be_bytes());
        out.push(0); // reserved
        out.push(if chroma_format == 3 { 1 } else { 0 }); // bitstream_version (0 = 4:2:2, 1 = 4:4:4)
        out.extend_from_slice(b"    "); // neutral creator placeholder (no creator/tool tag)
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(chroma_format << 6); // chroma_format (2 = 4:2:2, 3 = 4:4:4), progressive=0
        out.push(0x10 | (fps_to_prores_code(self.fps) & 0x0F));
        out.push(self.color.primaries);
        out.push(self.color.transfer);
        out.push(self.color.matrix);
        // source format 0; alpha_channel_type: 0 = none, 1 = 8-bit lossless, 2 = 16-bit lossless.
        out.push(alpha_channel_type);
        out.push(0x00); // reserved
        out.push(0x03); // load both luma and chroma qmats
        out.extend_from_slice(&luma_qmat);
        out.extend_from_slice(&chroma_qmat);
        debug_assert_eq!(out.len(), 8 + usize::from(frame_header_size));

        // Picture header (8 bytes)
        out.push(8u8 << 3); // picture header size = 8 bytes
        out.extend_from_slice(&(picture_size as u32).to_be_bytes());
        out.extend_from_slice(&(slice_count as u16).to_be_bytes());
        out.push(log2_slice_mb_w << 4); // log2_slice_mb_height = 0 (1 MB row)
        // Slice size table + slice payloads
        out.extend_from_slice(&slice_table);
        for sl in encoded_slices {
            out.extend_from_slice(&sl);
        }
        debug_assert_eq!(out.len(), total_frame_size);
        Ok(out)
    }

    /// Encode one 16-bit RGB picture into a complete intraframe.
    ///
    /// A 4:4:4 profile keeps chroma at full picture resolution; a 4:2:2
    /// profile averages chroma across each horizontal pair.
    pub fn encode_rgb16(&self, rgb: &[u16]) -> R<Vec<u8>> {
        let (y10, cb10, cr10) =
            rgb16_to_ycbcr444p10(rgb, self.width, self.height, self.color.matrix)?;
        if self.profile.is_444() {
            return self.encode_yuv444p10(&y10, &cb10, &cr10);
        }
        let cw = self.width / 2;
        let h = self.height;
        let mut cb_sub = vec![512u16; cw * h];
        let mut cr_sub = vec![512u16; cw * h];
        for row in 0..h {
            for col in 0..cw {
                let x0 = (col * 2).min(self.width - 1);
                let x1 = (x0 + 1).min(self.width - 1);
                let cb = (u32::from(cb10[row * self.width + x0])
                    + u32::from(cb10[row * self.width + x1])
                    + 1)
                    / 2;
                let cr = (u32::from(cr10[row * self.width + x0])
                    + u32::from(cr10[row * self.width + x1])
                    + 1)
                    / 2;
                cb_sub[row * cw + col] = cb as u16;
                cr_sub[row * cw + col] = cr as u16;
            }
        }
        self.encode_yuv422p10(&y10, &cb_sub, &cr_sub)
    }

    /// Encode one 16-bit RGBA picture into a complete 4:4:4:4 intraframe with a
    /// lossless 16-bit coded alpha plane beside the colour components.
    pub fn encode_rgba16(&self, rgba: &[u16]) -> R<Vec<u8>> {
        if !self.profile.is_444() {
            return Err("ProRes alpha plane requires a 4:4:4 profile".into());
        }
        let pixels = self.width * self.height;
        if rgba.len() < pixels * 4 {
            return Err("ProRes input RGBA16 buffer truncated".into());
        }
        let mut rgb = Vec::with_capacity(pixels * 3);
        let mut alpha16 = Vec::with_capacity(pixels);
        for i in 0..pixels {
            rgb.push(rgba[i * 4]);
            rgb.push(rgba[i * 4 + 1]);
            rgb.push(rgba[i * 4 + 2]);
            alpha16.push(rgba[i * 4 + 3]);
        }
        let (y10, cb10, cr10) =
            rgb16_to_ycbcr444p10(&rgb, self.width, self.height, self.color.matrix)?;
        self.encode_yuv4444_alpha16(&y10, &cb10, &cr10, &alpha16)
    }
}

/// Convert 16-bit RGB samples into 10-bit YCbCr planes at full resolution.
pub fn rgb16_to_ycbcr444p10(
    rgb: &[u16],
    width: usize,
    height: usize,
    matrix: u8,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if width == 0 || height == 0 {
        return Err("ProRes picture dimensions must be positive".into());
    }
    let pixels = width.checked_mul(height).ok_or("ProRes picture size overflow")?;
    if rgb.len() < pixels * 3 {
        return Err("ProRes input RGB16 buffer truncated".into());
    }
    let (kr, kb) = match matrix {
        9 => (0.2627f64, 0.0593f64),
        5 | 6 => (0.2990f64, 0.1140f64),
        _ => (0.2126f64, 0.0722f64),
    };
    let kg = 1.0 - kr - kb;
    let mut y10 = vec![512u16; pixels];
    let mut cb10 = vec![512u16; pixels];
    let mut cr10 = vec![512u16; pixels];
    for i in 0..pixels {
        let r = f64::from(rgb[i * 3]) / 65_535.0;
        let g = f64::from(rgb[i * 3 + 1]) / 65_535.0;
        let b = f64::from(rgb[i * 3 + 2]) / 65_535.0;
        let yv = kr * r + kg * g + kb * b;
        let cb = (b - yv) / (2.0 * (1.0 - kb));
        let cr = (r - yv) / (2.0 * (1.0 - kr));
        y10[i] = (64.0 + yv * 876.0).clamp(4.0, 1019.0) as u16;
        cb10[i] = (512.0 + cb * 896.0).clamp(4.0, 1019.0) as u16;
        cr10[i] = (512.0 + cr * 896.0).clamp(4.0, 1019.0) as u16;
    }
    Ok((y10, cb10, cr10))
}

/// Convert 16-bit alpha samples into the 10-bit alpha range.
pub fn alpha16_to_10bit(alpha16: &[u16]) -> Vec<u16> {
    alpha16
        .iter()
        .map(|&a| ((u32::from(a) * 1023 + 32_767) / 65_535) as u16)
        .collect()
}

/// Convert decoded 10-bit alpha samples back to 16-bit alpha.
pub fn alpha10_to_16bit(alpha10: &[u16]) -> Vec<u16> {
    let mut out = vec![0u16; alpha10.len()];
    alpha10_to_16bit_into(&mut out, alpha10);
    out
}

/// Convert decoded 10-bit alpha samples back to 16-bit alpha, in place.
///
/// Ten-bit alpha carries 1024 levels and sixteen-bit alpha carries 65536, so
/// every coded sample is scaled across the wider range.
pub fn alpha10_to_16bit_into(dst: &mut [u16], src: &[u16]) {
    for (out, &sample) in dst.iter_mut().zip(src.iter()) {
        *out = ((u32::from(sample) * 65_535 + 511) / 1023) as u16;
    }
}

/// Convert a decoded frame into 16-bit RGBA samples.
///
/// A 4:4:4 frame keeps one chroma sample per pixel; a 4:2:2 frame shares each
/// chroma sample across a horizontal pair. An alpha plane, when the frame
/// carries one, is passed through at 16 bits; every other frame is opaque.
pub fn decoded_to_rgba16(decoded: &DecodedProResFrame) -> R<Vec<u16>> {
    let w = decoded.width;
    let h = decoded.height;
    if w == 0 || h == 0 {
        return Err("Decoded ProRes frame has zero dimensions".into());
    }
    let cw = decoded.chroma_width();
    if decoded.y10.len() < w * h
        || decoded.cb10.len() < cw * h
        || decoded.cr10.len() < cw * h
    {
        return Err("Decoded ProRes frame planes are truncated".into());
    }
    let (kr, kb) = match decoded.color.matrix {
        9 => (0.2627f64, 0.0593f64),
        5 | 6 => (0.2990f64, 0.1140f64),
        _ => (0.2126f64, 0.0722f64),
    };
    let kg = 1.0 - kr - kb;
    let r_v = 2.0 * (1.0 - kr);
    let b_u = 2.0 * (1.0 - kb);
    let g_u = -2.0 * kb * (1.0 - kb) / kg;
    let g_v = -2.0 * kr * (1.0 - kr) / kg;
    let alpha16 = decoded.alpha16.as_deref();
    if let Some(a) = alpha16 {
        if a.len() < w * h {
            return Err("Decoded ProRes alpha plane is truncated".into());
        }
    }
    let mut out = vec![0u16; w * h * 4];
    for row in 0..h {
        for col in 0..w {
            let y_val = (f64::from(decoded.y10[row * w + col]) - 64.0) / 876.0;
            let cx = if decoded.chroma_format == 3 { col } else { col / 2 };
            let u_val = (f64::from(decoded.cb10[row * cw + cx]) - 512.0) / 896.0;
            let v_val = (f64::from(decoded.cr10[row * cw + cx]) - 512.0) / 896.0;
            let r = (y_val + r_v * v_val).clamp(0.0, 1.0);
            let g = (y_val + g_u * u_val + g_v * v_val).clamp(0.0, 1.0);
            let b = (y_val + b_u * u_val).clamp(0.0, 1.0);
            let i = row * w + col;
            out[i * 4] = (r * 65_535.0).round() as u16;
            out[i * 4 + 1] = (g * 65_535.0).round() as u16;
            out[i * 4 + 2] = (b * 65_535.0).round() as u16;
            out[i * 4 + 3] = alpha16.map_or(65_535, |a| a[i]);
        }
    }
    Ok(out)
}

/// Decode a complete SMPTE RDD 36 `icpf` intraframe back into 10-bit planar
/// YUV samples.
pub fn decode_prores_frame(frame: &[u8]) -> R<DecodedProResFrame> {
    if frame.len() < 16 || &frame[4..8] != b"icpf" {
        return Err("ProRes frame missing icpf atom header".into());
    }
    let declared_size = u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize;
    if declared_size > frame.len() || declared_size < 28 {
        return Err(format!(
            "ProRes declared frame size {declared_size} exceeds buffer ({} bytes)",
            frame.len()
        ));
    }
    let hdr = &frame[8..declared_size];
    let hdr_size = u16::from_be_bytes([hdr[0], hdr[1]]) as usize;
    if hdr_size < 20 || hdr_size > hdr.len() {
        return Err("ProRes frame header truncated".into());
    }
    // Keep the prediction and transform conventions of both existing
    // recording writers when reading their previously authored files.
    let coding = match &hdr[4..8] {
        b"dl00" => CoefficientCoding::Original,
        b"pr42" => CoefficientCoding::Progressive422,
        _ => CoefficientCoding::Standard,
    };
    let width = u16::from_be_bytes([hdr[8], hdr[9]]) as usize;
    let height = u16::from_be_bytes([hdr[10], hdr[11]]) as usize;
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("ProRes invalid dimensions {width}x{height}"));
    }
    let chroma_format = (hdr[12] >> 6) & 0x03;
    if chroma_format != 2 && chroma_format != 3 {
        return Err(format!(
            "ProRes unsupported chroma format {chroma_format} (expected 4:2:2 or 4:4:4)"
        ));
    }
    // Lower 4 bits of byte 17 signal alpha_channel_type: 0 = none, 1 = 8-bit, 2 = 16-bit.
    let alpha_channel_type = hdr[17] & 0x0F;
    let alpha_bits: u8 = match alpha_channel_type {
        0 => 0,
        1 => 8,
        2 => 16,
        other => {
            return Err(format!(
                "ProRes unsupported alpha_channel_type {other} (expected 0, 1, or 2)"
            ));
        }
    };
    let has_alpha = alpha_bits != 0;
    if has_alpha && chroma_format != 3 {
        return Err("ProRes alpha plane requires 4:4:4 chroma".into());
    }
    let frame_rate_code = hdr[13] & 0x0F;
    let color = ProResColorInfo {
        primaries: hdr[14],
        transfer: hdr[15],
        matrix: hdr[16],
        interlace_mode: (hdr[12] >> 2) & 0x03,
    };
    let qmat_flags = hdr[19];
    let mut cursor = 20usize;
    let mut luma_qmat = [4u8; 64];
    let mut chroma_qmat = [4u8; 64];
    if (qmat_flags & 0x02) != 0 {
        if cursor + 64 > hdr_size {
            return Err("ProRes luma qmat truncated".into());
        }
        luma_qmat.copy_from_slice(&hdr[cursor..cursor + 64]);
        cursor += 64;
    }
    if (qmat_flags & 0x01) != 0 {
        if cursor + 64 > hdr_size {
            return Err("ProRes chroma qmat truncated".into());
        }
        chroma_qmat.copy_from_slice(&hdr[cursor..cursor + 64]);
    } else {
        chroma_qmat = luma_qmat;
    }

    let pic = &hdr[hdr_size..];
    if pic.len() < 8 {
        return Err("ProRes picture header truncated".into());
    }
    let pic_hdr_size = usize::from(pic[0] >> 3);
    let pic_size = u32::from_be_bytes(pic[1..5].try_into().unwrap()) as usize;
    let slice_count = u16::from_be_bytes([pic[5], pic[6]]) as usize;
    let log2_slice_mb_w = (pic[7] >> 4) & 0x0F;
    if pic_hdr_size < 8 || pic_size > pic.len() {
        return Err("ProRes picture payload truncated".into());
    }
    let table_start = pic_hdr_size;
    let table_end = table_start + slice_count * 2;
    if table_end > pic_size {
        return Err("ProRes slice table truncated".into());
    }
    let mut slice_sizes = Vec::with_capacity(slice_count);
    for i in 0..slice_count {
        let off = table_start + i * 2;
        slice_sizes.push(u16::from_be_bytes([pic[off], pic[off + 1]]) as usize);
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let max_slice_mbs = 1usize << log2_slice_mb_w.min(6);
    let row_slices = partition_row_slices(mb_w, max_slice_mbs);
    if row_slices.len() * mb_h != slice_count {
        return Err(format!(
            "ProRes slice count mismatch: header has {slice_count}, geometry expects {}",
            row_slices.len() * mb_h
        ));
    }

    let dct_cos = build_dct_cos_table();
    let cw = if chroma_format == 3 { width } else { width / 2 };
    let chroma_blocks = if chroma_format == 3 { 4 } else { 2 };
    let mut y10 = vec![512u16; width * height];
    let mut cb10 = vec![512u16; cw * height];
    let mut cr10 = vec![512u16; cw * height];
    let mut a16 = if has_alpha {
        Some(vec![65_535u16; width * height])
    } else {
        None
    };

    let mut data_pos = table_end;
    let mut sl_idx = 0usize;
    for mb_y in 0..mb_h {
        let mut mb_x = 0usize;
        for &mb_count in &row_slices {
            let sl_len = slice_sizes[sl_idx];
            sl_idx += 1;
            let sl = pic
                .get(data_pos..data_pos + sl_len)
                .ok_or("ProRes slice data truncated")?;
            data_pos += sl_len;
            if sl.len() < 6 {
                return Err("SMPTE RDD 36 slice header truncated".into());
            }
            let sl_hdr_size = usize::from(sl[0] >> 3);
            let min_hdr = if has_alpha { 8usize } else { 6usize };
            if sl_hdr_size < min_hdr || sl_hdr_size > sl.len() {
                return Err(format!(
                    "SMPTE RDD 36 invalid slice header size {sl_hdr_size} (slice {} bytes)",
                    sl.len()
                ));
            }
            if sl[1] == 0 {
                return Err("SMPTE RDD 36 invalid zero quantization scale".into());
            }
            let qscale = decode_qscale(sl[1]);
            let y_bytes = u16::from_be_bytes([sl[2], sl[3]]) as usize;
            let cb_bytes = u16::from_be_bytes([sl[4], sl[5]]) as usize;
            let (cr_bytes, a_bytes) = if sl_hdr_size >= 8 {
                let cr = u16::from_be_bytes([sl[6], sl[7]]) as usize;
                let used = sl_hdr_size
                    .checked_add(y_bytes)
                    .and_then(|v| v.checked_add(cb_bytes))
                    .and_then(|v| v.checked_add(cr))
                    .ok_or("SMPTE RDD 36 slice component size overflow")?;
                if used > sl.len() {
                    return Err("SMPTE RDD 36 slice component lengths exceed slice size".into());
                }
                (cr, sl.len() - used)
            } else {
                let used = sl_hdr_size
                    .checked_add(y_bytes)
                    .and_then(|v| v.checked_add(cb_bytes))
                    .ok_or("SMPTE RDD 36 slice component size overflow")?;
                if used > sl.len() {
                    return Err("SMPTE RDD 36 slice component lengths exceed slice size".into());
                }
                (sl.len() - used, 0)
            };
            let mut off = sl_hdr_size;
            let y_stream = &sl[off..off + y_bytes];
            off += y_bytes;
            let cb_stream = &sl[off..off + cb_bytes];
            off += cb_bytes;
            let cr_stream = &sl[off..off + cr_bytes];
            off += cr_bytes;
            let a_stream = &sl[off..off + a_bytes];

            let y_blocks =
                decode_component(y_stream, mb_count * 4, &luma_qmat, qscale, &dct_cos, coding)?;
            let cb_blocks = decode_component(
                cb_stream,
                mb_count * chroma_blocks,
                &chroma_qmat,
                qscale,
                &dct_cos,
                coding,
            )?;
            let cr_blocks = decode_component(
                cr_stream,
                mb_count * chroma_blocks,
                &chroma_qmat,
                qscale,
                &dct_cos,
                coding,
            )?;

            for m in 0..mb_count {
                let gx = (mb_x + m) * 16;
                let gy = mb_y * 16;
                // 4 luma 8x8 blocks (SMPTE RDD 36 Figure 6: TL, TR, BL, BR).
                for (bi, &(ox, oy)) in LUMA_BLOCK_OFFSETS.iter().enumerate() {
                    store_block_10(&y_blocks[m * 4 + bi], &mut y10, width, height, gx + ox, gy + oy);
                }
                if chroma_format == 3 {
                    // 4:4:4 chroma: four 8x8 blocks per macroblock in SMPTE RDD 36
                    // Figure 8 column-major order (TL, BL, TR, BR).
                    for (bi, &(ox, oy)) in CHROMA_444_BLOCK_OFFSETS.iter().enumerate() {
                        store_block_10(&cb_blocks[m * 4 + bi], &mut cb10, cw, height, gx + ox, gy + oy);
                        store_block_10(&cr_blocks[m * 4 + bi], &mut cr10, cw, height, gx + ox, gy + oy);
                    }
                } else {
                    // 2 chroma 8x8 blocks per plane (4:2:2 -> 8x16 per MB): Top, Bottom
                    let cgx = (mb_x + m) * 8;
                    store_block_10(&cb_blocks[m * 2], &mut cb10, cw, height, cgx, gy);
                    store_block_10(&cb_blocks[m * 2 + 1], &mut cb10, cw, height, cgx, gy + 8);
                    store_block_10(&cr_blocks[m * 2], &mut cr10, cw, height, cgx, gy);
                    store_block_10(&cr_blocks[m * 2 + 1], &mut cr10, cw, height, cgx, gy + 8);
                }
            }
            if let Some(a_plane) = a16.as_mut() {
                if a_stream.is_empty() {
                    return Err("SMPTE RDD 36 alpha slice payload is empty".into());
                }
                let slice_w = mb_count * 16;
                let decoded_alpha = decode_alpha_plane(a_stream, slice_w * 16, alpha_bits)?;
                let gx0 = mb_x * 16;
                let gy0 = mb_y * 16;
                for ry in 0..16 {
                    let dy = gy0 + ry;
                    if dy >= height {
                        break;
                    }
                    let src_row = ry * slice_w;
                    for rx in 0..slice_w {
                        let dx = gx0 + rx;
                        if dx >= width {
                            break;
                        }
                        let sample = decoded_alpha[src_row + rx];
                        a_plane[dy * width + dx] = if alpha_bits == 8 {
                            (sample << 8) | sample
                        } else {
                            sample
                        };
                    }
                }
            }
            mb_x += mb_count;
        }
    }
    if data_pos != pic_size {
        return Err(format!(
            "SMPTE RDD 36 picture size mismatch: consumed {data_pos} bytes, header declares {pic_size}"
        ));
    }

    Ok(DecodedProResFrame {
        width,
        height,
        frame_rate_code,
        color,
        chroma_format,
        y10,
        cb10,
        cr10,
        alpha16: a16,
        alpha_bits,
    })
}

/// The slice header size the first slice of a ProRes frame declares.
///
/// SMPTE RDD 36 codes a slice without alpha (both 4:2:2 and 4:4:4) with a
/// 6-byte header, and a 4:4:4:4 slice carrying an alpha plane with an 8-byte
/// header. The size is the byte at the start of the first slice payload
/// shifted right by three. `None` means the frame does not carry a readable
/// picture header.
pub fn first_slice_header_size(frame: &[u8]) -> Option<usize> {
    if frame.len() < 16 || &frame[4..8] != b"icpf" {
        return None;
    }
    let declared_size = u32::from_be_bytes(frame[0..4].try_into().ok()?) as usize;
    if declared_size < 28 || declared_size > frame.len() {
        return None;
    }
    let hdr = &frame[8..declared_size];
    let hdr_size = u16::from_be_bytes([hdr[0], hdr[1]]) as usize;
    if hdr_size < 20 || hdr_size > hdr.len() {
        return None;
    }
    let pic = &hdr[hdr_size..];
    if pic.len() < 8 {
        return None;
    }
    let pic_hdr_size = usize::from(pic[0] >> 3);
    let pic_size = u32::from_be_bytes(pic[1..5].try_into().ok()?) as usize;
    let slice_count = u16::from_be_bytes([pic[5], pic[6]]) as usize;
    if pic_hdr_size < 8 || pic_size > pic.len() || slice_count == 0 {
        return None;
    }
    let table_end = pic_hdr_size + slice_count * 2;
    if table_end + 2 > pic.len() {
        return None;
    }
    let first_slice_len =
        u16::from_be_bytes([pic[pic_hdr_size], pic[pic_hdr_size + 1]]) as usize;
    if first_slice_len < 2 || table_end + first_slice_len > pic.len() {
        return None;
    }
    Some(usize::from(pic[table_end] >> 3))
}

fn fps_to_prores_code(fps: (u32, u32)) -> u8 {
    let rate = f64::from(fps.0) / f64::from(fps.1.max(1));
    if (rate - (24_000.0 / 1001.0)).abs() < 0.01 {
        1
    } else if (rate - 24.0).abs() < 0.01 {
        2
    } else if (rate - 25.0).abs() < 0.01 {
        3
    } else if (rate - (30_000.0 / 1001.0)).abs() < 0.01 {
        4
    } else if (rate - 30.0).abs() < 0.01 {
        5
    } else if (rate - 50.0).abs() < 0.01 {
        6
    } else if (rate - (60_000.0 / 1001.0)).abs() < 0.01 {
        7
    } else if (rate - 60.0).abs() < 0.01 {
        8
    } else {
        0
    }
}

fn decode_qscale(code: u8) -> i32 {
    let c = i32::from(code.max(1));
    if c <= 128 {
        c
    } else {
        128 + (c - 128) * 4
    }
}

fn partition_row_slices(mb_w: usize, max_slice_mbs: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut rem = mb_w;
    let mut size = max_slice_mbs.max(1);
    while rem > 0 {
        while size > rem && size > 1 {
            size >>= 1;
        }
        out.push(size);
        rem -= size;
    }
    out
}

fn build_dct_cos_table() -> [[f64; 8]; 8] {
    let mut tab = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let scale = if u == 0 {
            (1.0f64 / 8.0).sqrt()
        } else {
            (2.0f64 / 8.0).sqrt()
        };
        for x in 0..8 {
            tab[u][x] = scale * (((2 * x + 1) as f64) * (u as f64) * PI / 16.0).cos();
        }
    }
    tab
}

fn forward_dct_8x8(block: &[i32; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += f64::from(block[y * 8 + x]) * cos[u][x];
            }
            tmp[y * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for u in 0..8 {
        for v in 0..8 {
            let mut sum = 0.0;
            for y in 0..8 {
                sum += tmp[y * 8 + u] * cos[v][y];
            }
            // RDD 36 coefficient scale = 4 * orthonormal 2D DCT.
            out[v * 8 + u] = sum * 4.0;
        }
    }
    out
}

fn inverse_dct_8x8(coeffs: &[f64; 64], cos: &[[f64; 8]; 8], legacy_range: bool) -> [u16; 64] {
    let mut tmp = [0.0f64; 64];
    for v in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += (coeffs[v * 8 + u] * 0.25) * cos[u][x];
            }
            tmp[v * 8 + x] = sum;
        }
    }
    let mut out = [512u16; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * cos[v][y];
            }
            let centered = (sum.round() as i32).saturating_add(512);
            let sample = if legacy_range { centered.clamp(0, 1023) } else { centered.clamp(4, 1019) };
            out[y * 8 + x] = sample as u16;
        }
    }
    out
}

fn load_block_10(plane: &[u16], w: usize, h: usize, bx: usize, by: usize) -> [i32; 64] {
    let mut blk = [0i32; 64];
    for y in 0..8 {
        let sy = (by + y).min(h - 1);
        for x in 0..8 {
            let sx = (bx + x).min(w - 1);
            blk[y * 8 + x] = i32::from(plane[sy * w + sx]) - 512;
        }
    }
    blk
}

fn store_block_10(blk: &[u16; 64], plane: &mut [u16], w: usize, h: usize, bx: usize, by: usize) {
    for y in 0..8 {
        let dy = by + y;
        if dy >= h {
            break;
        }
        for x in 0..8 {
            let dx = bx + x;
            if dx >= w {
                break;
            }
            plane[dy * w + dx] = blk[y * 8 + x];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_slices_parallel(
    specs: &[(usize, usize, usize)],
    w: usize,
    h: usize,
    y10: &[u16],
    cb10: &[u16],
    cr10: &[u16],
    alpha_plane: Option<&[u16]>,
    alpha_bits: u8,
    chroma_format: u8,
    luma_qmat: &[u8; 64],
    chroma_qmat: &[u8; 64],
    qscale_code: u8,
    qscale_val: i32,
    dct_cos: &[[f64; 8]; 8],
) -> R<Vec<Vec<u8>>> {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if cores <= 1 || specs.len() < 4 {
        let mut out = Vec::with_capacity(specs.len());
        for &(mb_y, mb_x, count) in specs {
            out.push(encode_one_slice(
                mb_y,
                mb_x,
                count,
                w,
                h,
                y10,
                cb10,
                cr10,
                alpha_plane,
                alpha_bits,
                chroma_format,
                luma_qmat,
                chroma_qmat,
                qscale_code,
                qscale_val,
                dct_cos,
            )?);
        }
        return Ok(out);
    }
    let workers = cores.min(specs.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<R<Vec<u8>>>>> =
        (0..specs.len()).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= specs.len() {
                    break;
                }
                let (mb_y, mb_x, count) = specs[idx];
                let res = encode_one_slice(
                    mb_y,
                    mb_x,
                    count,
                    w,
                    h,
                    y10,
                    cb10,
                    cr10,
                    alpha_plane,
                    alpha_bits,
                    chroma_format,
                    luma_qmat,
                    chroma_qmat,
                    qscale_code,
                    qscale_val,
                    dct_cos,
                );
                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });
    let mut out = Vec::with_capacity(specs.len());
    for slot in slots {
        let res = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .ok_or_else(|| "ProRes slice worker did not finish".to_string())?;
        out.push(res?);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn encode_one_slice(
    mb_y: usize,
    mb_x: usize,
    mb_count: usize,
    w: usize,
    h: usize,
    y10: &[u16],
    cb10: &[u16],
    cr10: &[u16],
    alpha_plane: Option<&[u16]>,
    alpha_bits: u8,
    chroma_format: u8,
    luma_qmat: &[u8; 64],
    chroma_qmat: &[u8; 64],
    qscale_code: u8,
    qscale_val: i32,
    dct_cos: &[[f64; 8]; 8],
) -> R<Vec<u8>> {
    let full_chroma = chroma_format == 3;
    let cw = if full_chroma { w } else { w / 2 };
    let mut y_q = Vec::with_capacity(mb_count * 4);
    let mut cb_q = Vec::with_capacity(mb_count * if full_chroma { 4 } else { 2 });
    let mut cr_q = Vec::with_capacity(mb_count * if full_chroma { 4 } else { 2 });

    for m in 0..mb_count {
        let gx = (mb_x + m) * 16;
        let gy = mb_y * 16;
        // 4 luma 8x8 blocks (SMPTE RDD 36 Figure 6: TL, TR, BL, BR).
        for &(ox, oy) in &LUMA_BLOCK_OFFSETS {
            let blk = load_block_10(y10, w, h, gx + ox, gy + oy);
            y_q.push(quantize_block(&forward_dct_8x8(&blk, dct_cos), luma_qmat, qscale_val));
        }
        if full_chroma {
            // 4:4:4 chroma: four 8x8 blocks per macroblock in SMPTE RDD 36
            // Figure 8 column-major order (TL, BL, TR, BR).
            for &(ox, oy) in &CHROMA_444_BLOCK_OFFSETS {
                let bcb = load_block_10(cb10, cw, h, gx + ox, gy + oy);
                let bcr = load_block_10(cr10, cw, h, gx + ox, gy + oy);
                cb_q.push(quantize_block(&forward_dct_8x8(&bcb, dct_cos), chroma_qmat, qscale_val));
                cr_q.push(quantize_block(&forward_dct_8x8(&bcr, dct_cos), chroma_qmat, qscale_val));
            }
        } else {
            // 4:2:2 chroma: two 8x16 blocks per plane per macroblock.
            let cgx = (mb_x + m) * 8;
            for oy in [0, 8] {
                let bcb = load_block_10(cb10, cw, h, cgx, gy + oy);
                let bcr = load_block_10(cr10, cw, h, cgx, gy + oy);
                cb_q.push(quantize_block(&forward_dct_8x8(&bcb, dct_cos), chroma_qmat, qscale_val));
                cr_q.push(quantize_block(&forward_dct_8x8(&bcr, dct_cos), chroma_qmat, qscale_val));
            }
        }
    }

    let y_bytes = encode_component(&y_q);
    let cb_bytes = encode_component(&cb_q);
    let cr_bytes = encode_component(&cr_q);
    let a_bytes = if let Some(alpha) = alpha_plane {
        // SMPTE RDD 36 Section 7.2 lossless alpha plane: row-major across the
        // slice (16 rows x (mb_count * 16) columns).
        let slice_w = mb_count * 16;
        let mut slice_alpha = vec![0u16; slice_w * 16];
        let gx0 = mb_x * 16;
        let gy0 = mb_y * 16;
        for ry in 0..16 {
            let sy = (gy0 + ry).min(h - 1);
            let row_off = ry * slice_w;
            for rx in 0..slice_w {
                let sx = (gx0 + rx).min(w - 1);
                slice_alpha[row_off + rx] = alpha[sy * w + sx];
            }
        }
        encode_alpha_plane(&slice_alpha, alpha_bits)?
    } else {
        Vec::new()
    };

    let y_len = u16::try_from(y_bytes.len())
        .map_err(|_| "ProRes luma slice component exceeds 65535-byte limit".to_string())?;
    let cb_len = u16::try_from(cb_bytes.len())
        .map_err(|_| "ProRes Cb slice component exceeds 65535-byte limit".to_string())?;

    // SMPTE RDD 36 Section 4.4 slice header:
    // - Without alpha (both 4:2:2 and 4:4:4): 6-byte header (Y and Cb lengths; Cr is remainder).
    // - With alpha (4:4:4:4): 8-byte header (Y, Cb and Cr lengths; alpha is remainder).
    let has_alpha = alpha_plane.is_some();
    let hdr_bytes = if has_alpha { 8usize } else { 6usize };
    let mut out = Vec::with_capacity(
        hdr_bytes + y_bytes.len() + cb_bytes.len() + cr_bytes.len() + a_bytes.len(),
    );
    out.push((hdr_bytes as u8) << 3); // slice header size
    out.push(qscale_code);
    out.extend_from_slice(&y_len.to_be_bytes());
    out.extend_from_slice(&cb_len.to_be_bytes());
    if has_alpha {
        let cr_len = u16::try_from(cr_bytes.len())
            .map_err(|_| "ProRes Cr slice component exceeds 65535-byte limit".to_string())?;
        out.extend_from_slice(&cr_len.to_be_bytes());
    }
    out.extend_from_slice(&y_bytes);
    out.extend_from_slice(&cb_bytes);
    out.extend_from_slice(&cr_bytes);
    out.extend_from_slice(&a_bytes);
    Ok(out)
}

fn quantize_block(dct: &[f64; 64], qmat: &[u8; 64], qscale: i32) -> [i32; 64] {
    let mut out = [0i32; 64];
    for k in 0..64 {
        let step = f64::from(i32::from(qmat[k].max(1)) * qscale.max(1));
        out[k] = (dct[k] / step).round() as i32;
    }
    out
}

struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn put_bit(&mut self, bit: u8) {
        self.cur = (self.cur << 1) | (bit & 1);
        self.bits += 1;
        if self.bits == 8 {
            self.buf.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn put_bits(&mut self, val: u32, count: u8) {
        for shift in (0..count).rev() {
            self.put_bit(((val >> shift) & 1) as u8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.buf.push(self.cur);
        }
        self.buf
    }
}

struct BitReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    fn remaining_bits(&self) -> usize {
        self.buf.len().saturating_mul(8).saturating_sub(self.bit_pos)
    }

    fn remaining_bits_all_zero(&self) -> bool {
        let mut p = self.bit_pos;
        let total = self.buf.len().saturating_mul(8);
        while p < total {
            let bit = (self.buf[p / 8] >> (7 - (p % 8))) & 1;
            if bit != 0 {
                return false;
            }
            p += 1;
        }
        true
    }

    fn get_bit(&mut self) -> Option<u8> {
        let byte_idx = self.bit_pos / 8;
        if byte_idx >= self.buf.len() {
            return None;
        }
        let bit = (self.buf[byte_idx] >> (7 - (self.bit_pos % 8))) & 1;
        self.bit_pos += 1;
        Some(bit)
    }

    fn get_bits(&mut self, count: u8) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..count {
            v = (v << 1) | u32::from(self.get_bit()?);
        }
        Some(v)
    }
}

fn to_unsigned(v: i32) -> u32 {
    if v >= 0 {
        (v as u32) << 1
    } else {
        (((-v) as u32) << 1) - 1
    }
}

fn from_unsigned(u: u32) -> i32 {
    if (u & 1) == 0 {
        (u >> 1) as i32
    } else {
        -(((u + 1) >> 1) as i32)
    }
}

/// SMPTE RDD 36 Section 7.1.1.1 Golomb-Rice / Exp-Golomb codeword encoder.
fn encode_codeword(bw: &mut BitWriter, val: u32, codebook: u8) {
    let rice_order = codebook >> 5;
    let exp_order = (codebook >> 2) & 0x07;
    let switch_bits = u32::from(codebook & 0x03);
    let first_exp = (switch_bits + 1) << rice_order;

    if val < first_exp {
        let q = val >> rice_order;
        for _ in 0..q {
            bw.put_bit(0);
        }
        bw.put_bit(1);
        if rice_order > 0 {
            bw.put_bits(val & ((1u32 << rice_order) - 1), rice_order);
        }
    } else {
        let adjusted = val - first_exp + (1u32 << exp_order);
        let k = 31 - adjusted.leading_zeros();
        let zeros = k - u32::from(exp_order) + switch_bits + 1;
        for _ in 0..zeros {
            bw.put_bit(0);
        }
        bw.put_bit(1);
        if k > 0 {
            bw.put_bits(adjusted & ((1u32 << k) - 1), k as u8);
        }
    }
}

/// SMPTE RDD 36 Section 7.1.1.1 Golomb-Rice / Exp-Golomb codeword decoder.
fn decode_codeword(br: &mut BitReader<'_>, codebook: u8) -> Option<u32> {
    let rice_order = codebook >> 5;
    let exp_order = (codebook >> 2) & 0x07;
    let switch_bits = u32::from(codebook & 0x03);

    let mut q = 0u32;
    loop {
        let b = br.get_bit()?;
        if b == 1 {
            break;
        }
        q += 1;
        if q > 31 {
            return None;
        }
    }
    if q <= switch_bits {
        let rem = if rice_order > 0 {
            br.get_bits(rice_order)?
        } else {
            0
        };
        Some((q << rice_order) | rem)
    } else {
        let k = q - switch_bits - 1 + u32::from(exp_order);
        if k > 30 {
            return None;
        }
        let rem = if k > 0 { br.get_bits(k as u8)? } else { 0 };
        let first_exp = (switch_bits + 1) << rice_order;
        Some(((1u32 << k) | rem) - (1u32 << exp_order) + first_exp)
    }
}

/// Encode one alpha difference per SMPTE RDD 36 Tables 13 (8-bit) and 14 (16-bit).
fn put_alpha_diff(bw: &mut BitWriter, cur: u16, prev: u16, abits: u8) {
    let dbits: u8 = if abits == 8 { 4 } else { 7 };
    let dsize: i32 = 1 << (dbits - 1); // 8 for 8-bit, 64 for 16-bit
    let modulus: i32 = 1 << abits; // 256 for 8-bit, 65536 for 16-bit
    let mask: i32 = modulus - 1;
    let mut diff = (i32::from(cur) - i32::from(prev)) & mask;
    if diff >= modulus - dsize {
        diff -= modulus;
    }
    if diff == 0 || diff < -dsize || diff > dsize {
        bw.put_bit(1);
        bw.put_bits((diff & mask) as u32, abits);
    } else {
        bw.put_bit(0);
        bw.put_bits(diff.unsigned_abs() - 1, dbits - 1);
        bw.put_bit(u8::from(diff < 0));
    }
}

/// Encode one alpha repetition run per SMPTE RDD 36 Table 12.
fn put_alpha_run(bw: &mut BitWriter, run: u32) {
    if run == 0 {
        bw.put_bit(1);
    } else {
        bw.put_bit(0);
        if run < 16 {
            bw.put_bits(run, 4);
        } else {
            // 4 zero bits followed by 11-bit run (15 bits total, run in 16..=2047).
            bw.put_bits(run, 15);
        }
    }
}

/// Encode a slice's row-major alpha samples (`mb_count * 256` samples, `16` rows
/// by `mb_count * 16` columns) using SMPTE RDD 36 Section 7.2 lossless DPCM + RLE.
///
/// `abits` must be `8` (`alpha_channel_type = 1`) or `16` (`alpha_channel_type = 2`).
pub fn encode_alpha_plane(samples: &[u16], abits: u8) -> R<Vec<u8>> {
    if abits != 8 && abits != 16 {
        return Err(format!(
            "SMPTE RDD 36 alpha bit depth must be 8 or 16 (got {abits})"
        ));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let mask: u16 = if abits == 8 { 0x00FF } else { 0xFFFF };
    let mut bw = BitWriter::new();
    let mut prev = mask;
    let first = samples[0] & mask;
    put_alpha_diff(&mut bw, first, prev, abits);
    prev = first;

    let mut run = 0u32;
    for &raw in &samples[1..] {
        let cur = raw & mask;
        if cur != prev {
            put_alpha_run(&mut bw, run);
            put_alpha_diff(&mut bw, cur, prev, abits);
            prev = cur;
            run = 0;
        } else if run == 2047 {
            // Maximum 11-bit run reached; split cleanly while keeping lossless output.
            put_alpha_run(&mut bw, run);
            put_alpha_diff(&mut bw, cur, prev, abits);
            run = 0;
        } else {
            run += 1;
        }
    }
    put_alpha_run(&mut bw, run);
    Ok(bw.finish())
}

/// Decode a slice's SMPTE RDD 36 Section 7.2 lossless DPCM + RLE alpha stream
/// into `num_samples` (`mb_count * 256`) row-major samples at `abits` (`8` or `16`).
pub fn decode_alpha_plane(bytes: &[u8], num_samples: usize, abits: u8) -> R<Vec<u16>> {
    if abits != 8 && abits != 16 {
        return Err(format!(
            "SMPTE RDD 36 alpha bit depth must be 8 or 16 (got {abits})"
        ));
    }
    let mut out = vec![0u16; num_samples];
    if num_samples == 0 {
        return Ok(out);
    }
    let mask: u32 = if abits == 8 { 0xFF } else { 0xFFFF };
    let dbits: u8 = if abits == 8 { 4 } else { 7 };
    let mut br = BitReader::new(bytes);
    let mut alpha_val = mask;
    let mut idx = 0usize;

    while idx < num_samples {
        let is_escape = br
            .get_bit()
            .ok_or("SMPTE RDD 36 truncated alpha difference flag")?;
        if is_escape != 0 {
            let raw_diff = br
                .get_bits(abits)
                .ok_or("SMPTE RDD 36 truncated alpha escape difference")?;
            alpha_val = alpha_val.wrapping_add(raw_diff) & mask;
        } else {
            let v = br
                .get_bits(dbits)
                .ok_or("SMPTE RDD 36 truncated alpha short difference")?;
            let mag = (v >> 1) + 1;
            if (v & 1) != 0 {
                alpha_val = alpha_val.wrapping_sub(mag) & mask;
            } else {
                alpha_val = alpha_val.wrapping_add(mag) & mask;
            }
        }
        out[idx] = alpha_val as u16;
        idx += 1;

        if idx >= num_samples {
            // Consume optional final `run = 0` marker bit (1) written by standard encoders.
            if let Some(bit) = br.get_bit() {
                if bit == 0 {
                    let r4 = br.get_bits(4).unwrap_or(0);
                    let run = if r4 != 0 {
                        r4
                    } else {
                        br.get_bits(11).unwrap_or(0)
                    };
                    if run > 0 {
                        return Err("SMPTE RDD 36 alpha run exceeds slice sample count".into());
                    }
                }
            }
            break;
        }

        let run_is_zero = br
            .get_bit()
            .ok_or("SMPTE RDD 36 truncated alpha run flag")?;
        if run_is_zero == 0 {
            let r4 = br
                .get_bits(4)
                .ok_or("SMPTE RDD 36 truncated 4-bit alpha run")?;
            let run = if r4 != 0 {
                r4 as usize
            } else {
                br.get_bits(11)
                    .ok_or("SMPTE RDD 36 truncated 11-bit alpha run")? as usize
            };
            if idx + run > num_samples {
                return Err(format!(
                    "SMPTE RDD 36 alpha run overflow ({idx} + {run} > {num_samples})"
                ));
            }
            for _ in 0..run {
                out[idx] = alpha_val as u16;
                idx += 1;
            }
        }
    }
    Ok(out)
}

fn encode_component(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    if blocks.is_empty() {
        return bw.finish();
    }
    // 1. DC coefficients (first DC absolute, subsequent DCs differentially coded
    //    per SMPTE RDD 36 Section 7.1.1.3 / Table 9: initial code = 5, sign = 0,
    //    adaptive codebook indexed by previous unsigned codeword clamped to 6).
    let mut prev_dc = blocks[0][0];
    encode_codeword(&mut bw, to_unsigned(prev_dc), FIRST_DC_CODEBOOK);
    let mut prev_code: u32 = 5;
    let mut sign: i32 = 0;
    for blk in &blocks[1..] {
        let diff = blk[0] - prev_dc;
        let new_sign = if diff < 0 { -1 } else { 0 };
        let coded = if sign < 0 { -diff } else { diff };
        let code = to_unsigned(coded);
        let idx = (prev_code as usize).min(DC_CODEBOOK.len() - 1);
        encode_codeword(&mut bw, code, DC_CODEBOOK[idx]);
        prev_dc = blk[0];
        prev_code = code;
        sign = new_sign;
    }

    // 2. AC coefficients interleaved across all blocks in progressive scan order.
    let mut prev_run = 4u32;
    let mut prev_level = 2u32;
    let mut zero_run = 0u32;
    for &scan_idx in &PROGRESSIVE_SCAN[1..] {
        for blk in blocks {
            let level = blk[scan_idx];
            if level == 0 {
                zero_run += 1;
            } else {
                let run_cb = RUN_CODEBOOK[(prev_run as usize).min(RUN_CODEBOOK.len() - 1)];
                let lev_cb = LEVEL_CODEBOOK[(prev_level as usize).min(LEVEL_CODEBOOK.len() - 1)];
                let abs_lv = level.unsigned_abs();
                encode_codeword(&mut bw, zero_run, run_cb);
                encode_codeword(&mut bw, abs_lv - 1, lev_cb);
                bw.put_bit(u8::from(level < 0));
                prev_run = zero_run;
                prev_level = abs_lv;
                zero_run = 0;
            }
        }
    }

    bw.finish()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoefficientCoding {
    Standard,
    Original,
    Progressive422,
}

fn decode_component(
    bytes: &[u8],
    num_blocks: usize,
    qmat: &[u8; 64],
    qscale: i32,
    dct_cos: &[[f64; 8]; 8],
    coding: CoefficientCoding,
) -> R<Vec<[u16; 64]>> {
    let mut coeffs = vec![[0i32; 64]; num_blocks];
    if num_blocks == 0 {
        return Ok(Vec::new());
    }
    let mut br = BitReader::new(bytes);
    let first_raw = decode_codeword(&mut br, FIRST_DC_CODEBOOK)
        .ok_or("ProRes truncated first DC codeword")?;
    let mut prev_dc = from_unsigned(first_raw);
    coeffs[0][0] = prev_dc;
    let mut selector = if coding == CoefficientCoding::Original { 3 } else { 5 };
    let mut sign = 1i32;
    for blk in coeffs.iter_mut().skip(1) {
        let raw = decode_codeword(&mut br, DC_CODEBOOK[selector])
            .ok_or("ProRes truncated DC delta codeword")?;
        let diff = sign
            .checked_mul(from_unsigned(raw))
            .ok_or("ProRes DC delta overflow")?;
        prev_dc = prev_dc
            .checked_add(diff)
            .ok_or("ProRes DC coefficient overflow")?;
        blk[0] = prev_dc;
        if coding != CoefficientCoding::Original || diff != 0 {
            sign = if diff < 0 { -1 } else { 1 };
        }
        let next = if coding == CoefficientCoding::Original {
            diff.unsigned_abs()
        } else {
            raw
        };
        selector = (next as usize).min(DC_CODEBOOK.len() - 1);
    }

    let mut prev_run = 4u32;
    let mut prev_level = 2u32;
    let total_ac = 63 * num_blocks;
    let mut pos = 0usize;
    while pos < total_ac {
        let rem = br.remaining_bits();
        if rem == 0 {
            break;
        }
        // Standard SMPTE RDD 36 byte-alignment padding after the final non-zero
        // AC coefficient consists exclusively of 1..=7 trailing zero bits.
        if rem < 8 && br.remaining_bits_all_zero() {
            break;
        }
        let run_cb = RUN_CODEBOOK[(prev_run as usize).min(RUN_CODEBOOK.len() - 1)];
        let run = decode_codeword(&mut br, run_cb)
            .ok_or("SMPTE RDD 36 truncated or malformed AC run codeword")?;
        pos = pos.saturating_add(run as usize);
        if pos >= total_ac {
            return Err(format!(
                "SMPTE RDD 36 AC run overflow (pos={pos} >= total_ac={total_ac})"
            ));
        }
        let lev_cb = LEVEL_CODEBOOK[(prev_level as usize).min(LEVEL_CODEBOOK.len() - 1)];
        let level_minus_1 = decode_codeword(&mut br, lev_cb)
            .ok_or("SMPTE RDD 36 truncated AC level codeword")?;
        let sign_bit = br
            .get_bit()
            .ok_or("SMPTE RDD 36 truncated AC sign bit")?;
        let abs_lv = level_minus_1 + 1;
        let signed = if sign_bit != 0 {
            -(abs_lv as i32)
        } else {
            abs_lv as i32
        };
        let ac_rank = pos / num_blocks;
        let blk_idx = pos % num_blocks;
        coeffs[blk_idx][PROGRESSIVE_SCAN[1 + ac_rank]] = signed;
        prev_run = run;
        prev_level = abs_lv;
        pos += 1;
    }
    let trailing = br.remaining_bits();
    if trailing >= 8 || (trailing > 0 && !br.remaining_bits_all_zero()) {
        return Err("SMPTE RDD 36 unexpected trailing bits after AC coefficient stream".into());
    }

    let mut out = Vec::with_capacity(num_blocks);
    for blk in coeffs {
        let mut dequant = [0.0f64; 64];
        for k in 0..64 {
            let value = f64::from(blk[k]) * f64::from(i32::from(qmat[k]) * qscale);
            // The original writer scaled its forward transform by eight.
            dequant[k] = if coding == CoefficientCoding::Original {
                (value / 4.0).trunc() / 2.0
            } else {
                value
            };
        }
        out.push(inverse_dct_8x8(&dequant, dct_cos, coding == CoefficientCoding::Original));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codeword_round_trips_every_codebook_and_range() {
        let codebooks = [FIRST_DC_CODEBOOK, 0x04, 0x05, 0x06, 0x0A, 0x28, 0x29, 0x4C, 0x4D, 0x70];
        let values = [0u32, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 63, 128, 511, 2048, 8191];
        for cb in codebooks {
            let mut bw = BitWriter::new();
            for &v in &values {
                encode_codeword(&mut bw, v, cb);
            }
            let bytes = bw.finish();
            let mut br = BitReader::new(&bytes);
            for &v in &values {
                assert_eq!(decode_codeword(&mut br, cb), Some(v), "cb=0x{cb:02X} val={v}");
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
                ProResProfile::Hq | ProResProfile::Yuv4444 | ProResProfile::Yuv4444Xq => 40.0,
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
    fn prores_422_profiles_round_trip_with_high_psnr() {
        let w = 160usize;
        let h = 96usize;
        let cw = w / 2;
        let mut y10 = vec![0u16; w * h];
        let mut cb10 = vec![0u16; cw * h];
        let mut cr10 = vec![0u16; cw * h];
        for y in 0..h {
            for x in 0..w {
                y10[y * w + x] = (128 + ((x * 4 + y * 5) % 720)) as u16;
            }
            for x in 0..cw {
                cb10[y * cw + x] = (320 + ((x * 3 + y * 2) % 380)) as u16;
                cr10[y * cw + x] = (280 + ((x * 2 + y * 4) % 420)) as u16;
            }
        }

        for profile in [
            ProResProfile::Proxy,
            ProResProfile::Lt,
            ProResProfile::Standard,
            ProResProfile::Hq,
        ] {
            let enc = ProResEncoder::new(w, h, profile)
                .with_fps((24_000, 1001))
                .with_color(ProResColor::default());
            let frame = enc.encode_yuv422p10(&y10, &cb10, &cr10).expect("encode prores");
            assert_eq!(&frame[4..8], b"icpf");
            let dec = decode_prores_frame(&frame).expect("decode prores");
            assert_eq!(dec.width, w);
            assert_eq!(dec.height, h);
            assert_eq!(dec.frame_rate_code, 1);

            let mse_y: f64 = y10
                .iter()
                .zip(dec.y10.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / (y10.len() as f64);
            let psnr_y = if mse_y <= 1e-9 {
                99.0
            } else {
                10.0 * ((1023.0f64 * 1023.0) / mse_y).log10()
            };
            assert!(
                psnr_y >= 34.0,
                "SMPTE RDD 36 {:?} Y PSNR too low: {psnr_y:.2} dB",
                profile
            );
        }
    }

    #[test]
    fn smpte_rdd36_known_answer_handcrafted_bitstream_decodes_to_exact_reference() {
        // Construct a byte-exact 16x16 SMPTE RDD 36 `icpf` frame directly from
        // the specification without calling `ProResEncoder`:
        // - Flat quantization matrix qmat[k] = 4, qscale = 1 (dequant step = 4).
        // - Luma (4 blocks):
        //   * Block 0 DC = +16 (dequant = 64 -> spatial DC offset = 64 * 0.25 / 8 = +2 => 514),
        //     plus AC at scan_idx=1 (u=1, v=0) = +20 (dequant = 80).
        //   * Blocks 1..3 DC = +16 (delta = 0), all AC = 0 -> uniform spatial value 514.
        // - Cb (2 blocks): DC = -16 (spatial DC = 510), all AC = 0.
        // - Cr (2 blocks): DC = +32 (spatial DC = 516), all AC = 0.
        let qmat = [4u8; 64];

        // Hand-pack Luma component bits per SMPTE RDD 36 §7.1.1.1 & Table 9:
        // FIRST_DC_CODEBOOK = 0xB8 -> rice_order=5, exp_order=6, switch_bits=0, first_exp=32.
        // DC0 = +16 -> unsigned = 32 == first_exp -> exp-Golomb:
        //   adjusted = 32 - 32 + 64 = 64 (k=6), zeros = 6 - 6 + 0 + 1 = 1 -> bits: 0, 1, 000000 (8 bits = 0x40).
        // Delta DC1..DC3 = 0 -> unsigned = 0:
        //   * DC1: initial code=5 -> DC_CODEBOOK[5]=0x70 (rice=3, exp=4, switch=0): val=0 -> q=0 -> 1, 000 (4 bits)
        //   * DC2: prev code=0 -> DC_CODEBOOK[0]=0x04 (rice=0, exp=1, switch=0): val=0 -> q=0 -> 1 (1 bit)
        //   * DC3: prev code=0 -> DC_CODEBOOK[0]=0x04: val=0 -> 1 (1 bit)
        // AC: first coefficient at pos=0 (block 0, scan_idx=1 -> u=1, v=0), run=0, level=+20:
        //   * run=0 with prev_run=4 -> RUN_CODEBOOK[4]=0x04 (rice=0, exp=1, switch=0): val=0 -> 1 (1 bit)
        //   * level-1 = 19 with prev_level=2 -> LEVEL_CODEBOOK[2]=0x05 (rice=0, exp=1, switch=1, first_exp=2):
        //     adjusted = 19 - 2 + 2 = 19 (k=4, 0b10011), zeros = 4 - 1 + 1 + 1 = 5 -> 00000, 1, 0011 (10 bits)
        //   * sign = 0 (positive, 1 bit)
        // Total bits = 8 + 4 + 1 + 1 + 1 + 10 + 1 = 26 bits -> 4 bytes padded with 6 zero bits:
        //   Byte 0: 0100_0000 = 0x40
        //   Byte 1: 1000_1_1_1_0 = 0x8E
        //   Byte 2: 0000_1_001 = 0x09
        //   Byte 3: 1_0_000000 = 0x80
        let y_stream: [u8; 4] = [0x40, 0x8E, 0x09, 0x80];

        // Cb (2 blocks): DC0 = -16 -> unsigned = 31 (< 32, q=0, rem=31=0b11111) -> 1_11111 (6 bits)
        // DC1 delta = 0 (initial code=5 -> 0x70, rice=3) -> 1_000 (4 bits). Total 10 bits:
        //   Byte 0: 1111_1110 = 0xFE, Byte 1: 00_000000 = 0x00.
        let cb_stream: [u8; 2] = [0xFE, 0x00];

        // Cr (2 blocks): DC0 = +32 -> unsigned = 64 -> adjusted = 64 - 32 + 64 = 96 (k=6, rem=32=0b100000),
        //   zeros = 1 -> 0_1_100000 (8 bits = 0x60).
        // DC1 delta = 0 (initial code=5 -> 0x70, rice=3) -> 1_000 (4 bits) -> Byte 1 = 1000_0000 = 0x80.
        let cr_stream: [u8; 2] = [0x60, 0x80];

        // Build 1 slice (header 6 bytes + y + cb + cr = 14 bytes).
        let mut slice = Vec::new();
        slice.push(6u8 << 3); // sl_hdr_size = 6
        slice.push(1u8); // qscale = 1
        slice.extend_from_slice(&(y_stream.len() as u16).to_be_bytes());
        slice.extend_from_slice(&(cb_stream.len() as u16).to_be_bytes());
        slice.extend_from_slice(&y_stream);
        slice.extend_from_slice(&cb_stream);
        slice.extend_from_slice(&cr_stream);
        assert_eq!(slice.len(), 14);

        let pic_size = 8 + 2 + slice.len();
        let frame_hdr_size = 20 + 64 + 64;
        let total_size = 8 + frame_hdr_size + pic_size;

        let mut frame = Vec::with_capacity(total_size);
        frame.extend_from_slice(&(total_size as u32).to_be_bytes());
        frame.extend_from_slice(b"icpf");
        frame.extend_from_slice(&(frame_hdr_size as u16).to_be_bytes());
        frame.push(0); // reserved
        frame.push(0); // version 0
        frame.extend_from_slice(b"    "); // neutral creator
        frame.extend_from_slice(&16u16.to_be_bytes()); // width
        frame.extend_from_slice(&16u16.to_be_bytes()); // height
        frame.push(0x80); // 4:2:2 progressive
        frame.push(0x12); // frame_rate_code = 2 (24 fps)
        frame.extend_from_slice(&[1, 1, 1]); // BT.709 primaries/transfer/matrix
        frame.extend_from_slice(&[0, 0, 0x03]); // qmat_flags = load luma + chroma
        frame.extend_from_slice(&qmat);
        frame.extend_from_slice(&qmat);
        // Picture header
        frame.push(8u8 << 3);
        frame.extend_from_slice(&(pic_size as u32).to_be_bytes());
        frame.extend_from_slice(&1u16.to_be_bytes()); // 1 slice
        frame.push(0x00); // log2_slice_mb_w = 0 (1 MB wide)
        frame.extend_from_slice(&(slice.len() as u16).to_be_bytes());
        frame.extend_from_slice(&slice);

        let dec = decode_prores_frame(&frame).expect("handcrafted SMPTE RDD 36 vector must decode");
        assert_eq!(dec.width, 16);
        assert_eq!(dec.height, 16);
        assert_eq!(dec.frame_rate_code, 2);
        assert_eq!(dec.color, ProResColor::default());

        // Exact analytical reference for Block 0 (x in 0..8, y in 0..8):
        // DC = 64 * 0.25 * (1/sqrt(8))^2 = 2.0
        // AC(u=1,v=0) = 80 * 0.25 * sqrt(2/8) * cos((2x+1)*pi/16) * sqrt(1/8)
        //             = 20 * (sqrt(2)/8) * cos((2x+1)*pi/16)
        for y in 0..8 {
            for x in 0..8 {
                let dc_term = 2.0;
                let ac_term = 20.0 * (2.0f64.sqrt() / 8.0) * (((2 * x + 1) as f64) * PI / 16.0).cos();
                let expected = (512.0 + dc_term + ac_term).round() as u16;
                let actual = dec.y10[y * 16 + x];
                assert!(
                    actual.abs_diff(expected) <= 1,
                    "pixel ({x},{y}): expected {expected}, got {actual}"
                );
            }
        }
        // Blocks 1, 2, 3 have DC = +16 (offset +2 -> 514) and zero AC.
        assert_eq!(dec.y10[0 * 16 + 8], 514);
        assert_eq!(dec.y10[8 * 16 + 0], 514);
        assert_eq!(dec.y10[8 * 16 + 8], 514);
        // Cb = 512 - 2 = 510, Cr = 512 + 4 = 516 across every pixel.
        assert!(dec.cb10.iter().all(|&v| v == 510));
        assert!(dec.cr10.iter().all(|&v| v == 516));
    }

    #[test]
    fn smpte_rdd36_encoder_output_conforms_to_independent_spec_header_parser() {
        let w = 48usize;
        let h = 32usize;
        let y10: Vec<u16> = (0..w * h).map(|i| (128 + (i * 7) % 700) as u16).collect();
        let cb10 = vec![512u16; (w / 2) * h];
        let cr10 = vec![512u16; (w / 2) * h];

        for profile in [
            ProResProfile::Proxy,
            ProResProfile::Lt,
            ProResProfile::Standard,
            ProResProfile::Hq,
        ] {
            let cname = profile.compressor_name();
            let clen = usize::from(cname[0]);
            let label = std::str::from_utf8(&cname[1..1 + clen]).unwrap();
            assert!(
                !label.contains("Apple"),
                "R15 neutral naming violated in compressor_name: {label:?}"
            );

            let enc = ProResEncoder::new(w, h, profile)
                .with_fps((30, 1))
                .with_color(ProResColor::default());
            let frame = enc.encode_yuv422p10(&y10, &cb10, &cr10).unwrap();
            assert_eq!(u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize, frame.len());
            assert_eq!(&frame[4..8], b"icpf");
            let hdr_size = u16::from_be_bytes([frame[8], frame[9]]) as usize;
            assert_eq!(hdr_size, 148);
            assert_eq!(&frame[12..16], b"    ", "no creator/tool tag allowed in frame header");
            assert_eq!(u16::from_be_bytes([frame[16], frame[17]]) as usize, w);
            assert_eq!(u16::from_be_bytes([frame[18], frame[19]]) as usize, h);
            assert_eq!((frame[20] >> 6) & 0x03, 2, "must signal 4:2:2 chroma");
            assert_eq!(frame[21] & 0x0F, 5, "30 fps must signal frame_rate_code=5");
            assert_eq!(frame[27], 0x03, "must load both luma and chroma qmats");
            assert_eq!(&frame[28..92], &profile.luma_qmat());
            assert_eq!(&frame[92..156], &profile.chroma_qmat());

            let pic = &frame[8 + hdr_size..];
            let pic_hdr_size = usize::from(pic[0] >> 3);
            let pic_size = u32::from_be_bytes(pic[1..5].try_into().unwrap()) as usize;
            let slice_count = u16::from_be_bytes([pic[5], pic[6]]) as usize;
            assert_eq!(pic_hdr_size, 8);
            assert_eq!(pic_size, pic.len());
            let mut sum_slices = 0usize;
            for i in 0..slice_count {
                sum_slices += u16::from_be_bytes([pic[8 + i * 2], pic[9 + i * 2]]) as usize;
            }
            assert_eq!(8 + slice_count * 2 + sum_slices, pic_size);
        }
        // Verify all 8 standard SMPTE RDD 36 frame rate codes distinguish NTSC drop vs integer rates.
        for &(fps, expected_code) in &[
            ((24_000, 1001), 1u8),
            ((24, 1), 2),
            ((25, 1), 3),
            ((30_000, 1001), 4),
            ((30, 1), 5),
            ((50, 1), 6),
            ((60_000, 1001), 7),
            ((60, 1), 8),
        ] {
            assert_eq!(fps_to_prores_code(fps), expected_code, "fps={fps:?}");
        }
    }

    #[test]
    fn smpte_rdd36_decoder_rejects_truncated_and_malformed_ac_streams() {
        let dct_cos = build_dct_cos_table();
        let qmat = [4u8; 64];

        // 1. Valid 1-block component with DC=10 and two non-zero AC coefficients.
        let mut blk = [0i32; 64];
        blk[0] = 10;
        blk[PROGRESSIVE_SCAN[1]] = 15;
        blk[PROGRESSIVE_SCAN[5]] = -9;
        let full = encode_component(&[blk]);
        assert!(decode_component(&full, 1, &qmat, 1, &dct_cos, CoefficientCoding::Standard).is_ok());

        // 2. Truncating the AC stream byte-by-byte before completion must fail (never silently Ok).
        assert!(full.len() >= 3);
        let mut bw_trunc_level = BitWriter::new();
        encode_codeword(&mut bw_trunc_level, to_unsigned(10), FIRST_DC_CODEBOOK);
        // Write only a valid AC run=0, omitting level and sign completely.
        encode_codeword(&mut bw_trunc_level, 0, RUN_CODEBOOK[4]);
        let trunc_after_run = bw_trunc_level.finish();
        assert!(
            decode_component(&trunc_after_run, 1, &qmat, 1, &dct_cos, CoefficientCoding::Standard).is_err(),
            "AC stream truncated after run (missing level) must return Err"
        );

        // 3. Truncated right after level (missing sign bit) must return Err.
        let mut bw_trunc_sign = BitWriter::new();
        encode_codeword(&mut bw_trunc_sign, to_unsigned(10), FIRST_DC_CODEBOOK);
        encode_codeword(&mut bw_trunc_sign, 0, RUN_CODEBOOK[4]);
        encode_codeword(&mut bw_trunc_sign, 14, LEVEL_CODEBOOK[2]);
        // Omitting sign bit, force trailing byte boundary by packing a partial stream without sign.
        // Build exact bits without sign and check when bit length leaves no sign bit:
        let no_sign_exact_len_bits = {
            let mut bits = Vec::new();
            let mut push_cw = |val: u32, cb: u8| {
                let mut tmp = BitWriter::new();
                encode_codeword(&mut tmp, val, cb);
                for b in 0..((tmp.buf.len() * 8) + usize::from(tmp.bits)) {
                    let byte = if b / 8 < tmp.buf.len() {
                        tmp.buf[b / 8]
                    } else {
                        tmp.cur << (8 - tmp.bits)
                    };
                    bits.push((byte >> (7 - (b % 8))) & 1);
                }
            };
            push_cw(to_unsigned(10), FIRST_DC_CODEBOOK);
            push_cw(0, RUN_CODEBOOK[4]);
            // Choose level_minus_1 so total bits == multiple of 8 (0 bits left for sign!).
            let mut chosen = 0u32;
            for cand in 0..64u32 {
                let mut probe = bits.clone();
                let mut tmp = BitWriter::new();
                encode_codeword(&mut tmp, cand, LEVEL_CODEBOOK[2]);
                let len = tmp.buf.len() * 8 + usize::from(tmp.bits);
                if (probe.len() + len) % 8 == 0 {
                    chosen = cand;
                    for b in 0..len {
                        let byte = if b / 8 < tmp.buf.len() {
                            tmp.buf[b / 8]
                        } else {
                            tmp.cur << (8 - tmp.bits)
                        };
                        probe.push((byte >> (7 - (b % 8))) & 1);
                    }
                    bits = probe;
                    break;
                }
            }
            let _ = chosen;
            let mut out = vec![0u8; bits.len() / 8];
            for (i, &bit) in bits.iter().enumerate() {
                out[i / 8] |= bit << (7 - (i % 8));
            }
            out
        };
        assert!(
            decode_component(&no_sign_exact_len_bits, 1, &qmat, 1, &dct_cos, CoefficientCoding::Standard).is_err(),
            "AC stream truncated right before sign bit must return Err"
        );

        // 4. Out-of-bounds AC run (pos >= 63 * num_blocks) must return Err.
        let mut bw_overflow = BitWriter::new();
        encode_codeword(&mut bw_overflow, to_unsigned(10), FIRST_DC_CODEBOOK);
        encode_codeword(&mut bw_overflow, 80, RUN_CODEBOOK[4]);
        encode_codeword(&mut bw_overflow, 0, LEVEL_CODEBOOK[2]);
        bw_overflow.put_bit(0);
        let overflow_stream = bw_overflow.finish();
        assert!(
            decode_component(&overflow_stream, 1, &qmat, 1, &dct_cos, CoefficientCoding::Standard).is_err(),
            "AC run overflowing 63 AC positions must return Err"
        );

        // 5. Trailing lone non-zero bit (1 bit left == 1) must return Err.
        let mut bw_lone_bit = BitWriter::new();
        encode_codeword(&mut bw_lone_bit, to_unsigned(0), FIRST_DC_CODEBOOK); // 1 bit (1) -> rem 7 bits
        bw_lone_bit.put_bits(0, 6); // 6 zero bits, then 1 stray '1' bit at LSB of byte
        bw_lone_bit.put_bit(1);
        let lone_bit = bw_lone_bit.finish();
        assert!(
            decode_component(&lone_bit, 1, &qmat, 1, &dct_cos, CoefficientCoding::Standard).is_err(),
            "stray trailing 1 bit after DC/AC must return Err"
        );

        // 6. Full frame with zero qscale or truncated frame tail must return Err.
        let enc = ProResEncoder::new(16, 16, ProResProfile::Standard)
            .with_fps((24, 1))
            .with_color(ProResColor::default());
        let y10: Vec<u16> = (0..256).map(|i| (200 + (i * 3) % 500) as u16).collect();
        let cb10 = vec![512u16; 128];
        let cr10 = vec![512u16; 128];
        let valid_frame = enc.encode_yuv422p10(&y10, &cb10, &cr10).unwrap();
        assert!(decode_prores_frame(&valid_frame).is_ok());
        assert!(
            decode_prores_frame(&valid_frame[..valid_frame.len() - 1]).is_err(),
            "truncated frame must return Err"
        );
        let mut bad_qscale = valid_frame.clone();
        // Slice begins at 8 (atom) + 148 (frame hdr) + 8 (pic hdr) + 2 (1 slice size entry) = 166; byte 167 is qscale.
        bad_qscale[167] = 0;
        assert!(
            decode_prores_frame(&bad_qscale).is_err(),
            "zero qscale in slice header must return Err"
        );
    }

    #[test]
    fn smpte_rdd36_dc_codebook_adaptation_matches_table9_across_all_transitions() {
        // Exercise every Table 9 DC codebook transition: initial code=5 (0x70),
        // |diff|=0 (0x04), |diff|=1 (0x28), |diff|=2 (0x4D), |diff|>=3 (0x70),
        // plus positive/negative sign flips and zero-reset.
        let dc_seq: [i32; 12] = [10, 10, 11, 9, 6, 2, -2, -2, 1, -1, 12, -15];
        let mut blocks = Vec::with_capacity(dc_seq.len());
        for (i, &dc) in dc_seq.iter().enumerate() {
            let mut blk = [0i32; 64];
            blk[0] = dc;
            blk[PROGRESSIVE_SCAN[1]] = if i % 2 == 0 { 3 } else { -2 };
            blocks.push(blk);
        }
        let encoded = encode_component(&blocks);

        // Independent SMPTE RDD 36 Table 9 DC + Table 10/11 AC verifier.
        let mut br = BitReader::new(&encoded);
        let first_code = decode_codeword(&mut br, FIRST_DC_CODEBOOK).unwrap();
        let mut prev_dc = from_unsigned(first_code);
        assert_eq!(prev_dc, dc_seq[0]);

        let mut code: u32 = 5;
        let mut sign: i32 = 0;
        for &expected_dc in &dc_seq[1..] {
            let cb = match code {
                0 => 0x04,
                1 | 2 => 0x28,
                3 | 4 => 0x4D,
                _ => 0x70,
            };
            code = decode_codeword(&mut br, cb).expect("independent Table 9 DC decode");
            if code != 0 {
                if (code & 1) != 0 {
                    sign ^= -1;
                }
            } else {
                sign = 0;
            }
            let diff = (((code + 1) >> 1) as i32 ^ sign) - sign;
            prev_dc += diff;
            assert_eq!(prev_dc, expected_dc);
        }

        // Verify AC stream remains completely synchronized immediately after DC.
        let mut prev_run = 4u32;
        let mut prev_level = 2u32;
        for i in 0..dc_seq.len() {
            let run = decode_codeword(&mut br, RUN_CODEBOOK[(prev_run as usize).min(15)]).unwrap();
            assert_eq!(run, 0);
            let lev_m1 =
                decode_codeword(&mut br, LEVEL_CODEBOOK[(prev_level as usize).min(9)]).unwrap();
            let sgn = br.get_bit().unwrap();
            let val = if sgn != 0 {
                -((lev_m1 + 1) as i32)
            } else {
                (lev_m1 + 1) as i32
            };
            let expected_ac = if i % 2 == 0 { 3 } else { -2 };
            assert_eq!(val, expected_ac);
            prev_run = run;
            prev_level = lev_m1 + 1;
        }
        assert!(br.remaining_bits() < 8 && br.remaining_bits_all_zero());
    }

    #[test]
    fn smpte_rdd36_alpha_tables_12_13_14_handcrafted_and_lossless_round_trip() {
        // SMPTE RDD 36 Table 13 (8-bit alpha): initial prev = 0xFF (255).
        // Sequence: [0, 255, 2, 0] -> diffs from prev=255:
        //   0 - 255 = +1 (mod 256) -> 0_000_0 (5b), run=0 -> 1 (1b)
        //   255 - 0 = -1 (mod 256) -> 0_000_1 (5b), run=0 -> 1 (1b)
        //   2 - 255 = +3 (mod 256) -> 0_010_0 (5b), run=0 -> 1 (1b)
        //   0 - 2   = -2 (mod 256) -> 0_001_1 (5b), run=0 -> 1 (1b)
        // Total 24 bits: 000001_00 0011_0010 01_000111 = [0x04, 0x32, 0x47]
        let expected_bits: [u8; 3] = [0x04, 0x32, 0x47];
        let alpha8_samples: [u16; 4] = [0, 255, 2, 0];
        let encoded8 = encode_alpha_plane(&alpha8_samples, 8).unwrap();
        assert_eq!(encoded8, expected_bits);
        assert_eq!(decode_alpha_plane(&encoded8, 4, 8).unwrap(), alpha8_samples);

        // 16-bit alpha: test every critical delta boundary (-65, -64, -1, 0, +1, +64, +65),
        // long runs (1..15 and >=16 up to 2047), constant opaque, and constant transparent.
        let opaque = vec![65_535u16; 2048];
        let enc_opaque = encode_alpha_plane(&opaque, 16).unwrap();
        assert!(
            enc_opaque.len() <= 6,
            "constant opaque 8-MB alpha slice should RLE-compress to <=6 bytes (got {})",
            enc_opaque.len()
        );
        assert_eq!(decode_alpha_plane(&enc_opaque, 2048, 16).unwrap(), opaque);

        let transparent = vec![0u16; 2048];
        let enc_trans = encode_alpha_plane(&transparent, 16).unwrap();
        assert!(
            enc_trans.len() <= 4,
            "constant transparent 8-MB alpha slice should compress to <=4 bytes (got {})",
            enc_trans.len()
        );
        assert_eq!(
            decode_alpha_plane(&enc_trans, 2048, 16).unwrap(),
            transparent
        );

        let mut tricky = Vec::with_capacity(2048);
        let pattern: [u16; 18] = [
            0, 1, 2, 65, 64, 0, 65_535, 65_534, 65_471, 65_470, 32_767, 32_768, 32_768, 32_768,
            10_000, 10_064, 10_129, 123,
        ];
        while tricky.len() < 2048 {
            let v = pattern[tricky.len() % pattern.len()];
            tricky.push(v);
        }
        let enc_tricky = encode_alpha_plane(&tricky, 16).unwrap();
        assert_eq!(decode_alpha_plane(&enc_tricky, 2048, 16).unwrap(), tricky);
    }

    #[test]
    fn smpte_rdd36_4444_and_4444_xq_standard_headers_column_major_chroma_and_lossless_alpha16() {
        // Test both 16-aligned and non-16-aligned dimensions, both profiles, with & without alpha.
        for (w, h) in [(96usize, 64usize), (50usize, 34usize)] {
            let mut rgba = vec![0u16; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    // Distinct chroma per 8x8 quadrant inside every 16x16 macroblock so swapping
                    // SMPTE RDD 36 Figure 8 column-major blocks (TL, BL, TR, BR) is caught.
                    let qx = (x / 8) % 2;
                    let qy = (y / 8) % 2;
                    let (r, g, b) = match (qx, qy) {
                        (0, 0) => (58_000u16, 8_000u16, 8_000u16),  // TL: red
                        (1, 0) => (8_000u16, 58_000u16, 8_000u16),  // TR: green
                        (0, 1) => (8_000u16, 8_000u16, 58_000u16),  // BL: blue
                        _ => (56_000u16, 56_000u16, 8_000u16),      // BR: yellow
                    };
                    // Full 16-bit alpha including adjacent values lost by 10-bit quantization.
                    let a = ((i as u32 * 257 + (x as u32 * 3) + (y as u32 * 5)) & 0xFFFF) as u16;
                    rgba[i * 4] = r;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = b;
                    rgba[i * 4 + 3] = a;
                }
            }

            for profile in [ProResProfile::Yuv4444, ProResProfile::Yuv4444Xq] {
                let enc = ProResEncoder::new(w, h, profile)
                    .with_fps((25, 1))
                    .with_color(ProResColorInfo::default());

                // 1. 4:4:4 without alpha must use standard 6-byte slice header.
                let mut rgb = Vec::with_capacity(w * h * 3);
                for px in rgba.chunks_exact(4) {
                    rgb.extend_from_slice(&px[0..3]);
                }
                let frame_no_alpha = enc.encode_rgb16(&rgb).unwrap();
                assert_eq!(frame_no_alpha[11], 1, "4:4:4 must use bitstream_version=1");
                assert_eq!((frame_no_alpha[20] >> 6) & 0x03, 3, "chroma_format=3");
                assert_eq!(frame_no_alpha[25] & 0x0F, 0, "alpha_channel_type=0");
                assert_eq!(
                    first_slice_header_size(&frame_no_alpha),
                    Some(6),
                    "SMPTE RDD 36 4:4:4 without alpha must have 6-byte slice header"
                );
                let dec_no_alpha = decode_prores_frame(&frame_no_alpha).unwrap();
                assert!(dec_no_alpha.alpha16.is_none());
                assert_eq!(dec_no_alpha.alpha_bits, 0);

                // 2. 4:4:4:4 with 16-bit alpha must use standard 8-byte slice header and bit-exact alpha.
                let frame_alpha = enc.encode_rgba16(&rgba).unwrap();
                assert_eq!(frame_alpha[11], 1, "4:4:4:4 must use bitstream_version=1");
                assert_eq!((frame_alpha[20] >> 6) & 0x03, 3, "chroma_format=3");
                assert_eq!(frame_alpha[25] & 0x0F, 2, "alpha_channel_type=2 (16-bit)");
                assert_eq!(
                    first_slice_header_size(&frame_alpha),
                    Some(8),
                    "SMPTE RDD 36 4:4:4:4 with alpha must have 8-byte slice header"
                );
                let dec = decode_prores_frame(&frame_alpha).unwrap();
                assert_eq!(dec.alpha_bits, 16);
                let dec_alpha = dec.alpha16.as_ref().expect("decoded 16-bit alpha plane");
                for i in 0..(w * h) {
                    assert_eq!(
                        dec_alpha[i],
                        rgba[i * 4 + 3],
                        "{profile:?} {w}x{h} pixel {i} alpha must be bit-exact 16-bit"
                    );
                }

                // Verify decoded RGBA preserves quadrant colours AND bit-exact alpha.
                let dec_rgba = decoded_to_rgba16(&dec).unwrap();
                for i in 0..(w * h) {
                    assert_eq!(dec_rgba[i * 4 + 3], rgba[i * 4 + 3]);
                }
                // Check interior of each quadrant in macroblock (0, 0):
                // TR (12, 4) must be green; BL (4, 12) must be blue!
                let tr = (4 * w + 12) * 4;
                assert!(dec_rgba[tr + 1] > 45_000 && dec_rgba[tr] < 18_000 && dec_rgba[tr + 2] < 18_000);
                let bl = (12 * w + 4) * 4;
                assert!(dec_rgba[bl + 2] > 45_000 && dec_rgba[bl] < 18_000 && dec_rgba[bl + 1] < 18_000);

                // 3. 8-bit alpha (`alpha_channel_type = 1`) lossless round-trip.
                let (y10, cb10, cr10) = rgb16_to_ycbcr444p10(&rgb, w, h, 1).unwrap();
                let alpha8: Vec<u8> = (0..(w * h)).map(|i| ((i * 13) & 0xFF) as u8).collect();
                let frame_a8 = enc.encode_yuv4444_alpha8(&y10, &cb10, &cr10, &alpha8).unwrap();
                assert_eq!(frame_a8[25] & 0x0F, 1, "alpha_channel_type=1 (8-bit)");
                assert_eq!(first_slice_header_size(&frame_a8), Some(8));
                let dec_a8 = decode_prores_frame(&frame_a8).unwrap();
                assert_eq!(dec_a8.alpha_bits, 8);
                let dec_a8_plane = dec_a8.alpha16.as_ref().unwrap();
                for i in 0..(w * h) {
                    let expected16 = (u16::from(alpha8[i]) << 8) | u16::from(alpha8[i]);
                    assert_eq!(dec_a8_plane[i], expected16);
                }
            }
        }
    }

    #[test]
    fn smpte_rdd36_4444_chroma_order_matches_figure8_column_major_layout() {
        // Build a 16x16 4:4:4 frame with distinct constant Cb values in the 4 quadrants:
        // TL=200, TR=400, BL=600, BR=800. Under SMPTE RDD 36 Figure 8, the 4 coded Cb
        // blocks in the slice bitstream MUST appear in order [TL=200, BL=600, TR=400, BR=800].
        let w = 16usize;
        let h = 16usize;
        let y10 = vec![512u16; w * h];
        let cr10 = vec![512u16; w * h];
        let mut cb10 = vec![512u16; w * h];
        for y in 0..h {
            for x in 0..w {
                cb10[y * w + x] = match (x >= 8, y >= 8) {
                    (false, false) => 200, // TL
                    (true, false) => 400,  // TR
                    (false, true) => 600,  // BL
                    (true, true) => 800,   // BR
                };
            }
        }
        let enc = ProResEncoder::new(w, h, ProResProfile::Yuv4444Xq).with_quality(1);
        let frame = enc.encode_yuv444p10(&y10, &cb10, &cr10).unwrap();

        // Parse the raw slice directly to inspect coded Cb block order independent of decode_prores_frame.
        let hdr_size = u16::from_be_bytes([frame[8], frame[9]]) as usize;
        let pic = &frame[8 + hdr_size..];
        let pic_hdr_size = usize::from(pic[0] >> 3);
        let slice_len = u16::from_be_bytes([pic[pic_hdr_size], pic[pic_hdr_size + 1]]) as usize;
        let sl = &pic[pic_hdr_size + 2..pic_hdr_size + 2 + slice_len];
        let sl_hdr = usize::from(sl[0] >> 3);
        assert_eq!(sl_hdr, 6);
        let qscale = decode_qscale(sl[1]);
        let y_len = u16::from_be_bytes([sl[2], sl[3]]) as usize;
        let cb_len = u16::from_be_bytes([sl[4], sl[5]]) as usize;
        let cb_stream = &sl[sl_hdr + y_len..sl_hdr + y_len + cb_len];

        let qmat = ProResProfile::Yuv4444Xq.chroma_qmat();
        let dct_cos = build_dct_cos_table();
        let cb_blocks =
            decode_component(cb_stream, 4, &qmat, qscale, &dct_cos, CoefficientCoding::Standard)
                .unwrap();
        // Block 0 = TL (~200), Block 1 = BL (~600), Block 2 = TR (~400), Block 3 = BR (~800).
        let expected_order = [200u16, 600u16, 400u16, 800u16];
        for (bi, &expected) in expected_order.iter().enumerate() {
            let actual = cb_blocks[bi][0];
            assert!(
                actual.abs_diff(expected) <= 2,
                "Figure 8 block {bi}: expected ~{expected}, got {actual}"
            );
        }
    }

    #[test]
    fn original_dl00_and_progressive_pr42_frames_decode_alongside_rdd36_4444() {
        let qmat = [4u8; 64];
        let build_frame = |creator: [u8; 4], y_stream: &[u8], cb_stream: &[u8], cr_stream: &[u8]| {
            let mut slice = Vec::new();
            slice.push(6u8 << 3);
            slice.push(1u8); // qscale = 1
            slice.extend_from_slice(&(y_stream.len() as u16).to_be_bytes());
            slice.extend_from_slice(&(cb_stream.len() as u16).to_be_bytes());
            slice.extend_from_slice(y_stream);
            slice.extend_from_slice(cb_stream);
            slice.extend_from_slice(cr_stream);

            let pic_size = 8 + 2 + slice.len();
            let frame_hdr_size = 20 + 64 + 64;
            let total_size = 8 + frame_hdr_size + pic_size;
            let mut frame = Vec::with_capacity(total_size);
            frame.extend_from_slice(&(total_size as u32).to_be_bytes());
            frame.extend_from_slice(b"icpf");
            frame.extend_from_slice(&(frame_hdr_size as u16).to_be_bytes());
            frame.push(0);
            frame.push(0);
            frame.extend_from_slice(&creator);
            frame.extend_from_slice(&16u16.to_be_bytes());
            frame.extend_from_slice(&16u16.to_be_bytes());
            frame.push(0x80); // 4:2:2 progressive
            frame.push(0x15); // 30 fps
            frame.extend_from_slice(&[1, 1, 1, 0, 0, 0x03]);
            frame.extend_from_slice(&qmat);
            frame.extend_from_slice(&qmat);
            frame.push(8u8 << 3);
            frame.extend_from_slice(&(pic_size as u32).to_be_bytes());
            frame.extend_from_slice(&1u16.to_be_bytes());
            frame.push(0x00);
            frame.extend_from_slice(&(slice.len() as u16).to_be_bytes());
            frame.extend_from_slice(&slice);
            frame
        };

        // 1. Original `dl00` coding: initial selector=3, sign preserved across diff==0,
        //    next selector=diff.unsigned_abs(), legacy /8 transform scaling.
        let encode_original_dc = |dcs: &[i32]| -> Vec<u8> {
            let mut bw = BitWriter::new();
            encode_codeword(&mut bw, to_unsigned(dcs[0]), FIRST_DC_CODEBOOK);
            let mut prev_dc = dcs[0];
            let mut selector = 3usize;
            let mut sign = 1i32;
            for &dc in &dcs[1..] {
                let diff = dc - prev_dc;
                let code = to_unsigned(diff * sign);
                encode_codeword(&mut bw, code, DC_CODEBOOK[selector]);
                if diff != 0 {
                    sign = if diff < 0 { -1 } else { 1 };
                }
                selector = (diff.unsigned_abs() as usize).min(DC_CODEBOOK.len() - 1);
                prev_dc = dc;
            }
            bw.finish()
        };
        let dl00_y = encode_original_dc(&[256, 128, 128, -64]);
        let dl00_c = encode_original_dc(&[-128, 128]);
        let dl00_frame = build_frame(*b"dl00", &dl00_y, &dl00_c, &dl00_c);
        let dec_dl00 = decode_prores_frame(&dl00_frame).expect("dl00 Original frame decodes");
        assert_eq!(dec_dl00.y10[0], 516);
        assert_eq!(dec_dl00.y10[8], 514);
        assert_eq!(dec_dl00.y10[8 * 16], 514);
        assert_eq!(dec_dl00.y10[8 * 16 + 8], 511);
        assert_eq!(dec_dl00.cb10[0], 510);
        assert_eq!(dec_dl00.cb10[8 * 8], 514);

        // 2. Progressive422 `pr42` coding: initial selector=5, sign reset on diff==0,
        //    next selector=raw codeword, orthonormal transform scaling.
        let mut pr42_y_blks = [[0i32; 64]; 4];
        for (i, dc) in [64, 32, 32, -32].into_iter().enumerate() {
            pr42_y_blks[i][0] = dc;
        }
        let mut pr42_c_blks = [[0i32; 64]; 2];
        pr42_c_blks[0][0] = -16;
        pr42_c_blks[1][0] = 32;
        let pr42_y = encode_component(&pr42_y_blks);
        let pr42_c = encode_component(&pr42_c_blks);
        let pr42_frame = build_frame(*b"pr42", &pr42_y, &pr42_c, &pr42_c);
        let dec_pr42 = decode_prores_frame(&pr42_frame).expect("pr42 Progressive422 frame decodes");
        assert_eq!(dec_pr42.y10[0], 520);
        assert_eq!(dec_pr42.y10[8], 516);
        assert_eq!(dec_pr42.y10[8 * 16], 516);
        assert_eq!(dec_pr42.y10[8 * 16 + 8], 508);
        assert_eq!(dec_pr42.cb10[0], 510);
        assert_eq!(dec_pr42.cb10[8 * 8], 516);

        // 3. Standard `    ` RDD 36 4:4:4 and 4:4:4 XQ frames decode cleanly alongside both.
        let rgb = vec![32_768u16; 16 * 16 * 3];
        for profile in [ProResProfile::Yuv4444, ProResProfile::Yuv4444Xq] {
            let enc = ProResEncoder::new(16, 16, profile);
            let frame = enc.encode_rgb16(&rgb).expect("4444 encode");
            let dec = decode_prores_frame(&frame).expect("4444 decode");
            assert_eq!(dec.chroma_format, 3);
            assert_eq!((dec.width, dec.height), (16, 16));
        }
    }
}
