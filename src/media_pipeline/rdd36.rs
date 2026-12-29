//! Owned pure-Rust SMPTE RDD 36 10-bit 4:2:2 intraframe mezzanine encoder
//! and decoder for edit-ready NLE ingest.
//!
//! Supports all four standard 4:2:2 profiles (`apco` Proxy, `apcs` LT, `apcn`
//! Standard, `apch` HQ), writes spec-compliant `icpf` frame containers with
//! 148-byte frame headers, quantization matrices, progressive 8x8 DCT,
//! Golomb-Rice / Exp-Golomb DC and AC slice coding, and includes a matching
//! full bitstream decoder for end-to-end verification.

use std::f64::consts::PI;

pub type R<T> = Result<T, String>;

/// SMPTE RDD 36 intraframe mezzanine profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rdd36Profile {
    /// SMPTE RDD 36 422 Proxy (`apco`) — lightweight offline proxy editing.
    Proxy,
    /// SMPTE RDD 36 422 LT (`apcs`) — broadcast / compact mezzanine.
    Lt,
    /// SMPTE RDD 36 422 (`apcn`) — standard edit-ready mezzanine.
    Standard,
    /// SMPTE RDD 36 422 HQ (`apch`) — high-bitrate mastering mezzanine.
    Hq,
    /// SMPTE RDD 36 4444 (`ap4h`) — 12-bit 4:4:4 mastering with optional 8/16-bit alpha.
    Yuv4444,
    /// SMPTE RDD 36 4444 XQ (`ap4x`) — highest-precision 12-bit 4:4:4 with optional 8/16-bit alpha.
    Yuv4444Xq,
}

/// Compatibility alias for legacy internal callers of [`Rdd36Profile`].
pub type ProResProfile = Rdd36Profile;

#[allow(non_upper_case_globals)]
impl Rdd36Profile {
    /// Compatibility alias for [`Rdd36Profile::Yuv4444`].
    pub const ProRes4444: Self = Self::Yuv4444;
    /// Compatibility alias for [`Rdd36Profile::Yuv4444Xq`].
    pub const ProRes4444Xq: Self = Self::Yuv4444Xq;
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

impl Rdd36Profile {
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

    /// True for 12-bit 4:4:4 profiles (`ap4h` / `ap4x`).
    pub const fn is_444(self) -> bool {
        matches!(self, Self::Yuv4444 | Self::Yuv4444Xq)
    }

    /// Neutral SMPTE RDD 36 profile identifier.
    pub const fn rdd36_key(self) -> &'static str {
        match self {
            Self::Proxy => "proxy",
            Self::Lt => "lt",
            Self::Standard => "standard",
            Self::Hq => "hq",
            Self::Yuv4444 => "4444",
            Self::Yuv4444Xq => "4444_xq",
        }
    }

    /// Legacy settings identifier retained for existing callers.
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
            Self::Yuv4444 => 2,
            Self::Yuv4444Xq => 1,
        }
    }

    /// Alias matching SMPTE RDD 36 quantization index naming.
    pub const fn default_qidx(self) -> u8 {
        self.default_qscale()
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

    /// Parse a neutral SMPTE RDD 36 profile name, legacy compatibility alias, or FourCC.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "proxy" | "rdd36_proxy" | "rdd36-proxy" | "prores_proxy" | "prores-proxy" | "apco" => {
                Some(Self::Proxy)
            }
            "lt" | "rdd36_lt" | "rdd36-lt" | "prores_lt" | "prores-lt" | "apcs" => Some(Self::Lt),
            "standard" | "422" | "rdd36" | "rdd36_422" | "rdd36-422" | "rdd36_standard"
            | "prores" | "prores_422" | "prores-422" | "prores422" | "apcn" => {
                Some(Self::Standard)
            }
            "hq" | "422_hq" | "rdd36_hq" | "rdd36-hq" | "rdd36_422_hq" | "prores_hq"
            | "prores-hq" | "prores_422_hq" | "prores422hq" | "apch" => Some(Self::Hq),
            "4444" | "rdd36_4444" | "rdd36-4444" | "prores_4444" | "prores-4444"
            | "prores4444" | "ap4h" => Some(Self::Yuv4444),
            "4444_xq" | "4444-xq" | "rdd36_4444_xq" | "rdd36-4444-xq" | "prores_4444_xq"
            | "prores-4444-xq" | "prores4444xq" | "ap4x" => Some(Self::Yuv4444Xq),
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
            Self::Hq | Self::Yuv4444 => [
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 5,
                4, 4, 4, 4, 4, 4, 5, 5,
                4, 4, 4, 4, 4, 5, 5, 6,
                4, 4, 4, 4, 5, 5, 6, 7,
                4, 4, 4, 4, 5, 6, 7, 7,
            ],
            Self::Yuv4444Xq => [4; 64],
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
            Self::Hq | Self::Yuv4444 => [
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 4,
                4, 4, 4, 4, 4, 4, 4, 5,
                4, 4, 4, 4, 4, 4, 5, 5,
                4, 4, 4, 4, 4, 5, 5, 6,
                4, 4, 4, 4, 5, 5, 6, 7,
                4, 4, 4, 4, 5, 6, 7, 7,
            ],
            Self::Yuv4444Xq => [4; 64],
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

    /// True for any decodable SMPTE RDD 36 FourCC (422 family + 4444 / 4444 XQ).
    pub fn is_rdd36_fourcc(tag: &[u8; 4]) -> bool {
        matches!(tag, b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" | b"ap4x")
    }

    /// Compatibility alias for [`Self::is_rdd36_fourcc`].
    pub fn is_prores_fourcc(tag: &[u8; 4]) -> bool {
        Self::is_rdd36_fourcc(tag)
    }
}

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
pub struct Rdd36ColorInfo {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub interlace_mode: u8,
}

/// Compatibility aliases for [`Rdd36ColorInfo`].
pub type ProResColorInfo = Rdd36ColorInfo;
pub type ProResColor = Rdd36ColorInfo;

impl Default for Rdd36ColorInfo {
    fn default() -> Self {
        Self {
            primaries: 1, // BT.709
            transfer: 1,  // BT.709
            matrix: 1,    // BT.709
            interlace_mode: 0,
        }
    }
}

/// Parsed SMPTE RDD 36 frame header summary for pre-allocation budget admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rdd36FrameHeader {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub bitstream_version: u8,
    pub alpha_channel_type: u8,
    pub color: Rdd36ColorInfo,
    pub declared_size: usize,
}

/// Compatibility alias for [`Rdd36FrameHeader`].
pub type ProResFrameHeader = Rdd36FrameHeader;

/// Inspect a SMPTE RDD 36 frame header without allocating picture planes.
pub fn inspect_rdd36_header(frame: &[u8]) -> R<Rdd36FrameHeader> {
    if frame.len() < 28 {
        return Err("SMPTE RDD 36 frame is too short".into());
    }
    let declared_size = u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize;
    if &frame[4..8] != b"icpf" {
        return Err("SMPTE RDD 36 frame missing 'icpf' atom signature".into());
    }
    if declared_size > frame.len() || declared_size < 28 {
        return Err(format!(
            "SMPTE RDD 36 frame declared size {declared_size} exceeds buffer {}",
            frame.len()
        ));
    }
    let hdr_size = u16::from_be_bytes(frame[8..10].try_into().unwrap()) as usize;
    if hdr_size < 20 || 8 + hdr_size > declared_size {
        return Err("SMPTE RDD 36 frame header size out of bounds".into());
    }
    let bitstream_version = frame[11];
    let w = u16::from_be_bytes(frame[16..18].try_into().unwrap()) as usize;
    let h = u16::from_be_bytes(frame[18..20].try_into().unwrap()) as usize;
    if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
        return Err("SMPTE RDD 36 frame has invalid dimensions".into());
    }
    let flags = frame[20];
    let chroma_format = (flags >> 6) & 3;
    if !matches!(chroma_format, 2 | 3) {
        return Err(format!("Unsupported SMPTE RDD 36 chroma_format {chroma_format}"));
    }
    let interlace_mode = (flags >> 2) & 3;
    let color = Rdd36ColorInfo {
        primaries: frame[22],
        transfer: frame[23],
        matrix: frame[24],
        interlace_mode,
    };
    let alpha_channel_type = frame[25] & 0x0f;
    Ok(Rdd36FrameHeader {
        width: w,
        height: h,
        chroma_format,
        bitstream_version,
        alpha_channel_type,
        color,
        declared_size,
    })
}

/// Compatibility wrapper for [`inspect_rdd36_header`].
pub fn inspect_prores_header(frame: &[u8]) -> R<Rdd36FrameHeader> {
    inspect_rdd36_header(frame)
}

/// Estimate peak resident memory (bytes) required to decode one SMPTE RDD 36 frame
/// into planar 10/12-bit YCbCr (+ optional alpha), RGB24, and RGBA16 buffers.
pub fn rdd36_decode_working_bytes(hdr: &Rdd36FrameHeader) -> R<u64> {
    let pixels = (hdr.width as u64)
        .checked_mul(hdr.height as u64)
        .ok_or("SMPTE RDD 36 dimensions overflow")?;
    let chroma_pixels = if hdr.chroma_format == 3 {
        pixels
    } else {
        pixels.div_ceil(2)
    };
    let alpha_bytes = if hdr.alpha_channel_type != 0 {
        pixels.saturating_mul(2)
    } else {
        0
    };
    // y + cb + cr (u16), optional alpha (u16), rgba16 (8 B/px), rgb24 (3 B/px), plus slice scratch
    let plane_bytes = pixels
        .checked_add(chroma_pixels.saturating_mul(2))
        .and_then(|n| n.checked_mul(2))
        .ok_or("SMPTE RDD 36 plane bytes overflow")?;
    let rgb_bytes = pixels
        .checked_mul(11)
        .ok_or("SMPTE RDD 36 RGB bytes overflow")?;
    plane_bytes
        .checked_add(alpha_bytes)
        .and_then(|n| n.checked_add(rgb_bytes))
        .and_then(|n| n.checked_add(64 * 1024))
        .ok_or_else(|| "SMPTE RDD 36 working memory overflow".into())
}

/// Compatibility wrapper for [`rdd36_decode_working_bytes`].
pub fn prores_decode_working_bytes(hdr: &Rdd36FrameHeader) -> R<u64> {
    rdd36_decode_working_bytes(hdr)
}

/// Resolve the effective ITU-T H.273 matrix coefficients for a SMPTE RDD 36 frame.
pub fn resolve_rdd36_matrix(
    header_matrix: u8,
    fallback_matrix: Option<u8>,
    width: usize,
    height: usize,
) -> u8 {
    if header_matrix != 0 && header_matrix != 2 {
        return header_matrix;
    }
    if let Some(m) = fallback_matrix.filter(|&v| v != 0 && v != 2) {
        return m;
    }
    if width >= 1280 || height >= 720 {
        1 // BT.709
    } else {
        6 // BT.601
    }
}

/// Compatibility wrapper for [`resolve_rdd36_matrix`].
pub fn resolve_prores_matrix(
    header_matrix: u8,
    fallback_matrix: Option<u8>,
    width: usize,
    height: usize,
) -> u8 {
    resolve_rdd36_matrix(header_matrix, fallback_matrix, width, height)
}

/// Return `(Kr, Kb)` luma weights for an ITU-T H.273 matrix code.
pub fn matrix_kr_kb(matrix: u8) -> (f64, f64) {
    match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    }
}

/// Map SMPTE RDD 36 quantization index `1..=224` to linear `qscale`.
pub fn qidx_to_qscale(qidx: u8) -> i32 {
    decode_qscale(qidx.clamp(1, 224))
}

/// Decoded 10-bit 4:2:2 or 12-bit 4:4:4(4) picture.
///
/// For 4:2:2 frames, `chroma_format == 2`, `bit_depth == 10`, `y10`/`cb10`/`cr10`
/// carry the full 10-bit samples, and `y12`/`cb12`/`cr12`/`alpha16` are `None`.
/// For 4:4:4 / 4:4:4:4 frames (`ap4h`/`ap4x`), `chroma_format == 3`,
/// `bit_depth == 12`, `y12`/`cb12`/`cr12` preserve full 12-bit decoded samples
/// (`16..=4079`), `y10`/`cb10`/`cr10` hold a rounded 10-bit 4:4:4 view, and
/// `alpha16` preserves lossless decoded 8-bit (expanded to 16-bit) or 16-bit
/// per-pixel alpha whenever `alpha_channel_type != 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedRdd36Frame {
    pub width: usize,
    pub height: usize,
    pub frame_rate_code: u8,
    pub chroma_format: u8,
    pub bit_depth: u8,
    pub alpha_channel_type: u8,
    pub color: Rdd36ColorInfo,
    pub y10: Vec<u16>,
    pub cb10: Vec<u16>,
    pub cr10: Vec<u16>,
    pub y12: Option<Vec<u16>>,
    pub cb12: Option<Vec<u16>>,
    pub cr12: Option<Vec<u16>>,
    pub alpha16: Option<Vec<u16>>,
}

/// Compatibility alias for [`DecodedRdd36Frame`].
pub type DecodedProResFrame = DecodedRdd36Frame;

impl DecodedRdd36Frame {
    /// Downsample decoded 10-bit/12-bit 4:2:2 or 4:4:4 planes back to 8-bit planar YUV420p.
    pub fn to_yuv420p_8bit(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = self
            .y10
            .iter()
            .map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8)
            .collect();
        let cw = self.width / 2;
        let ch = self.height / 2;
        let is_444 = self.chroma_format == 3;
        let src_cw = if is_444 { self.width } else { cw };
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for row in 0..ch {
            let r0 = (row * 2).min(self.height.saturating_sub(1));
            let r1 = (row * 2 + 1).min(self.height.saturating_sub(1));
            for x in 0..cw {
                if is_444 {
                    let x0 = (x * 2).min(self.width.saturating_sub(1));
                    let x1 = (x * 2 + 1).min(self.width.saturating_sub(1));
                    let c_sum = u32::from(self.cb10[r0 * src_cw + x0])
                        + u32::from(self.cb10[r0 * src_cw + x1])
                        + u32::from(self.cb10[r1 * src_cw + x0])
                        + u32::from(self.cb10[r1 * src_cw + x1]);
                    let d_sum = u32::from(self.cr10[r0 * src_cw + x0])
                        + u32::from(self.cr10[r0 * src_cw + x1])
                        + u32::from(self.cr10[r1 * src_cw + x0])
                        + u32::from(self.cr10[r1 * src_cw + x1]);
                    u.push(((c_sum + 8) >> 4).min(255) as u8);
                    v.push(((d_sum + 8) >> 4).min(255) as u8);
                } else {
                    let c0 = u32::from(self.cb10[r0 * src_cw + x]);
                    let c1 = u32::from(self.cb10[r1 * src_cw + x]);
                    u.push(((c0 + c1 + 4) >> 3).min(255) as u8);
                    let d0 = u32::from(self.cr10[r0 * src_cw + x]);
                    let d1 = u32::from(self.cr10[r1 * src_cw + x]);
                    v.push(((d0 + d1 + 4) >> 3).min(255) as u8);
                }
            }
        }
        (y, u, v)
    }
}

/// Precomputed orthonormal 8x8 DCT-II cosine matrix (`c[k][n]`).
pub(super) fn dct_cos_table() -> [[f64; 8]; 8] {
    build_dct_cos_table()
}

/// Forward 8x8 DCT scaled by 8 (orthonormal 2D DCT * 8).
pub(super) fn fdct8x8(block: &[i16; 64], cos: &[[f64; 8]; 8]) -> [i32; 64] {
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
            out[v * 8 + u] = (sum * 8.0).round() as i32;
        }
    }
    out
}

/// Inverse 8x8 DCT from the 8x-scaled coefficient domain back to centered samples.
pub(super) fn idct8x8(coeffs: &[i32; 64], cos: &[[f64; 8]; 8]) -> [i16; 64] {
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

/// SMPTE RDD 36 4:2:2 / 4:4:4 intraframe mezzanine encoder.
#[derive(Clone, Debug)]
pub struct Rdd36Encoder {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub profile: Rdd36Profile,
    pub qscale: u8,
    /// Quantization index used by callers of the original encoder.
    pub qidx: u8,
    pub color: Rdd36ColorInfo,
    dct_cos: [[f64; 8]; 8],
    last_frame_bytes: Option<Vec<u8>>,
}

/// Compatibility alias for legacy internal callers of [`Rdd36Encoder`].
pub type ProResEncoder = Rdd36Encoder;

impl Rdd36Encoder {
    pub fn new(width: usize, height: usize, profile: Rdd36Profile) -> Self {
        Self {
            width,
            height,
            fps: (30, 1),
            profile,
            qscale: profile.default_qscale(),
            qidx: profile.default_qidx(),
            color: Rdd36ColorInfo::default(),
            dct_cos: build_dct_cos_table(),
            last_frame_bytes: None,
        }
    }

    pub fn encode_yuv422_10bit(&self, y: &[u16], cb: &[u16], cr: &[u16]) -> Vec<u8> {
        self.encode_yuv422p10(y, cb, cr).unwrap_or_default()
    }

    pub fn with_color(mut self, color: Rdd36ColorInfo) -> Self {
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

    /// Encode one 16-bit RGBA frame directly to 10-bit 4:2:2 (422 profiles) or
    /// 12-bit 4:4:4 with lossless 16-bit alpha (4444 / 4444 XQ profiles) without
    /// quantizing through an 8-bit intermediate buffer.
    pub fn encode_rgba16(&mut self, rgba16: &[[u16; 4]]) -> R<Vec<u8>> {
        if self.profile.is_444() {
            return self.encode_rgba16_with_alpha_type(rgba16, 2);
        }
        let w = self.width;
        let h = self.height;
        let expected = w.saturating_mul(h);
        if rgba16.len() < expected {
            return Err(format!(
                "SMPTE RDD 36 RGBA16 buffer too short ({} < {expected})",
                rgba16.len()
            ));
        }
        let cw = w / 2;
        let resolved_matrix = resolve_rdd36_matrix(self.color.matrix, None, w, h);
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
        let frame = self.encode_yuv422p10(&y10, &cb10, &cr10)?;
        self.last_frame_bytes = Some(frame.clone());
        Ok(frame)
    }

    /// Encode one 16-bit RGBA frame directly to 12-bit 4:4:4 SMPTE RDD 36
    /// (`bitstream_version = 1`, `chroma_format = 3`) with `alpha_channel_type`
    /// (`0` = no alpha, `1` = 8-bit lossless alpha, `2` = 16-bit lossless alpha).
    pub fn encode_rgba16_with_alpha_type(
        &mut self,
        rgba16: &[[u16; 4]],
        alpha_channel_type: u8,
    ) -> R<Vec<u8>> {
        if !matches!(alpha_channel_type, 0 | 1 | 2) {
            return Err(format!(
                "Unsupported SMPTE RDD 36 alpha_channel_type {alpha_channel_type}"
            ));
        }
        let w = self.width;
        let h = self.height;
        let expected = w.saturating_mul(h);
        if rgba16.len() < expected {
            return Err(format!(
                "SMPTE RDD 36 RGBA16 buffer too short ({} < {expected})",
                rgba16.len()
            ));
        }
        let resolved_matrix = resolve_rdd36_matrix(self.color.matrix, None, w, h);
        let (kr, kb) = matrix_kr_kb(resolved_matrix);
        let kg = 1.0 - kr - kb;
        let cb_div = 2.0 * (1.0 - kb);
        let cr_div = 2.0 * (1.0 - kr);
        let mut y12 = vec![256u16; expected];
        let mut cb12 = vec![2048u16; expected];
        let mut cr12 = vec![2048u16; expected];
        let mut alpha = if alpha_channel_type != 0 {
            Some(vec![u16::MAX; expected])
        } else {
            None
        };
        for i in 0..expected {
            let p = rgba16[i];
            let r = f64::from(p[0]) / 65535.0;
            let g = f64::from(p[1]) / 65535.0;
            let b = f64::from(p[2]) / 65535.0;
            let yv = kr * r + kg * g + kb * b;
            let cb_f = (b - yv) / cb_div;
            let cr_f = (r - yv) / cr_div;
            y12[i] = (256.0 + yv * 3504.0).round().clamp(16.0, 4079.0) as u16;
            cb12[i] = (2048.0 + cb_f * 3584.0).round().clamp(16.0, 4079.0) as u16;
            cr12[i] = (2048.0 + cr_f * 3584.0).round().clamp(16.0, 4079.0) as u16;
            if let Some(ref mut a_plane) = alpha {
                a_plane[i] = p[3];
            }
        }
        let frame = self.encode_yuv444p12_alpha(
            &y12,
            &cb12,
            &cr12,
            alpha.as_deref(),
            alpha_channel_type,
        )?;
        self.last_frame_bytes = Some(frame.clone());
        Ok(frame)
    }

    /// Encode one 12-bit planar YUV444p12 frame (plus optional 8-bit or 16-bit
    /// lossless alpha plane) into a complete SMPTE RDD 36 4444 `icpf` frame atom.
    pub fn encode_yuv444p12_alpha(
        &self,
        y12: &[u16],
        cb12: &[u16],
        cr12: &[u16],
        alpha16: Option<&[u16]>,
        alpha_channel_type: u8,
    ) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        if w < 16 || h < 16 || w % 2 != 0 || h % 2 != 0 {
            return Err("SMPTE RDD 36 requires even dimensions of at least 16x16".into());
        }
        if !matches!(alpha_channel_type, 0 | 1 | 2) {
            return Err(format!(
                "Unsupported SMPTE RDD 36 alpha_channel_type {alpha_channel_type}"
            ));
        }
        let pixels = w * h;
        if y12.len() < pixels || cb12.len() < pixels || cr12.len() < pixels {
            return Err("SMPTE RDD 36 input YUV444p12 planes truncated".into());
        }
        if alpha_channel_type != 0 {
            let a = alpha16.ok_or("SMPTE RDD 36 4444 alpha_channel_type set without alpha plane")?;
            if a.len() < pixels {
                return Err("SMPTE RDD 36 input alpha plane truncated".into());
            }
        }
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let log2_slice_mb_w = 3u8;
        let max_slice_mbs = 1usize << log2_slice_mb_w;
        let row_slices = partition_row_slices(mb_w, max_slice_mbs);
        let slice_count = row_slices.len() * mb_h;
        if slice_count > usize::from(u16::MAX) {
            return Err("SMPTE RDD 36 slice count exceeds 16-bit header field".into());
        }

        let luma_qmat = self.profile.luma_qmat();
        let chroma_qmat = self.profile.chroma_qmat();
        let qscale_code = self.qscale.clamp(1, 224);
        let qscale_val = decode_qscale(qscale_code);

        let mut slice_specs: Vec<(usize, usize, usize)> = Vec::with_capacity(slice_count);
        for mb_y in 0..mb_h {
            let mut mb_x = 0usize;
            for &count in &row_slices {
                slice_specs.push((mb_y, mb_x, count));
                mb_x += count;
            }
        }

        let mut encoded_slices = Vec::with_capacity(slice_count);
        for &(mb_y, mb_x, mb_count) in &slice_specs {
            encoded_slices.push(encode_one_slice_4444(
                mb_y,
                mb_x,
                mb_count,
                w,
                h,
                y12,
                cb12,
                cr12,
                alpha16,
                alpha_channel_type,
                &luma_qmat,
                &chroma_qmat,
                qscale_code,
                qscale_val,
                &self.dct_cos,
            )?);
        }

        let mut slice_table = Vec::with_capacity(slice_count * 2);
        let mut total_slice_bytes = 0usize;
        for sl in &encoded_slices {
            let sl_len = u16::try_from(sl.len())
                .map_err(|_| "SMPTE RDD 36 slice exceeds 65535-byte limit".to_string())?;
            slice_table.extend_from_slice(&sl_len.to_be_bytes());
            total_slice_bytes += sl.len();
        }

        let picture_size = 8 + slice_table.len() + total_slice_bytes;
        let frame_header_size: u16 = 20 + 64 + 64; // 148 bytes
        let total_frame_size = 8 + usize::from(frame_header_size) + picture_size;

        let mut out = Vec::with_capacity(total_frame_size);
        out.extend_from_slice(&(total_frame_size as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");
        out.extend_from_slice(&frame_header_size.to_be_bytes());
        out.push(0); // reserved
        out.push(1); // bitstream_version = 1 (4:4:4 / 4:4:4:4)
        out.extend_from_slice(b"    "); // neutral creator placeholder
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(0xC0 | ((self.color.interlace_mode & 0x03) << 2)); // chroma_format=3 (4:4:4)
        out.push(0x10 | (fps_to_rdd36_code(self.fps) & 0x0F));
        out.push(self.color.primaries);
        out.push(self.color.transfer);
        out.push(self.color.matrix);
        out.push(alpha_channel_type & 0x0F); // source_format=0, alpha_channel_type
        out.push(0x00); // reserved
        out.push(0x03); // load both luma and chroma qmats
        out.extend_from_slice(&luma_qmat);
        out.extend_from_slice(&chroma_qmat);
        debug_assert_eq!(out.len(), 8 + usize::from(frame_header_size));

        out.push(8u8 << 3);
        out.extend_from_slice(&(picture_size as u32).to_be_bytes());
        out.extend_from_slice(&(slice_count as u16).to_be_bytes());
        out.push(log2_slice_mb_w << 4);
        out.extend_from_slice(&slice_table);
        for sl in encoded_slices {
            out.extend_from_slice(&sl);
        }
        debug_assert_eq!(out.len(), total_frame_size);
        Ok(out)
    }

    /// Encode one 8-bit BGRA frame directly to 10-bit 4:2:2 SMPTE RDD 36.
    pub fn encode_bgra(&mut self, bgra: &[u8]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let expected = w.saturating_mul(h).saturating_mul(4);
        if bgra.len() < expected {
            return Err(format!(
                "SMPTE RDD 36 BGRA buffer too short ({} < {expected})",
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

    /// Encode one 8-bit planar YUV420p frame into a complete SMPTE RDD 36
    /// intraframe and retain the last encoded frame for container writers.
    pub fn encode_yuv420p(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let frame = self.encode_yuv420p_checked(y, u, v).unwrap_or_default();
        self.last_frame_bytes = Some(frame.clone());
        frame
    }

    /// Encode one 10-bit 4:2:2 frame and retain it for duplicate-frame holds.
    pub fn encode_and_retain_422(&mut self, y: &[u16], cb: &[u16], cr: &[u16]) -> R<Vec<u8>> {
        let frame = self.encode_yuv422p10(y, cb, cr)?;
        self.last_frame_bytes = Some(frame.clone());
        Ok(frame)
    }

    /// Encode one 8-bit planar YUV420p frame by upsampling cleanly to 10-bit
    /// 4:2:2 (`y << 2`, vertical linear chroma interpolation) and coding a full
    /// SMPTE RDD 36 intraframe.
    pub fn encode_yuv420p_checked(&self, y: &[u8], u: &[u8], v: &[u8]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        if w < 16 || h < 16 || w % 2 != 0 || h % 2 != 0 {
            return Err("SMPTE RDD 36 requires even dimensions of at least 16x16".into());
        }
        let y_len = w * h;
        let cw = w / 2;
        let ch420 = h / 2;
        if y.len() < y_len || u.len() < cw * ch420 || v.len() < cw * ch420 {
            return Err("SMPTE RDD 36 input YUV420p planes truncated".into());
        }
        let mut y10 = Vec::with_capacity(y_len);
        for &px in &y[..y_len] {
            y10.push(u16::from(px) << 2);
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

    /// Encode one 10-bit planar YUV422p10 frame into a complete SMPTE RDD 36
    /// `icpf` frame atom.
    pub fn encode_yuv422p10(&self, y10: &[u16], cb10: &[u16], cr10: &[u16]) -> R<Vec<u8>> {
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        if y10.len() < w * h || cb10.len() < cw * h || cr10.len() < cw * h {
            return Err("SMPTE RDD 36 input YUV422p10 planes truncated".into());
        }
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let log2_slice_mb_w = 3u8; // up to 8 MBs (128 px) per slice
        let max_slice_mbs = 1usize << log2_slice_mb_w;

        // Partition each macroblock row into power-of-2 slice widths (8, 4, 2, 1).
        let row_slices = partition_row_slices(mb_w, max_slice_mbs);
        let slice_count = row_slices.len() * mb_h;
        if slice_count > usize::from(u16::MAX) {
            return Err("SMPTE RDD 36 slice count exceeds 16-bit header field".into());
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
                .map_err(|_| "SMPTE RDD 36 slice exceeds 65535-byte limit".to_string())?;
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
        out.push(0); // bitstream_version = 0 (4:2:2)
        out.extend_from_slice(b"    "); // neutral creator placeholder (no creator/tool tag)
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(0x80); // chroma_format=2 (4:2:2), progressive=0
        out.push(0x10 | (fps_to_rdd36_code(self.fps) & 0x0F));
        out.push(self.color.primaries);
        out.push(self.color.transfer);
        out.push(self.color.matrix);
        out.push(0x00); // source_format=0, alpha=0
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
}

/// Decoded SMPTE RDD 36 422 / 4444 frame preserving full 10-bit/12-bit planes and
/// 16-bit RGBA pixels (alongside an 8-bit RGB preview view).
#[derive(Clone, Debug)]
pub struct DecodedRdd36Frame16 {
    pub width: usize,
    pub height: usize,
    pub chroma_format: u8,
    pub bit_depth: u8,
    pub alpha_channel_type: u8,
    pub resolved_matrix: u8,
    pub color: Rdd36ColorInfo,
    pub y10: Vec<u16>,
    pub cb10: Vec<u16>,
    pub cr10: Vec<u16>,
    pub alpha16: Option<Vec<u16>>,
    pub rgb24: Vec<u8>,
    pub rgba16: Vec<[u16; 4]>,
}

/// Compatibility alias for [`DecodedRdd36Frame16`].
pub type DecodedProResFrame16 = DecodedRdd36Frame16;

/// Decode one SMPTE RDD 36 422 / 4444 frame directly into planar samples and
/// 16-bit RGBA without quantizing through an 8-bit intermediate.
pub fn decode_frame_rgba16(data: &[u8]) -> R<DecodedRdd36Frame16> {
    decode_frame_rgba16_with_color(data, None)
}

/// Decode one SMPTE RDD 36 frame honoring its frame-header colour matrix
/// (or `fallback_matrix` from container `colr`/`Colour` metadata when header matrix is unspecified).
/// Preserves full 12-bit 4:4:4 image channels and lossless 8-bit/16-bit alpha for 4444/4444 XQ.
pub fn decode_frame_rgba16_with_color(
    data: &[u8],
    fallback_matrix: Option<u8>,
) -> R<DecodedRdd36Frame16> {
    let dec = decode_rdd36_frame(data)?;
    let w = dec.width;
    let h = dec.height;
    let is_444 = dec.chroma_format == 3;
    let cw = if is_444 { w } else { w / 2 };
    let resolved_matrix = resolve_rdd36_matrix(dec.color.matrix, fallback_matrix, w, h);
    let (kr, kb) = matrix_kr_kb(resolved_matrix);
    let kg = 1.0 - kr - kb;
    let r_cr = 2.0 * (1.0 - kr);
    let g_cb = 2.0 * kb * (1.0 - kb) / kg;
    let g_cr = 2.0 * kr * (1.0 - kr) / kg;
    let b_cb = 2.0 * (1.0 - kb);
    let use_12bit = dec.bit_depth == 12
        && dec.y12.is_some()
        && dec.cb12.is_some()
        && dec.cr12.is_some();
    let y_src: &[u16] = if use_12bit {
        dec.y12.as_deref().unwrap()
    } else {
        &dec.y10
    };
    let cb_src: &[u16] = if use_12bit {
        dec.cb12.as_deref().unwrap()
    } else {
        &dec.cb10
    };
    let cr_src: &[u16] = if use_12bit {
        dec.cr12.as_deref().unwrap()
    } else {
        &dec.cr10
    };
    let (y_off, y_span, c_mid, c_span) = if use_12bit {
        (256.0, 3504.0, 2048.0, 3584.0)
    } else {
        (64.0, 876.0, 512.0, 896.0)
    };
    let mut rgba16 = vec![[0u16, 0, 0, u16::MAX]; w * h];
    let mut rgb24 = vec![0u8; w * h * 3];
    for row in 0..h {
        let r_off = row * w;
        let c_off = row * cw;
        for col in 0..w {
            let idx = r_off + col;
            let y_f = (f64::from(y_src[idx]) - y_off) / y_span;
            let c_idx = if is_444 {
                col
            } else {
                (col / 2).min(cw.saturating_sub(1))
            };
            let cb_f = (f64::from(cb_src[c_off + c_idx]) - c_mid) / c_span;
            let cr_f = (f64::from(cr_src[c_off + c_idx]) - c_mid) / c_span;
            let (r, g, b) = if resolved_matrix == 10 {
                // ITU-R BT.2020 constant luminance (Table 4 / H.273)
                let r_nl = y_f + cr_f * if cr_f <= 0.0 { 1.7184 } else { 0.9936 };
                let b_nl = y_f + cb_f * if cb_f <= 0.0 { 1.9404 } else { 1.5816 };
                let dec_tr = |v: f64| -> f64 {
                    let x = v.clamp(0.0, 1.0);
                    match dec.color.transfer {
                        16 => {
                            let p = x.powf(32.0 / 2523.0);
                            let d = (2413.0 / 128.0 - (2392.0 / 128.0) * p).max(1e-12);
                            ((p - 3424.0 / 4096.0).max(0.0) / d).powf(16384.0 / 2610.0)
                        }
                        18 => {
                            if x <= 0.5 {
                                x * x / 3.0
                            } else {
                                (((x - 0.55991073) / 0.17883277).exp() + 0.28466892) / 12.0
                            }
                        }
                        _ => {
                            if x < 0.081 {
                                x / 4.5
                            } else {
                                ((x + 0.099) / 1.099).powf(1.0 / 0.45)
                            }
                        }
                    }
                };
                let enc_tr = |v: f64| -> f64 {
                    let x = v.clamp(0.0, 1.0);
                    match dec.color.transfer {
                        16 => {
                            let p = x.powf(2610.0 / 16384.0);
                            ((3424.0 / 4096.0 + (2413.0 / 128.0) * p)
                                / (1.0 + (2392.0 / 128.0) * p))
                                .powf(2523.0 / 32.0)
                        }
                        18 => {
                            if x <= 1.0 / 12.0 {
                                (3.0 * x).sqrt()
                            } else {
                                0.17883277 * (12.0 * x - 0.28466892).ln() + 0.55991073
                            }
                        }
                        _ => {
                            if x < 0.018 {
                                4.5 * x
                            } else {
                                1.099 * x.powf(0.45) - 0.099
                            }
                        }
                    }
                };
                let g_lin = (dec_tr(y_f) - kr * dec_tr(r_nl) - kb * dec_tr(b_nl)) / kg;
                (
                    r_nl.clamp(0.0, 1.0),
                    enc_tr(g_lin).clamp(0.0, 1.0),
                    b_nl.clamp(0.0, 1.0),
                )
            } else {
                (
                    (y_f + r_cr * cr_f).clamp(0.0, 1.0),
                    (y_f - g_cb * cb_f - g_cr * cr_f).clamp(0.0, 1.0),
                    (y_f + b_cb * cb_f).clamp(0.0, 1.0),
                )
            };
            let r16 = (r * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let g16 = (g * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let b16 = (b * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let a16 = dec.alpha16.as_ref().map_or(u16::MAX, |a| a[idx]);
            rgba16[idx] = [r16, g16, b16, a16];
            rgb24[idx * 3] = ((u32::from(r16) * 255 + 32768) / 65535) as u8;
            rgb24[idx * 3 + 1] = ((u32::from(g16) * 255 + 32768) / 65535) as u8;
            rgb24[idx * 3 + 2] = ((u32::from(b16) * 255 + 32768) / 65535) as u8;
        }
    }
    Ok(DecodedRdd36Frame16 {
        width: w,
        height: h,
        chroma_format: dec.chroma_format,
        bit_depth: dec.bit_depth,
        alpha_channel_type: dec.alpha_channel_type,
        resolved_matrix,
        color: dec.color,
        y10: dec.y10,
        cb10: dec.cb10,
        cr10: dec.cr10,
        alpha16: dec.alpha16,
        rgb24,
        rgba16,
    })
}

/// Decode one SMPTE RDD 36 422 / 4444 frame into an RGB view (and 16-bit RGBA).
pub fn decode_frame_rgb24(data: &[u8]) -> R<DecodedRdd36Frame16> {
    decode_frame_rgba16(data)
}

/// Decode a complete SMPTE RDD 36 `icpf` 4:2:2 (10-bit) or 4:4:4 / 4:4:4:4
/// (12-bit + optional 8/16-bit lossless alpha) intraframe.
pub fn decode_rdd36_frame(frame: &[u8]) -> R<DecodedRdd36Frame> {
    // Some older 4:4:4 recordings have a blank creator field but use the
    // unsigned DC codeword to select the next codebook. A selector mismatch
    // misaligns the following AC runs. Keep the current writer's convention
    // first and require a complete, valid picture under one convention.
    let coding = match frame.get(12..16) {
        Some(b"dl00") => CoefficientCoding::Original,
        Some(b"pr42") => CoefficientCoding::RawDelta,
        _ => CoefficientCoding::Standard,
    };
    let result = decode_frame_with_coding(frame, coding);
    if result.is_err()
        && frame.get(12..16) == Some(b"    ")
        && frame.get(20).is_some_and(|flags| flags >> 6 == 3)
    {
        if let Ok(picture) = decode_frame_with_coding(frame, CoefficientCoding::RawDelta) {
            return Ok(picture);
        }
    }
    result
}

/// Compatibility wrapper for [`decode_rdd36_frame`].
pub fn decode_prores_frame(frame: &[u8]) -> R<DecodedRdd36Frame> {
    decode_rdd36_frame(frame)
}

fn decode_frame_with_coding(frame: &[u8], coding: CoefficientCoding) -> R<DecodedRdd36Frame> {
    if frame.len() < 16 || &frame[4..8] != b"icpf" {
        return Err("SMPTE RDD 36 frame missing icpf atom header".into());
    }
    let declared_size = u32::from_be_bytes(frame[0..4].try_into().unwrap()) as usize;
    if declared_size > frame.len() || declared_size < 28 {
        return Err(format!(
            "SMPTE RDD 36 declared frame size {declared_size} exceeds buffer ({} bytes)",
            frame.len()
        ));
    }
    let hdr = &frame[8..declared_size];
    let hdr_size = u16::from_be_bytes([hdr[0], hdr[1]]) as usize;
    if hdr_size < 20 || hdr_size > hdr.len() {
        return Err("SMPTE RDD 36 frame header truncated".into());
    }
    let width = u16::from_be_bytes([hdr[8], hdr[9]]) as usize;
    let height = u16::from_be_bytes([hdr[10], hdr[11]]) as usize;
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!("SMPTE RDD 36 invalid dimensions {width}x{height}"));
    }
    let chroma_format = (hdr[12] >> 6) & 0x03;
    if !matches!(chroma_format, 2 | 3) {
        return Err(format!(
            "SMPTE RDD 36 unsupported chroma format {chroma_format} (expected 4:2:2 or 4:4:4)"
        ));
    }
    let is_444 = chroma_format == 3;
    let bit_depth: u8 = if is_444 { 12 } else { 10 };
    let frame_rate_code = hdr[13] & 0x0F;
    let color = Rdd36ColorInfo {
        primaries: hdr[14],
        transfer: hdr[15],
        matrix: hdr[16],
        interlace_mode: (hdr[12] >> 2) & 0x03,
    };
    let alpha_channel_type = hdr[17] & 0x0F;
    if !matches!(alpha_channel_type, 0 | 1 | 2) {
        return Err(format!(
            "SMPTE RDD 36 unsupported alpha_channel_type {alpha_channel_type}"
        ));
    }
    let qmat_flags = hdr[19];
    let mut cursor = 20usize;
    let mut luma_qmat = [4u8; 64];
    let mut chroma_qmat = [4u8; 64];
    if (qmat_flags & 0x02) != 0 {
        if cursor + 64 > hdr_size {
            return Err("SMPTE RDD 36 luma qmat truncated".into());
        }
        luma_qmat.copy_from_slice(&hdr[cursor..cursor + 64]);
        cursor += 64;
    }
    if (qmat_flags & 0x01) != 0 {
        if cursor + 64 > hdr_size {
            return Err("SMPTE RDD 36 chroma qmat truncated".into());
        }
        chroma_qmat.copy_from_slice(&hdr[cursor..cursor + 64]);
    } else {
        chroma_qmat = luma_qmat;
    }

    let pic = &hdr[hdr_size..];
    if pic.len() < 8 {
        return Err("SMPTE RDD 36 picture header truncated".into());
    }
    let pic_hdr_size = usize::from(pic[0] >> 3);
    let pic_size = u32::from_be_bytes(pic[1..5].try_into().unwrap()) as usize;
    let slice_count = u16::from_be_bytes([pic[5], pic[6]]) as usize;
    let log2_slice_mb_w = (pic[7] >> 4) & 0x0F;
    if pic_hdr_size < 8 || pic_size > pic.len() {
        return Err("SMPTE RDD 36 picture payload truncated".into());
    }
    let table_start = pic_hdr_size;
    let table_end = table_start + slice_count * 2;
    if table_end > pic_size {
        return Err("SMPTE RDD 36 slice table truncated".into());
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
            "SMPTE RDD 36 slice count mismatch: header has {slice_count}, geometry expects {}",
            row_slices.len() * mb_h
        ));
    }

    let dct_cos = build_dct_cos_table();
    let cw = if is_444 { width } else { width / 2 };
    let mut y10 = vec![512u16; width * height];
    let mut cb10 = vec![512u16; cw * height];
    let mut cr10 = vec![512u16; cw * height];
    let mut y12 = if is_444 {
        Some(vec![2048u16; width * height])
    } else {
        None
    };
    let mut cb12 = if is_444 {
        Some(vec![2048u16; cw * height])
    } else {
        None
    };
    let mut cr12 = if is_444 {
        Some(vec![2048u16; cw * height])
    } else {
        None
    };
    let mut alpha16 = if alpha_channel_type != 0 {
        Some(vec![u16::MAX; width * height])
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
                .ok_or("SMPTE RDD 36 slice data truncated")?;
            data_pos += sl_len;
            if sl.len() < 6 {
                return Err("SMPTE RDD 36 slice header truncated".into());
            }
            let sl_hdr_size = usize::from(sl[0] >> 3);
            let min_hdr = if alpha_channel_type != 0 { 8 } else { 6 };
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
            let cr_bytes = if sl_hdr_size >= 8 {
                u16::from_be_bytes([sl[6], sl[7]]) as usize
            } else {
                sl.len().saturating_sub(sl_hdr_size + y_bytes + cb_bytes)
            };
            if sl_hdr_size + y_bytes + cb_bytes + cr_bytes > sl.len() {
                return Err("SMPTE RDD 36 slice component lengths exceed slice size".into());
            }
            let y_stream = &sl[sl_hdr_size..sl_hdr_size + y_bytes];
            let cb_stream = &sl[sl_hdr_size + y_bytes..sl_hdr_size + y_bytes + cb_bytes];
            let cr_stream =
                &sl[sl_hdr_size + y_bytes + cb_bytes..sl_hdr_size + y_bytes + cb_bytes + cr_bytes];

            let c_blocks_per_mb = if is_444 { 4 } else { 2 };
            let y_blocks = decode_component_depth(
                y_stream,
                mb_count * 4,
                &luma_qmat,
                qscale,
                &dct_cos,
                coding,
                bit_depth,
            )?;
            let cb_blocks = decode_component_depth(
                cb_stream,
                mb_count * c_blocks_per_mb,
                &chroma_qmat,
                qscale,
                &dct_cos,
                coding,
                bit_depth,
            )?;
            let cr_blocks = decode_component_depth(
                cr_stream,
                mb_count * c_blocks_per_mb,
                &chroma_qmat,
                qscale,
                &dct_cos,
                coding,
                bit_depth,
            )?;

            let offsets = [(0, 0), (8, 0), (0, 8), (8, 8)];
            for m in 0..mb_count {
                let gx = (mb_x + m) * 16;
                let gy = mb_y * 16;
                if is_444 {
                    let y12_buf = y12.as_mut().unwrap();
                    let cb12_buf = cb12.as_mut().unwrap();
                    let cr12_buf = cr12.as_mut().unwrap();
                    for (bi, &(ox, oy)) in offsets.iter().enumerate() {
                        store_block_12_and_10(
                            &y_blocks[m * 4 + bi],
                            y12_buf,
                            &mut y10,
                            width,
                            height,
                            gx + ox,
                            gy + oy,
                        );
                        store_block_12_and_10(
                            &cb_blocks[m * 4 + bi],
                            cb12_buf,
                            &mut cb10,
                            cw,
                            height,
                            gx + ox,
                            gy + oy,
                        );
                        store_block_12_and_10(
                            &cr_blocks[m * 4 + bi],
                            cr12_buf,
                            &mut cr10,
                            cw,
                            height,
                            gx + ox,
                            gy + oy,
                        );
                    }
                } else {
                    for (bi, &(ox, oy)) in offsets.iter().enumerate() {
                        store_block_10(
                            &y_blocks[m * 4 + bi],
                            &mut y10,
                            width,
                            height,
                            gx + ox,
                            gy + oy,
                        );
                    }
                    let cgx = (mb_x + m) * 8;
                    store_block_10(&cb_blocks[m * 2], &mut cb10, cw, height, cgx, gy);
                    store_block_10(&cb_blocks[m * 2 + 1], &mut cb10, cw, height, cgx, gy + 8);
                    store_block_10(&cr_blocks[m * 2], &mut cr10, cw, height, cgx, gy);
                    store_block_10(&cr_blocks[m * 2 + 1], &mut cr10, cw, height, cgx, gy + 8);
                }
            }

            if alpha_channel_type != 0 {
                let alpha_stream = &sl[sl_hdr_size + y_bytes + cb_bytes + cr_bytes..];
                let slice_w = mb_count * 16;
                let slice_alpha =
                    decode_alpha_plane(alpha_stream, slice_w * 16, alpha_channel_type)?;
                let dst_alpha = alpha16.as_mut().unwrap();
                let gx = mb_x * 16;
                let gy = mb_y * 16;
                for r in 0..16 {
                    let dy = gy + r;
                    if dy >= height {
                        break;
                    }
                    for c in 0..slice_w {
                        let dx = gx + c;
                        if dx >= width {
                            break;
                        }
                        dst_alpha[dy * width + dx] = slice_alpha[r * slice_w + c];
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

    Ok(DecodedRdd36Frame {
        width,
        height,
        frame_rate_code,
        chroma_format,
        bit_depth,
        alpha_channel_type,
        color,
        y10,
        cb10,
        cr10,
        y12,
        cb12,
        cr12,
        alpha16,
    })
}

fn fps_to_rdd36_code(fps: (u32, u32)) -> u8 {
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

fn forward_dct_8x8_12(block_12: &[i32; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for x in 0..8 {
                sum += f64::from(block_12[y * 8 + x]) * cos[u][x];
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
            // RDD 36 coefficient scale = 4 * orthonormal_2d_dct((s12 - 2048) / 4)
            //                          = orthonormal_2d_dct(s12 - 2048).
            out[v * 8 + u] = sum;
        }
    }
    out
}

fn inverse_dct_8x8_depth(
    coeffs: &[f64; 64],
    cos: &[[f64; 8]; 8],
    legacy_range: bool,
    bit_depth: u8,
) -> [u16; 64] {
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
    let mut out = if bit_depth == 12 {
        [2048u16; 64]
    } else {
        [512u16; 64]
    };
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * cos[v][y];
            }
            let sample = if bit_depth == 12 {
                ((sum * 4.0).round() as i32).saturating_add(2048).clamp(16, 4079)
            } else {
                let centered = (sum.round() as i32).saturating_add(512);
                if legacy_range {
                    centered.clamp(0, 1023)
                } else {
                    centered.clamp(4, 1019)
                }
            };
            out[y * 8 + x] = sample as u16;
        }
    }
    out
}

fn load_block_12(plane: &[u16], w: usize, h: usize, bx: usize, by: usize) -> [i32; 64] {
    let mut blk = [0i32; 64];
    for y in 0..8 {
        let sy = (by + y).min(h - 1);
        for x in 0..8 {
            let sx = (bx + x).min(w - 1);
            blk[y * 8 + x] = i32::from(plane[sy * w + sx]) - 2048;
        }
    }
    blk
}

fn store_block_12_and_10(
    blk12: &[u16; 64],
    plane12: &mut [u16],
    plane10: &mut [u16],
    w: usize,
    h: usize,
    bx: usize,
    by: usize,
) {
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
            let v12 = blk12[y * 8 + x];
            plane12[dy * w + dx] = v12;
            plane10[dy * w + dx] = ((v12 + 2) >> 2).clamp(4, 1019);
        }
    }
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
        return Ok(specs
            .iter()
            .map(|&(mb_y, mb_x, count)| {
                encode_one_slice(
                    mb_y,
                    mb_x,
                    count,
                    w,
                    h,
                    y10,
                    cb10,
                    cr10,
                    luma_qmat,
                    chroma_qmat,
                    qscale_code,
                    qscale_val,
                    dct_cos,
                )
            })
            .collect());
    }
    let workers = cores.min(specs.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
        (0..specs.len()).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= specs.len() {
                    break;
                }
                let (mb_y, mb_x, count) = specs[idx];
                let bytes = encode_one_slice(
                    mb_y,
                    mb_x,
                    count,
                    w,
                    h,
                    y10,
                    cb10,
                    cr10,
                    luma_qmat,
                    chroma_qmat,
                    qscale_code,
                    qscale_val,
                    dct_cos,
                );
                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(bytes);
            });
        }
    });
    let mut out = Vec::with_capacity(specs.len());
    for slot in slots {
        let bytes = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .ok_or_else(|| "SMPTE RDD 36 slice worker did not finish".to_string())?;
        out.push(bytes);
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
    luma_qmat: &[u8; 64],
    chroma_qmat: &[u8; 64],
    qscale_code: u8,
    qscale_val: i32,
    dct_cos: &[[f64; 8]; 8],
) -> Vec<u8> {
    let cw = w / 2;
    let mut y_q = Vec::with_capacity(mb_count * 4);
    let mut cb_q = Vec::with_capacity(mb_count * 2);
    let mut cr_q = Vec::with_capacity(mb_count * 2);
    let offsets = [(0, 0), (8, 0), (0, 8), (8, 8)];

    for m in 0..mb_count {
        let gx = (mb_x + m) * 16;
        let gy = mb_y * 16;
        for &(ox, oy) in &offsets {
            let blk = load_block_10(y10, w, h, gx + ox, gy + oy);
            y_q.push(quantize_block(&forward_dct_8x8(&blk, dct_cos), luma_qmat, qscale_val));
        }
        let cgx = (mb_x + m) * 8;
        for oy in [0, 8] {
            let bcb = load_block_10(cb10, cw, h, cgx, gy + oy);
            let bcr = load_block_10(cr10, cw, h, cgx, gy + oy);
            cb_q.push(quantize_block(&forward_dct_8x8(&bcb, dct_cos), chroma_qmat, qscale_val));
            cr_q.push(quantize_block(&forward_dct_8x8(&bcr, dct_cos), chroma_qmat, qscale_val));
        }
    }

    let y_bytes = encode_component(&y_q);
    let cb_bytes = encode_component(&cb_q);
    let cr_bytes = encode_component(&cr_q);

    let mut out = Vec::with_capacity(6 + y_bytes.len() + cb_bytes.len() + cr_bytes.len());
    out.push(6u8 << 3); // slice header size = 6 bytes
    out.push(qscale_code);
    out.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(&(cb_bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(&y_bytes);
    out.extend_from_slice(&cb_bytes);
    out.extend_from_slice(&cr_bytes);
    out
}

#[allow(clippy::too_many_arguments)]
fn encode_one_slice_4444(
    mb_y: usize,
    mb_x: usize,
    mb_count: usize,
    w: usize,
    h: usize,
    y12: &[u16],
    cb12: &[u16],
    cr12: &[u16],
    alpha16: Option<&[u16]>,
    alpha_channel_type: u8,
    luma_qmat: &[u8; 64],
    chroma_qmat: &[u8; 64],
    qscale_code: u8,
    qscale_val: i32,
    dct_cos: &[[f64; 8]; 8],
) -> R<Vec<u8>> {
    let mut y_q = Vec::with_capacity(mb_count * 4);
    let mut cb_q = Vec::with_capacity(mb_count * 4);
    let mut cr_q = Vec::with_capacity(mb_count * 4);
    let offsets = [(0, 0), (8, 0), (0, 8), (8, 8)];

    for m in 0..mb_count {
        let gx = (mb_x + m) * 16;
        let gy = mb_y * 16;
        for &(ox, oy) in &offsets {
            let by = load_block_12(y12, w, h, gx + ox, gy + oy);
            let bcb = load_block_12(cb12, w, h, gx + ox, gy + oy);
            let bcr = load_block_12(cr12, w, h, gx + ox, gy + oy);
            y_q.push(quantize_block(&forward_dct_8x8_12(&by, dct_cos), luma_qmat, qscale_val));
            cb_q.push(quantize_block(&forward_dct_8x8_12(&bcb, dct_cos), chroma_qmat, qscale_val));
            cr_q.push(quantize_block(&forward_dct_8x8_12(&bcr, dct_cos), chroma_qmat, qscale_val));
        }
    }

    let y_bytes = encode_component(&y_q);
    let cb_bytes = encode_component(&cb_q);
    let cr_bytes = encode_component(&cr_q);
    let alpha_bytes = if alpha_channel_type != 0 {
        let a_plane = alpha16.ok_or("Missing alpha plane for SMPTE RDD 36 4444 slice")?;
        let slice_w = mb_count * 16;
        let gx = mb_x * 16;
        let gy = mb_y * 16;
        let mut slice_alpha = vec![u16::MAX; slice_w * 16];
        for r in 0..16 {
            let sy = (gy + r).min(h - 1);
            for c in 0..slice_w {
                let sx = (gx + c).min(w - 1);
                slice_alpha[r * slice_w + c] = a_plane[sy * w + sx];
            }
        }
        encode_alpha_plane(&slice_alpha, alpha_channel_type)?
    } else {
        Vec::new()
    };

    let y_len = u16::try_from(y_bytes.len())
        .map_err(|_| "SMPTE RDD 36 4444 slice luma exceeds 65535 bytes".to_string())?;
    let cb_len = u16::try_from(cb_bytes.len())
        .map_err(|_| "SMPTE RDD 36 4444 slice Cb exceeds 65535 bytes".to_string())?;
    let cr_len = u16::try_from(cr_bytes.len())
        .map_err(|_| "SMPTE RDD 36 4444 slice Cr exceeds 65535 bytes".to_string())?;

    let mut out =
        Vec::with_capacity(8 + y_bytes.len() + cb_bytes.len() + cr_bytes.len() + alpha_bytes.len());
    out.push(8u8 << 3); // slice header size = 8 bytes (includes explicit cr_size)
    out.push(qscale_code);
    out.extend_from_slice(&y_len.to_be_bytes());
    out.extend_from_slice(&cb_len.to_be_bytes());
    out.extend_from_slice(&cr_len.to_be_bytes());
    out.extend_from_slice(&y_bytes);
    out.extend_from_slice(&cb_bytes);
    out.extend_from_slice(&cr_bytes);
    out.extend_from_slice(&alpha_bytes);
    Ok(out)
}

fn put_alpha_diff(bw: &mut BitWriter, cur: u32, prev: u32, abits: u8) {
    let dbits = if abits == 8 { 4u8 } else { 7u8 };
    let dsize = 1i32 << (dbits - 1);
    let modulus = 1i32 << abits;
    let mask = (1u32 << abits) - 1;
    let mut diff = ((cur.wrapping_sub(prev)) & mask) as i32;
    if diff >= modulus - dsize {
        diff -= modulus;
    }
    if diff < -dsize || diff > dsize || diff == 0 {
        bw.put_bit(1);
        bw.put_bits((diff as u32) & mask, abits);
    } else {
        bw.put_bit(0);
        bw.put_bits((diff.unsigned_abs() - 1) as u32, dbits - 1);
        bw.put_bit(u8::from(diff < 0));
    }
}

fn put_alpha_run(bw: &mut BitWriter, run: usize) {
    if run > 0 {
        bw.put_bit(0);
        if run < 16 {
            bw.put_bits(run as u32, 4);
        } else {
            bw.put_bits(run as u32, 15);
        }
    } else {
        bw.put_bit(1);
    }
}

/// SMPTE RDD 36 lossless alpha slice encoder (`alpha_channel_type = 1` for 8-bit,
/// `2` for 16-bit).
fn encode_alpha_plane(samples16: &[u16], alpha_channel_type: u8) -> R<Vec<u8>> {
    let abits: u8 = match alpha_channel_type {
        1 => 8,
        2 => 16,
        other => {
            return Err(format!(
                "Unsupported SMPTE RDD 36 alpha_channel_type {other}"
            ))
        }
    };
    let mask = (1u32 << abits) - 1;
    let quant = |a16: u16| -> u32 {
        if abits == 8 {
            ((u32::from(a16) * 255 + 32768) / 65535).min(255)
        } else {
            u32::from(a16)
        }
    };
    let mut bw = BitWriter::new();
    if samples16.is_empty() {
        return Ok(bw.finish());
    }
    let mut prev = mask;
    let mut cur = quant(samples16[0]);
    put_alpha_diff(&mut bw, cur, prev, abits);
    prev = cur;
    let mut run = 0usize;
    for &sample in &samples16[1..] {
        cur = quant(sample);
        if cur != prev {
            put_alpha_run(&mut bw, run);
            put_alpha_diff(&mut bw, cur, prev, abits);
            prev = cur;
            run = 0;
        } else {
            run += 1;
        }
    }
    if run > 0 {
        put_alpha_run(&mut bw, run);
    }
    Ok(bw.finish())
}

/// SMPTE RDD 36 lossless alpha slice decoder (`alpha_channel_type = 1` for 8-bit
/// expanded to 16-bit, `2` for native 16-bit).
fn decode_alpha_plane(bytes: &[u8], num_coeffs: usize, alpha_channel_type: u8) -> R<Vec<u16>> {
    let (abits, dbits, mask): (u8, u8, u32) = match alpha_channel_type {
        1 => (8, 4, 0xFF),
        2 => (16, 7, 0xFFFF),
        other => {
            return Err(format!(
                "Unsupported SMPTE RDD 36 alpha_channel_type {other}"
            ))
        }
    };
    let mut out = vec![u16::MAX; num_coeffs];
    if num_coeffs == 0 {
        return Ok(out);
    }
    let mut br = BitReader::new(bytes);
    let mut alpha_val = mask;
    let mut idx = 0usize;
    while idx < num_coeffs {
        let flag = br
            .get_bit()
            .ok_or("SMPTE RDD 36 truncated alpha value flag")?;
        if flag != 0 {
            let diff = br
                .get_bits(abits)
                .ok_or("SMPTE RDD 36 truncated alpha raw difference")?;
            alpha_val = alpha_val.wrapping_add(diff) & mask;
        } else {
            let raw = br
                .get_bits(dbits)
                .ok_or("SMPTE RDD 36 truncated alpha delta codeword")?;
            let mag = (raw >> 1) + 1;
            alpha_val = if (raw & 1) != 0 {
                alpha_val.wrapping_sub(mag)
            } else {
                alpha_val.wrapping_add(mag)
            } & mask;
        }
        let a16 = if abits == 8 {
            ((alpha_val << 8) | alpha_val) as u16
        } else {
            alpha_val as u16
        };
        out[idx] = a16;
        idx += 1;
        if idx >= num_coeffs {
            // A final literal may carry the same no-repeat bit as an
            // interior literal. Only byte alignment may follow it. A run
            // reaching the end already consumed its own run flag.
            if br.remaining_bits() <= 8 && !br.remaining_bits_all_zero() {
                if br.get_bit() != Some(1) {
                    return Err("Invalid final alpha run flag".into());
                }
            }
            break;
        }
        let run_flag = br
            .get_bit()
            .ok_or("SMPTE RDD 36 truncated alpha run flag")?;
        if run_flag == 0 {
            let mut run = br
                .get_bits(4)
                .ok_or("SMPTE RDD 36 truncated 4-bit alpha run")? as usize;
            if run == 0 {
                run = br
                    .get_bits(11)
                    .ok_or("SMPTE RDD 36 truncated 11-bit alpha run")? as usize;
            }
            if run == 0 || idx + run > num_coeffs {
                return Err(format!(
                    "SMPTE RDD 36 invalid alpha run {run} at index {idx}/{num_coeffs}"
                ));
            }
            out[idx..idx + run].fill(a16);
            idx += run;
        }
    }
    if !br.remaining_bits_all_zero() {
        return Err("SMPTE RDD 36 unexpected trailing non-zero bits in alpha plane".into());
    }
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

fn encode_component(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    if blocks.is_empty() {
        return bw.finish();
    }
    // 1. DC coefficients (first DC absolute, subsequent DCs differentially coded).
    let mut prev_dc = blocks[0][0];
    encode_codeword(&mut bw, to_unsigned(prev_dc), FIRST_DC_CODEBOOK);
    let mut prev_delta: i32 = 3;
    for blk in &blocks[1..] {
        let diff = blk[0] - prev_dc;
        let idx = (prev_delta.unsigned_abs() as usize).min(DC_CODEBOOK.len() - 1);
        let coded = if prev_delta < 0 { -diff } else { diff };
        encode_codeword(&mut bw, to_unsigned(coded), DC_CODEBOOK[idx]);
        prev_dc = blk[0];
        prev_delta = diff;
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
    RawDelta,
}

#[cfg(test)]
fn decode_component(
    bytes: &[u8],
    num_blocks: usize,
    qmat: &[u8; 64],
    qscale: i32,
    dct_cos: &[[f64; 8]; 8],
    coding: CoefficientCoding,
) -> R<Vec<[u16; 64]>> {
    decode_component_depth(bytes, num_blocks, qmat, qscale, dct_cos, coding, 10)
}

fn decode_component_depth(
    bytes: &[u8],
    num_blocks: usize,
    qmat: &[u8; 64],
    qscale: i32,
    dct_cos: &[[f64; 8]; 8],
    coding: CoefficientCoding,
    bit_depth: u8,
) -> R<Vec<[u16; 64]>> {
    let mut coeffs = vec![[0i32; 64]; num_blocks];
    if num_blocks == 0 {
        return Ok(Vec::new());
    }
    let mut br = BitReader::new(bytes);
    let first_raw = decode_codeword(&mut br, FIRST_DC_CODEBOOK)
        .ok_or("SMPTE RDD 36 truncated first DC codeword")?;
    let mut prev_dc = from_unsigned(first_raw);
    coeffs[0][0] = prev_dc;
    let mut selector = if coding == CoefficientCoding::RawDelta { 5 } else { 3 };
    let mut sign = 1i32;
    for blk in coeffs.iter_mut().skip(1) {
        let raw = decode_codeword(&mut br, DC_CODEBOOK[selector])
            .ok_or("SMPTE RDD 36 truncated DC delta codeword")?;
        let diff = sign.checked_mul(from_unsigned(raw)).ok_or("SMPTE RDD 36 DC delta overflow")?;
        prev_dc = prev_dc.checked_add(diff).ok_or("SMPTE RDD 36 DC coefficient overflow")?;
        blk[0] = prev_dc;
        if coding != CoefficientCoding::Original || diff != 0 {
            sign = if diff < 0 { -1 } else { 1 };
        }
        let next = if coding == CoefficientCoding::RawDelta { raw } else { diff.unsigned_abs() };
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
        out.push(inverse_dct_8x8_depth(
            &dequant,
            dct_cos,
            coding == CoefficientCoding::Original,
            bit_depth,
        ));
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
                ProResProfile::ProRes4444 | ProResProfile::ProRes4444Xq => 44.0,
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

        // Hand-pack Luma component bits per SMPTE RDD 36 §7.1.1.1:
        // FIRST_DC_CODEBOOK = 0xB8 -> rice_order=5, exp_order=6, switch_bits=0, first_exp=32.
        // DC0 = +16 -> unsigned = 32 == first_exp -> exp-Golomb:
        //   adjusted = 32 - 32 + 64 = 64 (k=6), zeros = 6 - 6 + 0 + 1 = 1 -> bits: 0, 1, 000000 (8 bits = 0x40).
        // Delta DC1..DC3 = 0 -> unsigned = 0:
        //   * DC1: prev_delta=3 -> DC_CODEBOOK[3]=0x4D (rice=2, exp=3, switch=1): val=0 -> q=0 -> 1, 00 (3 bits)
        //   * DC2: prev_delta=0 -> DC_CODEBOOK[0]=0x04 (rice=0, exp=1, switch=0): val=0 -> q=0 -> 1 (1 bit)
        //   * DC3: prev_delta=0 -> DC_CODEBOOK[0]=0x04: val=0 -> 1 (1 bit)
        // AC: first coefficient at pos=0 (block 0, scan_idx=1 -> u=1, v=0), run=0, level=+20:
        //   * run=0 with prev_run=4 -> RUN_CODEBOOK[4]=0x04 (rice=0, exp=1, switch=0): val=0 -> 1 (1 bit)
        //   * level-1 = 19 with prev_level=2 -> LEVEL_CODEBOOK[2]=0x05 (rice=0, exp=1, switch=1, first_exp=2):
        //     adjusted = 19 - 2 + 2 = 19 (k=4, 0b10011), zeros = 4 - 1 + 1 + 1 = 5 -> 00000, 1, 0011 (10 bits)
        //   * sign = 0 (positive, 1 bit)
        // Total bits = 8 + 3 + 1 + 1 + 1 + 10 + 1 = 25 bits -> 4 bytes padded with 7 zero bits:
        //   Byte 0: 0100_0000 = 0x40
        //   Byte 1: 100_1_1_1_00 = 0x9C
        //   Byte 2: 000_1_0011 = 0x13
        //   Byte 3: 0_0000000 = 0x00
        let y_stream: [u8; 4] = [0x40, 0x9C, 0x13, 0x00];

        // Cb (2 blocks): DC0 = -16 -> unsigned = 31 (< 32, q=0, rem=31=0b11111) -> 1_11111 (6 bits)
        // DC1 delta = 0 (prev_delta=3 -> 0x4D, rice=2) -> 1_00 (3 bits). Total 9 bits -> 0xFC, 0x80?
        // Wait: bit0..5 = 111111, bit6..8 = 100 -> Byte0 = 1111_1110 = 0xFE, Byte1 = 0_0000000 = 0x00.
        let cb_stream: [u8; 2] = [0xFE, 0x00];

        // Cr (2 blocks): DC0 = +32 -> unsigned = 64 -> adjusted = 64 - 32 + 64 = 96 (k=6, rem=32=0b100000),
        //   zeros = 1 -> 0_1_100000 (8 bits = 0x60).
        // DC1 delta = 0 (prev_delta=3 -> 0x4D, rice=2) -> 1_00 (3 bits) -> Byte1 = 100_00000 = 0x80.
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
            assert_eq!(fps_to_rdd36_code(fps), expected_code, "fps={fps:?}");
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
    fn target_quality_prores_blank_header_raw_delta_picture_preserves_alpha() {
        let neutral = [2048u16; 256];
        let alpha = [0x1234u16; 256];
        let encoder = ProResEncoder::new(16, 16, ProResProfile::ProRes4444);
        let mut frame = encoder.encode_yuv444p12_alpha(
            &neutral, &neutral, &neutral, Some(&alpha), 2,
        ).unwrap();
        // One slice with four neutral blocks per plane. Zero first DC
        // (100000), zero delta in codebook 5 (1000), then two in codebook
        // 0 (11) and four alignment bits. No AC coefficients.
        let pic = 8 + usize::from(u16::from_be_bytes([frame[8], frame[9]]));
        let slice = pic + 8 + 2;
        for component in 0..3 {
            let len = slice + 2 + component * 2;
            assert_eq!(&frame[len..len + 2], &[0, 2]);
            let data = slice + 8 + component * 2;
            frame[data..data + 2].copy_from_slice(&[0x82, 0x30]);
        }
        assert!(decode_frame_with_coding(&frame, CoefficientCoding::Standard).is_err());
        let decoded = decode_prores_frame(&frame).unwrap();
        assert_eq!(decoded.y12.unwrap(), neutral);
        assert_eq!(decoded.alpha16.unwrap(), alpha);
        frame[slice + 1] = 0;
        assert!(decode_prores_frame(&frame).is_err());
    }

    #[test]
    fn target_quality_prores_final_literal_accepts_only_a_no_repeat_bit_and_padding() {
        // A raw 16-bit zero difference from the initial opaque sample.
        for tail in [0, 0x40] {
            assert_eq!(decode_alpha_plane(&[0x80, 0, tail], 1, 2).unwrap(), [u16::MAX]);
        }
        for tail in [0x20, 0x41, 0x7f] {
            assert!(decode_alpha_plane(&[0x80, 0, tail], 1, 2).is_err());
        }
        assert!(decode_alpha_plane(&[0x80, 0, 0x40, 0], 1, 2).is_err());
        assert!(decode_alpha_plane(&[0x80, 0], 1, 2).is_err());
    }

    #[test]
    fn prores_4444_preserves_12bit_precision_and_lossless_alpha() {
        let w = 64usize;
        let h = 32usize;
        // 1. Sub-10-bit 12-bit precision: two 8x8 blocks differing by 1 single 12-bit LSB
        //    (2048 vs 2049), which would both collapse to 512 in a 10-bit decoder.
        let mut y12 = vec![2048u16; w * h];
        let mut cb12 = vec![2048u16; w * h];
        let mut cr12 = vec![2048u16; w * h];
        for row in 0..h {
            for col in 0..w {
                if (col / 8) % 2 == 1 {
                    y12[row * w + col] = 2049;
                    cb12[row * w + col] = 2050;
                    cr12[row * w + col] = 2046;
                }
            }
        }
        // Rich 16-bit alpha exercising long runs (>16 px), single-pixel edges,
        // small deltas (<=64), large jumps, and exact 16-bit LSBs.
        let mut alpha16 = vec![u16::MAX; w * h];
        for row in 0..h {
            for col in 0..w {
                let idx = row * w + col;
                alpha16[idx] = if row < 4 {
                    u16::MAX // long opaque run across slice (> 16 pixels)
                } else if row < 8 {
                    0x0000 // long transparent run
                } else if row < 16 {
                    // Fine 16-bit gradient with 1-LSB steps
                    0x1200 + ((row * w + col) as u16)
                } else if col % 3 == 0 {
                    0x8001
                } else {
                    0x7FFE
                };
            }
        }

        for profile in [ProResProfile::ProRes4444, ProResProfile::ProRes4444Xq] {
            let mut enc = ProResEncoder::new(w, h, profile);
            enc.qscale = 1;
            let frame = enc
                .encode_yuv444p12_alpha(&y12, &cb12, &cr12, Some(&alpha16), 2)
                .expect("encode ProRes 4444 12-bit + 16-bit alpha");
            let hdr = inspect_prores_header(&frame).expect("inspect 4444 header");
            assert_eq!(hdr.chroma_format, 3);
            assert_eq!(hdr.bitstream_version, 1);
            assert_eq!(hdr.alpha_channel_type, 2);

            let dec = decode_prores_frame(&frame).expect("decode ProRes 4444 frame");
            assert_eq!(dec.chroma_format, 3);
            assert_eq!(dec.bit_depth, 12);
            assert_eq!(dec.alpha_channel_type, 2);
            let dec_y12 = dec.y12.as_ref().expect("12-bit luma plane preserved");
            let dec_cb12 = dec.cb12.as_ref().expect("12-bit Cb plane preserved");
            let dec_cr12 = dec.cr12.as_ref().expect("12-bit Cr plane preserved");
            assert_eq!(dec_y12[0], 2048);
            assert_eq!(dec_y12[8], 2049, "{profile:?} must preserve 12-bit 1-LSB step");
            assert_eq!(dec_cb12[8], 2050, "{profile:?} must preserve 12-bit Cb step");
            assert_eq!(dec_cr12[8], 2046, "{profile:?} must preserve 12-bit Cr step");

            // Lossless 16-bit alpha round-trip across every pixel!
            let dec_a = dec.alpha16.as_ref().expect("16-bit alpha preserved");
            assert_eq!(dec_a, &alpha16, "{profile:?} 16-bit alpha must be bit-exact");

            let dec16 = decode_frame_rgba16(&frame).expect("decode_frame_rgba16 4444");
            assert_eq!(dec16.bit_depth, 12);
            assert_eq!(dec16.alpha_channel_type, 2);
            for (i, &expected_a) in alpha16.iter().enumerate() {
                assert_eq!(
                    dec16.rgba16[i][3], expected_a,
                    "{profile:?} RGBA16 alpha mismatch at pixel {i}"
                );
            }
            // Also verify the 12-bit 1-LSB luma step survives into RGBA16 RGB channels!
            assert_ne!(
                dec16.rgba16[0][1], dec16.rgba16[8][1],
                "{profile:?} 12-bit step must survive into 16-bit RGBA"
            );

            // 2. Test 8-bit alpha mode (`alpha_channel_type = 1`) expanded to 16-bit.
            let alpha8_as_16: Vec<u16> = (0..w * h)
                .map(|i| {
                    let a8 = if i < 200 { 255u16 } else { (i % 256) as u16 };
                    a8 * 257
                })
                .collect();
            let frame8 = enc
                .encode_yuv444p12_alpha(&y12, &cb12, &cr12, Some(&alpha8_as_16), 1)
                .expect("encode ProRes 4444 8-bit alpha");
            let dec8 = decode_frame_rgba16(&frame8).expect("decode ProRes 4444 8-bit alpha");
            assert_eq!(dec8.alpha_channel_type, 1);
            for (i, &expected_a) in alpha8_as_16.iter().enumerate() {
                assert_eq!(
                    dec8.rgba16[i][3], expected_a,
                    "{profile:?} 8-bit alpha mismatch at pixel {i}"
                );
            }
        }
    }
}

/// Convert a decoded SMPTE RDD 36 frame into interleaved 16-bit RGBA samples
/// (`w * h * 4`), copying a coded lossless alpha plane when the frame carries one.
pub fn decoded_to_rgba16(decoded: &DecodedRdd36Frame) -> R<Vec<u16>> {
    let w = decoded.width;
    let h = decoded.height;
    if w == 0 || h == 0 {
        return Err("Decoded SMPTE RDD 36 frame has zero dimensions".into());
    }
    let cw = if decoded.chroma_format == 3 { w } else { w / 2 };
    if decoded.y10.len() < w * h
        || decoded.cb10.len() < cw * h
        || decoded.cr10.len() < cw * h
    {
        return Err("Decoded SMPTE RDD 36 frame planes are truncated".into());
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
