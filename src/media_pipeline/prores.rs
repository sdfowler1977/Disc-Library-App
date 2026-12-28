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

/// SMPTE RDD 36 4:2:2 intraframe mezzanine profile.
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
        }
    }

    /// Canonical settings identifier.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Proxy => "prores_proxy",
            Self::Lt => "prores_lt",
            Self::Standard => "prores_422",
            Self::Hq => "prores_422_hq",
        }
    }

    /// QuickTime `stsd` 32-byte Pascal compressor name.
    pub fn compressor_name(self) -> [u8; 32] {
        let text = match self {
            Self::Proxy => "SMPTE RDD 36 422 Proxy",
            Self::Lt => "SMPTE RDD 36 422 LT",
            Self::Standard => "SMPTE RDD 36 422",
            Self::Hq => "SMPTE RDD 36 422 HQ",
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
            Self::Hq => &QMAT_HQ,
        }
    }

    /// Parse a profile name or QuickTime FourCC.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prores_proxy" | "prores-proxy" | "apco" => Some(Self::Proxy),
            "prores_lt" | "prores-lt" | "apcs" => Some(Self::Lt),
            "prores" | "prores_422" | "prores-422" | "prores422" | "apcn" => Some(Self::Standard),
            "prores_hq" | "prores-hq" | "prores_422_hq" | "prores422hq" | "apch" => Some(Self::Hq),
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

    pub fn from_fourcc(fourcc: [u8; 4]) -> Option<Self> {
        match &fourcc {
            b"apco" => Some(Self::Proxy),
            b"apcs" => Some(Self::Lt),
            b"apcn" => Some(Self::Standard),
            b"apch" => Some(Self::Hq),
            _ => None,
        }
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

/// Decoded 10-bit 4:2:2 picture (`y`: `w * h`, `cb`/`cr`: `(w / 2) * h`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedProResFrame {
    pub width: usize,
    pub height: usize,
    pub frame_rate_code: u8,
    pub color: ProResColorInfo,
    pub y10: Vec<u16>,
    pub cb10: Vec<u16>,
    pub cr10: Vec<u16>,
}

impl DecodedProResFrame {
    /// Downsample decoded 10-bit 4:2:2 planes back to 8-bit planar YUV420p.
    pub fn to_yuv420p_8bit(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y: Vec<u8> = self
            .y10
            .iter()
            .map(|&v| ((v.min(1023) + 2) >> 2).min(255) as u8)
            .collect();
        let cw = self.width / 2;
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
            return Err("ProRes input YUV422p10 planes truncated".into());
        }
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
        out.push(0); // bitstream_version = 0 (4:2:2)
        out.extend_from_slice(b"    "); // neutral creator placeholder (no creator/tool tag)
        out.extend_from_slice(&(w as u16).to_be_bytes());
        out.extend_from_slice(&(h as u16).to_be_bytes());
        out.push(0x80); // chroma_format=2 (4:2:2), progressive=0
        out.push(0x10 | (fps_to_prores_code(self.fps) & 0x0F));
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

/// Decode a complete SMPTE RDD 36 `icpf` 4:2:2 intraframe back into
/// 10-bit planar YUV 4:2:2 samples.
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
    if chroma_format != 2 {
        return Err(format!("ProRes unsupported chroma format {chroma_format} (expected 4:2:2)"));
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
    let cw = width / 2;
    let mut y10 = vec![512u16; width * height];
    let mut cb10 = vec![512u16; cw * height];
    let mut cr10 = vec![512u16; cw * height];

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
            if sl_hdr_size < 6 || sl_hdr_size > sl.len() {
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
            if sl_hdr_size + y_bytes + cb_bytes > sl.len() {
                return Err("SMPTE RDD 36 slice component lengths exceed slice size".into());
            }
            let y_stream = &sl[sl_hdr_size..sl_hdr_size + y_bytes];
            let cb_stream = &sl[sl_hdr_size + y_bytes..sl_hdr_size + y_bytes + cb_bytes];
            let cr_stream = &sl[sl_hdr_size + y_bytes + cb_bytes..];

            let y_blocks = decode_component(y_stream, mb_count * 4, &luma_qmat, qscale, &dct_cos, coding)?;
            let cb_blocks = decode_component(cb_stream, mb_count * 2, &chroma_qmat, qscale, &dct_cos, coding)?;
            let cr_blocks = decode_component(cr_stream, mb_count * 2, &chroma_qmat, qscale, &dct_cos, coding)?;

            for m in 0..mb_count {
                let gx = (mb_x + m) * 16;
                let gy = mb_y * 16;
                // 4 luma 8x8 blocks: TL, TR, BL, BR
                let offsets = [(0, 0), (8, 0), (0, 8), (8, 8)];
                for (bi, &(ox, oy)) in offsets.iter().enumerate() {
                    store_block_10(&y_blocks[m * 4 + bi], &mut y10, width, height, gx + ox, gy + oy);
                }
                // 2 chroma 8x8 blocks per plane (4:2:2 -> 8x16 per MB): Top, Bottom
                let cgx = (mb_x + m) * 8;
                store_block_10(&cb_blocks[m * 2], &mut cb10, cw, height, cgx, gy);
                store_block_10(&cb_blocks[m * 2 + 1], &mut cb10, cw, height, cgx, gy + 8);
                store_block_10(&cr_blocks[m * 2], &mut cr10, cw, height, cgx, gy);
                store_block_10(&cr_blocks[m * 2 + 1], &mut cr10, cw, height, cgx, gy + 8);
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
        y10,
        cb10,
        cr10,
    })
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
            .ok_or_else(|| "ProRes slice worker did not finish".to_string())?;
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
    let mut selector = if coding == CoefficientCoding::Progressive422 { 5 } else { 3 };
    let mut sign = 1i32;
    for blk in coeffs.iter_mut().skip(1) {
        let raw = decode_codeword(&mut br, DC_CODEBOOK[selector])
            .ok_or("ProRes truncated DC delta codeword")?;
        let diff = sign.checked_mul(from_unsigned(raw)).ok_or("ProRes DC delta overflow")?;
        prev_dc = prev_dc.checked_add(diff).ok_or("ProRes DC coefficient overflow")?;
        blk[0] = prev_dc;
        if coding != CoefficientCoding::Original || diff != 0 {
            sign = if diff < 0 { -1 } else { 1 };
        }
        let next = if coding == CoefficientCoding::Progressive422 { raw } else { diff.unsigned_abs() };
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
}
