//! Pure-Rust 10-bit 4:2:2 edit-ready mezzanine and uncompressed video codecs:
//!
//! - **Apple ProRes 422 (`apcn`) & ProRes 422 HQ (`apch`)** per SMPTE RDD 36:
//!   10-bit 4:2:2 all-intra 8x8 DCT + adaptive Golomb-Rice / Exp-Golomb VLC
//!   encoder and matching decoder, with per-frame `qscale` (`1..=224`) rate
//!   control supporting VBR 1-pass, VBR 2-pass, CBR, CQP, and CRF.
//! - **Uncompressed 10-bit 4:2:2 YCbCr (`v210`)** per Apple Technical Note
//!   TN2162: 6 pixels packed into four 32-bit little-endian words with exact
//!   128-byte (48-pixel) row stride padding, plus matching decoder.
//!
//! Zero external binaries, zero `unsafe`, and strictly playback-only syntax.

use std::collections::VecDeque;
use std::f64::consts::PI;

type R<T> = Result<T, String>;

/// Planar 10-bit 4:2:2 YCbCr picture (`Y` = `w * h`, `Cb`/`Cr` = `(w / 2) * h`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Yuv422p10Frame {
    pub width: usize,
    pub height: usize,
    pub y: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
}

impl Yuv422p10Frame {
    /// Approximate heap byte footprint for R16 memory budget accounting.
    pub fn byte_len(&self) -> usize {
        (self.y.len() + self.cb.len() + self.cr.len()) * std::mem::size_of::<u16>()
    }

    /// Crop this planar 10-bit 4:2:2 picture directly in 10-bit YCbCr space
    /// without ever down-converting through 8-bit RGB24.
    pub fn crop(&self, x0: usize, y0: usize, crop_w: usize, crop_h: usize) -> R<Self> {
        if crop_w < 2 || crop_h < 2 || crop_w % 2 != 0 {
            return Err(format!(
                "10-bit 4:2:2 crop requires even width >= 2 and height >= 2 (got {crop_w}x{crop_h})"
            ));
        }
        if x0.checked_add(crop_w).is_none_or(|e| e > self.width)
            || y0.checked_add(crop_h).is_none_or(|e| e > self.height)
        {
            return Err(format!(
                "10-bit crop ({x0},{y0},{crop_w}x{crop_h}) lies outside {}x{} picture",
                self.width, self.height
            ));
        }
        let src_cw = self.width / 2;
        let dst_cw = crop_w / 2;
        let mut y = Vec::with_capacity(crop_w * crop_h);
        let mut cb = Vec::with_capacity(dst_cw * crop_h);
        let mut cr = Vec::with_capacity(dst_cw * crop_h);

        for row in 0..crop_h {
            let sy = y0 + row;
            let y_start = sy * self.width + x0;
            y.extend_from_slice(&self.y[y_start..y_start + crop_w]);
            let c_row = sy * src_cw;
            if x0 % 2 == 0 {
                let cx0 = x0 / 2;
                cb.extend_from_slice(&self.cb[c_row + cx0..c_row + cx0 + dst_cw]);
                cr.extend_from_slice(&self.cr[c_row + cx0..c_row + cx0 + dst_cw]);
            } else {
                // Odd horizontal crop start: resample 4:2:2 chroma in native 10-bit u16 precision.
                let cx0 = x0 / 2;
                for cx in 0..dst_cw {
                    let i0 = (cx0 + cx).min(src_cw - 1);
                    let i1 = (i0 + 1).min(src_cw - 1);
                    cb.push(((u32::from(self.cb[c_row + i0]) + u32::from(self.cb[c_row + i1]) + 1) >> 1) as u16);
                    cr.push(((u32::from(self.cr[c_row + i0]) + u32::from(self.cr[c_row + i1]) + 1) >> 1) as u16);
                }
            }
        }
        Ok(Self {
            width: crop_w,
            height: crop_h,
            y,
            cb,
            cr,
        })
    }
}

/// Convert packed high-bit-depth RGB (`u16` samples in `0..=maxval`, e.g.
/// 10-bit `1023` or 16-bit `65535`) directly to studio-range 10-bit 4:2:2
/// YCbCr without passing through an 8-bit working surface.
pub fn rgb16_to_yuv422p10(
    rgb16: &[u16],
    maxval: u16,
    width: usize,
    height: usize,
) -> R<Yuv422p10Frame> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "10-bit 4:2:2 requires even width >= 2 and height >= 2 (got {width}x{height})"
        ));
    }
    if maxval == 0 {
        return Err("maxval must be positive".into());
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture dimensions overflow")?;
    if rgb16.len() != expected {
        return Err(format!(
            "RGB16 buffer length mismatch: got {}, expected {expected}",
            rgb16.len()
        ));
    }
    let (kr, kb) = if height >= 720 {
        (0.2126f64, 0.0722f64)
    } else {
        (0.299f64, 0.114f64)
    };
    let kg = 1.0 - kr - kb;
    let cb_scale = 896.0 / (2.0 * (1.0 - kb));
    let cr_scale = 896.0 / (2.0 * (1.0 - kr));
    let inv_max = 1.0 / f64::from(maxval);

    let cw = width / 2;
    let mut y = vec![64u16; width * height];
    let mut cb = vec![512u16; cw * height];
    let mut cr = vec![512u16; cw * height];

    for py in 0..height {
        let row = py * width * 3;
        for cx in 0..cw {
            let p0 = row + (cx * 2) * 3;
            let p1 = p0 + 3;
            let r0 = f64::from(rgb16[p0]) * inv_max;
            let g0 = f64::from(rgb16[p0 + 1]) * inv_max;
            let b0 = f64::from(rgb16[p0 + 2]) * inv_max;
            let r1 = f64::from(rgb16[p1]) * inv_max;
            let g1 = f64::from(rgb16[p1 + 1]) * inv_max;
            let b1 = f64::from(rgb16[p1 + 2]) * inv_max;

            let y0_lin = kr * r0 + kg * g0 + kb * b0;
            let y1_lin = kr * r1 + kg * g1 + kb * b1;
            y[py * width + cx * 2] = (64.0 + 876.0 * y0_lin).round().clamp(64.0, 940.0) as u16;
            y[py * width + cx * 2 + 1] =
                (64.0 + 876.0 * y1_lin).round().clamp(64.0, 940.0) as u16;

            let r_avg = 0.5 * (r0 + r1);
            let b_avg = 0.5 * (b0 + b1);
            let y_avg = 0.5 * (y0_lin + y1_lin);
            cb[py * cw + cx] = (512.0 + (b_avg - y_avg) * cb_scale)
                .round()
                .clamp(64.0, 960.0) as u16;
            cr[py * cw + cx] = (512.0 + (r_avg - y_avg) * cr_scale)
                .round()
                .clamp(64.0, 960.0) as u16;
        }
    }

    Ok(Yuv422p10Frame {
        width,
        height,
        y,
        cb,
        cr,
    })
}

/// Convert packed 8-bit RGB24 to studio-range 10-bit 4:2:2 YCbCr (`[64..=940]`
/// luma, `[64..=960]` chroma, preserving full vertical chroma resolution).
///
/// Uses BT.709 coefficients for HD/UHD (`height >= 720`) and BT.601 for SD.
pub fn rgb24_to_yuv422p10(rgb: &[u8], width: usize, height: usize) -> R<Yuv422p10Frame> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!(
            "10-bit 4:2:2 requires even width >= 2 and height >= 2 (got {width}x{height})"
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Picture dimensions overflow")?;
    if rgb.len() != expected {
        return Err(format!(
            "RGB24 buffer length mismatch: got {}, expected {expected}",
            rgb.len()
        ));
    }
    let (kr, kb) = if height >= 720 {
        (0.2126f64, 0.0722f64) // BT.709
    } else {
        (0.299f64, 0.114f64) // BT.601
    };
    let kg = 1.0 - kr - kb;
    let cb_scale = 896.0 / (2.0 * (1.0 - kb));
    let cr_scale = 896.0 / (2.0 * (1.0 - kr));

    let cw = width / 2;
    let mut y = vec![64u16; width * height];
    let mut cb = vec![512u16; cw * height];
    let mut cr = vec![512u16; cw * height];

    for py in 0..height {
        let row = py * width * 3;
        for cx in 0..cw {
            let p0 = row + (cx * 2) * 3;
            let p1 = p0 + 3;
            let r0 = f64::from(rgb[p0]) / 255.0;
            let g0 = f64::from(rgb[p0 + 1]) / 255.0;
            let b0 = f64::from(rgb[p0 + 2]) / 255.0;
            let r1 = f64::from(rgb[p1]) / 255.0;
            let g1 = f64::from(rgb[p1 + 1]) / 255.0;
            let b1 = f64::from(rgb[p1 + 2]) / 255.0;

            let y0_lin = kr * r0 + kg * g0 + kb * b0;
            let y1_lin = kr * r1 + kg * g1 + kb * b1;
            y[py * width + cx * 2] = (64.0 + 876.0 * y0_lin).round().clamp(64.0, 940.0) as u16;
            y[py * width + cx * 2 + 1] =
                (64.0 + 876.0 * y1_lin).round().clamp(64.0, 940.0) as u16;

            let r_avg = 0.5 * (r0 + r1);
            let b_avg = 0.5 * (b0 + b1);
            let y_avg = 0.5 * (y0_lin + y1_lin);
            cb[py * cw + cx] = (512.0 + (b_avg - y_avg) * cb_scale)
                .round()
                .clamp(64.0, 960.0) as u16;
            cr[py * cw + cx] = (512.0 + (r_avg - y_avg) * cr_scale)
                .round()
                .clamp(64.0, 960.0) as u16;
        }
    }

    Ok(Yuv422p10Frame {
        width,
        height,
        y,
        cb,
        cr,
    })
}

/// Convert studio-range 10-bit 4:2:2 YCbCr back into packed 8-bit RGB24.
pub fn yuv422p10_to_rgb24(frame: &Yuv422p10Frame) -> R<Vec<u8>> {
    let w = frame.width;
    let h = frame.height;
    let cw = w / 2;
    if frame.y.len() != w * h || frame.cb.len() != cw * h || frame.cr.len() != cw * h {
        return Err("Invalid YUV422p10 plane dimensions".into());
    }
    let (kr, kb) = if h >= 720 {
        (0.2126f64, 0.0722f64)
    } else {
        (0.299f64, 0.114f64)
    };
    let kg = 1.0 - kr - kb;
    let r_cr = 2.0 * (1.0 - kr);
    let b_cb = 2.0 * (1.0 - kb);
    let g_cb = -2.0 * kb * (1.0 - kb) / kg;
    let g_cr = -2.0 * kr * (1.0 - kr) / kg;

    let mut rgb = vec![0u8; w * h * 3];
    for py in 0..h {
        for px in 0..w {
            let y_lin = (f64::from(frame.y[py * w + px]) - 64.0) / 876.0;
            let cb_lin = (f64::from(frame.cb[py * cw + (px / 2)]) - 512.0) / 896.0;
            let cr_lin = (f64::from(frame.cr[py * cw + (px / 2)]) - 512.0) / 896.0;
            let r = ((y_lin + r_cr * cr_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
            let g = ((y_lin + g_cb * cb_lin + g_cr * cr_lin) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            let b = ((y_lin + b_cb * cb_lin) * 255.0).round().clamp(0.0, 255.0) as u8;
            let dst = (py * w + px) * 3;
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = b;
        }
    }
    Ok(rgb)
}

// ===========================================================================
// Uncompressed 10-bit 4:2:2 YCbCr (`v210` — Apple QuickTime TN2162)
// ===========================================================================

/// Row byte stride for `v210`: padded to a multiple of 48 luma pixels (128 bytes).
pub fn v210_row_stride_bytes(width: usize) -> usize {
    width.div_ceil(48) * 128
}

/// Encode one 10-bit 4:2:2 YCbCr frame into Apple TN2162 `v210` bytes.
pub fn encode_v210_frame(frame: &Yuv422p10Frame) -> R<Vec<u8>> {
    let w = frame.width;
    let h = frame.height;
    let cw = w / 2;
    if w < 2 || h < 2 || w % 2 != 0 {
        return Err("v210 requires even width >= 2 and height >= 2".into());
    }
    let stride = v210_row_stride_bytes(w);
    let mut out = vec![0u8; stride * h];
    let groups = w.div_ceil(6);

    let sample_y = |py: usize, px: usize| -> u32 {
        u32::from(frame.y[py * w + px.min(w - 1)].clamp(4, 1019))
    };
    let sample_cb = |py: usize, cx: usize| -> u32 {
        u32::from(frame.cb[py * cw + cx.min(cw - 1)].clamp(4, 1019))
    };
    let sample_cr = |py: usize, cx: usize| -> u32 {
        u32::from(frame.cr[py * cw + cx.min(cw - 1)].clamp(4, 1019))
    };

    for py in 0..h {
        let row_off = py * stride;
        for g in 0..groups {
            let x = g * 6;
            let cx = g * 3;
            let cb0 = sample_cb(py, cx);
            let y0 = sample_y(py, x);
            let cr0 = sample_cr(py, cx);
            let y1 = sample_y(py, x + 1);
            let cb2 = sample_cb(py, cx + 1);
            let y2 = sample_y(py, x + 2);
            let cr2 = sample_cr(py, cx + 1);
            let y3 = sample_y(py, x + 3);
            let cb4 = sample_cb(py, cx + 2);
            let y4 = sample_y(py, x + 4);
            let cr4 = sample_cr(py, cx + 2);
            let y5 = sample_y(py, x + 5);

            let w0 = cb0 | (y0 << 10) | (cr0 << 20);
            let w1 = y1 | (cb2 << 10) | (y2 << 20);
            let w2 = cr2 | (y3 << 10) | (cb4 << 20);
            let w3 = y4 | (cr4 << 10) | (y5 << 20);

            let dst = row_off + g * 16;
            out[dst..dst + 4].copy_from_slice(&w0.to_le_bytes());
            out[dst + 4..dst + 8].copy_from_slice(&w1.to_le_bytes());
            out[dst + 8..dst + 12].copy_from_slice(&w2.to_le_bytes());
            out[dst + 12..dst + 16].copy_from_slice(&w3.to_le_bytes());
        }
    }
    Ok(out)
}

/// Decode one Apple TN2162 `v210` sample into planar 10-bit 4:2:2 YCbCr.
pub fn decode_v210_frame(data: &[u8], width: usize, height: usize) -> R<Yuv422p10Frame> {
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err("v210 decode requires even width >= 2 and height >= 2".into());
    }
    let stride = v210_row_stride_bytes(width);
    let expected = stride
        .checked_mul(height)
        .ok_or("v210 frame size overflow")?;
    if data.len() < expected {
        return Err(format!(
            "Truncated v210 sample: got {} bytes, expected at least {expected}",
            data.len()
        ));
    }
    let cw = width / 2;
    let mut y = vec![64u16; width * height];
    let mut cb = vec![512u16; cw * height];
    let mut cr = vec![512u16; cw * height];
    let groups = width.div_ceil(6);

    for py in 0..height {
        let row_off = py * stride;
        for g in 0..groups {
            let src = row_off + g * 16;
            let w0 = u32::from_le_bytes([data[src], data[src + 1], data[src + 2], data[src + 3]]);
            let w1 =
                u32::from_le_bytes([data[src + 4], data[src + 5], data[src + 6], data[src + 7]]);
            let w2 = u32::from_le_bytes([
                data[src + 8],
                data[src + 9],
                data[src + 10],
                data[src + 11],
            ]);
            let w3 = u32::from_le_bytes([
                data[src + 12],
                data[src + 13],
                data[src + 14],
                data[src + 15],
            ]);

            let x = g * 6;
            let cx = g * 3;
            let ys = [
                ((w0 >> 10) & 0x3FF) as u16,
                (w1 & 0x3FF) as u16,
                ((w1 >> 20) & 0x3FF) as u16,
                ((w2 >> 10) & 0x3FF) as u16,
                (w3 & 0x3FF) as u16,
                ((w3 >> 20) & 0x3FF) as u16,
            ];
            let cbs = [
                (w0 & 0x3FF) as u16,
                ((w1 >> 10) & 0x3FF) as u16,
                ((w2 >> 20) & 0x3FF) as u16,
            ];
            let crs = [
                ((w0 >> 20) & 0x3FF) as u16,
                (w2 & 0x3FF) as u16,
                ((w3 >> 10) & 0x3FF) as u16,
            ];
            for i in 0..6 {
                if x + i < width {
                    y[py * width + x + i] = ys[i];
                }
            }
            for i in 0..3 {
                if cx + i < cw {
                    cb[py * cw + cx + i] = cbs[i];
                    cr[py * cw + cx + i] = crs[i];
                }
            }
        }
    }

    Ok(Yuv422p10Frame {
        width,
        height,
        y,
        cb,
        cr,
    })
}

// ===========================================================================
// SMPTE RDD 36 Apple ProRes 422 (`apcn`) & ProRes 422 HQ (`apch`)
// ===========================================================================

/// ProRes 422 tier selecting the QuickTime fourcc, quantization matrices, and
/// nominal mezzanine bitrate scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResProfile {
    /// ProRes 422 (`apcn`, nominal ~147 Mbps @ 1080p30).
    Standard422,
    /// ProRes 422 HQ (`apch`, nominal ~220 Mbps @ 1080p30).
    Hq422,
}

impl ProResProfile {
    pub fn fourcc(self) -> [u8; 4] {
        match self {
            Self::Standard422 => *b"apcn",
            Self::Hq422 => *b"apch",
        }
    }

    pub fn luma_qmat(self) -> [u8; 64] {
        match self {
            Self::Standard422 => PRORES_QMAT_422_LUMA,
            Self::Hq422 => PRORES_QMAT_HQ_LUMA,
        }
    }

    pub fn chroma_qmat(self) -> [u8; 64] {
        match self {
            Self::Standard422 => PRORES_QMAT_422_CHROMA,
            Self::Hq422 => PRORES_QMAT_HQ_CHROMA,
        }
    }

    /// Nominal target bitrate in kbps scaled proportionally from 1920x1080@30fps.
    pub fn default_target_kbps(self, width: usize, height: usize, fps: (u32, u32)) -> u32 {
        let base_1080p30 = match self {
            Self::Standard422 => 147_000.0,
            Self::Hq422 => 220_000.0,
        };
        let fps_f = f64::from(fps.0.max(1)) / f64::from(fps.1.max(1));
        let scale = ((width as f64) * (height as f64) * fps_f) / (1920.0 * 1080.0 * 30.0);
        (base_1080p30 * scale).round().max(256.0) as u32
    }
}

/// Rate-control configuration for [`ProResEncoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProResRateControl {
    Vbr1Pass {
        target_kbps: u32,
        max_kbps: Option<u32>,
    },
    Vbr2Pass {
        target_kbps: u32,
        max_kbps: Option<u32>,
    },
    Cbr {
        target_kbps: u32,
    },
    Cqp {
        qp: u8,
    },
    Crf {
        crf: u8,
        max_kbps: Option<u32>,
    },
}

// SMPTE RDD 36 standard 8x8 quantization matrices (in raster order).
const PRORES_QMAT_422_LUMA: [u8; 64] = [
    4, 7, 9, 11, 13, 14, 15, 63,
    7, 7, 11, 12, 14, 15, 63, 63,
    9, 11, 13, 14, 15, 63, 63, 63,
    11, 11, 13, 14, 63, 63, 63, 63,
    11, 13, 14, 63, 63, 63, 63, 63,
    13, 14, 63, 63, 63, 63, 63, 63,
    13, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63,
];

const PRORES_QMAT_422_CHROMA: [u8; 64] = [
    4, 7, 9, 11, 13, 14, 63, 63,
    7, 7, 11, 12, 14, 63, 63, 63,
    9, 11, 13, 14, 63, 63, 63, 63,
    11, 11, 13, 14, 63, 63, 63, 63,
    11, 13, 14, 63, 63, 63, 63, 63,
    13, 14, 63, 63, 63, 63, 63, 63,
    13, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63, 63,
];

const PRORES_QMAT_HQ_LUMA: [u8; 64] = [
    4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4,
];

const PRORES_QMAT_HQ_CHROMA: [u8; 64] = PRORES_QMAT_HQ_LUMA;

// SMPTE RDD 36 Table 13 progressive scan order (8x8 block indices).
const PRORES_PROGRESSIVE_SCAN: [usize; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11,
    16, 17, 24, 25, 18, 19, 26, 27,
    4, 5, 12, 20, 13, 6, 7, 14,
    21, 28, 29, 22, 15, 23, 30, 31,
    32, 33, 40, 48, 41, 34, 35, 42,
    49, 56, 57, 50, 43, 36, 37, 44,
    51, 58, 59, 52, 45, 38, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

// SMPTE RDD 36 codeword descriptors: `(k_rice, k_exp, switch_bits)`
// First DC coefficient: `(5, 6, 0)`
const PRORES_FIRST_DC_CODEBOOK: (u32, u32, u32) = (5, 6, 0);

// Subsequent DC differences indexed by `prev_abs.min(6)` (RDD 36 Table 14).
const PRORES_DC_CODEBOOK: [(u32, u32, u32); 7] = [
    (0, 1, 0), // 0x04
    (1, 2, 1), // 0x28
    (1, 2, 1), // 0x28
    (2, 3, 1), // 0x4D
    (2, 3, 1), // 0x4D
    (3, 4, 1), // 0x70 -> (3, 4, 0) / (3, 4, 1)
    (3, 4, 1),
];

// AC run codebook indexed by `prev_run.min(15)` (RDD 36 Table 15).
const PRORES_RUN_CODEBOOK: [(u32, u32, u32); 16] = [
    (0, 0, 2), (0, 0, 2), (0, 1, 1), (0, 1, 1),
    (0, 1, 0), (1, 2, 1), (1, 2, 1), (1, 2, 1),
    (1, 2, 1), (1, 2, 0), (1, 2, 0), (1, 2, 0),
    (1, 2, 0), (1, 2, 0), (1, 2, 0), (2, 3, 0),
];

// AC level codebook indexed by `prev_level.min(9)` (RDD 36 Table 16).
const PRORES_LEVEL_CODEBOOK: [(u32, u32, u32); 10] = [
    (0, 2, 0), (0, 1, 1), (0, 2, 1), (0, 2, 0),
    (1, 2, 0), (1, 2, 0), (1, 2, 0), (1, 2, 0),
    (2, 3, 0), (2, 3, 0),
];

fn prores_qidx_to_qscale(qidx: u8) -> i32 {
    let q = i32::from(qidx.clamp(1, 224));
    if q <= 128 {
        q
    } else {
        128 + (q - 128) * 4
    }
}

struct ProResBitWriter {
    bytes: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl ProResBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(512),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn put_bits(&mut self, count: u32, val: u64) {
        if count == 0 {
            return;
        }
        let mask = if count >= 64 { u64::MAX } else { (1u64 << count) - 1 };
        self.acc = (self.acc << count) | (val & mask);
        self.bits += count;
        while self.bits >= 8 {
            self.bits -= 8;
            self.bytes.push(((self.acc >> self.bits) & 0xFF) as u8);
        }
    }

    fn write_codeword(&mut self, cb: (u32, u32, u32), val: u32) {
        let (k_rice, k_exp, switch_bits) = cb;
        let switch_thresh = (switch_bits + 1) << k_rice;
        if val < switch_thresh {
            let q = val >> k_rice;
            self.put_bits(q + 1, 1); // q zeros + 1 stop bit
            self.put_bits(k_rice, u64::from(val));
        } else {
            let exp_val = val - switch_thresh + (1u32 << k_exp);
            let bits = 31 - exp_val.leading_zeros();
            let zeros = (switch_bits + 1) + (bits - k_exp);
            self.put_bits(zeros + 1, 1);
            self.put_bits(bits, u64::from(exp_val));
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.put_bits(8 - self.bits, 0);
        }
        self.bytes
    }
}

struct ProResBitReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
}

impl<'a> ProResBitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit_pos: 0 }
    }

    fn bits_left(&self) -> usize {
        (self.bytes.len() * 8).saturating_sub(self.bit_pos)
    }

    fn read_bit(&mut self) -> R<u32> {
        let byte_idx = self.bit_pos >> 3;
        let b = *self
            .bytes
            .get(byte_idx)
            .ok_or_else(|| "ProRes bitstream truncated".to_owned())?;
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(u32::from((b >> shift) & 1))
    }

    fn read_bits(&mut self, count: u32) -> R<u32> {
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Ok(out)
    }

    fn read_codeword(&mut self, cb: (u32, u32, u32)) -> R<u32> {
        let (k_rice, k_exp, switch_bits) = cb;
        let mut q = 0u32;
        while self.read_bit()? == 0 {
            q += 1;
            if q > 30 {
                return Err("ProRes codeword prefix overflow".into());
            }
        }
        if q <= switch_bits {
            let rem = self.read_bits(k_rice)?;
            Ok((q << k_rice) | rem)
        } else {
            let bits = (q - (switch_bits + 1)) + k_exp;
            if bits > 24 {
                return Err("ProRes exp-golomb suffix overflow".into());
            }
            let suf = self.read_bits(bits)?;
            let exp_val = (1u32 << bits) | suf;
            let switch_thresh = (switch_bits + 1) << k_rice;
            Ok(exp_val - (1u32 << k_exp) + switch_thresh)
        }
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

fn dct8_basis() -> &'static [[f64; 8]; 8] {
    static BASIS: std::sync::OnceLock<[[f64; 8]; 8]> = std::sync::OnceLock::new();
    BASIS.get_or_init(|| {
        let mut m = [[0.0f64; 8]; 8];
        for k in 0..8 {
            let alpha = if k == 0 {
                (1.0f64 / 8.0).sqrt()
            } else {
                (2.0f64 / 8.0).sqrt()
            };
            for n in 0..8 {
                m[k][n] = alpha * (PI * (2.0 * n as f64 + 1.0) * k as f64 / 16.0).cos();
            }
        }
        m
    })
}

/// Forward 8x8 orthonormal DCT scaled by 4.0 per SMPTE RDD 36 10-bit domain.
fn prores_fdct_8x8(block: &[f64; 64]) -> [f64; 64] {
    let basis = dct8_basis();
    let mut tmp = [0.0f64; 64];
    for r in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for c in 0..8 {
                sum += block[r * 8 + c] * basis[u][c];
            }
            tmp[r * 8 + u] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for v in 0..8 {
        for u in 0..8 {
            let mut sum = 0.0;
            for r in 0..8 {
                sum += basis[v][r] * tmp[r * 8 + u];
            }
            out[v * 8 + u] = sum * 4.0;
        }
    }
    out
}

/// Inverse 8x8 orthonormal DCT with 1/4.0 scaling back to 10-bit `[-512..=511]`.
fn prores_idct_8x8(coeffs: &[f64; 64]) -> [f64; 64] {
    let basis = dct8_basis();
    let mut tmp = [0.0f64; 64];
    for v in 0..8 {
        for c in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                sum += coeffs[v * 8 + u] * basis[u][c];
            }
            tmp[v * 8 + c] = sum;
        }
    }
    let mut out = [0.0f64; 64];
    for r in 0..8 {
        for c in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                sum += basis[v][r] * tmp[v * 8 + c];
            }
            out[r * 8 + c] = sum * 0.25;
        }
    }
    out
}

fn encode_prores_plane_blocks(blocks: &[[i32; 64]]) -> Vec<u8> {
    let mut bw = ProResBitWriter::new();
    let num_blocks = blocks.len();
    if num_blocks == 0 {
        return Vec::new();
    }

    // 1. DC coefficients across all blocks in the slice.
    let first_dc = blocks[0][0];
    bw.write_codeword(PRORES_FIRST_DC_CODEBOOK, signed_to_unsigned(first_dc));
    let mut prev_dc = first_dc;
    let mut prev_diff_abs = 5usize;
    let mut prev_sign = 0i32; // 0 = positive, -1 = negative
    for b in blocks.iter().skip(1) {
        let diff = b[0] - prev_dc;
        prev_dc = b[0];
        let coded_diff = if prev_sign < 0 { -diff } else { diff };
        let cb = PRORES_DC_CODEBOOK[prev_diff_abs.min(6)];
        bw.write_codeword(cb, signed_to_unsigned(coded_diff));
        let abs_d = diff.unsigned_abs() as usize;
        if diff != 0 {
            prev_sign = if diff < 0 { -1 } else { 0 };
        }
        prev_diff_abs = abs_d;
    }

    // 2. AC coefficients interleaved across blocks by zigzag scan index 1..64.
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    let mut run = 0usize;
    for scan_idx in 1..64 {
        let pos = PRORES_PROGRESSIVE_SCAN[scan_idx];
        for b in blocks {
            let v = b[pos];
            if v == 0 {
                run += 1;
            } else {
                bw.write_codeword(PRORES_RUN_CODEBOOK[prev_run.min(15)], run as u32);
                prev_run = run;
                run = 0;

                let abs_v = v.unsigned_abs() as usize;
                bw.write_codeword(PRORES_LEVEL_CODEBOOK[prev_level.min(9)], (abs_v - 1) as u32);
                bw.put_bits(1, u64::from(v < 0));
                prev_level = abs_v;
            }
        }
    }

    bw.finish()
}

fn decode_prores_plane_blocks(data: &[u8], num_blocks: usize) -> R<Vec<[i32; 64]>> {
    let mut blocks = vec![[0i32; 64]; num_blocks];
    if num_blocks == 0 {
        return Ok(blocks);
    }
    let mut br = ProResBitReader::new(data);

    // 1. DC coefficients.
    let first_u = br.read_codeword(PRORES_FIRST_DC_CODEBOOK)?;
    let first_dc = unsigned_to_signed(first_u);
    blocks[0][0] = first_dc;
    let mut prev_dc = first_dc;
    let mut prev_diff_abs = 5usize;
    let mut prev_sign = 0i32;
    for block in blocks.iter_mut().skip(1) {
        let cb = PRORES_DC_CODEBOOK[prev_diff_abs.min(6)];
        let coded = unsigned_to_signed(br.read_codeword(cb)?);
        let diff = if prev_sign < 0 { -coded } else { coded };
        prev_dc = prev_dc.saturating_add(diff);
        block[0] = prev_dc;
        if diff != 0 {
            prev_sign = if diff < 0 { -1 } else { 0 };
        }
        prev_diff_abs = diff.unsigned_abs() as usize;
    }

    // 2. AC coefficients interleaved across blocks.
    let total_ac_slots = 63 * num_blocks;
    let mut slot = 0usize;
    let mut prev_run = 4usize;
    let mut prev_level = 2usize;
    while slot < total_ac_slots && br.bits_left() >= 2 {
        let Ok(run) = br.read_codeword(PRORES_RUN_CODEBOOK[prev_run.min(15)]) else {
            break;
        };
        let run = run as usize;
        if slot + run >= total_ac_slots {
            break;
        }
        slot += run;
        prev_run = run;
        let Ok(lvl_m1) = br.read_codeword(PRORES_LEVEL_CODEBOOK[prev_level.min(9)]) else {
            break;
        };
        let Ok(sign) = br.read_bit() else {
            break;
        };
        let abs_v = (lvl_m1 as usize) + 1;
        prev_level = abs_v;
        let signed = if sign != 0 {
            -(abs_v as i32)
        } else {
            abs_v as i32
        };
        let scan_idx = 1 + (slot / num_blocks);
        let blk_idx = slot % num_blocks;
        blocks[blk_idx][PRORES_PROGRESSIVE_SCAN[scan_idx]] = signed;
        slot += 1;
    }
    Ok(blocks)
}

/// SMPTE RDD 36 10-bit 4:2:2 ProRes 422 (`apcn`) / ProRes 422 HQ (`apch`)
/// encoder with real per-frame `qscale` rate control.
pub struct ProResEncoder {
    width: usize,
    height: usize,
    fps: (u32, u32),
    profile: ProResProfile,
    rate_control: ProResRateControl,
    luma_qmat: [u8; 64],
    chroma_qmat: [u8; 64],
    current_qidx: u8,
    planned_frame_bits: Option<u64>,
    vbv_bits_error: i64,
    total_bits: u64,
    frame_count: usize,
    window_bits: VecDeque<u64>,
    window_sum_bits: u64,
    peak_window_kbps: u32,
}

impl ProResEncoder {
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        profile: ProResProfile,
        rate_control: ProResRateControl,
    ) -> Self {
        let init_qidx = match rate_control {
            ProResRateControl::Cqp { qp } => ((u16::from(qp.clamp(0, 51)) * 223) / 51 + 1) as u8,
            ProResRateControl::Crf { crf, .. } => {
                ((u16::from(crf.clamp(0, 51)) * 223) / 51 + 1) as u8
            }
            _ => match profile {
                ProResProfile::Hq422 => 4,
                ProResProfile::Standard422 => 8,
            },
        };
        Self {
            width,
            height,
            fps,
            profile,
            rate_control,
            luma_qmat: profile.luma_qmat(),
            chroma_qmat: profile.chroma_qmat(),
            current_qidx: init_qidx.clamp(1, 224),
            planned_frame_bits: None,
            vbv_bits_error: 0,
            total_bits: 0,
            frame_count: 0,
            window_bits: VecDeque::new(),
            window_sum_bits: 0,
            peak_window_kbps: 0,
        }
    }

    pub fn fourcc(&self) -> [u8; 4] {
        self.profile.fourcc()
    }

    pub fn set_planned_frame_bits(&mut self, bits: Option<u64>) {
        self.planned_frame_bits = bits;
    }

    pub fn average_bitrate_kbps(&self) -> u32 {
        if self.frame_count == 0 {
            return 0;
        }
        ((self.total_bits as u128 * u128::from(self.fps.0.max(1)))
            / (self.frame_count as u128 * u128::from(self.fps.1.max(1)) * 1000)) as u32
    }

    pub fn peak_window_bitrate_kbps(&self) -> u32 {
        self.peak_window_kbps.max(self.average_bitrate_kbps())
    }

    fn record_frame_bits(&mut self, bits: u64) {
        self.total_bits = self.total_bits.saturating_add(bits);
        self.frame_count += 1;
        let win_len = ((u64::from(self.fps.0) + u64::from(self.fps.1) / 2)
            / u64::from(self.fps.1.max(1)))
        .clamp(1, 240) as usize;
        self.window_bits.push_back(bits);
        self.window_sum_bits = self.window_sum_bits.saturating_add(bits);
        while self.window_bits.len() > win_len {
            if let Some(old) = self.window_bits.pop_front() {
                self.window_sum_bits = self.window_sum_bits.saturating_sub(old);
            }
        }
        let n = self.window_bits.len() as u128;
        let win_kbps = ((self.window_sum_bits as u128 * u128::from(self.fps.0.max(1)))
            / (n * u128::from(self.fps.1.max(1)) * 1000)) as u32;
        self.peak_window_kbps = self.peak_window_kbps.max(win_kbps);
    }

    fn encode_frame_at_qidx(&self, frame: &Yuv422p10Frame, qidx: u8) -> Vec<u8> {
        let qidx = qidx.clamp(1, 224);
        let qscale = prores_qidx_to_qscale(qidx) as f64;
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);

        // Partition each macroblock row into SMPTE RDD 36 power-of-two slices (max 8 MBs).
        let mut row_slice_widths = Vec::new();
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
            row_slice_widths.push(sw);
            rem -= sw;
        }
        let num_slices = row_slice_widths.len() * mb_h;
        let mut slices: Vec<Vec<u8>> = Vec::with_capacity(num_slices);

        let sample_y = |py: usize, px: usize| -> f64 {
            f64::from(frame.y[py.min(h - 1) * w + px.min(w - 1)]) - 512.0
        };
        let sample_cb = |py: usize, px: usize| -> f64 {
            f64::from(frame.cb[py.min(h - 1) * cw + px.min(cw - 1)]) - 512.0
        };
        let sample_cr = |py: usize, px: usize| -> f64 {
            f64::from(frame.cr[py.min(h - 1) * cw + px.min(cw - 1)]) - 512.0
        };

        let quantize_block = |dct: &[f64; 64], qmat: &[u8; 64]| -> [i32; 64] {
            let mut out = [0i32; 64];
            for i in 0..64 {
                let step = f64::from(qmat[i]) * qscale;
                out[i] = (dct[i] / step).round().clamp(-16383.0, 16383.0) as i32;
            }
            out
        };

        for mby in 0..mb_h {
            let mut mbx = 0usize;
            for &sw in &row_slice_widths {
                let mut y_blocks = Vec::with_capacity(sw * 4);
                let mut cb_blocks = Vec::with_capacity(sw * 2);
                let mut cr_blocks = Vec::with_capacity(sw * 2);

                for sx in 0..sw {
                    let bx = (mbx + sx) * 16;
                    let by = mby * 16;
                    // Four 8x8 luma blocks per 16x16 MB: TL, TR, BL, BR.
                    for &(ox, oy) in &[(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                        let mut blk = [0.0f64; 64];
                        for r in 0..8 {
                            for c in 0..8 {
                                blk[r * 8 + c] = sample_y(by + oy + r, bx + ox + c);
                            }
                        }
                        let dct = prores_fdct_8x8(&blk);
                        y_blocks.push(quantize_block(&dct, &self.luma_qmat));
                    }
                    // Two 8x8 chroma blocks per 16x16 MB (4:2:2 -> 8x16 chroma): Top, Bottom.
                    let cbx = (mbx + sx) * 8;
                    for &oy in &[0usize, 8] {
                        let mut b_cb = [0.0f64; 64];
                        let mut b_cr = [0.0f64; 64];
                        for r in 0..8 {
                            for c in 0..8 {
                                b_cb[r * 8 + c] = sample_cb(by + oy + r, cbx + c);
                                b_cr[r * 8 + c] = sample_cr(by + oy + r, cbx + c);
                            }
                        }
                        cb_blocks.push(quantize_block(&prores_fdct_8x8(&b_cb), &self.chroma_qmat));
                        cr_blocks.push(quantize_block(&prores_fdct_8x8(&b_cr), &self.chroma_qmat));
                    }
                }

                let y_bytes = encode_prores_plane_blocks(&y_blocks);
                let cb_bytes = encode_prores_plane_blocks(&cb_blocks);
                let cr_bytes = encode_prores_plane_blocks(&cr_blocks);

                let mut slice = Vec::with_capacity(6 + y_bytes.len() + cb_bytes.len() + cr_bytes.len());
                slice.push(6 << 3); // slice_header_size = 6 bytes
                slice.push(qidx);
                slice.extend_from_slice(&(y_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&(cb_bytes.len() as u16).to_be_bytes());
                slice.extend_from_slice(&y_bytes);
                slice.extend_from_slice(&cb_bytes);
                slice.extend_from_slice(&cr_bytes);
                slices.push(slice);
                mbx += sw;
            }
        }

        // Frame header (148 bytes: 20 fixed bytes + 64 luma qmat + 64 chroma qmat).
        let color_code: u8 = if h >= 720 { 1 } else { 6 }; // BT.709 / BT.601
        let mut frame_hdr = Vec::with_capacity(148);
        frame_hdr.extend_from_slice(&148u16.to_be_bytes()); // header_size
        frame_hdr.extend_from_slice(&0u16.to_be_bytes()); // version = 0 (4:2:2)
        frame_hdr.extend_from_slice(b"dlpr"); // neutral creator identifier
        frame_hdr.extend_from_slice(&(w as u16).to_be_bytes());
        frame_hdr.extend_from_slice(&(h as u16).to_be_bytes());
        frame_hdr.push(0x80); // chroma_format = 2 (4:2:2), progressive = 0
        frame_hdr.push(0); // reserved
        frame_hdr.push(color_code); // color_primaries
        frame_hdr.push(color_code); // transfer_characteristic
        frame_hdr.push(color_code); // matrix_coefficients
        frame_hdr.push(0x40); // source_format = 4 (4:2:2), alpha = 0
        frame_hdr.push(0); // reserved
        frame_hdr.push(0x03); // load_luma_qmat | load_chroma_qmat
        frame_hdr.extend_from_slice(&self.luma_qmat);
        frame_hdr.extend_from_slice(&self.chroma_qmat);

        let slice_data_len: usize = slices.iter().map(Vec::len).sum();
        let pic_size = 8 + num_slices * 2 + slice_data_len;
        let total_size = 8 + frame_hdr.len() + pic_size;

        let mut out = Vec::with_capacity(total_size);
        out.extend_from_slice(&(total_size as u32).to_be_bytes());
        out.extend_from_slice(b"icpf");
        out.extend_from_slice(&frame_hdr);
        // Picture header (8 bytes)
        out.push(8 << 3); // picture_header_size = 8 bytes
        out.extend_from_slice(&(pic_size as u32).to_be_bytes());
        out.extend_from_slice(&(num_slices as u16).to_be_bytes());
        out.push(3 << 4); // log2_slice_mb_width = 3 (8 MBs), log2_slice_mb_height = 0
        // Slice size table
        for slice in &slices {
            out.extend_from_slice(&(slice.len() as u16).to_be_bytes());
        }
        // Slice payloads
        for slice in &slices {
            out.extend_from_slice(slice);
        }
        out
    }

    /// Encode one 10-bit 4:2:2 frame into a complete SMPTE RDD 36 ProRes frame
    /// honoring the active rate-control mode and target/max bitrate bounds.
    pub fn encode_frame(&mut self, frame: &Yuv422p10Frame) -> Vec<u8> {
        let fps_num = u64::from(self.fps.0.max(1));
        let fps_den = u64::from(self.fps.1.max(1));
        let frame_bits_for_kbps = |kbps: u32| -> u64 {
            ((u128::from(kbps.max(1)) * 1000 * u128::from(fps_den)) / u128::from(fps_num)).max(1024)
                as u64
        };

        let (mut qidx, target_bits, cap_bits) = match self.rate_control {
            ProResRateControl::Cqp { qp } => {
                let q = ((u16::from(qp.clamp(0, 51)) * 223) / 51 + 1).clamp(1, 224) as u8;
                (q, None, None)
            }
            ProResRateControl::Crf { crf, max_kbps } => {
                let base_q = ((u16::from(crf.clamp(0, 51)) * 223) / 51 + 1) as i32;
                let cap = max_kbps.map(frame_bits_for_kbps);
                (base_q.clamp(1, 224) as u8, None, cap)
            }
            ProResRateControl::Cbr { target_kbps } => {
                let target = frame_bits_for_kbps(target_kbps);
                (
                    self.current_qidx,
                    Some(target),
                    Some(target.saturating_mul(115) / 100),
                )
            }
            ProResRateControl::Vbr1Pass {
                target_kbps,
                max_kbps,
            } => {
                let target = frame_bits_for_kbps(target_kbps);
                (self.current_qidx, Some(target), max_kbps.map(frame_bits_for_kbps))
            }
            ProResRateControl::Vbr2Pass {
                target_kbps,
                max_kbps,
            } => {
                let target = self
                    .planned_frame_bits
                    .unwrap_or_else(|| frame_bits_for_kbps(target_kbps));
                (self.current_qidx, Some(target), max_kbps.map(frame_bits_for_kbps))
            }
        };

        let mut encoded = self.encode_frame_at_qidx(frame, qidx);
        let mut bits = (encoded.len() as u64) * 8;

        for _ in 0..5 {
            let over_cap = cap_bits.is_some_and(|cap| bits > cap);
            let next_q = if over_cap {
                let cap = cap_bits.unwrap().max(1);
                let ratio = bits as f64 / cap as f64;
                ((f64::from(qidx) * ratio.powf(0.85)).ceil() as i32)
                    .max(i32::from(qidx) + 2)
                    .clamp(1, 224) as u8
            } else if let Some(target) = target_bits {
                let hi = target.saturating_mul(120) / 100;
                let lo = target.saturating_mul(78) / 100;
                if bits > hi && qidx < 224 {
                    let ratio = bits as f64 / target.max(1) as f64;
                    ((f64::from(qidx) * ratio.powf(0.75)).ceil() as i32)
                        .max(i32::from(qidx) + 1)
                        .clamp(1, 224) as u8
                } else if bits < lo && qidx > 1 {
                    let ratio = bits as f64 / target.max(1) as f64;
                    ((f64::from(qidx) * ratio.powf(0.75)).floor() as i32)
                        .min(i32::from(qidx) - 1)
                        .clamp(1, 224) as u8
                } else {
                    qidx
                }
            } else {
                qidx
            };
            if next_q == qidx {
                break;
            }
            qidx = next_q;
            encoded = self.encode_frame_at_qidx(frame, qidx);
            bits = (encoded.len() as u64) * 8;
        }

        self.current_qidx = qidx;
        if let Some(target) = target_bits {
            self.vbv_bits_error = self
                .vbv_bits_error
                .saturating_add(bits as i64 - target as i64)
                .clamp(-(target as i64) * 4, (target as i64) * 4);
        }
        self.record_frame_bits(bits);
        encoded
    }
}

/// Decode one SMPTE RDD 36 ProRes 422 (`apcn`/`apch`) frame back into planar
/// 10-bit 4:2:2 YCbCr for round-trip verification and container ingest.
pub fn decode_prores_frame(data: &[u8]) -> R<Yuv422p10Frame> {
    if data.len() < 36 || &data[4..8] != b"icpf" {
        return Err("Not a valid ProRes icpf frame".into());
    }
    let frame_size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if frame_size > data.len() || frame_size < 36 {
        return Err("Truncated ProRes frame".into());
    }
    let hdr_size = u16::from_be_bytes([data[8], data[9]]) as usize;
    if hdr_size < 20 || 8 + hdr_size > frame_size {
        return Err("Invalid ProRes frame header size".into());
    }
    let width = u16::from_be_bytes([data[16], data[17]]) as usize;
    let height = u16::from_be_bytes([data[18], data[19]]) as usize;
    if width < 2 || height < 2 || width % 2 != 0 {
        return Err(format!("Invalid ProRes frame dimensions {width}x{height}"));
    }
    let chroma_format = (data[20] >> 6) & 3;
    if chroma_format != 2 {
        return Err(format!(
            "Unsupported ProRes chroma format {chroma_format} (expected 2 for 4:2:2)"
        ));
    }
    let qmat_flags = data[27];
    let mut luma_qmat = [4u8; 64];
    let mut chroma_qmat = [4u8; 64];
    let mut q_off = 28usize;
    if (qmat_flags & 0x02) != 0 {
        if q_off + 64 > 8 + hdr_size {
            return Err("Truncated ProRes luma quantization matrix".into());
        }
        luma_qmat.copy_from_slice(&data[q_off..q_off + 64]);
        q_off += 64;
    }
    if (qmat_flags & 0x01) != 0 {
        if q_off + 64 > 8 + hdr_size {
            return Err("Truncated ProRes chroma quantization matrix".into());
        }
        chroma_qmat.copy_from_slice(&data[q_off..q_off + 64]);
    } else {
        chroma_qmat = luma_qmat;
    }

    let pic_off = 8 + hdr_size;
    if pic_off + 8 > frame_size {
        return Err("Truncated ProRes picture header".into());
    }
    let pic_hdr_size = usize::from(data[pic_off] >> 3);
    if pic_hdr_size < 8 || pic_off + pic_hdr_size > frame_size {
        return Err("Invalid ProRes picture header size".into());
    }
    let num_slices = u16::from_be_bytes([data[pic_off + 5], data[pic_off + 6]]) as usize;
    let log2_slice_mb_w = usize::from((data[pic_off + 7] >> 4) & 0x0F).min(3);
    let max_slice_mb_w = 1usize << log2_slice_mb_w;

    let table_off = pic_off + pic_hdr_size;
    let slice_data_off = table_off + num_slices * 2;
    if slice_data_off > frame_size {
        return Err("Truncated ProRes slice size table".into());
    }
    let mut slice_sizes = Vec::with_capacity(num_slices);
    for i in 0..num_slices {
        let o = table_off + i * 2;
        slice_sizes.push(u16::from_be_bytes([data[o], data[o + 1]]) as usize);
    }

    let mb_w = width.div_ceil(16);
    let mb_h = height.div_ceil(16);
    let cw = width / 2;
    let mut y = vec![64u16; width * height];
    let mut cb = vec![512u16; cw * height];
    let mut cr = vec![512u16; cw * height];

    let mut row_widths = Vec::new();
    let mut rem = mb_w;
    while rem > 0 {
        let mut sw = max_slice_mb_w;
        while sw > rem && sw > 1 {
            sw >>= 1;
        }
        row_widths.push(sw);
        rem -= sw;
    }
    if row_widths.len() * mb_h != num_slices {
        return Err(format!(
            "ProRes slice count mismatch: header {num_slices}, expected {}",
            row_widths.len() * mb_h
        ));
    }

    let mut cursor = slice_data_off;
    let mut slice_idx = 0usize;
    for mby in 0..mb_h {
        let mut mbx = 0usize;
        for &sw in &row_widths {
            let sz = slice_sizes[slice_idx];
            slice_idx += 1;
            if sz < 6 || cursor + sz > frame_size {
                return Err("Truncated ProRes slice payload".into());
            }
            let s = &data[cursor..cursor + sz];
            cursor += sz;
            let sh_size = usize::from(s[0] >> 3);
            if sh_size < 6 || sh_size > sz {
                return Err("Invalid ProRes slice header".into());
            }
            let qscale = prores_qidx_to_qscale(s[1]) as f64;
            let y_sz = u16::from_be_bytes([s[2], s[3]]) as usize;
            let cb_sz = u16::from_be_bytes([s[4], s[5]]) as usize;
            if sh_size + y_sz + cb_sz > sz {
                return Err("ProRes slice component sizes exceed slice".into());
            }
            let y_raw = &s[sh_size..sh_size + y_sz];
            let cb_raw = &s[sh_size + y_sz..sh_size + y_sz + cb_sz];
            let cr_raw = &s[sh_size + y_sz + cb_sz..sz];

            let y_blks = decode_prores_plane_blocks(y_raw, sw * 4)?;
            let cb_blks = decode_prores_plane_blocks(cb_raw, sw * 2)?;
            let cr_blks = decode_prores_plane_blocks(cr_raw, sw * 2)?;

            let recon = |lvl: &[i32; 64], qmat: &[u8; 64]| -> [u16; 64] {
                let mut dq = [0.0f64; 64];
                for i in 0..64 {
                    dq[i] = (lvl[i] as f64) * f64::from(qmat[i]) * qscale;
                }
                let sp = prores_idct_8x8(&dq);
                let mut px = [0u16; 64];
                for i in 0..64 {
                    px[i] = (sp[i] + 512.0).round().clamp(4.0, 1019.0) as u16;
                }
                px
            };

            for sx in 0..sw {
                let bx = (mbx + sx) * 16;
                let by = mby * 16;
                for (bi, &(ox, oy)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)].iter().enumerate() {
                    let px = recon(&y_blks[sx * 4 + bi], &luma_qmat);
                    for r in 0..8 {
                        let py = by + oy + r;
                        if py >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let x = bx + ox + c;
                            if x < width {
                                y[py * width + x] = px[r * 8 + c];
                            }
                        }
                    }
                }
                let cbx = (mbx + sx) * 8;
                for (bi, &oy) in [0usize, 8].iter().enumerate() {
                    let p_cb = recon(&cb_blks[sx * 2 + bi], &chroma_qmat);
                    let p_cr = recon(&cr_blks[sx * 2 + bi], &chroma_qmat);
                    for r in 0..8 {
                        let py = by + oy + r;
                        if py >= height {
                            continue;
                        }
                        for c in 0..8 {
                            let x = cbx + c;
                            if x < cw {
                                cb[py * cw + x] = p_cb[r * 8 + c];
                                cr[py * cw + x] = p_cr[r * 8 + c];
                            }
                        }
                    }
                }
            }
            mbx += sw;
        }
    }

    Ok(Yuv422p10Frame {
        width,
        height,
        y,
        cb,
        cr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_rgb24(w: usize, h: usize, phase: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let fx = x as f64 / w.max(1) as f64;
                let fy = y as f64 / h.max(1) as f64;
                let ph = phase as f64 * 0.4;
                rgb[i] = (128.0 + 96.0 * (fx * 3.0 + ph).sin()).round().clamp(16.0, 235.0) as u8;
                rgb[i + 1] = (128.0 + 96.0 * (fy * 3.0 + ph * 0.7).cos()).round().clamp(16.0, 235.0) as u8;
                rgb[i + 2] = (128.0 + 88.0 * ((fx + fy) * 2.5 + ph).sin()).round().clamp(16.0, 235.0) as u8;
            }
        }
        rgb
    }

    fn psnr_u16_10bit(a: &[u16], b: &[u16]) -> f64 {
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (1023.0 * 1023.0 / mse).log10()
        }
    }

    fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn v210_10bit_422_round_trips_bit_exact_with_128_byte_stride() {
        let (w, h) = (70, 44); // non-multiple of 48 to verify 128-byte stride padding
        assert_eq!(v210_row_stride_bytes(w), 256);
        let rgb = synthetic_rgb24(w, h, 2);
        let yuv = rgb24_to_yuv422p10(&rgb, w, h).unwrap();
        let encoded = encode_v210_frame(&yuv).unwrap();
        assert_eq!(encoded.len(), 256 * h);
        let decoded = decode_v210_frame(&encoded, w, h).unwrap();
        assert_eq!(decoded, yuv, "v210 10-bit 4:2:2 packing must be bit-exact");
        let rgb_out = yuv422p10_to_rgb24(&decoded).unwrap();
        let psnr = psnr_u8(&rgb, &rgb_out);
        assert!(psnr > 42.0, "10-bit 4:2:2 RGB roundtrip PSNR too low: {psnr:.2} dB");
    }

    #[test]
    fn prores_422_and_hq_10bit_422_round_trip_and_honor_rate_control() {
        let (w, h) = (80, 48);
        let rgb = synthetic_rgb24(w, h, 1);
        let yuv = rgb24_to_yuv422p10(&rgb, w, h).unwrap();

        let mut hq = ProResEncoder::new(
            w,
            h,
            (24, 1),
            ProResProfile::Hq422,
            ProResRateControl::Cqp { qp: 2 },
        );
        let hq_bytes = hq.encode_frame(&yuv);
        assert_eq!(&hq_bytes[4..8], b"icpf");
        let dec_hq = decode_prores_frame(&hq_bytes).expect("decode ProRes 422 HQ");
        let y_psnr_hq = psnr_u16_10bit(&yuv.y, &dec_hq.y);
        assert!(y_psnr_hq > 48.0, "ProRes 422 HQ 10-bit luma PSNR too low: {y_psnr_hq:.2} dB");
        let rgb_hq = yuv422p10_to_rgb24(&dec_hq).unwrap();
        let psnr_hq = psnr_u8(&rgb, &rgb_hq);
        assert!(psnr_hq > 44.0, "ProRes 422 HQ RGB PSNR too low: {psnr_hq:.2} dB");

        let mut std_lo = ProResEncoder::new(
            w,
            h,
            (24, 1),
            ProResProfile::Standard422,
            ProResRateControl::Cqp { qp: 30 },
        );
        let lo_bytes = std_lo.encode_frame(&yuv);
        let dec_lo = decode_prores_frame(&lo_bytes).expect("decode ProRes 422 QP 30");
        assert_eq!((dec_lo.width, dec_lo.height), (w, h));
        assert!(
            lo_bytes.len() < hq_bytes.len(),
            "higher QP ProRes must emit fewer bytes ({} vs {})",
            lo_bytes.len(),
            hq_bytes.len()
        );

        let mut vbr = ProResEncoder::new(
            w,
            h,
            (24, 1),
            ProResProfile::Standard422,
            ProResRateControl::Vbr2Pass {
                target_kbps: 2000,
                max_kbps: Some(3000),
            },
        );
        vbr.set_planned_frame_bits(Some(80_000));
        let vbr_bytes = vbr.encode_frame(&yuv);
        let dec_vbr = decode_prores_frame(&vbr_bytes).expect("decode ProRes VBR2");
        assert_eq!((dec_vbr.width, dec_vbr.height), (w, h));
        assert!(vbr.average_bitrate_kbps() > 0);
    }
}
