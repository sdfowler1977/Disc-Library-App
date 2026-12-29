// Comparison reads only the video track. Decoder references stay in memory,
// while decoded pictures go directly to the seekable comparison input.
use crate::legacy_footage::hevc::HevcPictures;
use crate::media_pipeline::h264::BaselineH264Decoder as AvcPictures;
use std::fs::File as VideoFile;

include!("movie.rs");
include!("legacy.rs");

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VideoColorSpec {
    primaries: Option<u8>,
    transfer: Option<u8>,
    matrix: Option<u8>,
    full_range: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedVideoColor {
    primaries: Option<u8>,
    transfer: Option<u8>,
    matrix: u8,
    full_range: bool,
}

impl ResolvedVideoColor {
    fn resolve(
        bitstream: VideoColorSpec,
        container: VideoColorSpec,
        width: usize,
        height: usize,
    ) -> Self {
        let pick = |a: Option<u8>, b: Option<u8>| -> Option<u8> {
            a.filter(|&v| v != 2).or_else(|| b.filter(|&v| v != 2))
        };
        let matrix = pick(bitstream.matrix, container.matrix).unwrap_or_else(|| {
            if width >= 1280 || height >= 720 {
                1
            } else {
                6
            }
        });
        let primaries = pick(bitstream.primaries, container.primaries);
        let transfer = pick(bitstream.transfer, container.transfer);
        let full_range = bitstream
            .full_range
            .or(container.full_range)
            .unwrap_or(matrix == 0);
        Self {
            primaries,
            transfer,
            matrix,
            full_range,
        }
    }

    fn matrix_name(self) -> &'static str {
        match self.matrix {
            0 => "identity_gbr",
            1 => "bt709",
            4 => "fcc",
            5 => "bt470bg",
            6 => "bt601",
            7 => "smpte240m",
            8 => "ycgco",
            9 => "bt2020_ncl",
            10 => "bt2020_cl",
            11 => "smpte2085",
            12 => "chromaticity_ncl",
            13 => "chromaticity_cl",
            14 => "ictcp",
            _ => "unsupported",
        }
    }
}

fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-15 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

/// ITU-T H.273 Table 2 primary CIE 1931 chromaticities `(xr, yr, xg, yg, xb, yb, xw, yw)`.
fn primaries_xy(code: u8) -> Option<(f64, f64, f64, f64, f64, f64, f64, f64)> {
    match code {
        1 => Some((0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)), // BT.709
        4 => Some((0.67, 0.33, 0.21, 0.71, 0.14, 0.08, 0.310, 0.316)),   // BT.470M
        5 => Some((0.64, 0.33, 0.29, 0.60, 0.15, 0.06, 0.3127, 0.3290)), // BT.470BG
        6 | 7 => Some((0.630, 0.340, 0.310, 0.595, 0.155, 0.070, 0.3127, 0.3290)), // SMPTE 170M/240M
        8 => Some((0.681, 0.319, 0.243, 0.692, 0.145, 0.049, 0.310, 0.316)), // Generic Film
        9 => Some((0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290)), // BT.2020
        10 => Some((1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0)), // SMPTE ST 428 XYZ
        11 => Some((0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.314, 0.351)), // DCI-P3
        12 => Some((0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290)), // Display P3
        22 => Some((0.630, 0.340, 0.295, 0.605, 0.155, 0.077, 0.3127, 0.3290)), // EBU Tech 3213
        _ => None,
    }
}

/// Derive `(Kr, Kb)` directly from ITU-T H.273 `colour_primaries` (matrices 12 and 13).
fn chromaticity_derived_kr_kb(primaries: Option<u8>) -> R<(f64, f64)> {
    let code = primaries.unwrap_or(1);
    if code == 10 {
        return Ok((0.0, 0.0));
    }
    let (xr, yr, xg, yg, xb, yb, xw, yw) = primaries_xy(code).ok_or_else(|| {
        format!("Unsupported colour_primaries {code} for chromaticity-derived matrix")
    })?;
    let m = [
        [xr / yr, xg / yg, xb / yb],
        [1.0, 1.0, 1.0],
        [(1.0 - xr - yr) / yr, (1.0 - xg - yg) / yg, (1.0 - xb - yb) / yb],
    ];
    let inv = invert_3x3(m).ok_or("Singular colour primaries matrix")?;
    let wx = xw / yw;
    let wy = 1.0;
    let wz = (1.0 - xw - yw) / yw;
    let kr = inv[0][0] * wx + inv[0][1] * wy + inv[0][2] * wz;
    let kb = inv[2][0] * wx + inv[2][1] * wy + inv[2][2] * wz;
    if !(kr > 0.0 && kb > 0.0 && kr + kb < 1.0) {
        return Err(format!(
            "Invalid chromaticity-derived luma weights (Kr={kr}, Kb={kb}) for primaries {code}"
        ));
    }
    Ok((kr, kb))
}

#[inline]
fn h273_transfer_decode(value: f64, transfer: u8) -> f64 {
    let x = value.clamp(0.0, 1.0);
    match transfer {
        // Linear
        8 => x,
        // SMPTE ST 2084 PQ (normalized to 10,000 cd/m^2)
        16 => {
            let p = x.powf(32.0 / 2523.0);
            let denom = (2413.0 / 128.0 - (2392.0 / 128.0) * p).max(1e-12);
            ((p - 3424.0 / 4096.0).max(0.0) / denom).powf(16384.0 / 2610.0)
        }
        // ARIB STD-B67 HLG inverse OETF (scene-linear)
        18 => {
            if x <= 0.5 {
                x * x / 3.0
            } else {
                (((x - 0.55991073) / 0.17883277).exp() + 0.28466892) / 12.0
            }
        }
        // BT.2020 12-bit precision OETF inverse
        15 => {
            const ALPHA: f64 = 1.09929682680944;
            const BETA: f64 = 0.018053968510807;
            if x < 4.5 * BETA {
                x / 4.5
            } else {
                ((x + (ALPHA - 1.0)) / ALPHA).powf(1.0 / 0.45)
            }
        }
        // BT.709 / BT.601 / BT.2020 10-bit OETF inverse
        _ => {
            if x < 0.081 {
                x / 4.5
            } else {
                ((x + 0.099) / 1.099).powf(1.0 / 0.45)
            }
        }
    }
}

#[inline]
fn h273_transfer_encode(value: f64, transfer: u8) -> f64 {
    let x = value.clamp(0.0, 1.0);
    match transfer {
        8 => x,
        16 => {
            let p = x.powf(2610.0 / 16384.0);
            ((3424.0 / 4096.0 + (2413.0 / 128.0) * p) / (1.0 + (2392.0 / 128.0) * p))
                .powf(2523.0 / 32.0)
        }
        18 => {
            if x <= 1.0 / 12.0 {
                (3.0 * x).sqrt()
            } else {
                0.17883277 * (12.0 * x - 0.28466892).ln() + 0.55991073
            }
        }
        15 => {
            const ALPHA: f64 = 1.09929682680944;
            const BETA: f64 = 0.018053968510807;
            if x < BETA {
                4.5 * x
            } else {
                ALPHA * x.powf(0.45) - (ALPHA - 1.0)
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
}

#[derive(Clone, Copy)]
enum ColorMatrixTransform {
    IdentityGbr {
        full_range: bool,
    },
    Ncl {
        full_range: bool,
        r_v: f64,
        g_u: f64,
        g_v: f64,
        b_u: f64,
    },
    YCgCo {
        full_range: bool,
    },
    ConstantLuminance {
        full_range: bool,
        kr: f64,
        kb: f64,
        kg: f64,
        cb_neg: f64,
        cb_pos: f64,
        cr_neg: f64,
        cr_pos: f64,
        transfer: u8,
    },
    Smpte2085 {
        full_range: bool,
    },
    ICtCp {
        full_range: bool,
        transfer: u8,
        inv_ictcp: [[f64; 3]; 3],
        inv_lms: [[f64; 3]; 3],
    },
}

impl ColorMatrixTransform {
    fn prepare(color: ResolvedVideoColor) -> R<Self> {
        let full_range = color.full_range;
        let make_ncl = |kr: f64, kb: f64| -> Self {
            let kg = 1.0 - kr - kb;
            Self::Ncl {
                full_range,
                r_v: 2.0 * (1.0 - kr),
                b_u: 2.0 * (1.0 - kb),
                g_u: -2.0 * kb * (1.0 - kb) / kg,
                g_v: -2.0 * kr * (1.0 - kr) / kg,
            }
        };
        match color.matrix {
            0 => Ok(Self::IdentityGbr { full_range }),
            1 => Ok(make_ncl(0.2126, 0.0722)),
            4 => Ok(make_ncl(0.30, 0.11)),
            5 | 6 => Ok(make_ncl(0.299, 0.114)),
            7 => Ok(make_ncl(0.212, 0.087)),
            8 => Ok(Self::YCgCo { full_range }),
            9 => Ok(make_ncl(0.2627, 0.0593)),
            10 => {
                let transfer = color.transfer.unwrap_or(14);
                if !matches!(transfer, 1 | 6 | 8 | 14 | 15 | 16 | 18) {
                    return Err(format!(
                        "Unsupported transfer_characteristics {transfer} for BT.2020 constant luminance"
                    ));
                }
                let kr = 0.2627;
                let kb = 0.0593;
                Ok(Self::ConstantLuminance {
                    full_range,
                    kr,
                    kb,
                    kg: 1.0 - kr - kb,
                    cb_neg: 1.9404,
                    cb_pos: 1.5816,
                    cr_neg: 1.7184,
                    cr_pos: 0.9936,
                    transfer,
                })
            }
            11 => Ok(Self::Smpte2085 { full_range }),
            12 => {
                let (kr, kb) = chromaticity_derived_kr_kb(color.primaries)?;
                Ok(make_ncl(kr, kb))
            }
            13 => {
                let transfer = color.transfer.unwrap_or(14);
                if !matches!(transfer, 1 | 6 | 8 | 14 | 15 | 16 | 18) {
                    return Err(format!(
                        "Unsupported transfer_characteristics {transfer} for chromaticity-derived constant luminance"
                    ));
                }
                let (kr, kb) = chromaticity_derived_kr_kb(color.primaries)?;
                // ITU-T H.273 Section 8.3 constant-luminance Pb/Nb/Pr/Nr bounds
                let nb = h273_transfer_encode(1.0 - kb, 14);
                let pb = 1.0 - h273_transfer_encode(kb, 14);
                let nr = h273_transfer_encode(1.0 - kr, 14);
                let pr = 1.0 - h273_transfer_encode(kr, 14);
                Ok(Self::ConstantLuminance {
                    full_range,
                    kr,
                    kb,
                    kg: 1.0 - kr - kb,
                    cb_neg: 2.0 * nb,
                    cb_pos: 2.0 * pb,
                    cr_neg: 2.0 * nr,
                    cr_pos: 2.0 * pr,
                    transfer,
                })
            }
            14 => {
                let transfer = color.transfer.unwrap_or(16);
                if !matches!(transfer, 16 | 18) {
                    return Err(format!(
                        "Unsupported transfer_characteristics {transfer} for ITU-R BT.2100 ICtCp (expected 16 PQ or 18 HLG)"
                    ));
                }
                let fwd_ictcp = if transfer == 18 {
                    [
                        [2048.0 / 4096.0, 2048.0 / 4096.0, 0.0],
                        [3625.0 / 4096.0, -7465.0 / 4096.0, 3840.0 / 4096.0],
                        [9500.0 / 4096.0, -9212.0 / 4096.0, -288.0 / 4096.0],
                    ]
                } else {
                    [
                        [2048.0 / 4096.0, 2048.0 / 4096.0, 0.0],
                        [6610.0 / 4096.0, -13613.0 / 4096.0, 7003.0 / 4096.0],
                        [17933.0 / 4096.0, -17390.0 / 4096.0, -543.0 / 4096.0],
                    ]
                };
                let fwd_lms = [
                    [1688.0 / 4096.0, 2146.0 / 4096.0, 262.0 / 4096.0],
                    [683.0 / 4096.0, 2951.0 / 4096.0, 462.0 / 4096.0],
                    [99.0 / 4096.0, 309.0 / 4096.0, 3688.0 / 4096.0],
                ];
                let inv_ictcp =
                    invert_3x3(fwd_ictcp).ok_or("Singular BT.2100 ICtCp matrix")?;
                let inv_lms = invert_3x3(fwd_lms).ok_or("Singular BT.2100 LMS matrix")?;
                Ok(Self::ICtCp {
                    full_range,
                    transfer,
                    inv_ictcp,
                    inv_lms,
                })
            }
            other => Err(format!(
                "Unsupported ITU-T H.273 matrix_coefficients {other}"
            )),
        }
    }

    #[inline]
    fn to_rgb_norm(
        self,
        yv: f64,
        uv: f64,
        vv: f64,
        max_val: f64,
        scale: f64,
        c_mid: f64,
    ) -> (f64, f64, f64) {
        let norm_y = |s: f64, full_range: bool| -> f64 {
            if full_range {
                s / max_val
            } else {
                (s - 16.0 * scale) / (219.0 * scale)
            }
        };
        let norm_c = |s: f64, full_range: bool| -> f64 {
            if full_range {
                (s - c_mid) / max_val
            } else {
                (s - c_mid) / (224.0 * scale)
            }
        };
        match self {
            Self::IdentityGbr { full_range } => (
                norm_y(vv, full_range),
                norm_y(yv, full_range),
                norm_y(uv, full_range),
            ),
            Self::Ncl {
                full_range,
                r_v,
                g_u,
                g_v,
                b_u,
            } => {
                let yn = norm_y(yv, full_range);
                let un = norm_c(uv, full_range);
                let vn = norm_c(vv, full_range);
                (yn + r_v * vn, yn + g_u * un + g_v * vn, yn + b_u * un)
            }
            Self::YCgCo { full_range } => {
                let yn = norm_y(yv, full_range);
                let cg = norm_c(uv, full_range);
                let co = norm_c(vv, full_range);
                let tmp = yn - cg;
                (tmp + co, yn + cg, tmp - co)
            }
            Self::ConstantLuminance {
                full_range,
                kr,
                kb,
                kg,
                cb_neg,
                cb_pos,
                cr_neg,
                cr_pos,
                transfer,
            } => {
                let yn = norm_y(yv, full_range);
                let cb = norm_c(uv, full_range);
                let cr = norm_c(vv, full_range);
                let r = yn + cr * if cr <= 0.0 { cr_neg } else { cr_pos };
                let b = yn + cb * if cb <= 0.0 { cb_neg } else { cb_pos };
                let g_lin = (h273_transfer_decode(yn, transfer)
                    - kr * h273_transfer_decode(r, transfer)
                    - kb * h273_transfer_decode(b, transfer))
                    / kg;
                let g = h273_transfer_encode(g_lin, transfer);
                (r, g, b)
            }
            Self::Smpte2085 { full_range } => {
                let yn = norm_y(yv, full_range);
                let dz = norm_c(uv, full_range);
                let dx = norm_c(vv, full_range);
                let r = 0.991902 * yn + 2.0 * dx;
                let g = yn;
                let b = (yn + 2.0 * dz) / 0.986566;
                (r, g, b)
            }
            Self::ICtCp {
                full_range,
                transfer,
                inv_ictcp,
                inv_lms,
            } => {
                let i = norm_y(yv, full_range);
                let ct = norm_c(uv, full_range);
                let cp = norm_c(vv, full_range);
                let lp = inv_ictcp[0][0] * i + inv_ictcp[0][1] * ct + inv_ictcp[0][2] * cp;
                let mp = inv_ictcp[1][0] * i + inv_ictcp[1][1] * ct + inv_ictcp[1][2] * cp;
                let sp = inv_ictcp[2][0] * i + inv_ictcp[2][1] * ct + inv_ictcp[2][2] * cp;
                let l = h273_transfer_decode(lp, transfer);
                let m = h273_transfer_decode(mp, transfer);
                let s = h273_transfer_decode(sp, transfer);
                let r_lin = inv_lms[0][0] * l + inv_lms[0][1] * m + inv_lms[0][2] * s;
                let g_lin = inv_lms[1][0] * l + inv_lms[1][1] * m + inv_lms[1][2] * s;
                let b_lin = inv_lms[2][0] * l + inv_lms[2][1] * m + inv_lms[2][2] * s;
                (
                    h273_transfer_encode(r_lin, transfer),
                    h273_transfer_encode(g_lin, transfer),
                    h273_transfer_encode(b_lin, transfer),
                )
            }
        }
    }
}

struct DecodedPicture {
    width: usize,
    height: usize,
    bit_depth: u8,
    color: ResolvedVideoColor,
    rgb24: Vec<u8>,
    rgba16: Option<Vec<[u16; 4]>>,
}

fn video_rgb(
    w: usize,
    h: usize,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    color: ResolvedVideoColor,
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let pixels = w
        .checked_mul(h)
        .ok_or("Video picture dimensions overflow")?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let chroma_len = cw.checked_mul(ch).ok_or("Video chroma dimensions overflow")?;
    if w == 0 || h == 0 || y.len() < pixels || u.len() < chroma_len || v.len() < chroma_len {
        return Err("Invalid planar video picture".into());
    }
    let transform = ColorMatrixTransform::prepare(color)?;
    let mut rgb = budget.alloc_zeroed(
        pixels.checked_mul(3).ok_or("Video RGB size overflow")?,
        "video RGB picture",
    )?;
    rows_mut(
        &mut rgb,
        w * 3,
        pixels >= PARALLEL_ROW_PIXEL_THRESHOLD,
        |row, line| {
            let cy = (row / 2) * cw;
            for (x, dst) in line.chunks_exact_mut(3).enumerate() {
                let chroma = cy + x / 2;
                let (rn, gn, bn) = transform.to_rgb_norm(
                    f64::from(y[row * w + x]),
                    f64::from(u[chroma]),
                    f64::from(v[chroma]),
                    255.0,
                    1.0,
                    128.0,
                );
                dst[0] = (rn.clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[1] = (gn.clamp(0.0, 1.0) * 255.0).round() as u8;
                dst[2] = (bn.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        },
    )?;
    Ok(rgb)
}

#[allow(clippy::too_many_arguments)]
fn yuv_u16_to_decoded_picture(
    w: usize,
    h: usize,
    y: &[u16],
    u: &[u16],
    v: &[u16],
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    monochrome: bool,
    color: ResolvedVideoColor,
    budget: &BudgetGuard,
) -> R<DecodedPicture> {
    let pixels = w
        .checked_mul(h)
        .ok_or("Video picture dimensions overflow")?;
    let sx = usize::from(subsampling_x);
    let sy = usize::from(subsampling_y);
    let cw = w.div_ceil(1 << sx);
    let ch = h.div_ceil(1 << sy);
    let chroma_len = cw.checked_mul(ch).ok_or("Video chroma dimensions overflow")?;
    if w == 0
        || h == 0
        || y.len() < pixels
        || (!monochrome && (u.len() < chroma_len || v.len() < chroma_len))
    {
        return Err("Invalid high-depth planar video picture".into());
    }
    let transform = ColorMatrixTransform::prepare(color)?;
    let bd = bit_depth.clamp(8, 16);
    let high_depth = bd > 8;
    let rgb_len = pixels.checked_mul(3).ok_or("Video RGB size overflow")?;
    let mut rgb24 = budget.alloc_zeroed(rgb_len, "video RGB picture")?;
    let mut rgba16 = if high_depth {
        let pbudget = budget.with_reserved(rgb24.capacity() as u64, "video RGB picture")?;
        Some(alloc_precise_buffer(
            pixels,
            &pbudget,
            "high-depth video RGBA16 picture",
        )?)
    } else {
        None
    };

    let scale = f64::from(1u32 << (bd - 8));
    let max_val = f64::from((1u32 << bd) - 1);
    let mid_val = f64::from(1u32 << (bd - 1));

    if let Some(ref mut exact) = rgba16 {
        rows_mut(
            exact,
            w,
            pixels >= PARALLEL_ROW_PIXEL_THRESHOLD,
            |row, dst_row| {
                let cy = (row >> sy) * cw;
                for (x, dst) in dst_row.iter_mut().enumerate() {
                    let yv = f64::from(y[row * w + x]);
                    let (uv, vv) = if monochrome {
                        (mid_val, mid_val)
                    } else {
                        let c = cy + (x >> sx);
                        (f64::from(u[c]), f64::from(v[c]))
                    };
                    let (rn, gn, bn) =
                        transform.to_rgb_norm(yv, uv, vv, max_val, scale, mid_val);
                    *dst = [
                        (rn.clamp(0.0, 1.0) * 65535.0).round() as u16,
                        (gn.clamp(0.0, 1.0) * 65535.0).round() as u16,
                        (bn.clamp(0.0, 1.0) * 65535.0).round() as u16,
                        u16::MAX,
                    ];
                }
            },
        )?;
        rows_mut(
            &mut rgb24,
            w * 3,
            pixels >= PARALLEL_ROW_PIXEL_THRESHOLD,
            |row, line| {
                let base = row * w;
                for (x, dst) in line.chunks_exact_mut(3).enumerate() {
                    let px = exact[base + x];
                    dst[0] = scale_u16_to_u8(px[0]);
                    dst[1] = scale_u16_to_u8(px[1]);
                    dst[2] = scale_u16_to_u8(px[2]);
                }
            },
        )?;
    } else {
        rows_mut(
            &mut rgb24,
            w * 3,
            pixels >= PARALLEL_ROW_PIXEL_THRESHOLD,
            |row, line| {
                let cy = (row >> sy) * cw;
                for (x, dst) in line.chunks_exact_mut(3).enumerate() {
                    let yv = f64::from(y[row * w + x]);
                    let (uv, vv) = if monochrome {
                        (mid_val, mid_val)
                    } else {
                        let c = cy + (x >> sx);
                        (f64::from(u[c]), f64::from(v[c]))
                    };
                    let (rn, gn, bn) =
                        transform.to_rgb_norm(yv, uv, vv, max_val, scale, mid_val);
                    dst[0] = (rn.clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[1] = (gn.clamp(0.0, 1.0) * 255.0).round() as u8;
                    dst[2] = (bn.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            },
        )?;
    }

    Ok(DecodedPicture {
        width: w,
        height: h,
        bit_depth: bd,
        color,
        rgb24,
        rgba16,
    })
}

fn video_output_picture(
    output: &mut Option<LoadedInput>,
    path: &Path,
    pic: &DecodedPicture,
    fps: (u32, u32),
    time_ns: Option<u64>,
    budget: &BudgetGuard,
) -> R<()> {
    if output.is_none() {
        let mut created =
            LoadedInput::video_with_precision(path, pic.width, pic.height, fps, pic.rgba16.is_some())?;
        created.set_color_info(
            pic.bit_depth,
            pic.color.primaries,
            pic.color.transfer,
            Some(pic.color.matrix),
            Some(pic.color.matrix_name().to_owned()),
            Some(pic.color.full_range),
        );
        *output = Some(created);
    }
    let out = output.as_mut().ok_or("Missing video picture spool")?;
    if (out.meta.width, out.meta.height) != (pic.width, pic.height) {
        return Err("Picture dimensions change within the source".into());
    }
    match (&pic.rgba16, time_ns) {
        (Some(exact), Some(ts)) => out.push_timed_picture_precise(&pic.rgb24, exact, ts, budget),
        (Some(exact), None) => out.push_picture_precise(&pic.rgb24, exact, budget),
        (None, Some(ts)) => out.push_timed_picture(&pic.rgb24, ts, budget),
        (None, None) => out.push_picture(&pic.rgb24, budget),
    }
}

struct MpegVideo {
    reader: crate::media_pipeline::mpeg2::Mpeg2Reader,
    geometry: Option<crate::media_pipeline::mpeg2::SequenceInfo>,
    retained: u64,
}

impl MpegVideo {
    fn new() -> Self {
        Self {
            reader: crate::media_pipeline::mpeg2::Mpeg2Reader::new(),
            geometry: None,
            retained: 0,
        }
    }

    fn resident_bytes(&self) -> u64 {
        self.retained + self.reader.input_bytes() as u64
    }

    fn resolved_color(&self) -> Option<ResolvedVideoColor> {
        self.geometry.map(|info| {
            ResolvedVideoColor::resolve(
                VideoColorSpec {
                    primaries: info.color_primaries,
                    transfer: info.transfer_characteristics,
                    matrix: info.matrix_coefficients,
                    full_range: Some(false),
                },
                VideoColorSpec::default(),
                info.width,
                info.height,
            )
        })
    }

    fn feed(
        &mut self,
        chunk: &[u8],
        eof: bool,
        budget: &BudgetGuard,
        mut emit: impl FnMut(usize, usize, (u32, u32), &[u8], &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        // Include both 13-bit lookup tables and the packet/result headers.
        let base = budget.with_reserved(2 * 8192 * 3 + 4096, "MPEG coefficient tables")?;
        self.reader.try_push(chunk, |n| {
            base.check(self.retained.saturating_add(n as u64), "MPEG input packet")
        })?;
        if eof {
            self.reader.finish();
        }
        loop {
            check_cancelled()?;
            let pictures = self.reader.next_pictures_admitted(|bytes, info| {
                check_cancelled()?;
                base.check(
                    self.retained.saturating_add(bytes as u64),
                    "MPEG coded picture",
                )?;
                if let Some(info) = info {
                    if self
                        .geometry
                        .is_some_and(|old| (old.width, old.height) != (info.width, info.height))
                    {
                        return Err("MPEG picture dimensions change within the source".into());
                    }
                    self.geometry = Some(info);
                    self.retained = (info.width.next_multiple_of(16) as u64)
                        .saturating_mul(info.height.next_multiple_of(32) as u64)
                        .saturating_mul(6);
                }
                Ok(())
            })?;
            if pictures.is_empty() {
                break;
            }
            let info = self.geometry.ok_or("MPEG picture has no sequence clock")?;
            let color = ResolvedVideoColor::resolve(
                VideoColorSpec {
                    primaries: info.color_primaries,
                    transfer: info.transfer_characteristics,
                    matrix: info.matrix_coefficients,
                    full_range: Some(false),
                },
                VideoColorSpec::default(),
                info.width,
                info.height,
            );
            let output_bytes = pictures
                .iter()
                .map(|p| (p.y.capacity() + p.cb.capacity() + p.cr.capacity()) as u64)
                .sum::<u64>();
            let live = base.with_reserved(
                self.resident_bytes().saturating_add(output_bytes),
                "MPEG references and display pictures",
            )?;
            for p in pictures {
                let rgb = video_rgb(p.width, p.height, &p.y, &p.cb, &p.cr, color, &live)?;
                emit(
                    p.width,
                    p.height,
                    (info.frame_rate_num, info.frame_rate_den),
                    &rgb,
                    &live.with_reserved(rgb.capacity() as u64, "MPEG RGB picture")?,
                )?;
            }
        }
        Ok(())
    }
}

// HEVC parameter arrays include scaling lists, 16 SPS and 64 PPS slots,
// short-term reference sets and tile boundaries. Payload copies are additional.
const HEVC_PARAMETERS: u64 = 1024 * 1024;

enum VideoDecoder {
    Avc {
        dec: Box<AvcPictures>,
        container_color: VideoColorSpec,
    },
    Hevc {
        dec: Box<HevcPictures>,
        container_color: VideoColorSpec,
    },
    ProRes {
        container_color: VideoColorSpec,
    },
    Av1 {
        dec: Box<crate::media_pipeline::av1_comparison_codec::Av1Decoder>,
        container_color: VideoColorSpec,
    },
    Vp9 {
        dec: Box<crate::media_pipeline::vp9::Vp9Decoder>,
        container_color: VideoColorSpec,
    },
}
impl VideoDecoder {
    fn new(
        hevc: bool,
        config: &[u8],
        container_color: VideoColorSpec,
        budget: &BudgetGuard,
    ) -> R<Self> {
        check_cancelled()?;
        let config_bytes = (config.len() as u64).saturating_mul(16);
        if hevc {
            budget.check(
                HEVC_PARAMETERS.saturating_add(config_bytes),
                "HEVC configuration",
            )?;
            let mut reader = Box::new(HevcPictures::new());
            reader.configuration(config)?;
            Ok(Self::Hevc {
                dec: reader,
                container_color,
            })
        } else {
            budget.check(
                AvcPictures::parameter_bytes().saturating_add(config_bytes),
                "AVC configuration",
            )?;
            Ok(Self::Avc {
                dec: Box::new(AvcPictures::from_avcc(config)?),
                container_color,
            })
        }
    }

    fn prores(container_color: VideoColorSpec) -> Self {
        Self::ProRes { container_color }
    }

    fn av1(config: &[u8], container_color: VideoColorSpec, budget: &BudgetGuard) -> R<Self> {
        check_cancelled()?;
        budget.check(
            64 * 1024 + (config.len() as u64).saturating_mul(8),
            "AV1 configuration",
        )?;
        let mut dec = Box::new(crate::media_pipeline::av1_comparison_codec::Av1Decoder::new());
        if !config.is_empty() {
            dec.load_av1c(config)?;
        }
        Ok(Self::Av1 {
            dec,
            container_color,
        })
    }

    fn vp9(container_color: VideoColorSpec, budget: &BudgetGuard) -> R<Self> {
        check_cancelled()?;
        budget.check(64 * 1024, "VP9 decoder state")?;
        Ok(Self::Vp9 {
            dec: Box::new(crate::media_pipeline::vp9::Vp9Decoder::new()),
            container_color,
        })
    }

    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Avc { dec, .. } => dec.resident_bytes(),
            Self::Hevc { dec, .. } => HEVC_PARAMETERS.saturating_add(dec.picture_bytes()),
            Self::ProRes { .. } => 0,
            Self::Av1 { dec, .. } => dec.resident_bytes(),
            Self::Vp9 { dec, .. } => dec.resident_bytes(),
        }
    }

    fn push(
        &mut self,
        sample: &[u8],
        budget: &BudgetGuard,
        mut emit: impl FnMut(&DecodedPicture, &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        match self {
            Self::Avc {
                dec,
                container_color,
            } => {
                let (frame, _, _, _) =
                    dec.decode_admitted(sample, false, |n| budget.check(n, "AVC coded picture"))?;
                avc_display(dec, &frame, *container_color, budget, emit)
            }
            Self::Hevc {
                dec,
                container_color,
            } => {
                let mut rest = sample;
                let field = dec.length_size();
                if !(1..=4).contains(&field) {
                    return Err("Invalid HEVC sample framing".into());
                }
                while !rest.is_empty() {
                    let size = rest
                        .get(..field)
                        .ok_or("Truncated HEVC NAL size")?
                        .iter()
                        .fold(0usize, |n, b| (n << 8) | usize::from(*b));
                    let nal = rest.get(field..field + size).ok_or("Truncated HEVC NAL")?;
                    hevc_nal(dec, nal, *container_color, budget, &mut emit)?;
                    rest = &rest[field + size..];
                }
                Ok(())
            }
            Self::ProRes { container_color } => {
                let hdr = crate::media_pipeline::prores::inspect_prores_header(sample)?;
                let work_bytes = crate::media_pipeline::prores::prores_decode_working_bytes(&hdr)?;
                budget.check(work_bytes, "ProRes frame decode")?;
                let decoded = crate::media_pipeline::prores::decode_frame_rgba16_with_color(
                    sample,
                    container_color.matrix,
                )?;
                let color = ResolvedVideoColor {
                    primaries: container_color.primaries.or_else(|| {
                        (hdr.color.primaries != 0 && hdr.color.primaries != 2)
                            .then_some(hdr.color.primaries)
                    }),
                    transfer: container_color.transfer.or_else(|| {
                        (hdr.color.transfer != 0 && hdr.color.transfer != 2)
                            .then_some(hdr.color.transfer)
                    }),
                    matrix: decoded.resolved_matrix,
                    full_range: false,
                };
                let pic = DecodedPicture {
                    width: decoded.width,
                    height: decoded.height,
                    bit_depth: decoded.bit_depth,
                    color,
                    rgb24: decoded.rgb24,
                    rgba16: Some(decoded.rgba16),
                };
                let live_bytes = pic.rgb24.capacity()
                    + pic.rgba16.as_ref().map_or(0, |v| v.capacity() * 8);
                let live = budget.with_reserved(
                    live_bytes as u64,
                    "ProRes decoded high-depth picture",
                )?;
                emit(&pic, &live)
            }
            Self::Av1 {
                dec,
                container_color,
            } => {
                let container = *container_color;
                dec.decode_temporal_unit(
                    sample,
                    |bytes| budget.check(bytes, "AV1 frame decode"),
                    |frame| {
                        let color = ResolvedVideoColor::resolve(
                            VideoColorSpec {
                                primaries: frame.color_primaries,
                                transfer: frame.transfer_characteristics,
                                matrix: frame.matrix_coefficients,
                                full_range: Some(frame.full_range),
                            },
                            container,
                            frame.width,
                            frame.height,
                        );
                        let frame_bytes =
                            ((frame.y.capacity() + frame.u.capacity() + frame.v.capacity()) * 2)
                                as u64;
                        let conv_budget =
                            budget.with_reserved(frame_bytes, "AV1 decoded YUV planes")?;
                        let pic = yuv_u16_to_decoded_picture(
                            frame.width,
                            frame.height,
                            &frame.y,
                            &frame.u,
                            &frame.v,
                            frame.bit_depth,
                            frame.subsampling_x,
                            frame.subsampling_y,
                            frame.monochrome,
                            color,
                            &conv_budget,
                        )?;
                        let pic_bytes = pic.rgb24.capacity()
                            + pic.rgba16.as_ref().map_or(0, |v| v.capacity() * 8);
                        let live = conv_budget
                            .with_reserved(pic_bytes as u64, "AV1 decoded RGB picture")?;
                        emit(&pic, &live)
                    },
                )
            }
            Self::Vp9 {
                dec,
                container_color,
            } => {
                let frame = dec.decode_packet(sample)?;
                if !frame.show_frame {
                    return Ok(());
                }
                let vp9_matrix = match frame.color_space {
                    1 | 3 => Some(6u8),
                    2 => Some(1u8),
                    4 => Some(7u8),
                    5 => Some(9u8),
                    7 => Some(0u8),
                    _ => None,
                };
                let color = ResolvedVideoColor::resolve(
                    VideoColorSpec {
                        primaries: None,
                        transfer: None,
                        matrix: vp9_matrix,
                        full_range: Some(frame.full_range),
                    },
                    *container_color,
                    frame.width,
                    frame.height,
                );
                let frame_bytes =
                    ((frame.y.capacity() + frame.u.capacity() + frame.v.capacity()) * 2) as u64;
                let conv_budget = budget.with_reserved(frame_bytes, "VP9 decoded YUV planes")?;
                let pic = yuv_u16_to_decoded_picture(
                    frame.width,
                    frame.height,
                    &frame.y,
                    &frame.u,
                    &frame.v,
                    frame.bit_depth,
                    frame.subsampling_x != 0,
                    frame.subsampling_y != 0,
                    false,
                    color,
                    &conv_budget,
                )?;
                let pic_bytes = pic.rgb24.capacity()
                    + pic.rgba16.as_ref().map_or(0, |v| v.capacity() * 8);
                let live =
                    conv_budget.with_reserved(pic_bytes as u64, "VP9 decoded RGB picture")?;
                emit(&pic, &live)
            }
        }
    }

    fn flush(
        &mut self,
        budget: &BudgetGuard,
        mut emit: impl FnMut(&DecodedPicture, &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        if let Self::Hevc {
            dec: reader,
            container_color,
        } = self
        {
            let container = *container_color;
            let live = budget.with_reserved(
                HEVC_PARAMETERS.saturating_add(reader.picture_bytes()),
                "HEVC display queue",
            )?;
            reader.finish_decoded(|frame| hevc_frame_emit(frame, container, &live, &mut emit))?;
        }
        Ok(())
    }
}

fn hevc_frame_emit(
    frame: crate::legacy_footage::hevc::dec::DecodedHevcFrame,
    container_color: VideoColorSpec,
    budget: &BudgetGuard,
    emit: &mut impl FnMut(&DecodedPicture, &BudgetGuard) -> R<()>,
) -> R<()> {
    let color = ResolvedVideoColor::resolve(
        VideoColorSpec {
            primaries: frame.color_primaries,
            transfer: frame.transfer_characteristics,
            matrix: frame.matrix_coefficients,
            full_range: Some(frame.full_range),
        },
        container_color,
        frame.width,
        frame.height,
    );
    let pic = if let (Some(y16), Some(u16p), Some(v16p)) =
        (frame.y16.as_deref(), frame.u16.as_deref(), frame.v16.as_deref())
    {
        yuv_u16_to_decoded_picture(
            frame.width,
            frame.height,
            y16,
            u16p,
            v16p,
            frame.bit_depth_luma,
            true,
            true,
            false,
            color,
            budget,
        )?
    } else {
        let rgb24 = video_rgb(
            frame.width,
            frame.height,
            &frame.y,
            &frame.u,
            &frame.v,
            color,
            budget,
        )?;
        DecodedPicture {
            width: frame.width,
            height: frame.height,
            bit_depth: 8,
            color,
            rgb24,
            rgba16: None,
        }
    };
    let pic_bytes = pic.rgb24.capacity() + pic.rgba16.as_ref().map_or(0, |v| v.capacity() * 8);
    let live = budget.with_reserved(pic_bytes as u64, "HEVC RGB picture")?;
    emit(&pic, &live)
}

fn hevc_nal(
    dec: &mut HevcPictures,
    nal: &[u8],
    container_color: VideoColorSpec,
    budget: &BudgetGuard,
    emit: &mut impl FnMut(&DecodedPicture, &BudgetGuard) -> R<()>,
) -> R<()> {
    check_cancelled()?;
    // The unescaped slice and its byte-position map coexist with the NAL.
    let bytes = (nal.len() as u64).saturating_mul((2 + 2 * std::mem::size_of::<usize>()) as u64);
    let live = budget.with_reserved(
        HEVC_PARAMETERS
            .saturating_add(dec.picture_bytes())
            .saturating_add(bytes),
        "HEVC coded picture",
    )?;
    dec.nal_decoded(nal, |frame| hevc_frame_emit(frame, container_color, &live, emit))
}

fn avc_display(
    dec: &AvcPictures,
    frame: &crate::media_pipeline::h264::DecodedYuvFrame,
    container_color: VideoColorSpec,
    budget: &BudgetGuard,
    mut emit: impl FnMut(&DecodedPicture, &BudgetGuard) -> R<()>,
) -> R<()> {
    let planes = frame.y.capacity() + frame.u.capacity() + frame.v.capacity();
    let live = budget.with_reserved(
        dec.resident_bytes().saturating_add(planes as u64),
        "AVC reference pictures",
    )?;
    let (p, t, m, fr) = dec.active_color();
    let color = ResolvedVideoColor::resolve(
        VideoColorSpec {
            primaries: p,
            transfer: t,
            matrix: m,
            full_range: Some(fr),
        },
        container_color,
        frame.width,
        frame.height,
    );
    let rgb24 = video_rgb(
        frame.width,
        frame.height,
        &frame.y,
        &frame.u,
        &frame.v,
        color,
        &live,
    )?;
    let rgb_cap = rgb24.capacity() as u64;
    let pic = DecodedPicture {
        width: frame.width,
        height: frame.height,
        bit_depth: 8,
        color,
        rgb24,
        rgba16: None,
    };
    emit(&pic, &live.with_reserved(rgb_cap, "AVC RGB picture")?)
}

fn video_output<'a>(
    output: &'a mut Option<LoadedInput>,
    path: &Path,
    w: usize,
    h: usize,
    fps: (u32, u32),
) -> R<&'a mut LoadedInput> {
    if output.is_none() {
        *output = Some(LoadedInput::video(path, w, h, fps)?);
    }
    let out = output.as_mut().ok_or("Missing video picture spool")?;
    if (out.meta.width, out.meta.height) != (w, h) {
        return Err("Picture dimensions change within the source".into());
    }
    Ok(out)
}

fn video_rate(count: usize, span_ns: u64) -> R<(u32, u32)> {
    if count <= 1 {
        return Ok(STILL_VIDEO_FPS);
    }
    if span_ns == 0 {
        return Err("Video timestamps do not advance".into());
    }
    let n = ((count - 1) as u128) * 1_000_000_000;
    let d = u128::from(span_ns);
    let (mut a, mut b) = (n, d);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    if let (Ok(n), Ok(d)) = (u32::try_from(n / a), u32::try_from(d / a)) {
        return Ok((n, d));
    }
    // Represent a long, non-integral clock at the finest common scale
    // supported by the container rate interface. Per-picture times stay exact.
    let divisor = n.max(d).div_ceil(u128::from(u32::MAX));
    Ok((
        ((n + divisor / 2) / divisor).max(1) as u32,
        ((d + divisor / 2) / divisor).max(1) as u32,
    ))
}

fn video_bytes(file: &mut VideoFile, at: u64, n: u64, budget: &BudgetGuard) -> R<Vec<u8>> {
    check_cancelled()?;
    let n = usize::try_from(n).map_err(|_| "Video packet exceeds the address space")?;
    let mut bytes = budget.alloc_zeroed(n, "video packet")?;
    video_read_at(file, at, &mut bytes)?;
    Ok(bytes)
}

fn video_read_at(file: &mut VideoFile, at: u64, bytes: &mut [u8]) -> R<()> {
    file.seek(SeekFrom::Start(at)).map_err(|e| e.to_string())?;
    for chunk in bytes.chunks_mut(64 * 1024) {
        check_cancelled()?;
        file.read_exact(chunk).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn load_video(path: &Path, budget: &BudgetGuard) -> R<LoadedInput> {
    use crate::media_pipeline::{legacy::Legacy, source::SourceKind};
    check_cancelled()?;
    // Source detection reads 576 bytes, plus 64 KiB for elementary sources.
    budget.check(576, "video format detection")?;
    let mut file = VideoFile::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut head = [0u8; 576];
    let n = len.min(head.len() as u64) as usize;
    video_read_at(&mut file, 0, &mut head[..n])?;
    if let Some((packet, prefix)) = crate::media_pipeline::transport::packet_layout(&head[..n]) {
        return load_transport_video(path, &mut file, len, packet, prefix, budget);
    }
    if n >= 8
        && matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot"
        )
    {
        return load_movie(path, budget);
    }
    if head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return load_matroska_video(path, &mut file, len, budget);
    }
    if head.starts_with(b"RIFF") && &head[8..12] == b"AVI " {
        return load_avi_video(path, &mut file, len, budget);
    }
    if n >= 12 && &head[..4] == b"DKIF" && &head[8..12] == b"AV01" {
        return load_ivf_video(path, &mut file, len, budget);
    }
    if let Some(kind) = crate::media_pipeline::legacy::detect(&head[..n]) {
        if kind == Legacy::Flv {
            return load_flash_video(path, &mut file, len, budget);
        }
        return load_legacy_video(path, SourceKind::Legacy(kind), budget);
    }
    if head.starts_with(&[
        0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0, 0xaa, 0, 0x62, 0xce, 0x6c,
    ]) {
        return load_legacy_video(path, SourceKind::Asf, budget);
    }
    if head[..n]
        .windows(5)
        .take(5)
        .any(|w| w[..3] == [0, 0, 1] && w[3] == 64 && w[4] & 7 != 0)
    {
        return load_elementary_hevc(path, &mut file, budget);
    }
    if head.starts_with(&[0, 0, 1, 0xba]) {
        return load_program_video(path, budget);
    }
    if !head[..n].windows(4).any(|w| w == [0, 0, 1, 0xb3]) {
        if path.extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("av1") || ext.eq_ignore_ascii_case("obu")
        }) || looks_like_av1_obu(&head[..n])
        {
            return load_elementary_av1(path, &mut file, len, budget);
        }
        // Some movie writers put a private or padding box before ftyp.
        // Keep the same extension-assisted lookup as the footage reader,
        // using the budgeted box reader to validate the file.
        if n >= 8
            && path.extension().is_some_and(|ext| {
                ["mov", "m4v", "m4a", "m4b", "alac", "3gp", "3g2"]
                    .iter()
                    .any(|alias| ext.eq_ignore_ascii_case(alias))
            })
        {
            return load_movie(path, budget);
        }
        budget.check(65_536 + 576, "video sequence search")?;
        if crate::media_pipeline::source::detect(path)? != SourceKind::Mpeg2Elementary {
            return Err("No decodable pictures in the input".into());
        }
    }
    let mut decoder = MpegVideo::new();
    let mut output = None;
    let mut pos = 0;
    let mut chunk = [0; 16 * 1024];
    while pos < len {
        let take = (len - pos).min(chunk.len() as u64) as usize;
        video_read_at(&mut file, pos, &mut chunk[..take])?;
        pos += take as u64;
        decoder.feed(
            &chunk[..take],
            pos == len,
            budget,
            |w, h, fps, rgb, live| {
                video_output(&mut output, path, w, h, fps)?.push_picture(rgb, live)
            },
        )?;
    }
    if let (Some(ref mut out), Some(color)) = (&mut output, decoder.resolved_color()) {
        out.set_color_info(
            8,
            color.primaries,
            color.transfer,
            Some(color.matrix),
            Some(color.matrix_name().to_owned()),
            Some(color.full_range),
        );
    }
    output.ok_or_else(|| "No decodable MPEG pictures".into())
}

fn looks_like_av1_obu(head: &[u8]) -> bool {
    if head.len() < 4 || head[0] & 0x80 != 0 {
        return false;
    }
    let mut pos = 0usize;
    // Allow optional leading OBU_TEMPORAL_DELIMITER
    if head[0] == 0x12 && head.get(1) == Some(&0x00) {
        pos = 2;
    }
    let Some(&b) = head.get(pos) else {
        return false;
    };
    if b & 0x80 != 0 || ((b >> 3) & 0x0F) != crate::media_pipeline::av1_comparison_codec::OBU_SEQUENCE_HEADER {
        return false;
    }
    let has_ext = (b & 0x04) != 0;
    let has_sz = (b & 0x02) != 0;
    let mut p = pos + 1 + usize::from(has_ext);
    if !has_sz || p >= head.len() {
        return false;
    }
    let Ok((sz, used)) = crate::media_pipeline::av1_comparison_codec::read_leb128(&head[p..]) else {
        return false;
    };
    p += used;
    let Some(payload) = head.get(p..p.saturating_add(sz as usize)) else {
        return false;
    };
    crate::media_pipeline::av1_comparison_codec::parse_sequence_header_payload(payload).is_ok()
}

fn load_ivf_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    let header_bytes = video_bytes(file, 0, len.min(64), budget)?;
    let hdr = crate::media_pipeline::av1_comparison_codec::parse_ivf_header(&header_bytes)?;
    let fps = (hdr.timebase_den.max(1), hdr.timebase_num.max(1));
    let mut decoder = VideoDecoder::av1(&[], VideoColorSpec::default(), budget)?;
    let mut clock = VideoClock::default();
    let mut output = None;
    let mut pos = hdr.header_size as u64;
    let mut frame_hdr = [0u8; 12];
    while pos + 12 <= len {
        check_cancelled()?;
        video_read_at(file, pos, &mut frame_hdr)?;
        let size = u64::from(u32::from_le_bytes(frame_hdr[0..4].try_into().unwrap()));
        let pts = u64::from_le_bytes(frame_hdr[4..12].try_into().unwrap());
        pos += 12;
        let next = pos
            .checked_add(size)
            .filter(|&end| end <= len)
            .ok_or("Truncated IVF AV1 frame")?;
        let live_base = budget.with_reserved(
            clock.bytes().saturating_add(decoder.resident_bytes()),
            "IVF AV1 decoder and clock",
        )?;
        let packet = video_bytes(file, pos, size, &live_base)?;
        pos = next;
        let pts_ns = i128::from(pts)
            .checked_mul(i128::from(fps.1))
            .and_then(|v| v.checked_mul(1_000_000_000))
            .ok_or("IVF presentation timestamp overflow")?
            / i128::from(fps.0);
        let push_budget = live_base.with_reserved(packet.capacity() as u64, "IVF AV1 packet")?;
        decoder.push(&packet, &push_budget, |pic, b| {
            if pic.width != hdr.width || pic.height != hdr.height {
                return Err("IVF AV1 picture dimensions differ from file header".into());
            }
            clock.stamp(pts_ns, b)?;
            video_output_picture(&mut output, path, pic, fps, None, b)
        })?;
    }
    drop(decoder);
    let out = output.ok_or("IVF file contains no decodable AV1 pictures")?;
    if clock.0.len() == out.meta.frames && clock.0.len() > 1 {
        clock.finish(out, true, budget)
    } else {
        Ok(out)
    }
}

fn load_elementary_av1(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    let data = video_bytes(file, 0, len, budget)?;
    let live = budget.with_reserved(data.capacity() as u64, "elementary AV1 stream")?;
    let fps = crate::media_pipeline::av1_comparison_codec::iter_obus(&data)?
        .into_iter()
        .find(|obu| obu.obu_type == crate::media_pipeline::av1_comparison_codec::OBU_SEQUENCE_HEADER)
        .and_then(|obu| crate::media_pipeline::av1_comparison_codec::parse_sequence_header_payload(obu.payload).ok())
        .and_then(|seq| seq.frame_rate)
        .unwrap_or(STILL_VIDEO_FPS);
    let mut decoder = crate::media_pipeline::av1_comparison_codec::Av1Decoder::new();
    let mut output = None;
    decoder.decode_temporal_unit(
        &data,
        |bytes| live.check(bytes, "elementary AV1 decode"),
        |frame| {
            let color = ResolvedVideoColor::resolve(
                VideoColorSpec {
                    primaries: frame.color_primaries,
                    transfer: frame.transfer_characteristics,
                    matrix: frame.matrix_coefficients,
                    full_range: Some(frame.full_range),
                },
                VideoColorSpec::default(),
                frame.width,
                frame.height,
            );
            let frame_bytes =
                ((frame.y.capacity() + frame.u.capacity() + frame.v.capacity()) * 2) as u64;
            let conv_budget = live.with_reserved(frame_bytes, "elementary AV1 YUV planes")?;
            let pic = yuv_u16_to_decoded_picture(
                frame.width,
                frame.height,
                &frame.y,
                &frame.u,
                &frame.v,
                frame.bit_depth,
                frame.subsampling_x,
                frame.subsampling_y,
                frame.monochrome,
                color,
                &conv_budget,
            )?;
            let pic_bytes =
                pic.rgb24.capacity() + pic.rgba16.as_ref().map_or(0, |v| v.capacity() * 8);
            let push_budget =
                conv_budget.with_reserved(pic_bytes as u64, "elementary AV1 RGB picture")?;
            video_output_picture(&mut output, path, &pic, fps, None, &push_budget)
        },
    )?;
    output.ok_or_else(|| "No decodable AV1 pictures in elementary stream".into())
}

fn load_program_video(path: &Path, budget: &BudgetGuard) -> R<LoadedInput> {
    use crate::media_pipeline::ps::{EsKind, PsDemuxer};
    // The shared demuxer retains a 1 MiB reader, a PES packet and its
    // extracted payload. PES lengths use a 16-bit field.
    let live = budget.with_reserved((1 << 20) + 3 * 65536, "program stream reader")?;
    let mut reader = PsDemuxer::open(path)?;
    let mut decoder = MpegVideo::new();
    let mut clock = VideoClock::default();
    let mut timer = PesClock::default();
    let mut output = None;
    let mut emit = |w, h, fps, rgb: &[u8], b: &BudgetGuard| {
        video_output(&mut output, path, w, h, fps)?.push_picture(rgb, b)
    };
    while let Some(chunk) = reader.next_chunk()? {
        check_cancelled()?;
        if chunk.kind == EsKind::Video {
            if let Some(pts) = chunk.pts {
                clock.stamp(
                    i128::from(timer.time(pts)?),
                    &live.with_reserved(decoder.resident_bytes(), "MPEG references")?,
                )?;
            }
            decoder.feed(
                &chunk.data,
                false,
                &live.with_reserved(clock.bytes(), "program stream presentation clock")?,
                &mut emit,
            )?;
        }
    }
    decoder.feed(
        &[],
        true,
        &live.with_reserved(clock.bytes(), "program stream presentation clock")?,
        emit,
    )?;
    drop((decoder, reader));
    let out = output.ok_or("No decodable program stream pictures")?;
    // PES timestamps are optional and may apply only to some pictures.
    // Use the sequence clock when there is no one-to-one presentation map.
    if clock.0.len() == out.meta.frames && clock.0.iter().any(|t| t.0 != clock.0[0].0) {
        clock.finish(out, true, budget)
    } else {
        Ok(out)
    }
}

// Keep timing and ordinal metadata, never a collection of RGB pictures.
// Bias signed timestamps so a negative composition offset sorts naturally.
#[derive(Default)]
struct VideoClock(Vec<(u64, usize)>);
impl VideoClock {
    fn bytes(&self) -> u64 {
        (std::mem::size_of::<(u64, usize)>() * self.0.capacity()) as u64
    }
    fn stamp(&mut self, ns: i128, budget: &BudgetGuard) -> R<()> {
        let stamp =
            (i64::try_from(ns).map_err(|_| "Video timestamp exceeds nanosecond precision")? as u64)
                ^ (1 << 63);
        if self.0.len() == self.0.capacity() {
            let next = self
                .0
                .capacity()
                .max(8)
                .checked_mul(2)
                .ok_or("Video clock length overflow")?;
            budget.check(
                (next as u64).saturating_mul(std::mem::size_of::<(u64, usize)>() as u64),
                "video presentation index",
            )?;
            self.0
                .try_reserve_exact(next - self.0.len())
                .map_err(|_| "Cannot allocate presentation index")?;
        }
        self.0.push((stamp, self.0.len()));
        Ok(())
    }

    fn finish(
        mut self,
        mut out: LoadedInput,
        ordered: bool,
        budget: &BudgetGuard,
    ) -> R<LoadedInput> {
        check_cancelled()?;
        if self.0.is_empty() || self.0.len() != out.meta.frames {
            return Err("Video sample and picture counts differ".into());
        }
        self.0.sort_unstable();
        let origin = self.0[0].0;
        let span = self.0.last().ok_or("Video clock absent")?.0 - origin;
        if self.0.len() > 1 {
            out.meta.fps = Some(video_rate(self.0.len(), span)?);
        }
        for (n, (stamp, ordinal)) in self.0.iter_mut().enumerate() {
            *stamp -= origin;
            if ordered {
                *ordinal = n;
            }
        }
        out.order_pictures(
            &self.0,
            &budget.with_reserved(self.bytes(), "video presentation index")?,
        )?;
        Ok(out)
    }
}

fn load_flash_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    let mut offset = [0; 4];
    video_read_at(file, 5, &mut offset)?;
    let mut at = u64::from(u32::from_be_bytes(offset)) + 4;
    if !(13..=len).contains(&at) {
        return Err("Invalid FLV header offset".into());
    }
    let mut clock = VideoClock::default();
    let mut decoder = None::<VideoDecoder>;
    let mut output = None;
    let mut epoch = 0i128;
    let mut last = None::<u32>;
    while at < len {
        let mut tag = [0; 11];
        video_read_at(file, at, &mut tag)?;
        let n = u64::from(u32::from_be_bytes([0, tag[1], tag[2], tag[3]]));
        at = at
            .checked_add(15 + n)
            .filter(|&v| v <= len)
            .ok_or("Truncated FLV packet")?;
        if tag[0] != 9 {
            continue;
        }
        let bytes = video_bytes(
            file,
            at - 4 - n,
            n,
            &budget.with_reserved(
                clock
                    .bytes()
                    .saturating_add(decoder.as_ref().map_or(0, VideoDecoder::resident_bytes)),
                "FLV decoder",
            )?,
        )?;
        if bytes.len() < 5 || bytes[0] & 15 != 7 {
            return Err("Unsupported FLV video codec".into());
        }
        let live = budget.with_reserved(bytes.capacity() as u64, "FLV packet")?;
        match bytes[1] {
            0 => {
                drop(decoder.take());
                decoder = Some(VideoDecoder::new(
                    false,
                    &bytes[5..],
                    VideoColorSpec::default(),
                    &live.with_reserved(clock.bytes(), "FLV clock")?,
                )?);
            }
            1 => {
                let decoder = decoder
                    .as_mut()
                    .ok_or("FLV picture before decoder configuration")?;
                let stamp = u32::from_be_bytes([tag[7], tag[4], tag[5], tag[6]]);
                if last.is_some_and(|v| v.saturating_sub(stamp) > 1 << 31) {
                    epoch += 1i128 << 32;
                }
                last = Some(stamp);
                let offset = i32::from_be_bytes([
                    if bytes[2] & 0x80 != 0 { 0xff } else { 0 },
                    bytes[2],
                    bytes[3],
                    bytes[4],
                ]);
                clock.stamp(
                    (epoch + i128::from(stamp) + i128::from(offset)) * 1_000_000,
                    &live.with_reserved(decoder.resident_bytes(), "FLV decoder")?,
                )?;
                decoder.push(
                    &bytes[5..],
                    &live.with_reserved(clock.bytes(), "FLV clock")?,
                    |pic, b| video_output_picture(&mut output, path, pic, STILL_VIDEO_FPS, None, b),
                )?;
            }
            2 => {}
            _ => return Err("Invalid FLV video packet type".into()),
        }
    }
    drop(decoder);
    clock.finish(output.ok_or("No FLV pictures")?, false, budget)
}

#[derive(Clone, Copy)]
struct VideoElement {
    id: u64,
    body: u64,
    end: u64,
}
impl VideoElement {
    fn uint(self, file: &mut VideoFile) -> R<u64> {
        let n = usize::try_from(self.end - self.body).map_err(|_| "Invalid EBML number length")?;
        if n > 8 {
            return Err("EBML integer too wide".into());
        }
        let mut bytes = [0; 8];
        video_read_at(file, self.body, &mut bytes[8 - n..])?;
        Ok(u64::from_be_bytes(bytes))
    }
}

fn ebml_video_header(file: &mut VideoFile, pos: u64, end: u64) -> R<(VideoElement, bool)> {
    let mut buf = [0u8; 16];
    let n = (end - pos).min(16) as usize;
    video_read_at(file, pos, &mut buf[..n])?;
    if buf[0] == 0 {
        return Ok((
            VideoElement {
                id: 0,
                body: pos + 1,
                end: pos + 1,
            },
            false,
        ));
    }
    let id_len = buf[0].leading_zeros() as usize + 1;
    let size_len = buf[id_len].leading_zeros() as usize + 1;
    if id_len > 4 || size_len > 8 || id_len + size_len > n {
        return Err("Truncated EBML element".into());
    }
    let id = buf[..id_len]
        .iter()
        .fold(0u64, |v, b| v << 8 | u64::from(*b));
    let mask = (1u64 << (7 * size_len)) - 1;
    let size = buf[id_len..id_len + size_len]
        .iter()
        .fold(0u64, |v, b| v << 8 | u64::from(*b))
        & mask;
    let body = pos + (id_len + size_len) as u64;
    let unknown = size == mask;
    if unknown && !matches!(id, 0x18538067 | 0x1f43b675) {
        return Err("Unknown length for nested Matroska element".into());
    }
    let finish = if unknown {
        end
    } else {
        body.checked_add(size)
            .filter(|&v| v <= end)
            .ok_or("Matroska element exceeds parent")?
    };
    Ok((
        VideoElement {
            id,
            body,
            end: finish,
        },
        unknown,
    ))
}

fn video_elements(
    file: &mut VideoFile,
    parent: VideoElement,
    mut visit: impl FnMut(&mut VideoFile, VideoElement) -> R<()>,
) -> R<()> {
    let mut at = parent.body;
    while at < parent.end {
        let (mut child, unknown) = ebml_video_header(file, at, parent.end)?;
        if unknown && child.id == 0x1f43b675 {
            let mut cursor = child.body;
            while cursor < parent.end {
                let (item, _) = ebml_video_header(file, cursor, parent.end)?;
                if matches!(
                    item.id,
                    0x1f43b675
                        | 0x114d9b74
                        | 0x1549a966
                        | 0x1654ae6b
                        | 0x1c53bb6b
                        | 0x1941a469
                        | 0x1043a770
                        | 0x1254c367
                ) {
                    break;
                }
                cursor = item.end;
            }
            child.end = cursor;
        }
        at = child.end;
        visit(file, child)?;
    }
    Ok(())
}

fn load_matroska_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    let root = VideoElement {
        id: 0,
        body: 0,
        end: len,
    };
    let mut track = None;
    let mut scale = 1_000_000u64;
    let mut track_bytes = 0u64;
    // Track headers are permitted to follow clusters. Walk element extents
    // twice instead of retaining clusters or payload offsets.
    video_elements(file, root, |file, seg| {
        if seg.id == 0x18538067 {
            video_elements(file, seg, |file, header| {
                if header.id == 0x1549a966 {
                    video_elements(file, header, |file, v| {
                        if v.id == 0x2ad7b1 {
                            scale = v.uint(file)?;
                        }
                        Ok(())
                    })?;
                } else if header.id == 0x1654ae6b && track.is_none() {
                    video_elements(file, header, |file, entry| {
                        if entry.id == 0xae && track.is_none() {
                            let n = entry.end - entry.body;
                            budget.check(n.saturating_mul(3), "Matroska track description")?;
                            let raw = video_bytes(file, entry.body, n, budget)?;
                            let desc = crate::legacy_footage::mkv_track(&raw)?;
                            if desc.kind == 1 {
                                track = Some(desc);
                                track_bytes = n;
                            }
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            })?;
        }
        Ok(())
    })?;
    let track = track.ok_or("No Matroska video track")?;
    if scale == 0 {
        return Err("Matroska timestamp scale is zero".into());
    }
    let hevc = track.codec == "V_MPEGH/ISO/HEVC";
    let av1 = track.codec == "V_AV1";
    let container_color = VideoColorSpec {
        primaries: track.color_primaries,
        transfer: track.transfer_characteristics,
        matrix: track.matrix_coefficients,
        full_range: track.color_range.map(|r| r == 2),
    };
    let base = budget.with_reserved(track_bytes, "Matroska video track")?;
    let mut decoder = match track.codec.as_str() {
        "V_MPEG4/ISO/AVC" => VideoDecoder::new(false, &track.private, container_color, &base)?,
        "V_MPEGH/ISO/HEVC" => VideoDecoder::new(true, &track.private, container_color, &base)?,
        "V_AV1" => VideoDecoder::av1(&track.private, container_color, &base)?,
        "V_VP9" => VideoDecoder::vp9(container_color, &base)?,
        "V_QUICKTIME"
            if track
                .private
                .get(4..8)
                .and_then(|s| <[u8; 4]>::try_from(s).ok())
                .is_some_and(|tag| crate::media_pipeline::prores::ProResProfile::is_prores_fourcc(&tag)) =>
        {
            VideoDecoder::prores(container_color)
        }
        _ => return Err(format!("Unsupported Matroska video codec {}", track.codec)),
    };
    let mut clock = VideoClock::default();
    let mut output = None;
    let nominal = if track.default_duration == 0 {
        STILL_VIDEO_FPS
    } else {
        video_rate(2, track.default_duration)?
    };
    video_elements(file, root, |file, seg| {
        if seg.id != 0x18538067 {
            return Ok(());
        }
        video_elements(file, seg, |file, cluster| {
            if cluster.id != 0x1f43b675 {
                return Ok(());
            }
            let mut origin = 0u64;
            video_elements(file, cluster, |file, node| {
                if node.id == 0xe7 {
                    origin = node.uint(file)?;
                }
                Ok(())
            })?;
            video_elements(file, cluster, |file, node| {
                let mut duration = None;
                let block = match node.id {
                    0xa3 => node,
                    0xa0 => {
                        let mut block = None;
                        video_elements(file, node, |file, v| {
                            match v.id {
                                0xa1 if block.replace(v).is_some() => {
                                    return Err("Multiple Matroska Blocks in one BlockGroup".into())
                                }
                                0x9b => duration = Some(v.uint(file)?),
                                _ => {}
                            }
                            Ok(())
                        })?;
                        block.ok_or("Matroska BlockGroup missing Block")?
                    }
                    _ => return Ok(()),
                };
                let n = block.end - block.body;
                let mut prefix = [0u8; 8];
                video_read_at(file, block.body, &mut prefix[..n.min(8) as usize])?;
                let width = prefix[0].leading_zeros() as usize + 1;
                if width > 8 || (width as u64) + 3 > n {
                    return Err("Invalid Matroska block header".into());
                }
                let number = prefix[..width]
                    .iter()
                    .fold(0u64, |a, b| (a << 8) | u64::from(*b))
                    & ((1u64 << (7 * width)) - 1);
                if number != track.number {
                    return Ok(());
                }
                // A lace has an eight-bit count-minus-one field. At most
                // 256 lengths and 256 borrowed packet slices can coexist.
                let live = base.with_reserved(
                    256 * (std::mem::size_of::<usize>() + std::mem::size_of::<&[u8]>()) as u64,
                    "Matroska lace index",
                )?;
                let payload = video_bytes(
                    file,
                    block.body,
                    n,
                    &live.with_reserved(
                        clock.bytes().saturating_add(decoder.resident_bytes()),
                        "Matroska decoder and timing",
                    )?,
                )?;
                let live = live.with_reserved(payload.capacity() as u64, "Matroska block")?;
                let (_, relative, parts) = crate::legacy_footage::block_frames(&payload)?;
                if parts.len() > 1 && duration.is_none() && track.default_duration == 0 {
                    return Err("Laced Matroska video lacks picture duration".into());
                }
                let time = (i128::from(origin) + i128::from(relative))
                    .checked_mul(i128::from(scale))
                    .ok_or("Matroska timestamp overflow")?;
                for (i, part) in parts.iter().enumerate() {
                    let delta = match duration {
                        Some(ticks) => {
                            i128::from(ticks)
                                .checked_mul(i128::from(scale))
                                .and_then(|v| v.checked_mul(i as i128))
                                .ok_or("Matroska lace duration overflow")?
                                / (parts.len() as i128)
                        }
                        None => (i as i128) * i128::from(track.default_duration),
                    };
                    clock.stamp(
                        time.checked_add(delta)
                            .ok_or("Matroska timestamp overflow")?,
                        &live.with_reserved(decoder.resident_bytes(), "Matroska decoder")?,
                    )?;
                    decoder.push(
                        part,
                        &live.with_reserved(clock.bytes(), "Matroska clock")?,
                        |pic, b| video_output_picture(&mut output, path, pic, nominal, None, b),
                    )?;
                }
                Ok(())
            })
        })
    })?;
    decoder.flush(
        &base.with_reserved(clock.bytes(), "Matroska clock")?,
        |pic, b| video_output_picture(&mut output, path, pic, nominal, None, b),
    )?;
    drop(decoder);
    clock.finish(output.ok_or("No Matroska pictures")?, hevc || av1, &base)
}

// Retain a single incomplete Annex B NAL. A start code may itself cross a
// file-read, AVI chunk or transport packet boundary.
#[derive(Default)]
struct AnnexUnits {
    bytes: Vec<u8>,
    start: Option<usize>,
    scan: usize,
    stamp: Option<u64>,
}

impl AnnexUnits {
    fn feed(
        &mut self,
        chunk: &[u8],
        stamp: Option<u64>,
        eof: bool,
        resident: u64,
        budget: &BudgetGuard,
        mut nal: impl FnMut(&[u8], Option<u64>, &BudgetGuard) -> R<()>,
    ) -> R<()> {
        check_cancelled()?;
        let previous = self.bytes.len();
        let next = previous
            .checked_add(chunk.len())
            .ok_or("Annex B packet length overflow")?;
        budget.check(
            resident.saturating_add(next.max(self.bytes.capacity()) as u64),
            "Annex B packet",
        )?;
        self.bytes
            .try_reserve_exact(chunk.len())
            .map_err(|_| "Cannot allocate Annex B packet")?;
        self.bytes.extend_from_slice(chunk);
        let live = budget.with_reserved(self.bytes.capacity() as u64, "Annex B packet")?;
        let mut pos = self.scan;
        while pos + 3 <= self.bytes.len() {
            if self.bytes[pos..pos + 3] != [0, 0, 1] {
                pos += 1;
                continue;
            }
            if let Some(begin) = self.start {
                let mut end = pos;
                while end > begin && self.bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > begin {
                    nal(&self.bytes[begin..end], self.stamp, &live)?;
                }
            }
            pos += 3;
            self.start = Some(pos);
            if pos >= previous {
                self.stamp = stamp;
            }
        }
        if eof {
            if let Some(start) = self.start {
                let mut end = self.bytes.len();
                while end > start && self.bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > start {
                    nal(&self.bytes[start..end], self.stamp, &live)?;
                }
            }
            self.bytes.clear();
            self.start = None;
            self.scan = 0;
        } else {
            let discard = self.start.unwrap_or(pos);
            self.bytes.drain(..discard);
            if self.start.is_some() {
                self.start = Some(0);
            }
            self.scan = pos - discard;
        }
        Ok(())
    }
}

fn load_elementary_hevc(path: &Path, file: &mut VideoFile, budget: &BudgetGuard) -> R<LoadedInput> {
    budget.check(HEVC_PARAMETERS, "HEVC parameters")?;
    let mut units = AnnexUnits::default();
    let mut reader = HevcPictures::new();
    let mut output = None;
    let mut chunk = [0u8; 16 * 1024];
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    loop {
        let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
        units.feed(
            &chunk[..n],
            None,
            n == 0,
            HEVC_PARAMETERS.saturating_add(reader.picture_bytes()),
            budget,
            |nal, _, live| {
                let fps = reader.frame_rate();
                hevc_nal(&mut reader, nal, VideoColorSpec::default(), live, &mut |pic, b| {
                    let fps = fps.ok_or("HEVC sequence has no VUI timing")?;
                    video_output_picture(&mut output, path, pic, fps, None, b)
                })
            },
        )?;
        if n == 0 {
            break;
        }
    }
    drop(units);
    let fps = reader
        .frame_rate()
        .ok_or("HEVC sequence has no VUI timing")?;
    let live = budget.with_reserved(
        HEVC_PARAMETERS.saturating_add(reader.picture_bytes()),
        "HEVC display queue",
    )?;
    reader.finish_decoded(|frame| {
        hevc_frame_emit(frame, VideoColorSpec::default(), &live, &mut |pic, b| {
            video_output_picture(&mut output, path, pic, fps, None, b)
        })
    })?;
    output.ok_or_else(|| "No HEVC pictures".into())
}

#[derive(Default)]
struct AnnexAvc {
    units: AnnexUnits,
    picture: AvcAccess,
}

#[derive(Default)]
struct AvcAccess {
    data: Vec<u8>,
    has_slice: bool,
    decoder: Option<AvcPictures>,
    output: Option<LoadedInput>,
    stamp: Option<u64>,
    clock: VideoClock,
    complete_clock: bool,
    poc_order: VideoClock,
    group: u32,
    held: Option<(
        crate::media_pipeline::h264::DecodedYuvFrame,
        i32,
        bool,
        Option<u64>,
    )>,
}

impl AvcAccess {
    fn retained(&self) -> u64 {
        self.clock.bytes()
            + self.poc_order.bytes()
            + self.held.as_ref().map_or(0, |(f, _, _, _)| {
                (f.y.capacity() + f.u.capacity() + f.v.capacity()) as u64
            })
    }
    fn resident_bytes(&self) -> u64 {
        self.retained()
            + self.data.capacity() as u64
            + self.decoder.as_ref().map_or(0, AvcPictures::resident_bytes)
    }
    fn nal(&mut self, path: &Path, nal: &[u8], stamp: Option<u64>, budget: &BudgetGuard) -> R<()> {
        check_cancelled()?;
        let kind = nal[0] & 31;
        // first_mb_in_slice == 0 has the one-bit Exp-Golomb code '1'.
        let first = matches!(kind, 1 | 5) && nal.get(1).is_some_and(|v| v & 0x80 != 0);
        if self.has_slice && (matches!(kind, 6..=9) || first) {
            self.decode(path, budget)?;
        }
        if matches!(kind, 1 | 5 | 6 | 7 | 8) {
            if !self.has_slice && matches!(kind, 1 | 5) {
                self.has_slice = true;
                self.stamp = stamp;
            }
            let size = nal.len().checked_add(4).ok_or("AVC NAL length overflow")?;
            let next = self
                .data
                .len()
                .checked_add(size)
                .ok_or("AVC picture size overflow")?;
            budget.check(
                self.resident_bytes()
                    .saturating_add(next.saturating_sub(self.data.capacity()) as u64),
                "AVC access unit",
            )?;
            self.data
                .try_reserve_exact(size)
                .map_err(|_| "Cannot allocate AVC access unit")?;
            self.data.extend_from_slice(&[0, 0, 0, 1]);
            self.data.extend_from_slice(nal);
        }
        Ok(())
    }
    fn decode(&mut self, path: &Path, budget: &BudgetGuard) -> R<()> {
        if !self.has_slice {
            return Ok(());
        }
        let live = budget.with_reserved(
            self.retained() + self.data.capacity() as u64,
            "AVC access unit and clock",
        )?;
        if self.decoder.is_none() {
            let count = self.data.windows(3).filter(|b| *b == [0, 0, 1]).count();
            live.check(
                AvcPictures::parameter_bytes()
                    .saturating_add(self.data.len() as u64 * 2)
                    .saturating_add((count.max(4) as u64) * 32),
                "Annex B parameter sets",
            )?;
            self.decoder = Some(AvcPictures::from_annexb(&self.data)?);
        }
        let dec = self.decoder.as_mut().ok_or("No AVC decoder")?;
        let (frame, poc, idr, field) =
            dec.decode_admitted(&self.data, true, |n| live.check(n, "Annex B coded picture"))?;
        self.data.clear();
        self.has_slice = false;
        if field {
            if let Some((f, poc, idr, stamp)) = self.held.replace((frame, poc, idr, self.stamp)) {
                self.emit(path, f, poc, idr, stamp, budget)?;
            }
        } else {
            let stamp = self
                .held
                .take()
                .and_then(|(_, _, _, time)| time)
                .or(self.stamp);
            self.emit(path, frame, poc, idr, stamp, budget)?;
        }
        Ok(())
    }
    fn emit(
        &mut self,
        path: &Path,
        frame: crate::media_pipeline::h264::DecodedYuvFrame,
        poc: i32,
        idr: bool,
        stamp: Option<u64>,
        budget: &BudgetGuard,
    ) -> R<()> {
        if idr {
            self.group = self
                .group
                .checked_add(1)
                .ok_or("AVC group count overflow")?;
        }
        let planes = (frame.y.capacity() + frame.u.capacity() + frame.v.capacity()) as u64;
        let held = self.retained() - self.clock.bytes() - self.poc_order.bytes();
        let dec = self.decoder.as_ref().ok_or("No AVC decoder")?;
        let base = budget.with_reserved(held + self.data.capacity() as u64, "AVC coded data")?;
        let timing = base.with_reserved(planes + dec.resident_bytes(), "AVC reference pictures")?;
        let key = (i128::from(self.group) << 32) + i128::from(poc);
        self.poc_order.stamp(
            key,
            &timing.with_reserved(self.clock.bytes(), "AVC presentation times")?,
        )?;
        if self.poc_order.0.len() == 1 {
            self.complete_clock = stamp.is_some();
        }
        if let Some(t) = stamp {
            self.clock.stamp(
                i128::from(t),
                &timing.with_reserved(self.poc_order.bytes(), "AVC picture order")?,
            )?;
        } else {
            self.complete_clock = false;
        }
        let live = base.with_reserved(
            self.clock.bytes() + self.poc_order.bytes(),
            "AVC presentation index",
        )?;
        avc_display(dec, &frame, VideoColorSpec::default(), &live, |pic, b| {
            video_output_picture(&mut self.output, path, pic, STILL_VIDEO_FPS, None, b)
        })
    }
}

impl AnnexAvc {
    fn new() -> Self {
        Self::default()
    }
    fn feed(
        &mut self,
        path: &Path,
        chunk: &[u8],
        stamp: Option<u64>,
        budget: &BudgetGuard,
    ) -> R<()> {
        self.units.feed(
            chunk,
            stamp,
            false,
            self.picture.resident_bytes(),
            budget,
            |nal, time, b| self.picture.nal(path, nal, time, b),
        )
    }
    fn finish(mut self, path: &Path, fps: (u32, u32), budget: &BudgetGuard) -> R<LoadedInput> {
        self.units.feed(
            &[],
            None,
            true,
            self.picture.resident_bytes(),
            budget,
            |nal, time, b| self.picture.nal(path, nal, time, b),
        )?;
        drop(self.units);
        self.picture.decode(path, budget)?;
        if let Some((frame, poc, idr, stamp)) = self.picture.held.take() {
            self.picture.emit(path, frame, poc, idr, stamp, budget)?;
        }
        let AvcAccess {
            output,
            decoder,
            data,
            mut poc_order,
            clock,
            complete_clock,
            ..
        } = self.picture;
        drop((decoder, data));
        let mut output = output.ok_or("No AVC Annex B pictures")?;
        output.meta.fps = Some(fps);
        if complete_clock && (clock.0.len() < 2 || clock.0.iter().any(|p| p.0 != clock.0[0].0)) {
            drop(poc_order);
            clock.finish(output, false, budget)
        } else {
            drop(clock);
            poc_order.0.sort_unstable();
            for (i, (stamp, _)) in poc_order.0.iter_mut().enumerate() {
                *stamp = output.meta.frame_time(i)?;
            }
            output.order_pictures(
                &poc_order.0,
                &budget.with_reserved(poc_order.bytes(), "AVC display index")?,
            )?;
            Ok(output)
        }
    }
}

// MPEG timestamps count 90 kHz ticks modulo 2^33. Preserve local B-picture
// inversions without interpreting a normal wrap as a multi-hour discontinuity.
#[derive(Default)]
struct PesClock {
    previous: Option<u64>,
    epoch: i128,
}
impl PesClock {
    fn time(&mut self, value: u64) -> R<u64> {
        const WRAP: i128 = 1i128 << 33;
        // A first B-picture may precede the first DTS by several ticks.
        if self.previous.is_none() {
            self.epoch = WRAP;
        }
        if let Some(prev) = self.previous {
            let diff = i128::from(value) - i128::from(prev);
            if diff < -(WRAP / 2) {
                self.epoch += WRAP;
            } else if diff > WRAP / 2 {
                self.epoch -= WRAP;
            }
        }
        self.previous = Some(value);
        u64::try_from((self.epoch + i128::from(value)) * 1_000_000_000 / 90_000)
            .map_err(|_| "PES clock overflow".into())
    }
}

#[derive(Default)]
struct TransportHeader {
    bytes: Vec<u8>,
    remaining: Option<usize>,
    active: bool,
    ready: bool,
    stamp: Option<u64>,
    timer: PesClock,
}
impl TransportHeader {
    fn payload<'a>(&mut self, mut payload: &'a [u8], start: bool) -> R<(&'a [u8], Option<u64>)> {
        if start {
            self.complete()?;
            self.bytes.clear();
            self.active = true;
            self.ready = false;
            self.remaining = None;
            self.stamp = None;
        }
        if !self.active {
            return Ok((&[], None));
        }
        while !self.ready {
            let target = if self.bytes.len() < 9 {
                9
            } else {
                9 + usize::from(self.bytes[8])
            };
            let take = (target - self.bytes.len()).min(payload.len());
            self.bytes
                .try_reserve_exact(take)
                .map_err(|_| "Cannot allocate PES header")?;
            self.bytes.extend_from_slice(&payload[..take]);
            payload = &payload[take..];
            if self.bytes.len() < target {
                return Ok((&[], None));
            }
            if &self.bytes[..3] != b"\0\0\x01" || self.bytes[6] & 0x30 != 0 {
                return Err("Invalid or scrambled transport video packet".into());
            }
            if self.bytes.len() < 9 + usize::from(self.bytes[8]) {
                continue;
            }
            let n = usize::from(u16::from_be_bytes([self.bytes[4], self.bytes[5]]));
            if n != 0 {
                self.remaining = Some(
                    (n + 6)
                        .checked_sub(self.bytes.len())
                        .ok_or("Transport header exceeds PES length")?,
                );
            }
            if self.bytes[7] & 0x80 != 0 {
                let p = self
                    .bytes
                    .get(9..14)
                    .ok_or("Truncated transport timestamp")?;
                if p[0] & p[2] & p[4] & 1 == 0 {
                    return Err("Invalid transport timestamp markers".into());
                }
                let pts = (u64::from((p[0] >> 1) & 7) << 30)
                    | (u64::from(u16::from_be_bytes([p[1], p[2]]) >> 1) << 15)
                    | u64::from(u16::from_be_bytes([p[3], p[4]]) >> 1);
                self.stamp = Some(self.timer.time(pts)?);
            }
            self.ready = true;
        }
        if let Some(left) = &mut self.remaining {
            payload = &payload[..payload.len().min(*left)];
            *left -= payload.len();
        }
        Ok((payload, self.stamp))
    }
    fn complete(&self) -> R<()> {
        if self.active && (!self.ready || self.remaining.is_some_and(|n| n != 0)) {
            return Err("Truncated transport PES".into());
        }
        Ok(())
    }
}

fn load_transport_video(
    path: &Path,
    file: &mut VideoFile,
    len: u64,
    size: usize,
    prefix: usize,
    budget: &BudgetGuard,
) -> R<LoadedInput> {
    if len % size as u64 != 0 {
        return Err("Incomplete transport packet".into());
    }
    // Two PSI assemblers, their completed sections and the PES header.
    let base = budget.with_reserved(16 * 1024, "transport program tables")?;
    let mut tables = std::collections::BTreeMap::new();
    let mut pmt = None;
    let mut video = None::<(u16, u8)>;
    let mut cc = None::<u8>;
    let mut header = TransportHeader::default();
    let mut avc = AnnexAvc::new();
    let mut mpeg = MpegVideo::new();
    let mut output = None;
    let mut clock = VideoClock::default();
    let mut previous_stamp = None;
    let mut emit = |w, h, fps, rgb: &[u8], b: &BudgetGuard| {
        video_output(&mut output, path, w, h, fps)?.push_picture(rgb, b)
    };
    let mut bytes = [0; 192];
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    for _ in 0..len / size as u64 {
        check_cancelled()?;
        file.read_exact(&mut bytes[..size])
            .map_err(|e| e.to_string())?;
        let p = &bytes[prefix..size];
        if p[0] != 0x47 || p[1] & 0x80 != 0 {
            return Err("Lost transport packet sync or transmission error".into());
        }
        let pid = u16::from_be_bytes([p[1] & 31, p[2]]);
        let control = (p[3] >> 4) & 3;
        if control == 0 {
            return Err("Invalid transport adaptation control".into());
        }
        let start = p[1] & 0x40 != 0;
        let discontinuity = control & 2 != 0 && p[4] != 0 && p[5] & 0x80 != 0;
        if discontinuity {
            tables.remove(&pid);
            if video.is_some_and(|(id, _)| id == pid) {
                cc = None;
                header.active = false;
            }
        }
        if control & 1 == 0 {
            continue;
        }
        let payload = p
            .get(
                if control & 2 != 0 {
                    5 + usize::from(p[4])
                } else {
                    4
                }..,
            )
            .ok_or("Invalid transport adaptation length")?;
        if payload.is_empty() {
            continue;
        }
        if pid == 0 || Some(pid) == pmt {
            for table in
                crate::media_pipeline::transport::table_packet(pid, start, payload, &mut tables)?
            {
                if table.len() < 12 || table[5] & 1 == 0 {
                    continue;
                }
                if pid == 0 && table[0] == 0 && pmt.is_none() {
                    if let Some(entry) = table[8..table.len() - 4]
                        .chunks_exact(4)
                        .find(|b| b[..2] != [0, 0])
                    {
                        pmt = Some(u16::from_be_bytes([entry[2] & 31, entry[3]]));
                    }
                } else if Some(pid) == pmt && table[0] == 2 && table.len() >= 16 && video.is_none()
                {
                    let mut at = 12 + usize::from(u16::from_be_bytes([table[10] & 15, table[11]]));
                    while at + 5 <= table.len() - 4 {
                        let n =
                            usize::from(u16::from_be_bytes([table[at + 3] & 15, table[at + 4]]));
                        if at + 5 + n > table.len() - 4 {
                            return Err("Invalid transport descriptor length".into());
                        }
                        if matches!(table[at], 1 | 2 | 0x1b) {
                            let id = u16::from_be_bytes([table[at + 1] & 31, table[at + 2]]);
                            video = Some((id, table[at]));
                            break;
                        }
                        at += n + 5;
                    }
                }
            }
            continue;
        }
        let Some((wanted, codec)) = video else {
            continue;
        };
        if pid != wanted {
            continue;
        }
        if cc.is_some_and(|prev| (prev + 1) & 15 != p[3] & 15) {
            return Err("Transport video packet loss".into());
        }
        cc = Some(p[3] & 15);
        let (payload, stamp) = header.payload(payload, start)?;
        if payload.is_empty() {
            continue;
        }
        if codec == 0x1b {
            avc.feed(path, payload, stamp, &base)?;
        } else {
            if stamp != previous_stamp {
                if let Some(stamp) = stamp {
                    clock.stamp(
                        i128::from(stamp),
                        &base.with_reserved(mpeg.resident_bytes(), "MPEG references")?,
                    )?;
                }
                previous_stamp = stamp;
            }
            mpeg.feed(
                payload,
                false,
                &base.with_reserved(clock.bytes(), "MPEG presentation clock")?,
                &mut emit,
            )?;
        }
    }
    header.complete()?;
    if video.is_some_and(|(_, codec)| codec == 0x1b) {
        return avc.finish(path, STILL_VIDEO_FPS, &base);
    }
    mpeg.feed(
        &[],
        true,
        &base.with_reserved(clock.bytes(), "MPEG presentation clock")?,
        emit,
    )?;
    drop(mpeg);
    let out = output.ok_or("No pictures in transport stream")?;
    if clock.0.len() == out.meta.frames {
        clock.finish(out, true, &base)
    } else {
        Ok(out)
    }
}

#[cfg(test)]
mod video_input_tests {
    use super::*;
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    fn sequence(n: u32) -> Vec<u8> {
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: n,
            telecined: false,
            letterboxed: false,
            luma_level: 20,
        })
    }

    #[test]
    fn mpeg_admits_coded_picture_before_decoding_and_streams_over_the_clip_limit() {
        let bytes = sequence(48);
        let mut decoder = MpegVideo::new();
        let mut emitted = 0;
        let tight = BudgetGuard::with_ceiling(ResourceMode::Standard, 100_000);
        let error = decoder
            .feed(&bytes, true, &tight, |_, _, _, _, _| {
                emitted += 1;
                Ok(())
            })
            .unwrap_err();
        assert!(error.contains("MPEG coded picture"), "{error}");
        assert_eq!(emitted, 0);
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 270_000);
        let mut decoder = MpegVideo::new();
        // Deliberately split through sequence headers and slice data.
        for chunk in bytes.chunks(37) {
            decoder
                .feed(chunk, false, &budget, |w, h, fps, rgb, _| {
                    assert_eq!((w, h, rgb.len()), (64, 48, 64 * 48 * 3));
                    assert_eq!(fps, (30000, 1001));
                    emitted += 1;
                    Ok(())
                })
                .unwrap();
        }
        decoder
            .feed(&[], true, &budget, |_, _, _, _, _| {
                emitted += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted, 48);
        assert!(64 * 48 * 3 * emitted > budget.ceiling_bytes as usize);
    }

    #[test]
    fn cancellation_during_mpeg_decode_stops_before_another_picture() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Yolo, 1);
        let bytes = sequence(8);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut count = 0;
        let result = crate::net::with_operation_token(&cancel, || {
            MpegVideo::new().feed(&bytes, true, &budget, |_, _, _, _, _| {
                count += 1;
                cancel.store(true, Ordering::Relaxed);
                Ok(())
            })
        });
        assert_eq!(count, 1);
        assert!(result.unwrap_err().contains("cancelled"));
        check_cancelled().unwrap();
    }

    #[test]
    fn split_start_codes_and_wrapped_transport_clocks_preserve_picture_boundaries() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Performance, 1024);
        let mut units = AnnexUnits::default();
        let mut output = Vec::new();
        let bytes = [
            0, 0, 0, 1, 0x67, 0x01, 0, 0, 1, 0x68, 0x02, 0, 0, 0, 1, 0x65, 0x80,
        ];
        for (i, byte) in bytes.iter().enumerate() {
            units
                .feed(
                    std::slice::from_ref(byte),
                    None,
                    i + 1 == bytes.len(),
                    0,
                    &budget,
                    |nal, _, _| {
                        output.push(nal.to_vec());
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(output, vec![vec![0x67, 1], vec![0x68, 2], vec![0x65, 0x80]]);
        let mut clock = PesClock::default();
        let before = clock.time((1 << 33) - 900).unwrap();
        assert_eq!(clock.time(900).unwrap() - before, 20_000_000);
        assert_eq!(clock.time(0).unwrap() - before, 10_000_000);
    }

    #[test]
    fn signed_composition_offsets_order_real_picture_bytes_and_preserve_gaps() {
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 4096);
        let mut out = LoadedInput::video(Path::new("timing.mkv"), 2, 2, (25, 1)).unwrap();
        let mut clock = VideoClock::default();
        for (value, stamp) in [(10, 0i128), (20, 80_000_000), (30, -40_000_000)] {
            out.push_picture(&[value; 12], &budget).unwrap();
            clock.stamp(stamp, &budget).unwrap();
        }
        let out = clock.finish(out, false, &budget).unwrap();
        assert_eq!(out.time(0).unwrap(), 0);
        assert_eq!(out.time(1).unwrap(), 40_000_000);
        assert_eq!(out.time(2).unwrap(), 120_000_000);
        for (n, value) in [30, 10, 20].into_iter().enumerate() {
            assert_eq!(out.picture(n, &budget).unwrap().rgb, [value; 12]);
        }
    }
}
