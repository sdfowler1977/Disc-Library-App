//! Owned conversion between the YUV420p planes and packed colour.
//!
//! The neural engine works on packed colour pictures, so the pictures the
//! pipeline decodes are turned into colour for it and turned back again
//! afterwards. The conversion is the one the television system uses for
//! ordinary definition video, with the range that the standard gives.

type R<T> = Result<T, String>;

/// Turn a YUV420p picture into packed colour.
///
/// The blue difference and the red difference planes are sampled at half the
/// width and half the height, so each colour sample is shared by four of the
/// luma samples.
pub fn yuv420p_to_rgb24(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if y.len() < width * height || cb.len() < width * height / 4 || cr.len() < width * height / 4 {
        return Err("The picture does not hold the planes it needs".into());
    }
    let mut out = vec![0u8; width * height * 3];
    let chroma_width = width / 2;
    let out_ptr = super::compute::SyncPtr(out.as_mut_ptr());
    let run_rows = |y0: usize, y1: usize| {
        for row in y0..y1 {
            let chroma_row = (row / 2) * chroma_width;
            let y_row = row * width;
            for column in 0..width {
                let chroma = chroma_row + column / 2;
                let luma = i32::from(y[y_row + column]);
                let blue = i32::from(cb[chroma]) - 128;
                let red = i32::from(cr[chroma]) - 128;
                // Limited-range BT.601. Round only after combining components.
                let luma = (luma - 16) * 298 + 128;
                let r = ((luma + red * 409) >> 8).clamp(0, 255);
                let g = ((luma - blue * 100 - red * 208) >> 8).clamp(0, 255);
                let b = ((luma + blue * 516) >> 8).clamp(0, 255);
                let at = (y_row + column) * 3;
                // SAFETY: row ranges [y0..y1) are disjoint across tasks.
                unsafe {
                    *out_ptr.offset(at) = r as u8;
                    *out_ptr.offset(at + 1) = g as u8;
                    *out_ptr.offset(at + 2) = b as u8;
                }
            }
        }
    };
    if height >= 32 {
        let band = 16usize;
        let bands = height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(height);
            run_rows(y0, y1);
        });
    } else {
        run_rows(0, height);
    }
    Ok(out)
}

/// Turn a BT.709 limited-range YUV420p picture (HD/Blu-ray sources, height >= 720)
/// into packed RGB24 without applying a BT.601 colour shift.
pub fn yuv420p_bt709_to_rgb24(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if y.len() < width * height || cb.len() < width * height / 4 || cr.len() < width * height / 4 {
        return Err("The picture does not hold the planes it needs".into());
    }
    let mut out = vec![0u8; width * height * 3];
    let chroma_width = width / 2;
    let out_ptr = super::compute::SyncPtr(out.as_mut_ptr());
    let run_rows = |y0: usize, y1: usize| {
        for row in y0..y1 {
            let chroma_row = (row / 2) * chroma_width;
            let y_row = row * width;
            for column in 0..width {
                let chroma = chroma_row + column / 2;
                let luma = i32::from(y[y_row + column]);
                let blue = i32::from(cb[chroma]) - 128;
                let red = i32::from(cr[chroma]) - 128;
                // Limited-range ITU-R BT.709:
                // R = 1.16438*(Y-16) + 1.79274*(Cr-128)
                // G = 1.16438*(Y-16) - 0.21325*(Cb-128) - 0.53291*(Cr-128)
                // B = 1.16438*(Y-16) + 2.11240*(Cb-128)
                let luma = (luma - 16) * 298 + 128;
                let r = ((luma + red * 459) >> 8).clamp(0, 255);
                let g = ((luma - blue * 55 - red * 136) >> 8).clamp(0, 255);
                let b = ((luma + blue * 541) >> 8).clamp(0, 255);
                let at = (y_row + column) * 3;
                // SAFETY: row ranges [y0..y1) are disjoint across tasks.
                unsafe {
                    *out_ptr.offset(at) = r as u8;
                    *out_ptr.offset(at + 1) = g as u8;
                    *out_ptr.offset(at + 2) = b as u8;
                }
            }
        }
    };
    if height >= 32 {
        let band = 16usize;
        let bands = height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(height);
            run_rows(y0, y1);
        });
    } else {
        run_rows(0, height);
    }
    Ok(out)
}

/// Convert a limited-range BT.601 YUV420p picture in-place to limited-range
/// BT.709 YUV420p for non-neural SD -> HD/4K upscaling so colourimetry matches
/// the HD/4K SPS VUI BT.709 signalling.
pub fn bt601_to_bt709_yuv420p(
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    width: usize,
    height: usize,
) {
    if width == 0
        || height == 0
        || width % 2 != 0
        || height % 2 != 0
        || y.len() < width * height
        || cb.len() < width * height / 4
        || cr.len() < width * height / 4
    {
        return;
    }
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let y_ptr = super::compute::SyncPtr(y.as_mut_ptr());
    let cb_ptr = super::compute::SyncPtr(cb.as_mut_ptr());
    let cr_ptr = super::compute::SyncPtr(cr.as_mut_ptr());
    let run_chroma_rows = |cy0: usize, cy1: usize| {
        for cy in cy0..cy1 {
            let r0 = cy * 2;
            let r1 = r0 + 1;
            let y0_off = r0 * width;
            let y1_off = r1 * width;
            let c_off = cy * chroma_width;
            for cx in 0..chroma_width {
                let c_idx = c_off + cx;
                // SAFETY: chroma row bands [cy0..cy1) are disjoint across tasks.
                let (u_in, v_in) = unsafe {
                    (
                        i32::from(*cb_ptr.offset(c_idx)) - 128,
                        i32::from(*cr_ptr.offset(c_idx)) - 128,
                    )
                };
                // Exact limited-range BT.601 -> BT.709 linear matrix (scaled by 1024):
                // Y'709 = Y'601 - 0.118*Cb601 - 0.213*Cr601
                // Cb709 = 1.018*Cb601 + 0.115*Cr601
                // Cr709 = 0.075*Cb601 + 1.029*Cr601
                let y_delta = (-121 * u_in - 218 * v_in + 512) >> 10;
                let cb_out = (128 + ((1042 * u_in + 118 * v_in + 512) >> 10)).clamp(16, 240) as u8;
                let cr_out = (128 + ((77 * u_in + 1054 * v_in + 512) >> 10)).clamp(16, 240) as u8;
                let col0 = cx * 2;
                unsafe {
                    *cb_ptr.offset(c_idx) = cb_out;
                    *cr_ptr.offset(c_idx) = cr_out;
                    for px in [y0_off + col0, y0_off + col0 + 1, y1_off + col0, y1_off + col0 + 1] {
                        let y_val = (i32::from(*y_ptr.offset(px)) + y_delta).clamp(16, 235) as u8;
                        *y_ptr.offset(px) = y_val;
                    }
                }
            }
        }
    };
    if chroma_height >= 16 {
        let band = 8usize;
        let bands = chroma_height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let cy0 = b * band;
            let cy1 = (cy0 + band).min(chroma_height);
            run_chroma_rows(cy0, cy1);
        });
    } else {
        run_chroma_rows(0, chroma_height);
    }
}

/// Turn packed colour into a YUV420p picture.
///
/// The colour is averaged over the four luma samples that share a pair of
/// difference samples, so the difference planes match the luma plane.
pub fn rgb24_to_yuv420p(
    rgb: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if rgb.len() < width * height * 3 {
        return Err("The picture does not hold the colour it needs".into());
    }
    let mut y = vec![0u8; width * height];
    let mut cb = vec![0u8; width * height / 4];
    let mut cr = vec![0u8; width * height / 4];
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let y_ptr = super::compute::SyncPtr(y.as_mut_ptr());
    let cb_ptr = super::compute::SyncPtr(cb.as_mut_ptr());
    let cr_ptr = super::compute::SyncPtr(cr.as_mut_ptr());
    let run_chroma_rows = |cy0: usize, cy1: usize| {
        for cy in cy0..cy1 {
            let r0 = cy * 2;
            let r1 = r0 + 1;
            let y0_off = r0 * width;
            let y1_off = r1 * width;
            let c_off = cy * chroma_width;
            for cx in 0..chroma_width {
                let col0 = cx * 2;
                let mut blue_total = 0i32;
                let mut red_total = 0i32;
                for (y_off, c_add) in [(y0_off, 0usize), (y0_off, 1), (y1_off, 0), (y1_off, 1)] {
                    let px = y_off + col0 + c_add;
                    let at = px * 3;
                    let r = i32::from(rgb[at]);
                    let g = i32::from(rgb[at + 1]);
                    let b = i32::from(rgb[at + 2]);
                    // SAFETY: chroma row bands [cy0..cy1) cover disjoint luma rows [2*cy0..2*cy1).
                    unsafe {
                        *y_ptr.offset(px) = (16 + ((r * 66 + g * 129 + b * 25 + 128) >> 8)) as u8;
                    }
                    blue_total += 112 * b - 38 * r - 74 * g;
                    red_total += 112 * r - 94 * g - 18 * b;
                }
                // SAFETY: chroma row bands [cy0..cy1) are disjoint across tasks.
                unsafe {
                    *cb_ptr.offset(c_off + cx) = (128 + ((blue_total + 512) >> 10)) as u8;
                    *cr_ptr.offset(c_off + cx) = (128 + ((red_total + 512) >> 10)) as u8;
                }
            }
        }
    };
    if chroma_height >= 16 {
        let band = 8usize;
        let bands = chroma_height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let cy0 = b * band;
            let cy1 = (cy0 + band).min(chroma_height);
            run_chroma_rows(cy0, cy1);
        });
    } else {
        run_chroma_rows(0, chroma_height);
    }
    Ok((y, cb, cr))
}

/// Turn packed colour into a BT.709 limited-range YUV420p picture for HD/4K
/// delivery (1080p and 2160p). Uses ITU-R BT.709 matrix coefficients so HD/4K
/// players render exact colours after decoding BT.601 SD DVD sources.
pub fn rgb24_to_yuv420p_bt709(
    rgb: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if rgb.len() < width * height * 3 {
        return Err("The picture does not hold the colour it needs".into());
    }
    let mut y = vec![0u8; width * height];
    let mut cb = vec![0u8; width * height / 4];
    let mut cr = vec![0u8; width * height / 4];
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let y_ptr = super::compute::SyncPtr(y.as_mut_ptr());
    let cb_ptr = super::compute::SyncPtr(cb.as_mut_ptr());
    let cr_ptr = super::compute::SyncPtr(cr.as_mut_ptr());
    let run_chroma_rows = |cy0: usize, cy1: usize| {
        for cy in cy0..cy1 {
            let r0 = cy * 2;
            let r1 = r0 + 1;
            let y0_off = r0 * width;
            let y1_off = r1 * width;
            let c_off = cy * chroma_width;
            for cx in 0..chroma_width {
                let col0 = cx * 2;
                let mut blue_total = 0i32;
                let mut red_total = 0i32;
                for (y_off, c_add) in [(y0_off, 0usize), (y0_off, 1), (y1_off, 0), (y1_off, 1)] {
                    let px = y_off + col0 + c_add;
                    let at = px * 3;
                    let r = i32::from(rgb[at]);
                    let g = i32::from(rgb[at + 1]);
                    let b = i32::from(rgb[at + 2]);
                    // Limited-range ITU-R BT.709: Y in [16..235], Cb/Cr in [16..240].
                    // SAFETY: chroma row bands [cy0..cy1) cover disjoint luma rows [2*cy0..2*cy1).
                    unsafe {
                        *y_ptr.offset(px) =
                            (16 + ((r * 47 + g * 157 + b * 16 + 128) >> 8)).clamp(16, 235) as u8;
                    }
                    blue_total += 112 * b - 26 * r - 86 * g;
                    red_total += 112 * r - 102 * g - 10 * b;
                }
                // SAFETY: chroma row bands [cy0..cy1) are disjoint across tasks.
                unsafe {
                    *cb_ptr.offset(c_off + cx) =
                        (128 + ((blue_total + 512) >> 10)).clamp(16, 240) as u8;
                    *cr_ptr.offset(c_off + cx) =
                        (128 + ((red_total + 512) >> 10)).clamp(16, 240) as u8;
                }
            }
        }
    };
    if chroma_height >= 16 {
        let band = 8usize;
        let bands = chroma_height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let cy0 = b * band;
            let cy1 = (cy0 + band).min(chroma_height);
            run_chroma_rows(cy0, cy1);
        });
    } else {
        run_chroma_rows(0, chroma_height);
    }
    Ok((y, cb, cr))
}

/// Turn a BT.2020 non-constant-luminance limited-range YUV420p picture
/// (UHD / HDR10 / HLG sources) into packed RGB24 without applying a BT.601
/// or BT.709 colour shift.
pub fn yuv420p_bt2020_to_rgb24(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if y.len() < width * height || cb.len() < width * height / 4 || cr.len() < width * height / 4 {
        return Err("The picture does not hold the planes it needs".into());
    }
    let mut out = vec![0u8; width * height * 3];
    let chroma_width = width / 2;
    let convert_band = |y0: usize, dst: &mut [u8]| {
        let rows = dst.len() / (width * 3);
        for local_row in 0..rows {
            let row = y0 + local_row;
            let chroma_row = (row / 2) * chroma_width;
            let y_row = row * width;
            let out_row = &mut dst[local_row * width * 3..(local_row + 1) * width * 3];
            for column in 0..width {
                let chroma = chroma_row + column / 2;
                let luma = i32::from(y[y_row + column]);
                let blue = i32::from(cb[chroma]) - 128;
                let red = i32::from(cr[chroma]) - 128;
                // Limited-range ITU-R BT.2020 NCL (Kr=0.2627, Kg=0.6780, Kb=0.0593):
                // R = 1.16438*(Y-16) + 1.67867*(Cr-128)
                // G = 1.16438*(Y-16) - 0.18733*(Cb-128) - 0.65042*(Cr-128)
                // B = 1.16438*(Y-16) + 2.14177*(Cb-128)
                let luma = (luma - 16) * 298 + 128;
                let r = ((luma + red * 430) >> 8).clamp(0, 255);
                let g = ((luma - blue * 48 - red * 167) >> 8).clamp(0, 255);
                let b = ((luma + blue * 548) >> 8).clamp(0, 255);
                let at = column * 3;
                out_row[at] = r as u8;
                out_row[at + 1] = g as u8;
                out_row[at + 2] = b as u8;
            }
        }
    };
    if height >= 32 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let rows_per_chunk = height.div_ceil(workers).max(16);
        let chunk_bytes = rows_per_chunk * width * 3;
        std::thread::scope(|scope| {
            for (chunk_idx, dst_chunk) in out.chunks_mut(chunk_bytes).enumerate() {
                let y0 = chunk_idx * rows_per_chunk;
                scope.spawn(move || convert_band(y0, dst_chunk));
            }
        });
    } else {
        convert_band(0, &mut out);
    }
    Ok(out)
}

/// Turn packed RGB24 colour into a BT.2020 non-constant-luminance limited-range
/// YUV420p picture for UHD / HDR delivery.
pub fn rgb24_to_yuv420p_bt2020(
    rgb: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if rgb.len() < width * height * 3 {
        return Err("The picture does not hold the colour it needs".into());
    }
    let mut y = vec![0u8; width * height];
    let mut cb = vec![0u8; width * height / 4];
    let mut cr = vec![0u8; width * height / 4];
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let convert_band = |cy0: usize, y_band: &mut [u8], cb_band: &mut [u8], cr_band: &mut [u8]| {
        let band_c_rows = cb_band.len() / chroma_width;
        for local_cy in 0..band_c_rows {
            let cy = cy0 + local_cy;
            let r0 = cy * 2;
            let r1 = r0 + 1;
            let y0_local = local_cy * 2 * width;
            let y1_local = (local_cy * 2 + 1) * width;
            let c_local = local_cy * chroma_width;
            for cx in 0..chroma_width {
                let col0 = cx * 2;
                let mut blue_total = 0i32;
                let mut red_total = 0i32;
                for (src_row, dst_row_off, c_add) in [
                    (r0, y0_local, 0usize),
                    (r0, y0_local, 1),
                    (r1, y1_local, 0),
                    (r1, y1_local, 1),
                ] {
                    let at = (src_row * width + col0 + c_add) * 3;
                    let r = i32::from(rgb[at]);
                    let g = i32::from(rgb[at + 1]);
                    let b = i32::from(rgb[at + 2]);
                    // Limited-range ITU-R BT.2020 NCL (Kr=0.2627, Kg=0.6780, Kb=0.0593):
                    // Y = 16 + (58*R + 149*G + 13*B + 128) >> 8
                    // Cb = 128 + (-31*R - 81*G + 112*B) / 256 (averaged over 4 pixels => >> 10)
                    // Cr = 128 + (112*R - 103*G - 9*B) / 256
                    y_band[dst_row_off + col0 + c_add] =
                        (16 + ((r * 58 + g * 149 + b * 13 + 128) >> 8)).clamp(16, 235) as u8;
                    blue_total += 112 * b - 31 * r - 81 * g;
                    red_total += 112 * r - 103 * g - 9 * b;
                }
                cb_band[c_local + cx] = (128 + ((blue_total + 512) >> 10)).clamp(16, 240) as u8;
                cr_band[c_local + cx] = (128 + ((red_total + 512) >> 10)).clamp(16, 240) as u8;
            }
        }
    };
    if chroma_height >= 16 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let c_rows_per_chunk = chroma_height.div_ceil(workers).max(8);
        let y_chunks = y.chunks_mut(c_rows_per_chunk * 2 * width);
        let cb_chunks = cb.chunks_mut(c_rows_per_chunk * chroma_width);
        let cr_chunks = cr.chunks_mut(c_rows_per_chunk * chroma_width);
        std::thread::scope(|scope| {
            for (chunk_idx, ((y_band, cb_band), cr_band)) in
                y_chunks.zip(cb_chunks).zip(cr_chunks).enumerate()
            {
                let cy0 = chunk_idx * c_rows_per_chunk;
                scope.spawn(move || convert_band(cy0, y_band, cb_band, cr_band));
            }
        });
    } else {
        convert_band(0, &mut y, &mut cb, &mut cr);
    }
    Ok((y, cb, cr))
}

/// Convert planar YUV420p directly into 16-bit RGBA (`0..=65535`) using full
/// floating-point colorimetry (BT.601 / BT.709 / BT.2020, limited or full range),
/// avoiding intermediate 8-bit RGB24 rounding before 16-bit transition compositing.
pub fn yuv420p_to_rgba16(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    matrix_coefficients: u16,
    full_range: bool,
) -> R<Vec<u16>> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if y.len() < width * height || cb.len() < width * height / 4 || cr.len() < width * height / 4 {
        return Err("The picture does not hold the planes it needs".into());
    }
    let (kr, kb) = match matrix_coefficients {
        1 => (0.2126_f64, 0.0722_f64),   // BT.709
        9 => (0.2627_f64, 0.0593_f64),   // BT.2020 NCL
        _ => (0.299_f64, 0.114_f64),     // BT.601
    };
    let kg = 1.0 - kr - kb;
    let r_v = 2.0 * (1.0 - kr);
    let b_u = 2.0 * (1.0 - kb);
    let g_u = -2.0 * kb * (1.0 - kb) / kg;
    let g_v = -2.0 * kr * (1.0 - kr) / kg;

    let mut out = vec![0u16; width * height * 4];
    let chroma_width = width / 2;
    let out_ptr = super::compute::SyncPtr(out.as_mut_ptr());
    let run_rows = |y0: usize, y1: usize| {
        for row in y0..y1 {
            let chroma_row = (row / 2) * chroma_width;
            let y_row = row * width;
            for column in 0..width {
                let chroma = chroma_row + column / 2;
                let (yn, un, vn) = if full_range {
                    (
                        f64::from(y[y_row + column]) / 255.0,
                        (f64::from(cb[chroma]) - 128.0) / 255.0,
                        (f64::from(cr[chroma]) - 128.0) / 255.0,
                    )
                } else {
                    (
                        (f64::from(y[y_row + column]) - 16.0) / 219.0,
                        (f64::from(cb[chroma]) - 128.0) / 224.0,
                        (f64::from(cr[chroma]) - 128.0) / 224.0,
                    )
                };
                let r = ((yn + r_v * vn) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let g = ((yn + g_u * un + g_v * vn) * 65535.0)
                    .round()
                    .clamp(0.0, 65535.0) as u16;
                let b = ((yn + b_u * un) * 65535.0).round().clamp(0.0, 65535.0) as u16;
                let at = (y_row + column) * 4;
                // SAFETY: row ranges [y0..y1) are disjoint across tasks.
                unsafe {
                    *out_ptr.offset(at) = r;
                    *out_ptr.offset(at + 1) = g;
                    *out_ptr.offset(at + 2) = b;
                    *out_ptr.offset(at + 3) = u16::MAX;
                }
            }
        }
    };
    if height >= 32 {
        let band = 16usize;
        let bands = height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(height);
            run_rows(y0, y1);
        });
    } else {
        run_rows(0, height);
    }
    Ok(out)
}

/// Convert 16-bit RGBA (`width * height * 4` `u16` samples) directly into planar
/// YUV420p (BT.601 / BT.709 / BT.2020, limited or full range) with zero intermediate
/// 8-bit RGB24 quantization.
pub fn rgba16_to_yuv420p(
    rgba16: &[u16],
    width: usize,
    height: usize,
    matrix_coefficients: u16,
    full_range: bool,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    if rgba16.len() < width * height * 4 {
        return Err("The 16-bit picture does not hold the RGBA samples it needs".into());
    }
    let (kr, kb) = match matrix_coefficients {
        1 => (0.2126_f64, 0.0722_f64),   // BT.709
        9 => (0.2627_f64, 0.0593_f64),   // BT.2020 NCL
        _ => (0.299_f64, 0.114_f64),     // BT.601
    };
    let kg = 1.0 - kr - kb;
    let inv_u = 0.5 / (1.0 - kb);
    let inv_v = 0.5 / (1.0 - kr);

    let mut y = vec![0u8; width * height];
    let mut cb = vec![0u8; width * height / 4];
    let mut cr = vec![0u8; width * height / 4];
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let y_ptr = super::compute::SyncPtr(y.as_mut_ptr());
    let cb_ptr = super::compute::SyncPtr(cb.as_mut_ptr());
    let cr_ptr = super::compute::SyncPtr(cr.as_mut_ptr());
    let run_chroma_rows = |cy0: usize, cy1: usize| {
        for cy in cy0..cy1 {
            let r0 = cy * 2;
            let r1 = r0 + 1;
            let y0_off = r0 * width;
            let y1_off = r1 * width;
            let c_off = cy * chroma_width;
            for cx in 0..chroma_width {
                let col0 = cx * 2;
                let mut u_sum = 0.0_f64;
                let mut v_sum = 0.0_f64;
                for (y_off, c_add) in [(y0_off, 0usize), (y0_off, 1), (y1_off, 0), (y1_off, 1)] {
                    let px = y_off + col0 + c_add;
                    let at = px * 4;
                    let r = f64::from(rgba16[at]) / 65535.0;
                    let g = f64::from(rgba16[at + 1]) / 65535.0;
                    let b = f64::from(rgba16[at + 2]) / 65535.0;
                    let yn = kr * r + kg * g + kb * b;
                    let y8 = if full_range {
                        (yn * 255.0).round().clamp(0.0, 255.0) as u8
                    } else {
                        (16.0 + yn * 219.0).round().clamp(16.0, 235.0) as u8
                    };
                    // SAFETY: chroma row bands cover disjoint luma rows [2*cy0..2*cy1).
                    unsafe {
                        *y_ptr.offset(px) = y8;
                    }
                    u_sum += (b - yn) * inv_u;
                    v_sum += (r - yn) * inv_v;
                }
                let u_avg = u_sum * 0.25;
                let v_avg = v_sum * 0.25;
                let (cb8, cr8) = if full_range {
                    (
                        (128.0 + u_avg * 255.0).round().clamp(0.0, 255.0) as u8,
                        (128.0 + v_avg * 255.0).round().clamp(0.0, 255.0) as u8,
                    )
                } else {
                    (
                        (128.0 + u_avg * 224.0).round().clamp(16.0, 240.0) as u8,
                        (128.0 + v_avg * 224.0).round().clamp(16.0, 240.0) as u8,
                    )
                };
                // SAFETY: chroma row bands [cy0..cy1) are disjoint across tasks.
                unsafe {
                    *cb_ptr.offset(c_off + cx) = cb8;
                    *cr_ptr.offset(c_off + cx) = cr8;
                }
            }
        }
    };
    if chroma_height >= 16 {
        let band = 8usize;
        let bands = chroma_height.div_ceil(band);
        super::compute::parallel_for(bands, |b| {
            let cy0 = b * band;
            let cy1 = (cy0 + band).min(chroma_height);
            run_chroma_rows(cy0, cy1);
        });
    } else {
        run_chroma_rows(0, chroma_height);
    }
    Ok((y, cb, cr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturated_primary_colours_keep_the_full_chroma_range() {
        for rgb in [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]] {
            let (y, cb, cr) = rgb24_to_yuv420p(&rgb.repeat(4), 2, 2).unwrap();
            let pixels = yuv420p_to_rgb24(&y, &cb, &cr, 2, 2).unwrap();
            assert!(pixels.iter().zip(rgb.repeat(4)).all(|(x, y)| x.abs_diff(y) <= 2));
        }
    }

    #[test]
    fn a_grey_picture_stays_grey() {
        let width = 4;
        let height = 4;
        let y = vec![128u8; width * height];
        let cb = vec![128u8; width * height / 4];
        let cr = vec![128u8; width * height / 4];
        let rgb = yuv420p_to_rgb24(&y, &cb, &cr, width, height).expect("colour");
        assert_eq!(rgb.len(), width * height * 3);
        for pixel in rgb.chunks(3) {
            assert_eq!(pixel[0], pixel[1]);
            assert_eq!(pixel[1], pixel[2]);
        }
    }

    #[test]
    fn bt2020_safe_parallel_conversion_round_trips_cleanly() {
        for (w, h) in [(8usize, 8usize), (64usize, 48usize)] {
            let mut rgb = Vec::with_capacity(w * h * 3);
            for row in 0..h {
                for col in 0..w {
                    // Use 2x2-block-uniform colours so 4:2:0 chroma subsampling is exact.
                    let bx = col / 2;
                    let by = row / 2;
                    let bw = (w / 2).max(1);
                    let bh = (h / 2).max(1);
                    rgb.push(((bx * 255) / bw) as u8);
                    rgb.push(((by * 255) / bh) as u8);
                    rgb.push((((bx + by) * 200) / (bw + bh)) as u8);
                }
            }
            let (y, cb, cr) = rgb24_to_yuv420p_bt2020(&rgb, w, h).expect("bt2020 encode");
            let back = yuv420p_bt2020_to_rgb24(&y, &cb, &cr, w, h).expect("bt2020 decode");
            assert_eq!(back.len(), rgb.len());
            let max_diff = rgb
                .iter()
                .zip(back.iter())
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 3,
                "bt2020 round-trip diff too large ({w}x{h}): {max_diff}"
            );
        }
    }

    #[test]
    fn a_colour_picture_keeps_its_colour() {
        let width = 2;
        let height = 2;
        let y = vec![128u8; width * height];
        let cb = vec![110u8; width * height / 4];
        let cr = vec![150u8; width * height / 4];
        let rgb = yuv420p_to_rgb24(&y, &cb, &cr, width, height).expect("colour");
        assert!(rgb[0] > rgb[2], "the picture should be warm, got {rgb:?}");
    }

    #[test]
    fn a_picture_goes_back_to_what_it_was() {
        let width = 4;
        let height = 4;
        let y = vec![120u8; width * height];
        let cb = vec![128u8; width * height / 4];
        let cr = vec![128u8; width * height / 4];
        let rgb = yuv420p_to_rgb24(&y, &cb, &cr, width, height).expect("colour");
        let (back_y, back_cb, back_cr) = rgb24_to_yuv420p(&rgb, width, height).expect("planes");
        // The trip through colour rounds the samples, so the picture comes
        // back close to what it was rather than exactly what it was.
        let close = |back: &[u8], was: &[u8]| {
            assert_eq!(back.len(), was.len());
            for (a, b) in back.iter().zip(was) {
                assert!(a.abs_diff(*b) <= 2, "{back:?} is not close to {was:?}");
            }
        };
        close(&back_y, &y);
        close(&back_cb, &cb);
        close(&back_cr, &cr);
    }

    #[test]
    fn bt709_preserves_black_white_and_uses_hd_luma_weights() {
        let (wy, wcb, wcr) = rgb24_to_yuv420p_bt709(&[255, 255, 255].repeat(4), 2, 2).unwrap();
        assert_eq!(wy, [235; 4]);
        assert_eq!(wcb, [128]);
        assert_eq!(wcr, [128]);
        let (by, bcb, bcr) = rgb24_to_yuv420p_bt709(&[0, 0, 0].repeat(4), 2, 2).unwrap();
        assert_eq!(by, [16; 4]);
        assert_eq!(bcb, [128]);
        assert_eq!(bcr, [128]);
        // Pure red has lower luma in BT.709 (~63) than in BT.601 (~82).
        let (ry709, _, _) = rgb24_to_yuv420p_bt709(&[255, 0, 0].repeat(4), 2, 2).unwrap();
        let (ry601, _, _) = rgb24_to_yuv420p(&[255, 0, 0].repeat(4), 2, 2).unwrap();
        assert!((ry709[0] as i32 - 63).abs() <= 1, "got {}", ry709[0]);
        assert!(ry709[0] + 15 < ry601[0]);
    }

    #[test]
    fn bt709_round_trips_saturated_primaries() {
        for rgb in [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]] {
            let (y, cb, cr) = rgb24_to_yuv420p_bt709(&rgb.repeat(4), 2, 2).unwrap();
            let back = yuv420p_bt709_to_rgb24(&y, &cb, &cr, 2, 2).unwrap();
            assert!(
                back.iter().zip(rgb.repeat(4)).all(|(a, b)| a.abs_diff(b) <= 3),
                "bt709 roundtrip mismatch for {rgb:?}: got {back:?}"
            );
        }
    }

    #[test]
    fn bt601_to_bt709_matches_rgb_conversion() {
        for rgb in [[220, 40, 40], [40, 210, 50], [40, 60, 220], [180, 180, 180]] {
            let (mut y, mut cb, mut cr) = rgb24_to_yuv420p(&rgb.repeat(4), 2, 2).unwrap();
            bt601_to_bt709_yuv420p(&mut y, &mut cb, &mut cr, 2, 2);
            let (ref_y, ref_cb, ref_cr) = rgb24_to_yuv420p_bt709(&rgb.repeat(4), 2, 2).unwrap();
            assert!(y[0].abs_diff(ref_y[0]) <= 2, "Y mismatch for {rgb:?}: {} vs {}", y[0], ref_y[0]);
            assert!(cb[0].abs_diff(ref_cb[0]) <= 2, "Cb mismatch for {rgb:?}: {} vs {}", cb[0], ref_cb[0]);
            assert!(cr[0].abs_diff(ref_cr[0]) <= 2, "Cr mismatch for {rgb:?}: {} vs {}", cr[0], ref_cr[0]);
        }
    }
}
