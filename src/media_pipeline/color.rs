//! Owned conversion between YUV420p planes and packed colour.

type R<T> = Result<T, String>;

fn transfer_decode(value: f64, transfer: u16) -> f64 {
    let x = value.clamp(0.0, 1.0);
    match transfer {
        // SMPTE ST 2084, normalized to the 10,000-nit reference.
        16 => {
            let p = x.powf(1.0 / (2523.0 / 32.0));
            let denom = ((2413.0 / 128.0) - (2392.0 / 128.0) * p).max(1e-12);
            ((p - 3424.0 / 4096.0).max(0.0) / denom).powf(1.0 / (2610.0 / 16384.0))
        }
        // ARIB STD-B67 system gamma is intentionally not applied here:
        // constant-luminance conversion uses the scene-linear transfer.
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
}

fn transfer_encode(value: f64, transfer: u16) -> f64 {
    let x = value.clamp(0.0, 1.0);
    match transfer {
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
        _ => {
            if x < 0.018 {
                4.5 * x
            } else {
                1.099 * x.powf(0.45) - 0.099
            }
        }
    }
}

/// Decode an H.273 YCbCr (4:0:0, 4:2:0, 4:2:2, or 4:4:4) picture at 8..=16-bit
/// native depth into RGB code values expanded to 16 bits.
/// Values remain transfer encoded; transfer is used only by constant-luminance
/// BT.2020, whose green component must be solved in linear light.
#[allow(clippy::too_many_arguments)]
pub fn yuv_planar_matrix_to_rgb16<T: Copy + Into<u16>>(
    y: &[T],
    u: &[T],
    v: &[T],
    width: usize,
    height: usize,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
    depth: u8,
    matrix: u16,
    full_range: bool,
    transfer: Option<u16>,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if width == 0 || height == 0 || !(8..=16).contains(&depth) {
        return Err("invalid YUV picture dimensions or sample depth".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("YUV picture dimensions overflow")?;
    let (cw, ch) = if mono_chrome {
        (0usize, 0usize)
    } else {
        (
            if subsampling_x {
                width.div_ceil(2)
            } else {
                width
            },
            if subsampling_y {
                height.div_ceil(2)
            } else {
                height
            },
        )
    };
    let chroma = cw.checked_mul(ch).ok_or("YUV chroma dimensions overflow")?;
    if y.len() < count || (!mono_chrome && (u.len() < chroma || v.len() < chroma)) {
        return Err("The picture does not hold the planes it needs".into());
    }
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),      // BT.709
        4 => (0.30, 0.11),          // FCC
        5 | 6 => (0.299, 0.114),    // BT.470BG / SMPTE 170M
        7 => (0.212, 0.087),        // SMPTE 240M
        9 | 10 => (0.2627, 0.0593), // BT.2020 NCL / CL
        0 | 8 => (0.0, 0.0),        // GBR / YCgCo handled below
        _ => return Err(format!("unsupported H.273 matrix coefficient {matrix}")),
    };
    if matrix == 10 && transfer.is_some_and(|t| !matches!(t, 1 | 6 | 14 | 15 | 16 | 18)) {
        return Err("unsupported transfer characteristic for BT.2020 constant luminance".into());
    }
    let max = ((1u32 << depth) - 1) as f64;
    let scale = (1u32 << (depth - 8)) as f64;
    let y_min = if full_range { 0.0 } else { 16.0 * scale };
    let y_span = if full_range { max } else { 219.0 * scale };
    let c_mid = (1u32 << (depth - 1)) as f64;
    let c_span = if full_range { max } else { 224.0 * scale };
    let encode = |value: f64| (value.clamp(0.0, 1.0) * 65535.0).round() as u16;
    let copy_plane = |plane: &[T], len: usize| -> R<Vec<u16>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| "picture allocation failed")?;
        values.extend(plane[..len].iter().copied().map(Into::into));
        Ok(values)
    };
    let y_samples = copy_plane(y, count)?;
    let u_samples = if mono_chrome {
        Vec::new()
    } else {
        copy_plane(u, chroma)?
    };
    let v_samples = if mono_chrome {
        Vec::new()
    } else {
        copy_plane(v, chroma)?
    };
    if y_samples
        .iter()
        .chain(&u_samples)
        .chain(&v_samples)
        .any(|&sample| f64::from(sample) > max)
    {
        return Err("YUV420 sample exceeds declared bit depth".into());
    }
    let allocate = || -> R<Vec<u16>> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| "RGB picture allocation failed")?;
        values.resize(count, 0);
        Ok(values)
    };
    let mut red = allocate()?;
    let mut green = allocate()?;
    let mut blue = allocate()?;
    let transfer = transfer.unwrap_or(14);
    let sx_shift = usize::from(subsampling_x);
    let sy_shift = usize::from(subsampling_y);
    let convert = |first_row: usize, r_band: &mut [u16], g_band: &mut [u16], b_band: &mut [u16]| {
        for (local_row, ((r_row, g_row), b_row)) in r_band
            .chunks_exact_mut(width)
            .zip(g_band.chunks_exact_mut(width))
            .zip(b_band.chunks_exact_mut(width))
            .enumerate()
        {
            let row = first_row + local_row;
            for col in 0..width {
                let yy = f64::from(y_samples[row * width + col]);
                let (uu, vv) = if mono_chrome {
                    (c_mid, c_mid)
                } else {
                    let ci = (row >> sy_shift) * cw + (col >> sx_shift);
                    (f64::from(u_samples[ci]), f64::from(v_samples[ci]))
                };
                let yn = (yy - y_min) / y_span;
                let cb = (uu - c_mid) / c_span;
                let cr = (vv - c_mid) / c_span;
                let (r, g, b) = if mono_chrome {
                    (yn, yn, yn)
                } else {
                    match matrix {
                        0 => ((vv - y_min) / y_span, yn, (uu - y_min) / y_span),
                        8 => (yn - cb + cr, yn + cb, yn - cb - cr),
                        10 => {
                            let r = yn + cr * if cr <= 0.0 { 1.7184 } else { 0.9936 };
                            let b = yn + cb * if cb <= 0.0 { 1.9404 } else { 1.5816 };
                            let g_linear = (transfer_decode(yn, transfer)
                                - kr * transfer_decode(r, transfer)
                                - kb * transfer_decode(b, transfer))
                                / (1.0 - kr - kb);
                            (r, transfer_encode(g_linear, transfer), b)
                        }
                        _ => {
                            let kg = 1.0 - kr - kb;
                            let r = yn + 2.0 * (1.0 - kr) * cr;
                            let b = yn + 2.0 * (1.0 - kb) * cb;
                            let g = yn
                                - 2.0 * kb * (1.0 - kb) / kg * cb
                                - 2.0 * kr * (1.0 - kr) / kg * cr;
                            (r, g, b)
                        }
                    }
                };
                r_row[col] = encode(r);
                g_row[col] = encode(g);
                b_row[col] = encode(b);
            }
        }
    };
    if height >= 32 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(height / 16)
            .max(1);
        let rows = height.div_ceil(workers).div_ceil(2) * 2;
        let pixels_per_band = rows
            .checked_mul(width)
            .ok_or("picture dimensions overflow")?;
        std::thread::scope(|scope| -> R<()> {
            let mut handles = Vec::new();
            for (i, ((r_band, g_band), b_band)) in red
                .chunks_mut(pixels_per_band)
                .zip(green.chunks_mut(pixels_per_band))
                .zip(blue.chunks_mut(pixels_per_band))
                .enumerate()
            {
                let first_row = i * rows;
                let handle = std::thread::Builder::new()
                    .spawn_scoped(scope, move || convert(first_row, r_band, g_band, b_band))
                    .map_err(|_| "colour worker launch failed")?;
                handles.push(handle);
            }
            for handle in handles {
                handle.join().map_err(|_| "colour worker panicked")?;
            }
            Ok(())
        })?;
    } else {
        convert(0, &mut red, &mut green, &mut blue);
    }
    Ok((red, green, blue))
}

/// Decode an H.273 YCbCr (4:0:0, 4:2:0, 4:2:2, or 4:4:4) picture at 8..=16-bit
/// native depth into packed RGB24.
#[allow(clippy::too_many_arguments)]
pub fn yuv_planar_matrix_to_rgb24<T: Copy + Into<u16>>(
    y: &[T],
    cb: &[T],
    cr: &[T],
    width: usize,
    height: usize,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
    depth: u8,
    matrix_coefficients: u16,
    full_range: bool,
) -> R<Vec<u8>> {
    let (r, g, b) = yuv_planar_matrix_to_rgb16(
        y,
        cb,
        cr,
        width,
        height,
        subsampling_x,
        subsampling_y,
        mono_chrome,
        depth,
        matrix_coefficients,
        full_range,
        None,
    )?;
    let len = r
        .len()
        .checked_mul(3)
        .ok_or("RGB picture dimensions overflow")?;
    let mut out = Vec::with_capacity(len);
    for i in 0..r.len() {
        out.extend_from_slice(&[
            ((u32::from(r[i]) * 255 + 32767) / 65535) as u8,
            ((u32::from(g[i]) * 255 + 32767) / 65535) as u8,
            ((u32::from(b[i]) * 255 + 32767) / 65535) as u8,
        ]);
    }
    Ok(out)
}

/// Decode an H.273 YCbCr 4:2:0 picture into RGB code values expanded to 16 bits.
/// Values remain transfer encoded; transfer is used only by constant-luminance
/// BT.2020, whose green component must be solved in linear light.
pub fn yuv420p_matrix_to_rgb16<T: Copy + Into<u16>>(
    y: &[T],
    u: &[T],
    v: &[T],
    width: usize,
    height: usize,
    depth: u8,
    matrix: u16,
    full_range: bool,
    transfer: Option<u16>,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 || !(8..=16).contains(&depth)
    {
        return Err("invalid YUV420 picture dimensions or sample depth".into());
    }
    yuv_planar_matrix_to_rgb16(
        y, u, v, width, height, true, true, false, depth, matrix, full_range, transfer,
    )
}

pub fn yuv420p_matrix_to_rgb24(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    matrix_coefficients: u16,
    full_range: bool,
) -> R<Vec<u8>> {
    let (r, g, b) = yuv420p_matrix_to_rgb16(
        y,
        cb,
        cr,
        width,
        height,
        8,
        matrix_coefficients,
        full_range,
        None,
    )?;
    let len = r
        .len()
        .checked_mul(3)
        .ok_or("RGB picture dimensions overflow")?;
    let mut out = Vec::with_capacity(len);
    for i in 0..r.len() {
        out.extend_from_slice(&[
            ((u32::from(r[i]) * 255 + 32767) / 65535) as u8,
            ((u32::from(g[i]) * 255 + 32767) / 65535) as u8,
            ((u32::from(b[i]) * 255 + 32767) / 65535) as u8,
        ]);
    }
    Ok(out)
}

pub fn yuv420p_to_rgb24(y: &[u8], cb: &[u8], cr: &[u8], width: usize, height: usize) -> R<Vec<u8>> {
    yuv420p_matrix_to_rgb24(y, cb, cr, width, height, 6, false)
}

pub fn yuv420p_bt709_to_rgb24(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
) -> R<Vec<u8>> {
    yuv420p_matrix_to_rgb24(y, cb, cr, width, height, 1, false)
}
pub fn bt601_to_bt709_yuv420p(
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    width: usize,
    height: usize,
) {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return;
    }
    let Some(count) = width.checked_mul(height) else {
        return;
    };
    if y.len() < count || cb.len() < count / 4 || cr.len() < count / 4 {
        return;
    }
    let chroma_width = width / 2;
    // Pair each chroma row with its own two luma rows. No output aliases.
    for (y_rows, (u_row, v_row)) in y[..count].chunks_exact_mut(width * 2).zip(
        cb[..count / 4]
            .chunks_exact_mut(chroma_width)
            .zip(cr[..count / 4].chunks_exact_mut(chroma_width)),
    ) {
        for cx in 0..chroma_width {
            let u_in = i32::from(u_row[cx]) - 128;
            let v_in = i32::from(v_row[cx]) - 128;
            let y_delta = (-121 * u_in - 218 * v_in + 512) >> 10;
            u_row[cx] = (128 + ((1042 * u_in + 118 * v_in + 512) >> 10)).clamp(16, 240) as u8;
            v_row[cx] = (128 + ((77 * u_in + 1054 * v_in + 512) >> 10)).clamp(16, 240) as u8;
            for px in [2 * cx, 2 * cx + 1, width + 2 * cx, width + 2 * cx + 1] {
                y_rows[px] = (i32::from(y_rows[px]) + y_delta).clamp(16, 235) as u8;
            }
        }
    }
}

/// Turn packed colour into a YUV420p picture.
///
/// The colour is averaged over the four luma samples that share a pair of
/// difference samples, so the difference planes match the luma plane.
fn rgb24_to_yuv420p_matrix(
    rgb: &[u8],
    width: usize,
    height: usize,
    matrix: u16,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("A planar picture requires positive even dimensions".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("picture dimensions overflow")?;
    let bytes = count.checked_mul(3).ok_or("picture dimensions overflow")?;
    if rgb.len() < bytes {
        return Err("The picture does not hold the colour it needs".into());
    }
    let (yr, yg, yb, ur, ug, ub, vr, vg, vb) = match matrix {
        1 => (47, 157, 16, -26, -86, 112, 112, -102, -10),
        6 => (66, 129, 25, -38, -74, 112, 112, -94, -18),
        _ => return Err("unsupported RGB to YUV matrix".into()),
    };
    let mut y = vec![0u8; count];
    let mut cb = vec![0u8; count / 4];
    let mut cr = vec![0u8; count / 4];
    let cw = width / 2;
    let convert_band = |cy0: usize, y_band: &mut [u8], cb_band: &mut [u8], cr_band: &mut [u8]| {
        for (local_cy, (u_row, v_row)) in cb_band
            .chunks_exact_mut(cw)
            .zip(cr_band.chunks_exact_mut(cw))
            .enumerate()
        {
            let cy = cy0 + local_cy;
            let y_rows = &mut y_band[local_cy * width * 2..(local_cy + 1) * width * 2];
            for cx in 0..cw {
                let mut u_total = 0;
                let mut v_total = 0;
                for px in [2 * cx, 2 * cx + 1, width + 2 * cx, width + 2 * cx + 1] {
                    let at = (cy * width * 2 + px) * 3;
                    let r = i32::from(rgb[at]);
                    let g = i32::from(rgb[at + 1]);
                    let b = i32::from(rgb[at + 2]);
                    y_rows[px] =
                        (16 + ((r * yr + g * yg + b * yb + 128) >> 8)).clamp(16, 235) as u8;
                    u_total += ur * r + ug * g + ub * b;
                    v_total += vr * r + vg * g + vb * b;
                }
                u_row[cx] = (128 + ((u_total + 512) >> 10)).clamp(16, 240) as u8;
                v_row[cx] = (128 + ((v_total + 512) >> 10)).clamp(16, 240) as u8;
            }
        }
    };
    if height >= 32 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);
        let rows = (height / 2).div_ceil(workers).max(8);
        std::thread::scope(|scope| {
            for (i, ((y_band, cb_band), cr_band)) in y
                .chunks_mut(rows * width * 2)
                .zip(cb.chunks_mut(rows * cw))
                .zip(cr.chunks_mut(rows * cw))
                .enumerate()
            {
                scope.spawn(move || convert_band(i * rows, y_band, cb_band, cr_band));
            }
        });
    } else {
        convert_band(0, &mut y, &mut cb, &mut cr);
    }
    Ok((y, cb, cr))
}

pub fn rgb24_to_yuv420p(rgb: &[u8], width: usize, height: usize) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    rgb24_to_yuv420p_matrix(rgb, width, height, 6)
}

pub fn rgb24_to_yuv420p_bt709(
    rgb: &[u8],
    width: usize,
    height: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    rgb24_to_yuv420p_matrix(rgb, width, height, 1)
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
    yuv420p_matrix_to_rgb24(y, cb, cr, width, height, 9, false)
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
    let count = width
        .checked_mul(height)
        .ok_or("picture dimensions overflow")?;
    let bytes = count.checked_mul(3).ok_or("picture dimensions overflow")?;
    if rgb.len() < bytes {
        return Err("The picture does not hold the colour it needs".into());
    }
    let mut y = vec![0u8; count];
    let mut cb = vec![0u8; count / 4];
    let mut cr = vec![0u8; count / 4];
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_ten_is_distinct_and_high_depth_is_preserved() {
        let y = [512u16; 4];
        let u = [700u16];
        let v = [200u16];
        let ncl = yuv420p_matrix_to_rgb16(&y, &u, &v, 2, 2, 10, 9, false, Some(14)).unwrap();
        let cl = yuv420p_matrix_to_rgb16(&y, &u, &v, 2, 2, 10, 10, false, Some(14)).unwrap();
        assert_ne!(ncl, cl);
        assert!(cl.2[0] > 0);
        assert!(yuv420p_matrix_to_rgb16(&y, &u, &v, 2, 2, 10, 2, false, None).is_err());
        assert!(yuv420p_matrix_to_rgb16(&[1024u16; 4], &u, &v, 2, 2, 10, 9, false, None).is_err());
    }

    #[test]
    fn deep_parallel_bands_match_single_block() {
        let width = 64;
        let height = 48;
        let y = vec![512u16; width * height];
        let u = vec![700u16; width * height / 4];
        let v = vec![200u16; width * height / 4];
        let many =
            yuv420p_matrix_to_rgb16(&y, &u, &v, width, height, 10, 10, false, Some(14)).unwrap();
        let one = yuv420p_matrix_to_rgb16(
            &[512u16; 4],
            &[700u16],
            &[200u16],
            2,
            2,
            10,
            10,
            false,
            Some(14),
        )
        .unwrap();
        assert!(many.0.iter().all(|&value| value == one.0[0]));
        assert!(many.1.iter().all(|&value| value == one.1[0]));
        assert!(many.2.iter().all(|&value| value == one.2[0]));
    }

    #[test]
    fn saturated_primary_colours_keep_the_full_chroma_range() {
        for rgb in [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]] {
            let (y, cb, cr) = rgb24_to_yuv420p(&rgb.repeat(4), 2, 2).unwrap();
            let pixels = yuv420p_to_rgb24(&y, &cb, &cr, 2, 2).unwrap();
            assert!(pixels
                .iter()
                .zip(rgb.repeat(4))
                .all(|(x, y)| x.abs_diff(y) <= 2));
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
                back.iter()
                    .zip(rgb.repeat(4))
                    .all(|(a, b)| a.abs_diff(b) <= 3),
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
            assert!(
                y[0].abs_diff(ref_y[0]) <= 2,
                "Y mismatch for {rgb:?}: {} vs {}",
                y[0],
                ref_y[0]
            );
            assert!(
                cb[0].abs_diff(ref_cb[0]) <= 2,
                "Cb mismatch for {rgb:?}: {} vs {}",
                cb[0],
                ref_cb[0]
            );
            assert!(
                cr[0].abs_diff(ref_cr[0]) <= 2,
                "Cr mismatch for {rgb:?}: {} vs {}",
                cr[0],
                ref_cr[0]
            );
        }
    }

    #[test]
    fn yuv420p_matrix_to_rgb24_handles_bt709_bt601_bt2020_and_full_range() {
        // #20C040 (32, 192, 64) limited-range BT.709 round-trip must not suffer BT.601 shift.
        let sample = [32u8, 192, 64].repeat(4);
        let (y709, cb709, cr709) = rgb24_to_yuv420p_bt709(&sample, 2, 2).unwrap();
        let dec709 = yuv420p_matrix_to_rgb24(&y709, &cb709, &cr709, 2, 2, 1, false).unwrap();
        for (a, b) in dec709.iter().zip(&sample) {
            assert!(
                a.abs_diff(*b) <= 2,
                "BT.709 limited mismatch: {dec709:?} vs {sample:?}"
            );
        }

        // Limited-range BT.601 round-trip.
        let (y601, cb601, cr601) = rgb24_to_yuv420p(&sample, 2, 2).unwrap();
        let dec601 = yuv420p_matrix_to_rgb24(&y601, &cb601, &cr601, 2, 2, 6, false).unwrap();
        for (a, b) in dec601.iter().zip(&sample) {
            assert!(
                a.abs_diff(*b) <= 2,
                "BT.601 limited mismatch: {dec601:?} vs {sample:?}"
            );
        }

        // Full-range BT.709: black (0,128,128) -> (0,0,0), white (255,128,128) -> (255,255,255),
        // and #20C040 full-range Y=149, Cb=82, Cr=54.
        let black_full = yuv420p_matrix_to_rgb24(&[0; 4], &[128], &[128], 2, 2, 1, true).unwrap();
        assert_eq!(black_full, [0u8, 0, 0].repeat(4));
        let white_full = yuv420p_matrix_to_rgb24(&[255; 4], &[128], &[128], 2, 2, 1, true).unwrap();
        assert_eq!(white_full, [255u8, 255, 255].repeat(4));
        let mid_full = yuv420p_matrix_to_rgb24(&[149; 4], &[82], &[54], 2, 2, 1, true).unwrap();
        for (a, b) in mid_full.iter().zip(&sample) {
            assert!(
                a.abs_diff(*b) <= 2,
                "BT.709 full mismatch: {mid_full:?} vs {sample:?}"
            );
        }

        // Limited-range BT.2020 preserves neutral black/white endpoints accurately.
        let black_2020 = yuv420p_matrix_to_rgb24(&[16; 4], &[128], &[128], 2, 2, 9, false).unwrap();
        assert_eq!(black_2020, [0u8, 0, 0].repeat(4));
        let white_2020 =
            yuv420p_matrix_to_rgb24(&[235; 4], &[128], &[128], 2, 2, 9, false).unwrap();
        assert_eq!(white_2020, [255u8, 255, 255].repeat(4));
    }

    #[test]
    fn bt2020_constant_luminance_pq_superwhite_never_corrupts_green_to_black() {
        // Super-white limited-range 10-bit PQ Y=980 with high Cr=960 pushes R' above 1.0
        // before clamping; transfer_decode must clamp safely instead of yielding NaN -> 0.
        let (r, g, b) = yuv420p_matrix_to_rgb16(
            &[980u16; 4],
            &[512u16],
            &[960u16],
            2,
            2,
            10,
            10,
            false,
            Some(16),
        )
        .unwrap();
        assert_eq!(r, vec![65535; 4]);
        assert!(
            g.iter().all(|&v| v > 60_000),
            "expected bright green on super-white PQ CL pixel, got {g:?}"
        );
        assert!(
            b.iter().all(|&v| v > 60_000),
            "expected bright blue on super-white PQ CL pixel, got {b:?}"
        );
    }
}
