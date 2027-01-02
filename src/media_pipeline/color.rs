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
            if subsampling_x { width.div_ceil(2) } else { width },
            if subsampling_y { height.div_ceil(2) } else { height },
        )
    };
    let chroma = cw
        .checked_mul(ch)
        .ok_or("YUV chroma dimensions overflow")?;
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

