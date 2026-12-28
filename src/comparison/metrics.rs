/// Per-channel picture difference statistics.
#[derive(Clone, Copy)]
struct ChannelMetrics {
    mean_delta: f64,
    rmse: f64,
}

/// The quality metrics one frame pair carries.
#[derive(Clone, Copy)]
struct FrameMetrics {
    mse: f64,
    rmse: f64,
    psnr_db: Option<f64>,
    identical: bool,
    ssim: f64,
    mae: f64,
    max_delta: u32,
    channels: [ChannelMetrics; 4],
    peak_sample: u16,
    alpha: bool,
    changed_pixels: usize,
    worst_pixel: (usize, usize),
}
fn metrics_json(metrics: &FrameMetrics, index: usize) -> Value {
    let psnr = match metrics.psnr_db {
        Some(value) => json!(value),
        None => Value::Null,
    };
    json!({
        "index": index,
        "mse": metrics.mse,
        "rmse": metrics.rmse,
        "psnr_db": psnr,
        "identical": metrics.identical,
        "ssim": metrics.ssim,
        "mae": metrics.mae,
        "max_delta": metrics.max_delta,
        "max_delta_u16": metrics.peak_sample, "changed_pixels":metrics.changed_pixels,
        "worst_pixel": metrics.worst_pixel, "alpha_included":metrics.alpha,
        "channels": {
            "red": {"mean_delta": metrics.channels[0].mean_delta, "rmse": metrics.channels[0].rmse},
            "green": {"mean_delta": metrics.channels[1].mean_delta, "rmse": metrics.channels[1].rmse},
            "blue": {"mean_delta": metrics.channels[2].mean_delta, "rmse": metrics.channels[2].rmse},
            "alpha":{"mean_delta": metrics.channels[3].mean_delta, "rmse": metrics.channels[3].rmse},
        }
    })
}

fn ssim_working_bytes(width: usize, height: usize) -> R<u64> {
    let planes = if width < 11 || height < 11 {
        2u64
    } else {
        SSIM_PEAK_PLANES
    };
    (width as u64)
        .checked_mul(height as u64)
        .and_then(|p| p.checked_mul(std::mem::size_of::<f64>() as u64))
        .and_then(|b| b.checked_mul(planes))
        .ok_or_else(|| "SSIM working buffer size overflows".to_string())
}

fn luma_weights(color_matrix: Option<u8>) -> (f64, f64, f64) {
    match color_matrix {
        Some(1) => (0.2126, 0.7152, 0.0722),       // BT.709
        Some(4) => (0.30, 0.59, 0.11),             // FCC
        Some(7) => (0.212, 0.701, 0.087),          // SMPTE 240M
        Some(9 | 10) => (0.2627, 0.6780, 0.0593),  // BT.2020
        _ => (0.299, 0.587, 0.114),                // BT.601 / RGB still default
    }
}

fn luma_plane(frame: &Frame, budget: &BudgetGuard, parallel_rows: bool) -> R<Vec<f64>> {
    let width = frame.width;
    let height = frame.height;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "SSIM luma plane dimensions overflow".to_string())?;
    let (kr, kg, kb) = luma_weights(frame.color_matrix);
    let mut out = budget.alloc_f64(pixels, "SSIM luma plane")?;
    rows_mut(&mut out, width, parallel_rows, |y, row| {
        for (x, value) in row.iter_mut().enumerate() {
            let [r, g, b, _] = frame.sample(y * width + x);
            *value = kr * (r as f64 / 257.0)
                + kg * (g as f64 / 257.0)
                + kb * (b as f64 / 257.0);
        }
    })?;
    Ok(out)
}

fn gaussian_kernel() -> [f64; 11] {
    let sigma = 1.5f64;
    let mut kernel = [0f64; 11];
    let mut sum = 0.0;
    for (i, entry) in kernel.iter_mut().enumerate() {
        let x = i as f64 - 5.0;
        *entry = (-(x * x) / (2.0 * sigma * sigma)).exp();
        sum += *entry;
    }
    for entry in kernel.iter_mut() {
        *entry /= sum;
    }
    kernel
}

fn filter_plane(
    src: &[f64],
    dst: &mut [f64],
    kernel: &[f64],
    width: usize,
    height: usize,
    parallel: bool,
    vertical: bool,
) -> R<()> {
    let radius = (kernel.len() / 2) as isize;
    rows_mut(dst, width, parallel, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let mut value = 0.0;
            for (tap, weight) in kernel.iter().enumerate() {
                let shift = tap as isize - radius;
                let (sx, sy) = if vertical {
                    (x, y.wrapping_add_signed(shift))
                } else {
                    (x.wrapping_add_signed(shift), y)
                };
                if sx < width && sy < height {
                    value += weight * src[sy * width + sx];
                }
            }
            *out = value;
        }
    })
}
fn convolve_separable_into(
    plane: &[f64],
    horizontal: &mut [f64],
    vertical: &mut [f64],
    kernel: &[f64],
    width: usize,
    height: usize,
    parallel_rows: bool,
) -> R<()> {
    filter_plane(
        plane,
        horizontal,
        kernel,
        width,
        height,
        parallel_rows,
        false,
    )?;
    filter_plane(
        horizontal,
        vertical,
        kernel,
        width,
        height,
        parallel_rows,
        true,
    )
}

fn convolve_separable_in_place(
    plane: &mut [f64],
    horizontal: &mut [f64],
    kernel: &[f64],
    width: usize,
    height: usize,
    parallel_rows: bool,
) -> R<()> {
    filter_plane(
        plane,
        horizontal,
        kernel,
        width,
        height,
        parallel_rows,
        false,
    )?;
    filter_plane(
        horizontal,
        plane,
        kernel,
        width,
        height,
        parallel_rows,
        true,
    )
}

const SSIM_C1: f64 = 6.5025;
const SSIM_C2: f64 = 58.5225;

#[inline]
fn ssim_value(mu_x: f64, mu_y: f64, var_x: f64, var_y: f64, cov: f64) -> f64 {
    let numerator = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov + SSIM_C2);
    let denominator = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2);
    numerator / denominator
}

/// Windowed SSIM on the luminance channel: an 11x11 Gaussian window, the
/// structural constants of Wang et al., averaged over every window that sits
/// fully inside the picture. A picture smaller than the window is measured
/// as one whole-picture window. Peak live allocation is strictly bounded to
/// `SSIM_PEAK_PLANES` (6) `f64` planes (2 for sub-window frames) with every
/// allocation checked against the active R16 [`BudgetGuard`].
fn ssim(first: &Frame, second: &Frame, budget: &BudgetGuard, parallel_rows: bool) -> R<f64> {
    let width = first.width;
    let height = first.height;
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "SSIM frame dimensions overflow".to_string())?;
    let plane_bytes = (pixels as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| "SSIM plane size overflows".to_string())?;
    let peak_bytes = ssim_working_bytes(width, height)?;
    budget.check(peak_bytes, "SSIM working planes")?;

    let mut ya = luma_plane(first, budget, parallel_rows)?;
    let b1 = budget.with_reserved(plane_bytes, "SSIM luma X plane")?;
    let mut yb = luma_plane(second, &b1, parallel_rows)?;
    if width < 11 || height < 11 {
        let n = pixels as f64;
        let mu_x = ya.iter().sum::<f64>() / n;
        let mu_y = yb.iter().sum::<f64>() / n;
        let var_x = ya.iter().map(|v| (v - mu_x) * (v - mu_x)).sum::<f64>() / n;
        let var_y = yb.iter().map(|v| (v - mu_y) * (v - mu_y)).sum::<f64>() / n;
        let cov = ya
            .iter()
            .zip(yb.iter())
            .map(|(x, y)| (x - mu_x) * (y - mu_y))
            .sum::<f64>()
            / n;
        return Ok(ssim_value(mu_x, mu_y, var_x.max(0.0), var_y.max(0.0), cov));
    }

    let kernel = gaussian_kernel();
    let b2 = b1.with_reserved(plane_bytes, "SSIM luma Y plane")?;
    let mut horizontal = b2.alloc_f64(pixels, "SSIM convolution scratch")?;
    let b3 = b2.with_reserved(plane_bytes, "SSIM convolution scratch")?;
    let mut mu_x = b3.alloc_f64(pixels, "SSIM mean X plane")?;
    convolve_separable_into(
        &ya,
        &mut horizontal,
        &mut mu_x,
        &kernel,
        width,
        height,
        parallel_rows,
    )?;

    let b4 = b3.with_reserved(plane_bytes, "SSIM mean X plane")?;
    let mut mu_y = b4.alloc_f64(pixels, "SSIM mean Y plane")?;
    convolve_separable_into(
        &yb,
        &mut horizontal,
        &mut mu_y,
        &kernel,
        width,
        height,
        parallel_rows,
    )?;

    let b5 = b4.with_reserved(plane_bytes, "SSIM mean Y plane")?;
    let mut product = b5.alloc_f64(pixels, "SSIM cross-product plane")?;
    // Reuse `ya` and `yb` in place for `square_x` and `square_y` so live
    // allocation never exceeds 6 `f64` planes (`SSIM_PEAK_PLANES`).
    rows_mut(&mut product, width, parallel_rows, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            let i = y * width + x;
            *v = ya[i] * yb[i];
        }
    })?;
    for plane in [&mut ya, &mut yb] {
        rows_mut(plane, width, parallel_rows, |_, row| {
            for value in row {
                *value *= *value;
            }
        })?;
    }
    // Convolve `square_x`, `square_y`, and `product` in place using the
    // single `horizontal` scratch plane so peak remains exactly 6 planes.
    convolve_separable_in_place(
        &mut ya,
        &mut horizontal,
        &kernel,
        width,
        height,
        parallel_rows,
    )?;
    convolve_separable_in_place(
        &mut yb,
        &mut horizontal,
        &kernel,
        width,
        height,
        parallel_rows,
    )?;
    convolve_separable_in_place(
        &mut product,
        &mut horizontal,
        &kernel,
        width,
        height,
        parallel_rows,
    )?;
    drop(horizontal);

    let mean_square_x = ya;
    let mean_square_y = yb;
    let mean_product = product;

    let inner_rows = height - 10;
    let inner_cols = width - 10;
    let count = (inner_rows * inner_cols) as u64;
    if count == 0 {
        return Ok(1.0);
    }
    let mut sums = b5.alloc_f64(inner_rows, "SSIM row reduction")?;
    rows_mut(&mut sums, 1, parallel_rows, |row_idx, dst| {
        let y = row_idx + 5;
        for x in 5..width - 5 {
            let i = y * width + x;
            let vx = (mean_square_x[i] - mu_x[i] * mu_x[i]).max(0.0);
            let vy = (mean_square_y[i] - mu_y[i] * mu_y[i]).max(0.0);
            let cov = mean_product[i] - mu_x[i] * mu_y[i];
            dst[0] += ssim_value(mu_x[i], mu_y[i], vx, vy, cov);
        }
    })?;
    Ok(sums.into_iter().sum::<f64>() / count as f64)
}

#[derive(Default, Clone, Copy)]
struct RowAccum {
    squared: [u128; 4],
    absolute: [u128; 4],
    peak: u16,
    changed: usize,
    worst: usize,
    alpha: bool,
}

#[cfg(test)]
fn compare_frames(
    first: &Frame,
    second: &Frame,
    budget: &BudgetGuard,
    parallel_rows: bool,
) -> R<FrameMetrics> {
    compare_frames_with_delta(first, second, budget, parallel_rows, None)
}

fn compare_frames_with_delta(
    first: &Frame,
    second: &Frame,
    budget: &BudgetGuard,
    parallel_rows: bool,
    device_delta: Option<&[f32]>,
) -> R<FrameMetrics> {
    let pixels = first
        .width
        .checked_mul(first.height)
        .ok_or("Comparison dimensions overflow")?;
    // Use bands rather than one accumulator per row, including on tall, narrow images.
    let bands = if parallel_rows {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(first.height)
    } else {
        1
    };
    let fast_rgb8 = first.precise.is_none() && second.precise.is_none();
    let reduce = |band: usize, acc: &mut RowAccum| {
        let stride = pixels.div_ceil(bands);
        let lo = band * stride;
        let hi = ((band + 1) * stride).min(pixels);
        if lo >= hi {
            return;
        }
        if let Some(delta) = device_delta {
            // Readback-verified GPU/NPU signed channel deltas (planar [C][pixels]).
            let mut sq = [0u64; 3];
            let mut ab = [0u64; 3];
            let mut peak8 = (acc.peak / 257) as u8;
            let mut worst = acc.worst;
            let mut changed = 0usize;
            for i in lo..hi {
                let dr = delta[i].abs().round() as u8;
                let dg = delta[pixels + i].abs().round() as u8;
                let db = delta[2 * pixels + i].abs().round() as u8;
                ab[0] += u64::from(dr);
                ab[1] += u64::from(dg);
                ab[2] += u64::from(db);
                sq[0] += u64::from(dr) * u64::from(dr);
                sq[1] += u64::from(dg) * u64::from(dg);
                sq[2] += u64::from(db) * u64::from(db);
                let p = dr.max(dg).max(db);
                if p != 0 {
                    changed += 1;
                    if p > peak8 {
                        peak8 = p;
                        worst = i;
                    }
                }
            }
            for c in 0..3 {
                acc.absolute[c] += u128::from(ab[c]) * 257u128;
                acc.squared[c] += u128::from(sq[c]) * (257u128 * 257u128);
            }
            let peak16 = u16::from(peak8) * 257;
            if peak16 > acc.peak {
                acc.peak = peak16;
                acc.worst = worst;
            }
            acc.changed += changed;
            return;
        }
        if fast_rgb8 {
            reduce_rgb8_band(&first.rgb[lo * 3..hi * 3], &second.rgb[lo * 3..hi * 3], lo, acc);
            return;
        }
        for i in lo..hi {
            let a = first.sample(i);
            let b = second.sample(i);
            let mut peak = 0;
            for c in 0..4 {
                let d = a[c].abs_diff(b[c]);
                peak = peak.max(d);
                acc.absolute[c] += u128::from(d);
                acc.squared[c] += u128::from(d) * u128::from(d);
            }
            if peak > acc.peak {
                acc.peak = peak;
                acc.worst = i;
            }
            acc.changed += usize::from(peak != 0);
            acc.alpha |= a[3] != 65535 || b[3] != 65535;
        }
    };
    let mut stats = RowAccum::default();
    if bands > 1 {
        budget.check((bands * size_of::<RowAccum>()) as u64, "channel reduction")?;
        let mut parts = reserved_vec(bands, "channel reduction")?;
        parts.resize(bands, RowAccum::default());
        rows_mut(&mut parts, 1, true, |band, row| reduce(band, &mut row[0]))?;
        for part in parts {
            for c in 0..4 {
                stats.squared[c] += part.squared[c];
                stats.absolute[c] += part.absolute[c];
            }
            if part.peak > stats.peak {
                stats.peak = part.peak;
                stats.worst = part.worst;
            }
            stats.changed += part.changed;
            stats.alpha |= part.alpha;
        }
    } else {
        reduce(0, &mut stats);
    }
    let samples = pixels as f64 * if stats.alpha { 4.0 } else { 3.0 };
    let mse = stats.squared.iter().sum::<u128>() as f64 / (257. * 257. * samples);
    let mae = stats.absolute.iter().sum::<u128>() as f64 / (257. * samples);
    let identical = stats.peak == 0;
    let channels = std::array::from_fn(|c| ChannelMetrics {
        mean_delta: stats.absolute[c] as f64 / (257. * pixels as f64),
        rmse: (stats.squared[c] as f64 / (257. * 257. * pixels as f64)).sqrt(),
    });
    Ok(FrameMetrics {
        mse,
        rmse: mse.sqrt(),
        psnr_db: (!identical).then(|| 10. * (255. * 255. / mse).log10()),
        identical,
        ssim: ssim(first, second, budget, parallel_rows)?,
        mae,
        max_delta: u32::from(stats.peak).div_ceil(257),
        peak_sample: stats.peak,
        alpha: stats.alpha,
        changed_pixels: stats.changed,
        worst_pixel: (stats.worst % first.width, stats.worst / first.width),
        channels,
    })
}

#[derive(Default)]
struct Aggregate {
    count: usize,
    finite: usize,
    mse: f64,
    rmse: f64,
    psnr: f64,
    ssim: f64,
    mae: f64,
    peak: u16,
    alpha: bool,
    worst: usize,
    worst_mse: f64,
    changed: u128,
}
impl Aggregate {
    fn add(&mut self, m: &FrameMetrics) {
        if m.mse > self.worst_mse {
            self.worst_mse = m.mse;
            self.worst = self.count;
        }
        self.count += 1;
        if let Some(db) = m.psnr_db {
            self.finite += 1;
            self.psnr += db;
        }
        self.mse += m.mse;
        self.rmse += m.rmse;
        self.ssim += m.ssim;
        self.mae += m.mae;
        self.peak = self.peak.max(m.peak_sample);
        self.alpha |= m.alpha;
        self.changed += m.changed_pixels as u128;
    }
    fn json_with_context(
        &self,
        display_label: &str,
        dimensions_matched: bool,
        resampled_input: Option<&str>,
    ) -> Value {
        let n = self.count as f64;
        json!({"frames_compared":self.count,"identical_frames":self.count-self.finite,
            "mean_mse":self.mse/n,"mean_rmse":self.rmse/n,"mean_ssim":self.ssim/n,
            "mean_mae":self.mae/n,"mean_psnr_db":(self.finite>0).then(||self.psnr/self.finite as f64),
            "finite_psnr_frames":self.finite,"max_delta":u32::from(self.peak).div_ceil(257),
            "max_delta_u16":self.peak, "alpha_included":self.alpha,"changed_pixels":self.changed,
            "worst_frame":self.worst,"worst_mse":self.worst_mse,
            "dimensions_matched":dimensions_matched,"resampled_input":resampled_input,
            "samples":"unassociated source RGB and nonopaque alpha, normalized to 0..255",
            "ssim_plane":"source luma","display":display_label,"max_delta_unit":"8-bit steps rounded up"})
    }
}
