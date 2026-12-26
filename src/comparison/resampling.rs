#[inline]
fn lanczos3_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-9 {
        1.0
    } else if ax < 3.0 {
        let pi_x = std::f64::consts::PI * ax;
        let pi_x3 = pi_x / 3.0;
        (pi_x.sin() / pi_x) * (pi_x3.sin() / pi_x3)
    } else {
        0.0
    }
}

struct ResampleAxis {
    /// Start index into `indices` / `weights` for each destination coordinate,
    /// with length `dst_len + 1`.
    ranges: Vec<usize>,
    indices: Vec<usize>,
    weights: Vec<f64>,
}

// Count the actual taps before reserving any of the three backing arrays.
// A wide reduction has many out-of-bounds taps clamped to the same edge.
fn axis_taps(src_len: usize, dst_len: usize, mut emit: impl FnMut(usize, usize, f64)) -> R<usize> {
    let scale = src_len as f64 / dst_len as f64;
    let filter = scale.max(1.0);
    let mut count = 0usize;
    for d in 0..dst_len {
        check_cancelled()?;
        let center = (d as f64 + 0.5) * scale - 0.5;
        let lo = (center - 3.0 * filter).ceil() as isize;
        let hi = (center + 3.0 * filter).floor() as isize;
        for s in lo..=hi {
            if s & 4095 == 0 {
                check_cancelled()?;
            }
            let weight = lanczos3_weight((s as f64 - center) / filter);
            if weight != 0.0 {
                count = count.checked_add(1).ok_or("Lanczos tap count overflow")?;
                emit(d, s.clamp(0, src_len as isize - 1) as usize, weight);
            }
        }
    }
    Ok(count)
}

fn axis_bytes(dst: usize, taps: usize) -> R<u64> {
    let word = size_of::<usize>();
    dst.checked_add(1)
        .and_then(|n| n.checked_mul(word))
        .and_then(|n| n.checked_add(taps.checked_mul(word + size_of::<f64>())?))
        .map(|n| n as u64)
        .ok_or_else(|| "Lanczos filter table size overflow".into())
}

fn build_lanczos3_axis(src: usize, dst: usize, taps: usize) -> R<ResampleAxis> {
    let mut axis = ResampleAxis {
        ranges: reserved_vec(dst + 1, "Lanczos ranges")?,
        indices: reserved_vec(taps, "Lanczos indices")?,
        weights: reserved_vec(taps, "Lanczos weights")?,
    };
    axis.ranges.resize(dst + 1, 0);
    axis_taps(src, dst, |d, index, weight| {
        axis.indices.push(index);
        axis.weights.push(weight);
        axis.ranges[d + 1] = axis.weights.len();
    })?;
    for range in axis.ranges.windows(2) {
        let weights = &mut axis.weights[range[0]..range[1]];
        let sum = weights.iter().sum::<f64>();
        if sum.abs() < 1e-12 {
            return Err("Degenerate Lanczos filter".into());
        }
        for w in weights {
            *w /= sum;
        }
    }
    Ok(axis)
}

fn scale_frame(
    source: &Frame,
    w: usize,
    h: usize,
    budget: &BudgetGuard,
    parallel: bool,
) -> R<Frame> {
    if [source.width, source.height, w, h].contains(&0) {
        return Err("Cannot resample a zero-dimension frame".into());
    }
    let wide = source.precise.is_some();
    let channels = if wide { 4 } else { 3 };
    let pixels = w.checked_mul(h).ok_or("Resample dimensions overflow")?;
    let out_bytes = pixels
        .checked_mul(if wide { 11 } else { 3 })
        .ok_or("Resample size overflow")?;
    let scratch = source
        .height
        .checked_mul(w)
        .and_then(|n| n.checked_mul(channels))
        .ok_or("Resample plane overflow")?;
    let nx = axis_taps(source.width, w, |_, _, _| {})?;
    let ny = axis_taps(source.height, h, |_, _, _| {})?;
    let tables = axis_bytes(w, nx)?
        .checked_add(axis_bytes(h, ny)?)
        .ok_or("Lanczos table overflow")?;
    let peak = (scratch as u64)
        .checked_mul(8)
        .and_then(|n| n.checked_add(out_bytes as u64))
        .and_then(|n| n.checked_add(tables))
        .ok_or("Lanczos working set overflow")?;
    budget.check(peak, "Lanczos resampling with filter tables")?;
    let x = build_lanczos3_axis(source.width, w, nx)?;
    let y = build_lanczos3_axis(source.height, h, ny)?;
    let mut plane = budget.alloc_f64(scratch, "Lanczos horizontal pass")?;
    rows_mut(&mut plane, w * channels, parallel, |sy, row| {
        for (dx, out) in row.chunks_exact_mut(channels).enumerate() {
            for tap in x.ranges[dx]..x.ranges[dx + 1] {
                let px = sy * source.width + x.indices[tap];
                let weights = x.weights[tap];
                for (c, dst) in out.iter_mut().enumerate() {
                    let v = if let Some(exact) = &source.precise {
                        exact[px][c] as f64
                    } else {
                        source.rgb[3 * px + c] as f64
                    };
                    *dst += v * weights;
                }
            }
        }
    })?;
    let value = |dy: usize, dx: usize, c: usize| {
        let mut v = 0.0;
        for tap in y.ranges[dy]..y.ranges[dy + 1] {
            v += plane[(y.indices[tap] * w + dx) * channels + c] * y.weights[tap];
        }
        v.round()
    };
    let mut result = Frame::new(w, h, budget.alloc_zeroed(pixels * 3, "Lanczos RGB output")?);
    result.bit_depth = source.bit_depth;
    result.color_matrix = source.color_matrix;
    if wide {
        let mut exact = reserved_vec(pixels, "Lanczos RGBA output")?;
        exact.resize(pixels, [0u16; 4]);
        rows_mut(&mut exact, w, parallel, |dy, row| {
            for (dx, pixel) in row.iter_mut().enumerate() {
                *pixel = std::array::from_fn(|c| value(dy, dx, c).clamp(0.0, 65535.0) as u16);
            }
        })?;
        result.precise = Some(exact);
    }
    rows_mut(&mut result.rgb, w * 3, parallel, |dy, row| {
        for (i, dst) in row.iter_mut().enumerate() {
            *dst = if let Some(exact) = &result.precise {
                scale_u16_to_u8(exact[dy * w + i / 3][i % 3])
            } else {
                value(dy, i / 3, i % 3).clamp(0.0, 255.0) as u8
            };
        }
    })?;
    Ok(result)
}
