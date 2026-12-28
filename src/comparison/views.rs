use std::cell::RefCell;

thread_local! {
    static VIEW_EXECUTION: RefCell<Value> = RefCell::new(json!({"backend":"cpu","precision":"integer RGB8","accelerator_executed":false,"fallback_reason":"no delta kernel for this view"}));
}

fn reset_view_execution() {
    VIEW_EXECUTION.with(|slot| {
        *slot.borrow_mut() = json!({
            "backend": "cpu",
            "simd_isa": active_simd_isa(),
            "precision": "integer RGB8",
            "accelerator_executed": false,
            "fallback_reason": "pending comparison dispatch"
        })
    });
}

fn view_execution() -> Value {
    VIEW_EXECUTION.with(|slot| slot.borrow().clone())
}

fn set_view_execution(value: Value) {
    VIEW_EXECUTION.with(|slot| *slot.borrow_mut() = value);
}

/// Compute signed channel differences on a real optional device. The full
/// readback is checked against the integer CPU result before it is used.
fn accelerated_delta(first: &Frame, second: &Frame, budget: &BudgetGuard) -> Option<Vec<f32>> {
    let simd = active_simd_isa();
    let fallback = |reason: &str| {
        set_view_execution(json!({"backend":"cpu","simd_isa":simd,"accelerator_executed":false,
            "precision":"integer RGBA16","fallback_reason":reason}));
        None
    };
    if first.precise.is_some() || second.precise.is_some() {
        return fallback("source depth or alpha requires the precise pixel path");
    }
    if !accelerators_enabled_by_policy()
        || std::env::var("CUDA_VISIBLE_DEVICES")
            .is_ok_and(|v| v.trim().is_empty() || v.trim() == "-1")
    {
        return fallback("device computation disabled");
    }
    if first.width < 16 || first.height < 16 || first.rgb.len() != second.rgb.len() {
        return fallback("ineligible tensor dimensions");
    }
    let plane = first.width.checked_mul(first.height)?;
    let input_len = plane.checked_mul(6)?;
    let output_len = plane.checked_mul(3)?;
    let live_bytes = input_len
        .checked_add(output_len)?
        .checked_mul(8)?
        .checked_add(162 * 4)?;
    if budget
        .check(live_bytes as u64, "comparison accelerator tensors")
        .is_err()
    {
        return fallback("tensor allocation exceeds the system budget");
    }
    let selection = crate::accelerator::options().accelerator;
    let report = if selection == "gpu" || selection.starts_with("gpu:") {
        disc_os_ffi::compute::probe_gpu_only()
    } else {
        disc_os_ffi::compute::probe()
    };
    let mut policy = crate::memory_budget::shared_policy();
    let Some(device) = report.devices.iter().find(|d| {
        let eligible = match d.backend.as_str() {
            "gpu" => report.gpu.is_ok(),
            "npu" => report.npu.is_ok(),
            _ => false,
        };
        if !eligible
            || !(selection == "auto"
                || selection == d.backend
                || selection == format!("{}:{}", d.backend, d.id))
        {
            return false;
        }
        policy.capacity.accelerator_total = d
            .dedicated_bytes
            .filter(|v| *v != 0)
            .or(d.shared_bytes)
            .unwrap_or(0);
        policy.accelerator_ceiling() >= live_bytes as u64
    }) else {
        return fallback("no verified compatible device within the memory budget");
    };
    let id = format!("{}:{}", device.backend, device.id);
    let mut input = Vec::new();
    if input.try_reserve_exact(input_len).is_err() {
        return fallback("tensor reservation failed");
    }
    for channel in 0..3 {
        input.extend(first.rgb.chunks_exact(3).map(|p| p[channel] as f32));
    }
    for channel in 0..3 {
        input.extend(second.rgb.chunks_exact(3).map(|p| p[channel] as f32));
    }
    let mut weights = [0.0f32; 162];
    for channel in 0..3 {
        weights[(channel * 6 + channel) * 9 + 4] = 1.0;
        weights[(channel * 6 + channel + 3) * 9 + 4] = -1.0;
    }
    let started = std::time::Instant::now();
    struct RestoreDevice(Option<String>);
    impl Drop for RestoreDevice {
        fn drop(&mut self) {
            disc_os_ffi::compute::JOB_DEVICE.set(self.0.take());
        }
    }
    let _restore = RestoreDevice(disc_os_ffi::compute::JOB_DEVICE.replace(Some(id.clone())));
    let result = match disc_os_ffi::compute::convolve(
        device.backend == "npu",
        &input,
        first.width,
        first.height,
        6,
        3,
        &weights,
    ) {
        Ok(result) => result,
        Err(reason) => {
            set_view_execution(json!({"backend":"cpu","accelerator_executed":false,
                "fallback_reason":reason,"device":id,"precision":"integer RGB8","attempted_kernel":"convolution"}));
            return None;
        }
    };
    if result.len() != output_len || result.iter().any(|v| !v.is_finite()) {
        set_view_execution(json!({"backend":"cpu","accelerator_executed":false,
            "fallback_reason":"invalid device result","attempted_kernel":"convolution"}));
        return None;
    }
    for channel in 0..3 {
        for pixel in 0..plane {
            let expected =
                first.rgb[pixel * 3 + channel] as f32 - second.rgb[pixel * 3 + channel] as f32;
            if result[channel * plane + pixel] != expected {
                set_view_execution(json!({"backend":"cpu","accelerator_executed":false,
                    "fallback_reason":"device result differs from integer reference","attempted_kernel":"convolution"}));
                return None;
            }
        }
    }
    set_view_execution(json!({
        "backend":device.backend, "device":id,"accelerator_executed":true,
        "simd_isa":simd,
        "kernel":"convolution", "precision":"f32_exact_integer_delta",
        "input_bytes":input_len * 4, "output_bytes":output_len * 4,
        "weights_bytes":weights.len()*4,"readback_bytes":result.len()*4,
        "resident_budget_bytes":live_bytes,
        "elapsed_ns":started.elapsed().as_nanos().min(u64::MAX as u128) as u64,
        "readback_verified":true
    }));
    Some(result)
}

fn heat_colour(t: f64) -> [u8; 3] {
    const STOPS: [(f64, [u8; 3]); 5] = [
        (0.0, [0, 0, 255]),
        (0.25, [0, 255, 255]),
        (0.5, [0, 255, 0]),
        (0.75, [255, 255, 0]),
        (1.0, [255, 0, 0]),
    ];
    let t = t.clamp(0.0, 1.0);
    for window in STOPS.windows(2) {
        if t <= window[1].0 {
            let span = window[1].0 - window[0].0;
            let blend = if span == 0.0 {
                0.0
            } else {
                (t - window[0].0) / span
            };
            let from = window[0].1;
            let to = window[1].1;
            return [
                (from[0] as f64 + (to[0] as f64 - from[0] as f64) * blend) as u8,
                (from[1] as f64 + (to[1] as f64 - from[1] as f64) * blend) as u8,
                (from[2] as f64 + (to[2] as f64 - from[2] as f64) * blend) as u8,
            ];
        }
    }
    STOPS[4].1
}

fn heat_colour_16(t: f64) -> [u16; 3] {
    const STOPS: [(f64, [u16; 3]); 5] = [
        (0.0, [0, 0, 65535]),
        (0.25, [0, 65535, 65535]),
        (0.5, [0, 65535, 0]),
        (0.75, [65535, 65535, 0]),
        (1.0, [65535, 0, 0]),
    ];
    let t = t.clamp(0.0, 1.0);
    for window in STOPS.windows(2) {
        if t <= window[1].0 {
            let span = window[1].0 - window[0].0;
            let blend = if span == 0.0 {
                0.0
            } else {
                (t - window[0].0) / span
            };
            let from = window[0].1;
            let to = window[1].1;
            return [
                (from[0] as f64 + (to[0] as f64 - from[0] as f64) * blend).round() as u16,
                (from[1] as f64 + (to[1] as f64 - from[1] as f64) * blend).round() as u16,
                (from[2] as f64 + (to[2] as f64 - from[2] as f64) * blend).round() as u16,
            ];
        }
    }
    STOPS[4].1
}

fn alloc_precise_buffer(
    pixels: usize,
    budget: &BudgetGuard,
    label: &str,
) -> R<Vec<[u16; 4]>> {
    let bytes = pixels
        .checked_mul(8)
        .ok_or_else(|| format!("{label} size overflows"))?;
    budget.check(bytes as u64, label)?;
    let mut exact = reserved_vec(pixels, label)?;
    exact.resize(pixels, [0, 0, 0, u16::MAX]);
    Ok(exact)
}

/// Render one comparison frame for the requested mode under the active R16
/// memory budget.
#[cfg(test)]
fn render_comparison(
    mode: &str,
    first: &Frame,
    second: &Frame,
    split_ratio: f64,
    gain: f64,
    budget: &BudgetGuard,
    parallel_rows: bool,
) -> R<Frame> {
    render_comparison_with_delta(mode, first, second, split_ratio, gain, budget, parallel_rows, None)
}

#[allow(clippy::too_many_arguments)]
fn render_comparison_with_delta(
    mode: &str,
    first: &Frame,
    second: &Frame,
    split_ratio: f64,
    gain: f64,
    budget: &BudgetGuard,
    parallel_rows: bool,
    precomputed_delta: Option<&[f32]>,
) -> R<Frame> {
    let wide = first.precise.is_some() || second.precise.is_some();
    let out_bit_depth = first.bit_depth.max(second.bit_depth);
    let out_matrix = first.color_matrix.or(second.color_matrix);
    match mode {
        "side_by_side" => {
            let width = first
                .width
                .checked_add(second.width)
                .ok_or_else(|| "Comparison output width overflows".to_string())?;
            let height = first.height.max(second.height);
            let pixels = width
                .checked_mul(height)
                .ok_or_else(|| "Comparison output pixel count overflows".to_string())?;
            let rgb_len = pixels
                .checked_mul(3)
                .ok_or_else(|| "Comparison output buffer size overflows".to_string())?;
            let mut rgb = budget.alloc_zeroed(rgb_len, "comparison side_by_side frame")?;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                if row < first.height {
                    let src = &first.rgb[row * first.width * 3..(row + 1) * first.width * 3];
                    dst_row[..first.width * 3].copy_from_slice(src);
                }
                if row < second.height {
                    let src = &second.rgb[row * second.width * 3..(row + 1) * second.width * 3];
                    let off = first.width * 3;
                    dst_row[off..off + second.width * 3].copy_from_slice(src);
                }
            };
            rows_mut(
                &mut rgb,
                width * 3,
                parallel_rows && height >= 8,
                render_row,
            )?;
            let mut out = Frame::new(width, height, rgb);
            out.bit_depth = out_bit_depth;
            out.color_matrix = out_matrix;
            if wide {
                let precise_budget =
                    budget.with_reserved(out.rgb.capacity() as u64, "side_by_side display RGB")?;
                let mut exact = alloc_precise_buffer(
                    pixels,
                    &precise_budget,
                    "comparison side_by_side precise frame",
                )?;
                rows_mut(&mut exact, width, parallel_rows && height >= 8, |row, dst| {
                    if row < first.height {
                        let base = row * first.width;
                        for x in 0..first.width {
                            dst[x] = first.sample(base + x);
                        }
                    }
                    if row < second.height {
                        let base = row * second.width;
                        for x in 0..second.width {
                            dst[first.width + x] = second.sample(base + x);
                        }
                    }
                })?;
                out.precise = Some(exact);
            }
            Ok(out)
        }
        "split_vertical" => {
            let cut = ((split_ratio * first.width as f64).round() as usize).min(first.width);
            let pixels = first
                .width
                .checked_mul(first.height)
                .ok_or_else(|| "Comparison output pixel count overflows".to_string())?;
            let rgb_len = pixels
                .checked_mul(3)
                .ok_or_else(|| "Comparison output buffer size overflows".to_string())?;
            let mut rgb = budget.alloc_zeroed(rgb_len, "comparison split_vertical frame")?;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                let f_row = &first.rgb[row * first.width * 3..(row + 1) * first.width * 3];
                dst_row.copy_from_slice(f_row);
                if cut < first.width && row < second.height && cut < second.width {
                    let copy_pixels = (first.width - cut).min(second.width - cut);
                    let src_start = (row * second.width + cut) * 3;
                    let dst_start = cut * 3;
                    let byte_len = copy_pixels * 3;
                    dst_row[dst_start..dst_start + byte_len]
                        .copy_from_slice(&second.rgb[src_start..src_start + byte_len]);
                }
            };
            rows_mut(
                &mut rgb,
                first.width * 3,
                parallel_rows && first.height >= 8,
                render_row,
            )?;
            let mut out = Frame::new(first.width, first.height, rgb);
            out.bit_depth = out_bit_depth;
            out.color_matrix = out_matrix;
            if wide {
                let precise_budget = budget
                    .with_reserved(out.rgb.capacity() as u64, "split_vertical display RGB")?;
                let mut exact = alloc_precise_buffer(
                    pixels,
                    &precise_budget,
                    "comparison split_vertical precise frame",
                )?;
                rows_mut(
                    &mut exact,
                    first.width,
                    parallel_rows && first.height >= 8,
                    |row, dst| {
                        let fbase = row * first.width;
                        for x in 0..first.width {
                            dst[x] = first.sample(fbase + x);
                        }
                        if cut < first.width && row < second.height && cut < second.width {
                            let copy_pixels = (first.width - cut).min(second.width - cut);
                            let sbase = row * second.width + cut;
                            for i in 0..copy_pixels {
                                dst[cut + i] = second.sample(sbase + i);
                            }
                        }
                    },
                )?;
                out.precise = Some(exact);
            }
            Ok(out)
        }
        "split_horizontal" => {
            let cut = ((split_ratio * first.height as f64).round() as usize).min(first.height);
            let pixels = first
                .width
                .checked_mul(first.height)
                .ok_or_else(|| "Comparison output pixel count overflows".to_string())?;
            let rgb_len = pixels
                .checked_mul(3)
                .ok_or_else(|| "Comparison output buffer size overflows".to_string())?;
            let mut rgb = budget.alloc_zeroed(rgb_len, "comparison split_horizontal frame")?;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                if row < cut {
                    let src = &first.rgb[row * first.width * 3..(row + 1) * first.width * 3];
                    dst_row.copy_from_slice(src);
                } else {
                    let srow = row.min(second.height - 1);
                    let src = &second.rgb[srow * second.width * 3..(srow + 1) * second.width * 3];
                    let span = dst_row.len().min(src.len());
                    dst_row[..span].copy_from_slice(&src[..span]);
                }
            };
            rows_mut(
                &mut rgb,
                first.width * 3,
                parallel_rows && first.height >= 8,
                render_row,
            )?;
            let mut out = Frame::new(first.width, first.height, rgb);
            out.bit_depth = out_bit_depth;
            out.color_matrix = out_matrix;
            if wide {
                let precise_budget = budget
                    .with_reserved(out.rgb.capacity() as u64, "split_horizontal display RGB")?;
                let mut exact = alloc_precise_buffer(
                    pixels,
                    &precise_budget,
                    "comparison split_horizontal precise frame",
                )?;
                rows_mut(
                    &mut exact,
                    first.width,
                    parallel_rows && first.height >= 8,
                    |row, dst| {
                        if row < cut {
                            let fbase = row * first.width;
                            for x in 0..first.width {
                                dst[x] = first.sample(fbase + x);
                            }
                        } else {
                            let srow = row.min(second.height - 1);
                            let sbase = srow * second.width;
                            let span = first.width.min(second.width);
                            for x in 0..span {
                                dst[x] = second.sample(sbase + x);
                            }
                        }
                    },
                )?;
                out.precise = Some(exact);
            }
            Ok(out)
        }
        "difference" => {
            let mut rgb = budget.alloc_zeroed(first.rgb.len(), "comparison difference frame")?;
            let row_bytes = first.width * 3;
            let owned_delta = if precomputed_delta.is_none() {
                accelerated_delta(
                    first,
                    second,
                    &budget.with_reserved(rgb.capacity() as u64, "display RGB")?,
                )
            } else {
                None
            };
            let device_delta = precomputed_delta.or(owned_delta.as_deref());
            let plane = first.width * first.height;
            let fast_unit_rgb8 = device_delta.is_none()
                && !wide
                && (gain - 1.0).abs() < 1e-12;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                if fast_unit_rgb8 {
                    let off = row * row_bytes;
                    absdiff_bytes_row(
                        &first.rgb[off..off + row_bytes],
                        &second.rgb[off..off + row_bytes],
                        dst_row,
                    );
                    return;
                }
                for x in 0..first.width {
                    let pixel = row * first.width + x;
                    let a = first.sample(pixel);
                    let b = second.sample(pixel);
                    let alpha = a[3].abs_diff(b[3]) as f64 / 257.0;
                    for channel in 0..3 {
                        let delta = if let Some(d) = device_delta {
                            d[channel * plane + pixel].abs() as f64
                        } else {
                            a[channel].abs_diff(b[channel]) as f64 / 257.0
                        };
                        dst_row[x * 3 + channel] = (delta.max(alpha) * gain).min(255.0) as u8;
                    }
                }
            };
            rows_mut(
                &mut rgb,
                row_bytes,
                parallel_rows && first.height >= 8,
                render_row,
            )?;
            let mut out = Frame::new(first.width, first.height, rgb);
            out.bit_depth = out_bit_depth;
            out.color_matrix = out_matrix;
            if wide {
                let precise_budget = budget
                    .with_reserved(out.rgb.capacity() as u64, "difference display RGB")?;
                let mut exact = alloc_precise_buffer(
                    plane,
                    &precise_budget,
                    "comparison difference precise frame",
                )?;
                rows_mut(
                    &mut exact,
                    first.width,
                    parallel_rows && first.height >= 8,
                    |row, dst| {
                        for x in 0..first.width {
                            let pixel = row * first.width + x;
                            let a = first.sample(pixel);
                            let b = second.sample(pixel);
                            let alpha16 = a[3].abs_diff(b[3]) as f64;
                            let mut px = [0u16, 0, 0, u16::MAX];
                            for channel in 0..3 {
                                let delta16 = a[channel].abs_diff(b[channel]) as f64;
                                px[channel] = (delta16.max(alpha16) * gain)
                                    .round()
                                    .clamp(0.0, 65535.0) as u16;
                            }
                            dst[x] = px;
                        }
                    },
                )?;
                out.precise = Some(exact);
            }
            Ok(out)
        }
        _ => {
            let mut rgb = budget.alloc_zeroed(first.rgb.len(), "comparison heatmap frame")?;
            let row_bytes = first.width * 3;
            let owned_delta = if precomputed_delta.is_none() {
                accelerated_delta(
                    first,
                    second,
                    &budget.with_reserved(rgb.capacity() as u64, "display RGB")?,
                )
            } else {
                None
            };
            let device_delta = precomputed_delta.or(owned_delta.as_deref());
            let plane = first.width * first.height;
            let render_row = |row: usize, dst_row: &mut [u8]| {
                for x in 0..first.width {
                    let p = x * 3;
                    let pixel = row * first.width + x;
                    let a = first.sample(pixel);
                    let b = second.sample(pixel);
                    let mut delta = a[3].abs_diff(b[3]) as f64 / 257.0;
                    for channel in 0..3 {
                        let mag = if let Some(d) = device_delta {
                            d[channel * plane + pixel].abs() as f64
                        } else {
                            a[channel].abs_diff(b[channel]) as f64 / 257.0
                        };
                        if mag > delta {
                            delta = mag;
                        }
                    }
                    let colour = heat_colour((delta * gain / 255.0).clamp(0.0, 1.0));
                    dst_row[p] = colour[0];
                    dst_row[p + 1] = colour[1];
                    dst_row[p + 2] = colour[2];
                }
            };
            rows_mut(
                &mut rgb,
                row_bytes,
                parallel_rows && first.height >= 8,
                render_row,
            )?;
            let mut out = Frame::new(first.width, first.height, rgb);
            out.bit_depth = out_bit_depth;
            out.color_matrix = out_matrix;
            if wide {
                let precise_budget =
                    budget.with_reserved(out.rgb.capacity() as u64, "heatmap display RGB")?;
                let mut exact = alloc_precise_buffer(
                    plane,
                    &precise_budget,
                    "comparison heatmap precise frame",
                )?;
                rows_mut(
                    &mut exact,
                    first.width,
                    parallel_rows && first.height >= 8,
                    |row, dst| {
                        for x in 0..first.width {
                            let pixel = row * first.width + x;
                            let a = first.sample(pixel);
                            let b = second.sample(pixel);
                            let mut delta16 = a[3].abs_diff(b[3]) as f64;
                            for channel in 0..3 {
                                let mag = a[channel].abs_diff(b[channel]) as f64;
                                if mag > delta16 {
                                    delta16 = mag;
                                }
                            }
                            let c16 = heat_colour_16((delta16 * gain / 65535.0).clamp(0.0, 1.0));
                            dst[x] = [c16[0], c16[1], c16[2], u16::MAX];
                        }
                    },
                )?;
                out.precise = Some(exact);
            }
            Ok(out)
        }
    }
}

/// Convert a high-depth rendered comparison frame into an even-dimension 16-bit
/// RGBA buffer for 10-bit mezzanine/ProRes encoding without 8-bit quantization.
fn frame_to_even_rgba16(
    frame: &Frame,
    enc_width: usize,
    enc_height: usize,
    budget: &BudgetGuard,
) -> R<Vec<[u16; 4]>> {
    let pixels = enc_width
        .checked_mul(enc_height)
        .ok_or_else(|| "Comparison video RGBA16 dimensions overflow".to_string())?;
    let mut out = alloc_precise_buffer(pixels, budget, "comparison video RGBA16 frame")?;
    for y in 0..frame.height {
        check_cancelled()?;
        let src_base = y * frame.width;
        let dst_base = y * enc_width;
        for x in 0..frame.width {
            out[dst_base + x] = frame.sample(src_base + x);
        }
    }
    Ok(out)
}

/// Convert a rendered comparison frame into an even-dimension BGRA buffer
/// suitable for 4:2:0 video container muxing. Any 1-pixel right/bottom odd
/// border is padded with opaque black solely at the video encoding boundary,
/// after metrics have already been measured on exact source pixels.
fn frame_to_even_bgra(
    frame: &Frame,
    enc_width: usize,
    enc_height: usize,
    budget: &BudgetGuard,
) -> R<Vec<u8>> {
    let bgra_len = enc_width
        .checked_mul(enc_height)
        .and_then(|p| p.checked_mul(4))
        .ok_or_else(|| "Comparison video BGRA buffer size overflows".to_string())?;
    let mut bgra = budget.alloc_zeroed(bgra_len, "comparison video BGRA frame")?;
    for px in bgra.chunks_exact_mut(4) {
        px[3] = 255;
    }
    for y in 0..frame.height {
        check_cancelled()?;
        let src_row = &frame.rgb[y * frame.width * 3..(y + 1) * frame.width * 3];
        let dst_row = &mut bgra[y * enc_width * 4..(y * enc_width + frame.width) * 4];
        rgb24_to_bgra_row(src_row, dst_row);
    }
    Ok(bgra)
}

#[cfg(test)]
mod view_tests {
    use super::*;

    #[test]
    fn channel_and_alpha_changes_are_visible_in_quantized_views() {
        let mut first = Frame::new(1, 1, vec![128, 0, 0]);
        let mut second = Frame::new(1, 1, vec![128, 0, 0]);
        first.precise = Some(vec![[32768, 0, 0, 65535]]);
        second.precise = Some(vec![[32769, 0, 0, 0]]);
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 4096);
        let difference =
            render_comparison("difference", &first, &second, 0.5, 1.0, &budget, false).unwrap();
        assert_eq!(difference.rgb, vec![255, 255, 255]);
        let heatmap =
            render_comparison("heatmap", &first, &second, 0.5, 1.0, &budget, false).unwrap();
        assert_eq!(heatmap.rgb, vec![255, 0, 0]);
        assert!(!view_execution()["accelerator_executed"]
            .as_bool()
            .unwrap_or(false));
    }

    #[test]
    fn high_depth_precision_preserved_across_all_views_and_even_rgba16() {
        let mut first = Frame::new(2, 2, vec![128; 12]);
        let mut second = Frame::new(2, 2, vec![128; 12]);
        // Both 32770 and 33020 quantize to the exact same 8-bit value 128,
        // so preserving them in rendered.precise proves zero 8-bit bottleneck.
        first.precise = Some(vec![[32770, 32770, 32770, u16::MAX]; 4]);
        second.precise = Some(vec![[33020, 33020, 33020, u16::MAX]; 4]);
        let budget = BudgetGuard::with_ceiling(ResourceMode::Standard, 1 << 20);

        let sbs = render_comparison("side_by_side", &first, &second, 0.5, 1.0, &budget, false).unwrap();
        let sbs_p = sbs.precise.as_ref().expect("side_by_side keeps precise");
        assert_eq!(sbs_p[0][0], 32770);
        assert_eq!(sbs_p[2][0], 33020);

        let sv = render_comparison("split_vertical", &first, &second, 0.5, 1.0, &budget, false).unwrap();
        let sv_p = sv.precise.as_ref().expect("split_vertical keeps precise");
        assert_eq!(sv_p[0][0], 32770);
        assert_eq!(sv_p[1][0], 33020);

        let sh = render_comparison("split_horizontal", &first, &second, 0.5, 1.0, &budget, false).unwrap();
        let sh_p = sh.precise.as_ref().expect("split_horizontal keeps precise");
        assert_eq!(sh_p[0][0], 32770);
        assert_eq!(sh_p[2][0], 33020);

        let diff = render_comparison("difference", &first, &second, 0.5, 1.0, &budget, false).unwrap();
        let diff_p = diff.precise.as_ref().expect("difference keeps precise");
        assert_eq!(diff_p[0][0], 250, "sub-8-bit delta 250 must survive in precise difference");

        let heat = render_comparison("heatmap", &first, &second, 0.5, 4.0, &budget, false).unwrap();
        let heat_p = heat.precise.as_ref().expect("heatmap keeps precise");
        assert!(heat_p[0][1] > 0, "sub-8-bit delta must advance 16-bit heatmap green stop");

        let even16 = frame_to_even_rgba16(&sbs, 4, 2, &budget).unwrap();
        assert_eq!(even16[0][0], 32770);
        assert_eq!(even16[2][0], 33020);
    }
}

// ---------------------------------------------------------------------------
// Output writing
// ---------------------------------------------------------------------------
