//! Tensor packing for the operating-system NPU graph.

use super::{half, interpolation, ResampleKernel};

fn product(values: &[usize]) -> Result<usize, String> {
    values.iter().try_fold(1usize, |n, &v| {
        n.checked_mul(v)
            .ok_or_else(|| "NPU tensor size overflow".into())
    })
}

pub(super) fn half_finite(value: f32) -> Result<u16, String> {
    if !value.is_finite() {
        return Err("NPU tensor contains non-finite input".into());
    }
    let bits = half::to_f16(value);
    let roundtrip = half::from_f16(bits);
    // A magnitude below binary16's smallest subnormal flushes to signed zero,
    // which matches the device's FP16 path. Overflow is the only
    // representability failure that must keep a layer on the CPU fallback.
    if !roundtrip.is_finite() {
        return Err("NPU binary16 overflow; use CPU fallback".into());
    }
    Ok(bits)
}

fn padded_planar(
    pixels: &[f32],
    width: usize,
    height: usize,
    radius: usize,
) -> Result<(Vec<u16>, usize, usize), String> {
    let pw = width
        .checked_add(radius.checked_mul(2).ok_or("NPU padding overflow")?)
        .ok_or("NPU padding overflow")?;
    let ph = height
        .checked_add(radius.checked_mul(2).ok_or("NPU padding overflow")?)
        .ok_or("NPU padding overflow")?;
    let count = product(&[pw, ph])?;
    let mut packed = Vec::new();
    packed.try_reserve_exact(count).map_err(|e| e.to_string())?;
    for y in 0..ph {
        let sy = y.saturating_sub(radius).min(height - 1);
        for x in 0..pw {
            let sx = x.saturating_sub(radius).min(width - 1);
            packed.push(half_finite(pixels[sy * width + sx])?);
        }
    }
    Ok((packed, pw, ph))
}

fn picture_filters_for(kernel: ResampleKernel, scale: usize) -> Result<Vec<u16>, String> {
    let radius = if scale == 1 {
        1
    } else {
        interpolation::kernel_radius(kernel)
    };
    let ksize = radius * 2 + 1;
    let channels = product(&[scale, scale])?;
    let mut filters = Vec::new();
    filters
        .try_reserve_exact(product(&[ksize, ksize, channels])?)
        .map_err(|e| e.to_string())?;
    let phases: Vec<_> = (0..scale)
        .map(|p| interpolation::kernel_phase_weights(kernel, p as u32, scale as u32))
        .collect();
    for ky in 0..ksize {
        for kx in 0..ksize {
            for py in 0..scale {
                for px in 0..scale {
                    filters.push(half_finite(phases[py][ky] * phases[px][kx])?);
                }
            }
        }
    }
    Ok(filters)
}


#[cfg(windows)]
pub(super) fn dispatch(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<(Vec<f32>, String), String> {
    dispatch_kernel(ResampleKernel::Bicubic, pixels, width, height, scale)
}

#[cfg(windows)]
pub(super) fn dispatch_kernel(
    kernel: ResampleKernel,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<(Vec<f32>, String), String> {
    if width == 0 || height == 0 || product(&[width, height])? != pixels.len() {
        return Err("NPU tile dimensions do not match input".into());
    }
    if scale != 1 && scale != 2 {
        return Err("NPU picture graph supports scales one and two".into());
    }
    let radius = if scale == 1 {
        1
    } else {
        interpolation::kernel_radius(kernel)
    };
    let ksize = radius * 2 + 1;
    let channels = product(&[scale, scale])?;
    let (input, pw, ph) = padded_planar(pixels, width, height, radius)?;
    let filters = picture_filters_for(kernel, scale)?;
    let shape = [
        1,
        u32::try_from(ph).map_err(|_| "NPU height exceeds u32")?,
        u32::try_from(pw).map_err(|_| "NPU width exceeds u32")?,
        1,
    ];
    let filter_shape = [ksize as u32, ksize as u32, 1, channels as u32];
    let (output, detail) =
        super::npu_graph::execute(&input, shape, &filters, filter_shape, scale as u32)?;
    let expected = product(&[width, height, channels])?;
    if output.len() != expected {
        return Err(format!(
            "NPU graph returned {} values; expected {expected}",
            output.len()
        ));
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(expected)
        .map_err(|e| e.to_string())?;
    for bits in output {
        let value = half::from_f16(bits);
        if !value.is_finite() {
            return Err("NPU graph returned non-finite output".into());
        }
        result.push(value.clamp(0.0, 1.0));
    }
    Ok((result, detail))
}

pub(super) fn model_filters(
    weights: &[f32],
    input_channels: usize,
    output_channels: usize,
) -> Result<Vec<u16>, String> {
    let mut filters = Vec::new();
    filters
        .try_reserve_exact(weights.len())
        .map_err(|e| e.to_string())?;
    for ky in 0..3 {
        for kx in 0..3 {
            for c in 0..input_channels {
                for o in 0..output_channels {
                    filters.push(half_finite(
                        weights[((o * input_channels + c) * 3 + ky) * 3 + kx],
                    )?);
                }
            }
        }
    }
    Ok(filters)
}

#[cfg(windows)]
pub(super) fn convolve(
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
) -> Result<(Vec<f32>, String), String> {
    let plane = product(&[width, height])?;
    if width == 0
        || height == 0
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != product(&[plane, input_channels])?
        || weights.len() != product(&[output_channels, input_channels, 9])?
    {
        return Err("NPU convolution dimensions do not match input".into());
    }
    let pw = width.checked_add(2).ok_or("NPU width overflow")?;
    let ph = height.checked_add(2).ok_or("NPU height overflow")?;
    let mut input = Vec::new();
    input
        .try_reserve_exact(product(&[pw, ph, input_channels])?)
        .map_err(|e| e.to_string())?;
    for y in 0..ph {
        for x in 0..pw {
            for c in 0..input_channels {
                let value = if x == 0 || y == 0 || x == pw - 1 || y == ph - 1 {
                    0.0
                } else {
                    pixels[c * plane + (y - 1) * width + x - 1]
                };
                input.push(half_finite(value)?);
            }
        }
    }
    let filters = model_filters(weights, input_channels, output_channels)?;
    let shape = [
        1,
        u32::try_from(ph).map_err(|_| "NPU height exceeds u32")?,
        u32::try_from(pw).map_err(|_| "NPU width exceeds u32")?,
        u32::try_from(input_channels).map_err(|_| "NPU channels exceed u32")?,
    ];
    let filter_shape = [
        3,
        3,
        shape[3],
        u32::try_from(output_channels).map_err(|_| "NPU channels exceed u32")?,
    ];
    let (output, detail) = super::npu_graph::execute(&input, shape, &filters, filter_shape, 1)?;
    let count = product(&[plane, output_channels])?;
    if output.len() != count {
        return Err(format!(
            "NPU graph returned {} values; expected {count}",
            output.len()
        ));
    }
    let mut result = vec![0.0; count];
    for y in 0..height {
        for x in 0..width {
            for o in 0..output_channels {
                let value = half::from_f16(output[(y * width + x) * output_channels + o]);
                if !value.is_finite() {
                    return Err("NPU graph returned non-finite output".into());
                }
                result[o * plane + y * width + x] = value;
            }
        }
    }
    Ok((result, detail))
}

#[cfg(windows)]
pub(super) fn convolve_model_nhwc_f16_into(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[super::ModelLayer<'_>],
    input_channels: usize,
    output_channels: usize,
    model_key: [u64; 2],
    input_buf: &mut Vec<u16>,
    output_buf: &mut Vec<u16>,
) -> Result<String, String> {
    let plane = product(&[width, height])?;
    if width == 0
        || height == 0
        || layers.is_empty()
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != product(&[plane, input_channels])?
    {
        return Err("NPU model dimensions do not match input".into());
    }
    if layers[0].in_channels != input_channels
        || layers[layers.len() - 1].out_channels != output_channels
        || layers
            .windows(2)
            .any(|pair| pair[0].out_channels != pair[1].in_channels)
    {
        return Err("NPU model layers do not form one channel chain".into());
    }
    let in_count = product(&[plane, input_channels])?;
    input_buf.clear();
    if input_buf.capacity() < in_count {
        input_buf
            .try_reserve_exact(in_count - input_buf.capacity())
            .map_err(|e| e.to_string())?;
    }
    for y in 0..height {
        for x in 0..width {
            for c in 0..input_channels {
                input_buf.push(half_finite(pixels[c * plane + y * width + x])?);
            }
        }
    }
    let shape = [
        1,
        u32::try_from(height).map_err(|_| "NPU height exceeds u32")?,
        u32::try_from(width).map_err(|_| "NPU width exceeds u32")?,
        u32::try_from(input_channels).map_err(|_| "NPU channels exceed u32")?,
    ];
    let detail =
        super::npu_graph::execute_model_into(input_buf, shape, layers, model_key, output_buf)?;
    let count = product(&[plane, output_channels])?;
    if output_buf.len() != count {
        return Err(format!(
            "NPU model graph returned {} values; expected {count}",
            output_buf.len()
        ));
    }
    Ok(detail)
}

#[cfg(windows)]
pub(super) fn convolve_model_nhwc_f16(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[super::ModelLayer<'_>],
    input_channels: usize,
    output_channels: usize,
    model_key: [u64; 2],
) -> Result<(Vec<u16>, String), String> {
    let mut input_buf = Vec::new();
    let mut output_buf = Vec::new();
    let detail = convolve_model_nhwc_f16_into(
        pixels,
        width,
        height,
        layers,
        input_channels,
        output_channels,
        model_key,
        &mut input_buf,
        &mut output_buf,
    )?;
    Ok((output_buf, detail))
}

#[cfg(windows)]
pub(super) fn convolve_model(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[super::ModelLayer<'_>],
    input_channels: usize,
    output_channels: usize,
    model_key: [u64; 2],
) -> Result<(Vec<f32>, String), String> {
    let (output, detail) = convolve_model_nhwc_f16(
        pixels,
        width,
        height,
        layers,
        input_channels,
        output_channels,
        model_key,
    )?;
    let plane = product(&[width, height])?;
    let count = product(&[plane, output_channels])?;
    let lut = half::from_f16_lut();
    let mut result = vec![0.0f32; count];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * output_channels;
            let px = y * width + x;
            for o in 0..output_channels {
                let value = lut[usize::from(output[base + o])];
                if !value.is_finite() {
                    return Err("NPU model graph returned non-finite output".into());
                }
                result[o * plane + px] = value;
            }
        }
    }
    Ok((result, detail))
}

