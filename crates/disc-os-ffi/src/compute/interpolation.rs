//! Normalized spatial phases for the picture operators.
fn cubic(distance: f32) -> f32 {
    let x = distance.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

pub(crate) fn phase_weights(phase: u32, scale: u32) -> Vec<f32> {
    if scale == 1 {
        return vec![0.125, 0.75, 0.125];
    }
    let center = (f64::from(phase) + 0.5) / f64::from(scale) - 0.5;
    let mut weights: Vec<f32> = (-2..=2)
        .map(|offset| cubic(offset as f32 - center as f32))
        .collect();
    let sum: f32 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

/// Four shifted input planes let a single 3x3 device convolution cover
/// the complete 5x5 support. Only packing and phase interleaving run here.
pub(crate) fn bicubic(
    pixels: &[f32],
    width: usize,
    height: usize,
    convolve: impl FnOnce(&[f32], usize, usize, usize, usize, &[f32]) -> Result<Vec<f32>, String>,
) -> Result<Vec<f32>, String> {
    let area = width.checked_mul(height).ok_or("bicubic tile overflow")?;
    if width == 0 || height == 0 || pixels.len() != area || pixels.iter().any(|v| !v.is_finite()) {
        return Err("bicubic input invalid".into());
    }
    let pw = width
        .checked_add(4)
        .ok_or("bicubic padded width overflow")?;
    let ph = height
        .checked_add(4)
        .ok_or("bicubic padded height overflow")?;
    let plane = pw.checked_mul(ph).ok_or("bicubic padded area overflow")?;
    let size = plane
        .checked_mul(4)
        .ok_or("bicubic input channels overflow")?;
    let mut input = Vec::new();
    input
        .try_reserve_exact(size)
        .map_err(|_| "bicubic input allocation failed")?;
    for channel in 0..4 {
        let sx = if channel & 1 == 0 { -1isize } else { 1 };
        let sy = if channel & 2 == 0 { -1isize } else { 1 };
        for y in 0..ph {
            let iy = (y as isize - 2 + sy).clamp(0, height as isize - 1) as usize;
            for x in 0..pw {
                let ix = (x as isize - 2 + sx).clamp(0, width as isize - 1) as usize;
                input.push(pixels[iy * width + ix]);
            }
        }
    }
    let mut weights = vec![0.0f32; 4 * 4 * 9];
    for phase in 0..4 {
        let wx = phase_weights((phase & 1) as u32, 2);
        let wy = phase_weights((phase >> 1) as u32, 2);
        for dy in -2..=2 {
            for dx in -2..=2 {
                let channel = usize::from(dx > 0) | (usize::from(dy > 0) << 1);
                let kx = (dx - if dx > 0 { 1 } else { -1 } + 1) as usize;
                let ky = (dy - if dy > 0 { 1 } else { -1 } + 1) as usize;
                weights[((phase * 4 + channel) * 3 + ky) * 3 + kx] =
                    wy[(dy + 2) as usize] * wx[(dx + 2) as usize];
            }
        }
    }
    let planes = convolve(&input, pw, ph, 4, 4, &weights)?;
    if planes.len() != size {
        return Err("incorrect device phase count".into());
    }
    let ow = width
        .checked_mul(2)
        .ok_or("bicubic output width overflow")?;
    let oh = height
        .checked_mul(2)
        .ok_or("bicubic output height overflow")?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(ow.checked_mul(oh).ok_or("bicubic output area overflow")?)
        .map_err(|_| "bicubic output allocation failed")?;
    for y in 0..oh {
        for x in 0..ow {
            let phase = (y & 1) * 2 + (x & 1);
            let index = phase * plane + (y / 2 + 2) * pw + x / 2 + 2;
            output.push(planes[index]);
        }
    }
    Ok(output)
}
