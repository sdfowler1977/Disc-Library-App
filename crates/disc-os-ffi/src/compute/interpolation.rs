//! Normalized spatial phases for the picture operators.

/// Spatial resampling kernel for 2× accelerator execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResampleKernel {
    Nearest,
    Bilinear,
    Bicubic,
    Lanczos3,
}

fn cubic(distance: f64) -> f64 {
    let x = distance.abs();
    if x <= 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

fn lanczos3(distance: f64) -> f64 {
    let a = distance.abs();
    if a >= 3.0 {
        0.0
    } else if a == 0.0 {
        1.0
    } else {
        let p = std::f64::consts::PI * a;
        let q = p / 3.0;
        (p.sin() / p) * (q.sin() / q)
    }
}

/// Support radius in source samples for one 2× spatial resampling kernel.
pub(crate) fn kernel_radius(kernel: ResampleKernel) -> usize {
    match kernel {
        ResampleKernel::Nearest | ResampleKernel::Bilinear => 1,
        ResampleKernel::Bicubic => 2,
        ResampleKernel::Lanczos3 => 3,
    }
}

/// Separable 1D tap weights over `[-radius ..= +radius]` matching the CPU
/// reference executor for 2× spatial resampling (`scale == 2`) or 1× denoise.
pub(crate) fn kernel_phase_weights(kernel: ResampleKernel, phase: u32, scale: u32) -> Vec<f32> {
    if scale == 1 {
        return vec![0.125, 0.75, 0.125];
    }
    let radius = kernel_radius(kernel) as i32;
    let center = (f64::from(phase) + 0.5) / f64::from(scale) - 0.5;
    match kernel {
        ResampleKernel::Nearest => {
            let target = (center + 0.5).floor() as i32;
            (-radius..=radius)
                .map(|offset| if offset == target { 1.0 } else { 0.0 })
                .collect()
        }
        ResampleKernel::Bilinear => (-radius..=radius)
            .map(|offset| {
                let d = (f64::from(offset) - center).abs();
                (1.0 - d).max(0.0) as f32
            })
            .collect(),
        ResampleKernel::Bicubic => {
            let mut weights: Vec<f64> = (-radius..=radius)
                .map(|offset| cubic(f64::from(offset) - center))
                .collect();
            let sum: f64 = weights.iter().sum();
            if sum != 0.0 {
                for weight in &mut weights {
                    *weight /= sum;
                }
            }
            weights.into_iter().map(|w| w as f32).collect()
        }
        ResampleKernel::Lanczos3 => (-radius..=radius)
            .map(|offset| lanczos3(f64::from(offset) - center) as f32)
            .collect(),
    }
}

#[allow(dead_code)]
pub(crate) fn phase_weights(phase: u32, scale: u32) -> Vec<f32> {
    kernel_phase_weights(ResampleKernel::Bicubic, phase, scale)
}

