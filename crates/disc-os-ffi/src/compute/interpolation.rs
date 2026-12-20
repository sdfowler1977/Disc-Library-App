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
