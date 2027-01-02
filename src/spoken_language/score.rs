//! Posterior probability calibration and scoring utilities over acoustic
//! language logits.

use super::network;

/// Convert raw language logits into calibrated posterior probabilities using
/// the held-out temperature carried in the embedded acoustic model.
pub fn share(logits: &[f64]) -> Vec<f64> {
    share_at_temperature(logits, network::calibration().temperature)
}

/// Convert raw language logits into posterior probabilities at a specific
/// temperature.
pub fn share_at_temperature(logits: &[f64], temperature: f64) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let temp = temperature.max(1e-3);
    let top = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut out: Vec<f64> = logits
        .iter()
        .map(|value| ((value - top) / temp).exp())
        .collect();
    let total: f64 = out.iter().sum();
    if total > 0.0 && total.is_finite() {
        for value in &mut out {
            *value /= total;
        }
    }
    out
}

/// Return whether the strongest prototype similarity indicates an unsupported
/// language outside the modeled language set.
pub fn is_unsupported_language(max_cosine: f64) -> bool {
    !max_cosine.is_finite() || max_cosine < network::calibration().unsupported_cosine_threshold
}

