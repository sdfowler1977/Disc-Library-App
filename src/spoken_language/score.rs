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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spoken_language::models;

    #[test]
    fn posterior_shares_sum_to_one_and_rank_highest_logit_first() {
        let logits = vec![1.0, 5.0, 2.0, -1.0];
        let probs = share_at_temperature(&logits, 1.5);
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "sum={sum}");
        assert!(probs[1] > probs[2] && probs[2] > probs[0] && probs[0] > probs[3]);
    }

    #[test]
    fn embedded_network_matches_language_table_and_separates_prototypes() {
        let net = network::network();
        assert_eq!(net.num_classes(), models::LANGUAGES.len());
        let cal = network::calibration();
        assert!(cal.temperature.is_finite() && cal.temperature > 0.0);
        assert!(cal.confidence_threshold > 0.0 && cal.confidence_threshold < 1.0);
        assert!(
            (cal.confidence_threshold - super::super::model_data::CONFIDENCE_THRESHOLD).abs() < 1e-4,
            "model_data::CONFIDENCE_THRESHOLD must match embedded model header"
        );
        assert!(cal.unsupported_cosine_threshold > 0.0 && cal.unsupported_cosine_threshold < 1.0);
    }

    #[test]
    fn low_cosine_similarity_is_flagged_as_unsupported_language() {
        assert!(is_unsupported_language(0.05));
        assert!(is_unsupported_language(-0.2));
        assert!(is_unsupported_language(f64::NAN));
        assert!(!is_unsupported_language(0.95));
    }
}
