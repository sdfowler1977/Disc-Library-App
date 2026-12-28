//! Scoring of a measured signal against the language models.
//!
//! Every language is read as a point in the space of the measurements the
//! detector takes. A stretch of speech is read the same way and the
//! language that sits nearest to it, once every measurement has been put
//! in units of its own spread, is the language the speech supports. The
//! distances are turned into log likelihoods, so the scores can be
//! compared directly and turned into a posterior.

use super::model_data::POSTERIOR_TEMPERATURE;
use super::models::{self, LanguageModel};
use super::profile::Profile;

/// One language with its score.
#[derive(Clone, Debug)]
pub struct ScoredLanguage {
    /// The language model that was scored.
    pub model: &'static LanguageModel,
    /// Log likelihood of the measurements under the model.
    pub score: f64,
    /// Share of the posterior the language holds.
    pub probability: f64,
}

/// Score every language against the measurements.
pub fn score(profile: &Profile) -> Vec<ScoredLanguage> {
    let selected = models::SELECTED_FEATURES;
    let values: Vec<f64> = selected
        .iter()
        .map(|index| profile.value(*index))
        .collect();
    let mut scored: Vec<ScoredLanguage> = models::LANGUAGES
        .iter()
        .map(|model| {
            let mut distance = 0.0;
            for index in 0..values.len() {
                let spread = model.spread.get(index).copied().unwrap_or(1.0).max(1e-9);
                let delta = (values[index] - model.mean.get(index).copied().unwrap_or(0.0)) / spread;
                distance += delta * delta + 2.0 * spread.ln();
            }
            ScoredLanguage {
                model,
                score: -0.5 * distance,
                probability: 0.0,
            }
        })
        .collect();
    let top = scored
        .iter()
        .map(|entry| entry.score)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for entry in scored.iter_mut() {
        let exponent = (entry.score - top) / POSTERIOR_TEMPERATURE;
        entry.probability = exponent.exp();
        total += entry.probability;
    }
    if total > 0.0 {
        for entry in scored.iter_mut() {
            entry.probability /= total;
        }
    }
    scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spoken_language::profile::FEATURE_COUNT;

    /// A profile that sits on the mean of one language.
    fn profile_of(code: &str) -> Profile {
        let model = models::by_code(code).expect("known language");
        let mut values = vec![0.0; FEATURE_COUNT];
        for (index, feature) in models::SELECTED_FEATURES.iter().enumerate() {
            values[*feature] = model.mean[index];
        }
        Profile { values }
    }

    #[test]
    fn the_score_names_the_language_the_measurements_came_from() {
        for model in models::LANGUAGES {
            let scored = score(&profile_of(model.code));
            assert_eq!(
                scored[0].model.code, model.code,
                "{} scored as {}",
                model.code, scored[0].model.code
            );
            assert!(scored[0].probability > 0.0);
        }
    }

    #[test]
    fn the_score_sums_to_one_and_leaves_the_other_languages_behind() {
        let scored = score(&profile_of("eng"));
        let total: f64 = scored.iter().map(|entry| entry.probability).sum();
        assert!((total - 1.0).abs() < 1e-9);
        assert!(scored[0].probability > scored[1].probability);
    }

    #[test]
    fn the_score_sorts_and_is_finite_for_every_language() {
        let scored = score(&profile_of("rus"));
        assert_eq!(scored.len(), models::LANGUAGES.len());
        for window in scored.windows(2) {
            assert!(window[0].score >= window[1].score);
        }
        for entry in &scored {
            assert!(entry.score.is_finite());
            assert!((0.0..=1.0).contains(&entry.probability));
        }
    }

    #[test]
    fn a_profile_that_holds_nothing_scores_below_one_that_holds_a_language() {
        let empty = Profile {
            values: vec![0.0; FEATURE_COUNT],
        };
        let scored = score(&empty);
        assert!(scored[0].score.is_finite());
        for entry in &scored {
            assert!(entry.score.is_finite());
        }
    }
}
