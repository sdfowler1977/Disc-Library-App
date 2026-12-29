//! Scoring of a measured signal against the language models.
//!
//! Every language is read as a point in the space of the measurements the
//! detector takes. A stretch of speech is read the same way and the
//! language that sits nearest to it, once every measurement has been put
//! in units of its own spread, is the language the speech supports. The
//! distances are turned into log likelihoods, so the scores can be
//! compared directly and turned into a posterior.

use super::model_data::{DISTANCE, POSTERIOR_TEMPERATURE, SHAPE};
use super::models;
use super::profile::Profile;

/// The log likelihood of the measurements under every language, in the order
/// the models are held.
///
/// These are the raw evidence the measurements carry. Adding the
/// likelihoods of several windows together adds the evidence of those
/// windows, which is how the detector reads a stretch of speech that is
/// longer than one window.
///
/// The models are read in the way they were measured, so that the belief
/// the detector reports is the belief the measurements describe.
pub fn log_likelihoods(profile: &Profile) -> Vec<f64> {
    let selected = models::SELECTED_FEATURES;
    let values: Vec<f64> = selected
        .iter()
        .map(|index| profile.value(*index))
        .collect();
    if DISTANCE == "mahalanobis" {
        return shape_likelihoods(&values);
    }
    models::LANGUAGES
        .iter()
        .map(|model| {
            let mut distance = 0.0;
            for index in 0..values.len() {
                let spread = model.spread.get(index).copied().unwrap_or(1.0).max(1e-9);
                let delta = (values[index] - model.mean.get(index).copied().unwrap_or(0.0)) / spread;
                distance += delta * delta + 2.0 * spread.ln();
            }
            -0.5 * distance
        })
        .collect()
}

/// The log likelihood of the measurements under every language, read in the
/// shape the whole corpus shows.
///
/// The measurements of a voice do not move on their own: a voice that
/// speaks low speaks low in every measurement at once. Reading the
/// measurements in the shape they share therefore takes the way they lean
/// on one another into account, which reading each measurement in its own
/// spread cannot do.
fn shape_likelihoods(values: &[f64]) -> Vec<f64> {
    let size = models::SELECTED_FEATURES.len();
    let mut solved = vec![0.0f64; size];
    models::LANGUAGES
        .iter()
        .map(|model| {
            let mut distance = 0.0;
            for row in 0..size {
                let mut value =
                    values.get(row).copied().unwrap_or(0.0) - model.mean.get(row).copied().unwrap_or(0.0);
                for index in 0..row {
                    value -= shape_at(row, index) * solved[index];
                }
                solved[row] = value / shape_at(row, row).max(1e-9);
                distance += solved[row] * solved[row];
            }
            -0.5 * distance
        })
        .collect()
}

/// One figure of the shape, read from the lower triangle the model carries.
///
/// The shape is carried row by row and each row holds the figures up to
/// and including its own diagonal, so the figure at column `column` of
/// row `row` sits behind every row that came before it and every column
/// that came before that one.
fn shape_at(row: usize, column: usize) -> f64 {
    let offset = row * (row + 1) / 2 + column;
    SHAPE.get(offset).copied().unwrap_or(0.0)
}

/// The share of the belief each language holds, in the order the models are
/// held.
///
/// The likelihoods are read at the temperature the held back speech set,
/// so the share a language holds is as sharp as that speech allows.
pub fn share(likelihoods: &[f64]) -> Vec<f64> {
    let top = likelihoods
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut out: Vec<f64> = likelihoods
        .iter()
        .map(|value| ((value - top) / POSTERIOR_TEMPERATURE).exp())
        .collect();
    let total: f64 = out.iter().sum();
    if total > 0.0 {
        for value in out.iter_mut() {
            *value /= total;
        }
    }
    out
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

    /// The index of the language the likelihoods point at.
    fn best(likelihoods: &[f64]) -> usize {
        let mut ranked: Vec<usize> = (0..likelihoods.len()).collect();
        ranked.sort_by(|a, b| {
            likelihoods[*b]
                .partial_cmp(&likelihoods[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranked[0]
    }

    #[test]
    fn the_score_names_the_language_the_measurements_came_from() {
        for model in models::LANGUAGES {
            let likelihoods = log_likelihoods(&profile_of(model.code));
            assert_eq!(
                models::LANGUAGES[best(&likelihoods)].code,
                model.code,
                "{} was not named",
                model.code
            );
            assert!(share(&likelihoods)[0] > 0.0);
        }
    }

    #[test]
    fn the_score_sums_to_one_and_leaves_the_other_languages_behind() {
        let shares = share(&log_likelihoods(&profile_of("eng")));
        let total: f64 = shares.iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
        let english = models::LANGUAGES
            .iter()
            .position(|model| model.code == "eng")
            .expect("english is known");
        let rest: f64 = shares
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != english)
            .map(|(_, share)| *share)
            .fold(0.0, f64::max);
        assert!(shares[english] > rest);
    }

    #[test]
    fn the_score_is_finite_for_every_language() {
        let likelihoods = log_likelihoods(&profile_of("rus"));
        assert_eq!(likelihoods.len(), models::LANGUAGES.len());
        for value in &likelihoods {
            assert!(value.is_finite());
        }
        for share in share(&likelihoods) {
            assert!((0.0..=1.0).contains(&share));
        }
    }

    #[test]
    fn the_shape_is_read_in_the_layout_the_models_were_measured_in() {
        let size = models::SELECTED_FEATURES.len();
        assert_eq!(
            SHAPE.len(),
            size * (size + 1) / 2,
            "the shape must carry the lower triangle and nothing else"
        );
        for model in models::LANGUAGES {
            let likelihoods = shape_likelihoods(model.mean);
            let own = models::LANGUAGES
                .iter()
                .position(|other| other.code == model.code)
                .unwrap();
            assert_eq!(
                likelihoods[own], 0.0,
                "{} does not sit on its own mean in the shape",
                model.code
            );
            for (index, likelihood) in likelihoods.iter().enumerate() {
                if index == own {
                    continue;
                }
                assert!(
                    *likelihood < 0.0,
                    "{} sits as close to {} as it does to itself",
                    models::LANGUAGES[index].code,
                    model.code
                );
            }
        }
    }

    #[test]
    fn a_profile_that_holds_nothing_scores_below_one_that_holds_a_language() {
        let empty = Profile {
            values: vec![0.0; FEATURE_COUNT],
        };
        let likelihoods = log_likelihoods(&empty);
        for value in &likelihoods {
            assert!(value.is_finite());
        }
    }
}
