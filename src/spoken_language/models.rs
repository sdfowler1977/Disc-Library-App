//! Acoustic models for the languages the detector knows.
//!
//! Every language carries the expectation of each measurement the
//! detector takes, together with the spread of that measurement across
//! the speech of the language. The figures were measured from public
//! domain read speech and are written down in [`super::model_data`], so
//! the detector carries no model file and consults nothing but the audio
//! it is given.

use super::model_data::FEATURE_INDEXES;

/// The acoustic model of one language.
#[derive(Clone, Copy, Debug)]
pub struct LanguageModel {
    /// ISO 639-2 code.
    pub code: &'static str,
    /// English name.
    pub name: &'static str,
    /// Mean of every measurement the models use, in the order of
    /// [`FEATURE_INDEXES`].
    pub mean: &'static [f64],
    /// Spread of every measurement within this language's own speech, in
    /// the order of [`FEATURE_INDEXES`].
    pub spread: &'static [f64],
}

/// The measurements the models use.
pub const SELECTED_FEATURES: &[usize] = FEATURE_INDEXES;

/// Every language the detector can name.
pub use super::model_data::LANGUAGES;

/// Look up a language by its ISO 639-2 code.
pub fn by_code(code: &str) -> Option<&'static LanguageModel> {
    let wanted = code.trim().to_ascii_lowercase();
    LANGUAGES.iter().find(|model| model.code == wanted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_language_has_a_distinct_code_and_a_usable_model() {
        let mut codes: Vec<&str> = LANGUAGES.iter().map(|model| model.code).collect();
        codes.sort_unstable();
        let count = codes.len();
        codes.dedup();
        assert_eq!(codes.len(), count, "language codes must be unique");
        assert!(LANGUAGES.len() >= 2, "the detector needs more than one language");
        for model in LANGUAGES {
            assert!(model.name.len() > 2, "{} needs a name", model.code);
            assert_eq!(
                model.mean.len(),
                FEATURE_INDEXES.len(),
                "{} needs a mean for every measurement",
                model.code
            );
            assert_eq!(
                model.spread.len(),
                FEATURE_INDEXES.len(),
                "{} needs a spread for every measurement",
                model.code
            );
            assert!(
                model.mean.iter().all(|value| value.is_finite()),
                "{} holds a measurement that is not a number",
                model.code
            );
            assert!(
                model.spread.iter().all(|value| value.is_finite() && *value > 0.0),
                "{} holds a spread that is not a usable number",
                model.code
            );
        }
    }

    #[test]
    fn the_measurements_of_the_models_are_the_ones_the_profile_carries() {
        assert!(!FEATURE_INDEXES.is_empty());
        for index in FEATURE_INDEXES {
            assert!(*index < super::super::profile::FEATURE_COUNT);
        }
    }

    #[test]
    fn language_lookup_accepts_the_written_code() {
        assert_eq!(by_code("spa").map(|m| m.name), Some("Spanish"));
        assert_eq!(by_code(" ENG ").map(|m| m.code), Some("eng"));
        assert!(by_code("xyz").is_none());
    }
}
