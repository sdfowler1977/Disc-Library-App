//! Acoustic language definitions for the spoken-language detector.
//!
//! Every modeled language carries its ISO 639-2 code and English name in the
//! exact order expected by the embedded acoustic encoder prototypes in
//! [`super::model_data`]. Nothing outside the binary is read at runtime.

/// Descriptor of one supported language in the acoustic model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanguageModel {
    /// ISO 639-2 code.
    pub code: &'static str,
    /// English name.
    pub name: &'static str,
}

/// Every language the detector models.
pub use super::model_data::LANGUAGES;

/// Look up a supported language by its ISO 639-2 code.
pub fn by_code(code: &str) -> Option<&'static LanguageModel> {
    let wanted = code.trim().to_ascii_lowercase();
    LANGUAGES.iter().find(|model| model.code == wanted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_language_has_a_distinct_code_and_name() {
        let mut codes: Vec<&str> = LANGUAGES.iter().map(|model| model.code).collect();
        codes.sort_unstable();
        let count = codes.len();
        codes.dedup();
        assert_eq!(codes.len(), count, "language codes must be unique");
        assert!(
            LANGUAGES.len() >= 20,
            "the detector must cover at least twenty languages"
        );
        for model in LANGUAGES {
            assert_eq!(model.code.len(), 3, "{} must be ISO 639-2", model.code);
            assert!(model.name.len() > 2, "{} needs a name", model.code);
        }
    }

    #[test]
    fn language_lookup_accepts_the_written_code() {
        assert_eq!(by_code("spa").map(|m| m.name), Some("Spanish"));
        assert_eq!(by_code(" ENG ").map(|m| m.code), Some("eng"));
        assert_eq!(by_code("jpn").map(|m| m.name), Some("Japanese"));
        assert_eq!(by_code("zho").map(|m| m.name), Some("Mandarin Chinese"));
        assert!(by_code("xyz").is_none());
    }
}
