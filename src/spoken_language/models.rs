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

