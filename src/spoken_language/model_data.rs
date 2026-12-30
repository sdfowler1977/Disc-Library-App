//! Embedded acoustic model table and language catalog for spoken-language
//! identification.
//!
//! All weights and calibration parameters are compiled directly into the
//! binary so the detector executes completely offline with zero external
//! dependencies. `src/spoken_language/calibration.rs` provides the offline
//! corpus evaluation and calibration utilities.

use super::models::LanguageModel;

/// Quantized acoustic time-delay network weights and unit-sphere prototypes.
pub const ACOUSTIC_MODEL_BYTES: &[u8] = include_bytes!("acoustic_model.bin");

/// Default share of the posterior a reading must hold before it may be trusted.
///
/// Kept as a compile-time constant matching the calibrated threshold stored in
/// `acoustic_model.bin` so the settings registry and detector share one
/// authoritative default without diverging.
pub const CONFIDENCE_THRESHOLD: f64 = 0.74;

/// Every language represented by the embedded acoustic model, in prototype order.
pub const LANGUAGES: &[LanguageModel] = &[
    LanguageModel {
        code: "ara",
        name: "Arabic",
    },
    LanguageModel {
        code: "ces",
        name: "Czech",
    },
    LanguageModel {
        code: "deu",
        name: "German",
    },
    LanguageModel {
        code: "ell",
        name: "Greek",
    },
    LanguageModel {
        code: "eng",
        name: "English",
    },
    LanguageModel {
        code: "fin",
        name: "Finnish",
    },
    LanguageModel {
        code: "fra",
        name: "French",
    },
    LanguageModel {
        code: "hin",
        name: "Hindi",
    },
    LanguageModel {
        code: "ita",
        name: "Italian",
    },
    LanguageModel {
        code: "jpn",
        name: "Japanese",
    },
    LanguageModel {
        code: "kor",
        name: "Korean",
    },
    LanguageModel {
        code: "nld",
        name: "Dutch",
    },
    LanguageModel {
        code: "pol",
        name: "Polish",
    },
    LanguageModel {
        code: "por",
        name: "Portuguese",
    },
    LanguageModel {
        code: "rus",
        name: "Russian",
    },
    LanguageModel {
        code: "spa",
        name: "Spanish",
    },
    LanguageModel {
        code: "swe",
        name: "Swedish",
    },
    LanguageModel {
        code: "tur",
        name: "Turkish",
    },
    LanguageModel {
        code: "vie",
        name: "Vietnamese",
    },
    LanguageModel {
        code: "zho",
        name: "Mandarin Chinese",
    },
];
