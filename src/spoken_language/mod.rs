//! Offline spoken-language identification.
//!
//! The detector reads the audio itself. It measures the speech in the
//! signal, compares those measurements against the acoustic model of every
//! language it knows, and reports the language the audio supports, the
//! confidence behind that answer and the stretches of the source that
//! carry it. Nothing outside the process is consulted: there is no model
//! download, no service call and no metadata shortcut, so a track whose
//! container claims one language and whose audio speaks another is reported
//! as it sounds.
//!
//! The chain is deliberately explicit:
//!
//! 1. [`dsp`] resamples and measures the signal.
//! 2. [`features`] turns the signal into per-frame measurements.
//! 3. [`voice`] reads the frames as speech, music or silence and pulls the
//!    vowel nuclei out of the speech.
//! 4. [`profile`] gathers the measurements of the whole stretch into one
//!    vector.
//! 5. [`models`] holds the acoustic model of every known language.
//! 6. [`score`] compares the measurements against the models and turns the
//!    scores into a posterior, a confidence and the per-stretch reading.
//!
//! [`selection`] sits beside the detector: it decides which audio track a
//! delivery leads with when the container's language tag and the spoken
//! language disagree.

mod dsp;
mod features;
mod model_data;
mod models;
mod profile;
pub mod selection;
mod score;
mod voice;

#[cfg(test)]
mod fit;

use serde::Serialize;

pub use models::LanguageModel;

/// Name of the detector, reported with every result.
pub const DETECTOR: &str = "in-house cepstral envelope, phonotactics and prosody model";

/// The share of the belief a reading must hold before it may be trusted.
///
/// The bar was measured on the speech the models were not fitted to. A
/// reading under it is reported as uncertain, and a track whose reading is
/// under it is never allowed to contradict its container tag.
///
/// It is a constant so that the settings registry can offer it as the
/// default of the reading without keeping a second copy of the number.
pub const fn default_minimum_confidence() -> f64 {
    model_data::CONFIDENCE_THRESHOLD
}

/// Shortest stretch of speech that can carry a language answer.
pub const MIN_SPEECH_SECONDS: f64 = 2.0;

/// Smallest share of a source that must hold speech.
pub const MIN_SPEECH_SHARE: f64 = 0.15;

/// Length of the window used to read a stretch of the source.
const SEGMENT_WINDOW_MS: u64 = 5000;

/// Hop between the windows used to read a stretch of the source.
const SEGMENT_HOP_MS: u64 = 1000;

/// Shortest window that can carry a language answer.
const MIN_SEGMENT_TOKENS: usize = 3;

/// One language the detector considered.
#[derive(Clone, Debug, Serialize)]
pub struct LanguageCandidate {
    /// ISO 639-2 code.
    pub language: &'static str,
    /// English name of the language.
    pub language_name: &'static str,
    /// Share of the posterior the language holds.
    pub confidence: f64,
}

/// One stretch of the source read in a single language.
#[derive(Clone, Debug, Serialize)]
pub struct LanguageSegment {
    /// Start of the stretch in milliseconds.
    pub start_ms: u64,
    /// End of the stretch in milliseconds.
    pub end_ms: u64,
    /// ISO 639-2 code.
    pub language: &'static str,
    /// English name of the language.
    pub language_name: &'static str,
    /// Share of the posterior the language holds across the stretch.
    pub confidence: f64,
}

/// The result of reading one source.
#[derive(Clone, Debug, Serialize)]
pub struct SpokenLanguageReport {
    /// ISO 639-2 code of the language the audio supports.
    pub language: &'static str,
    /// English name of the language the audio supports.
    pub language_name: &'static str,
    /// Share of the posterior the language holds.
    pub confidence: f64,
    /// Whether the detector was not sure enough to name the language.
    pub uncertain: bool,
    /// Why the answer is or is not uncertain.
    pub reason: &'static str,
    /// The languages the detector considered, best first.
    pub candidates: Vec<LanguageCandidate>,
    /// The stretches of the source and the language each carries.
    pub segments: Vec<LanguageSegment>,
    /// Seconds of the source read as speech.
    pub speech_seconds: f64,
    /// Seconds of the source read as music.
    pub music_seconds: f64,
    /// Seconds of the source read as silence.
    pub silence_seconds: f64,
    /// Seconds of the source examined.
    pub analyzed_seconds: f64,
    /// Vowel nuclei read in the source.
    pub syllables: usize,
    /// Name of the detector that produced the result.
    pub detector: &'static str,
}

/// The language read from one audio track of a media file.
#[derive(Clone, Debug, Serialize)]
pub struct TrackLanguage {
    /// Index of the track inside the container.
    pub track: usize,
    /// Language code the container declares for the track.
    pub declared: String,
    /// ISO 639-2 code the detector read from the audio.
    pub detected: &'static str,
    /// Share of the posterior the detected language holds.
    pub confidence: f64,
    /// Whether the detector was not sure enough to name the language.
    pub uncertain: bool,
}

/// Read the spoken language out of interleaved samples.
///
/// `minimum_confidence` is the share of the posterior a reading must hold
/// before it may be trusted. It is the caller's own bar, so the reading
/// reports the same certainty the caller will act on.
pub fn analyze_samples(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    minimum_confidence: f64,
) -> SpokenLanguageReport {
    let mono = dsp::to_mono(samples, channels.max(1));
    analyze_mono(&mono, sample_rate, minimum_confidence)
}

/// Read the spoken language out of mono samples already at the analysis rate.
fn analyze_mono(mono: &[f64], sample_rate: u32, minimum_confidence: f64) -> SpokenLanguageReport {
    let resampled = dsp::resample(mono, sample_rate, dsp::ANALYSIS_RATE);
    let set = features::extract(&resampled, dsp::ANALYSIS_RATE);
    let analysis = voice::analyze(&set);
    let scored = match profile::profile(&analysis.tokens, &set.frames, &analysis.classes) {
        Some(measured) => score::score(&measured),
        None => Vec::new(),
    };
    build_report(&analysis, &scored, &set, minimum_confidence)
}

fn build_report(
    analysis: &voice::VoiceAnalysis,
    scored: &[score::ScoredLanguage],
    set: &features::FrameSet,
    minimum_confidence: f64,
) -> SpokenLanguageReport {
    let top = scored.first();
    let runner_up = scored.get(1);
    let margin = match (top, runner_up) {
        (Some(first), Some(second)) => first.score - second.score,
        (Some(first), None) => first.score,
        _ => 0.0,
    };
    let confidence = top.map(|entry| entry.probability).unwrap_or(0.0);

    let speech_share = if analysis.analyzed_seconds > 0.0 {
        analysis.speech_seconds / analysis.analyzed_seconds
    } else {
        0.0
    };
    let reason = if analysis.speech_seconds < MIN_SPEECH_SECONDS {
        "not_enough_speech"
    } else if speech_share < MIN_SPEECH_SHARE {
        "mostly_not_speech"
    } else if margin < model_data::CONFIDENCE_MARGIN {
        "close_candidates"
    } else if confidence < minimum_confidence {
        "low_confidence"
    } else {
        "identified"
    };
    let uncertain = reason != "identified";

    let candidates = scored
        .iter()
        .take(6)
        .map(|entry| LanguageCandidate {
            language: entry.model.code,
            language_name: entry.model.name,
            confidence: entry.probability,
        })
        .collect();

    let segments = read_segments(analysis, set);

    SpokenLanguageReport {
        language: top.map(|entry| entry.model.code).unwrap_or("und"),
        language_name: top.map(|entry| entry.model.name).unwrap_or("Undetermined"),
        confidence,
        uncertain,
        reason,
        candidates,
        segments,
        speech_seconds: analysis.speech_seconds,
        music_seconds: analysis.music_seconds,
        silence_seconds: analysis.silence_seconds,
        analyzed_seconds: analysis.analyzed_seconds,
        syllables: analysis.tokens.len(),
        detector: DETECTOR,
    }
}

/// Read the language of every stretch of the source.
fn read_segments(analysis: &voice::VoiceAnalysis, set: &features::FrameSet) -> Vec<LanguageSegment> {
    if analysis.tokens.is_empty() {
        return Vec::new();
    }
    let total_ms = (analysis.analyzed_seconds * 1000.0) as u64;
    if total_ms < SEGMENT_WINDOW_MS {
        return Vec::new();
    }
    let hop = u64::from(dsp::HOP_MS.max(1));
    let mut raw: Vec<LanguageSegment> = Vec::new();
    let mut start = 0u64;
    while start + SEGMENT_WINDOW_MS <= total_ms {
        let end = start + SEGMENT_WINDOW_MS;
        let window_tokens: Vec<voice::VowelToken> = analysis
            .tokens
            .iter()
            .filter(|token| {
                let middle = (token.start_ms + token.end_ms) / 2;
                middle >= start && middle < end
            })
            .cloned()
            .collect();
        if window_tokens.len() >= MIN_SEGMENT_TOKENS {
            let first = (start / hop) as usize;
            let last = ((end / hop) as usize).min(set.frames.len());
            if last > first {
                let window_frames = &set.frames[first..last];
                let window_classes = &analysis.classes[first..last];
                let window_profile =
                    profile::profile(&window_tokens, window_frames, window_classes);
                if let Some(measured) = window_profile {
                    let window_scored = score::score(&measured);
                    if let Some(best) = window_scored.first() {
                        raw.push(LanguageSegment {
                            start_ms: start,
                            end_ms: end,
                            language: best.model.code,
                            language_name: best.model.name,
                            confidence: best.probability,
                        });
                    }
                }
            }
        }
        start += SEGMENT_HOP_MS;
    }
    merge_segments(raw)
}

/// Join neighbouring stretches that carry the same language.
fn merge_segments(raw: Vec<LanguageSegment>) -> Vec<LanguageSegment> {
    let mut merged: Vec<LanguageSegment> = Vec::new();
    for segment in raw {
        match merged.last_mut() {
            Some(last) if last.language == segment.language => {
                last.end_ms = segment.end_ms;
                last.confidence = last.confidence.max(segment.confidence);
            }
            _ => merged.push(segment),
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_reported_as_uncertain_rather_than_guessed() {
        let samples = vec![0.0f32; 16_000];
        let report = analyze_samples(&samples, 1, 16_000, default_minimum_confidence());
        assert!(report.uncertain);
        assert_eq!(report.reason, "not_enough_speech");
        assert_eq!(report.speech_seconds, 0.0);
        assert_eq!(report.syllables, 0);
    }

    #[test]
    fn noise_is_reported_as_uncertain_rather_than_guessed() {
        let mut seed = 0x1234_5678u64;
        let samples: Vec<f32> = (0..16_000)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0) * 0.3
            })
            .collect();
        let report = analyze_samples(&samples, 1, 16_000, default_minimum_confidence());
        assert!(report.uncertain);
        assert!(report.speech_seconds < 1.0, "{}", report.speech_seconds);
    }

    #[test]
    fn a_tone_carries_no_vowel_nuclei() {
        let samples: Vec<f32> = (0..16_000)
            .map(|index| {
                (2.0 * std::f64::consts::PI * 300.0 * index as f64 / 16_000.0).sin() as f32 * 0.3
            })
            .collect();
        let report = analyze_samples(&samples, 1, 16_000, default_minimum_confidence());
        assert_eq!(report.syllables, 0);
        assert!(report.uncertain);
    }

    #[test]
    fn the_settings_registry_offers_the_measured_bar_as_its_default() {
        let bar = default_minimum_confidence();
        let descriptors = crate::settings_registry::built_in_descriptors();
        let descriptor = descriptors
            .iter()
            .find(|descriptor| descriptor.key == "disc.spoken_language_minimum_confidence")
            .expect("the registry publishes the trust bar");
        assert_eq!(
            descriptor.default,
            crate::settings_registry::SettingValue::Float(bar),
            "the registry default and the measured bar disagree"
        );

        let operation = crate::settings_registry::OPERATIONS
            .iter()
            .find(|row| row.0 == "spoken_language")
            .expect("the registry publishes the operation");
        let defaults: serde_json::Value =
            serde_json::from_str(operation.2).expect("the operation defaults are one document");
        let shown = defaults["minimum_confidence"]
            .as_f64()
            .expect("the operation names the bar");
        assert!(
            (shown - bar).abs() < 1e-9,
            "the operation shows {shown} and the measured bar is {bar}"
        );
    }

    #[test]
    fn interleaved_stereo_is_read_as_the_same_speech_as_its_mono_mix() {
        let mono: Vec<f32> = (0..32_000)
            .map(|index| {
                let t = index as f64 / 16_000.0;
                ((2.0 * std::f64::consts::PI * 180.0 * t).sin() * 0.4
                    + (2.0 * std::f64::consts::PI * 900.0 * t).sin() * 0.2) as f32
            })
            .collect();
        let mut stereo = Vec::with_capacity(mono.len() * 2);
        for value in &mono {
            stereo.push(*value);
            stereo.push(*value);
        }
        let from_stereo = analyze_samples(&stereo, 2, 16_000, default_minimum_confidence());
        let from_mono = analyze_samples(&mono, 1, 16_000, default_minimum_confidence());
        assert_eq!(from_stereo.language, from_mono.language);
        assert_eq!(from_stereo.syllables, from_mono.syllables);
    }
}
