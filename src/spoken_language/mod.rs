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

/// Length of one window of speech the detector reads.
///
/// The window is the unit the models were fitted on. A source is read in
/// several windows and the evidence of the windows is added together, so
/// a longer stretch of speech is read with more evidence than a shorter
/// one, and a source that carries less than one window cannot be read at
/// all.
///
/// The belief the reading carries is read from the evidence of one window,
/// so that the measured bar means the same thing for a short clip and for
/// a long track.
pub const WINDOW_SECONDS: f64 = 20.0;

/// Hop between the windows the detector reads.
pub const WINDOW_HOP_SECONDS: f64 = 10.0;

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
    let windows = read_windows(&analysis, &set, resampled.len());
    build_report(&analysis, &windows, minimum_confidence)
}

/// One window of the source the detector read.
struct Window {
    /// Start of the window in milliseconds.
    start_ms: u64,
    /// End of the window in milliseconds.
    end_ms: u64,
    /// Log likelihood under every language, in the order the models are held.
    likelihoods: Vec<f64>,
}

/// Read the source in the windows the models were fitted on.
///
/// The windows are laid out in the samples of the source, so that the
/// detector reads a track exactly as the models were fitted on the
/// recordings. They overlap, so the whole of the source is covered and no
/// part of it is counted twice in one window. A window that holds no
/// speech to measure is left out: it carries no evidence either for a
/// language or against one.
fn read_windows(
    analysis: &voice::VoiceAnalysis,
    set: &features::FrameSet,
    samples: usize,
) -> Vec<Window> {
    let rate = f64::from(dsp::ANALYSIS_RATE);
    let window = (WINDOW_SECONDS * rate) as usize;
    let hop = (WINDOW_HOP_SECONDS * rate).max(1.0) as usize;
    if samples < window {
        return Vec::new();
    }
    let mut starts: Vec<usize> = Vec::new();
    let mut start = 0usize;
    while start + window <= samples {
        starts.push(start);
        start += hop;
    }

    // The samples of one frame step, so that a window of samples is the
    // window of frames that covers the same stretch of the source.
    let step = (u64::from(dsp::ANALYSIS_RATE) * u64::from(dsp::HOP_MS.max(1)) / 1000).max(1)
        as usize;
    let mut windows = Vec::new();
    for start in starts {
        // The last window runs to the end of the audio that is there, so
        // that no stretch of the report reaches past the source.
        let end = (start + window).min(samples);
        let start_ms = (start as u64 * 1000) / u64::from(dsp::ANALYSIS_RATE);
        let end_ms = (end as u64 * 1000) / u64::from(dsp::ANALYSIS_RATE);
        let tokens: Vec<voice::VowelToken> = analysis
            .tokens
            .iter()
            .filter(|token| {
                let middle = (token.start_ms + token.end_ms) / 2;
                middle >= start_ms && middle < end_ms
            })
            .cloned()
            .collect();
        let first = start / step;
        let last = (end / step).min(set.frames.len());
        if last <= first {
            continue;
        }
        let frames = &set.frames[first..last];
        let classes = &analysis.classes[first..last];
        let Some(measured) = profile::profile(&tokens, frames, classes) else {
            continue;
        };
        windows.push(Window {
            start_ms,
            end_ms,
            likelihoods: score::log_likelihoods(&measured),
        });
    }
    windows
}

fn build_report(
    analysis: &voice::VoiceAnalysis,
    windows: &[Window],
    minimum_confidence: f64,
) -> SpokenLanguageReport {
    // The evidence of every window is gathered and averaged, so that the
    // belief the reading carries is the belief the windows agree on
    // rather than a number that grows with the length of the source.
    let mut totals = vec![0.0f64; models::LANGUAGES.len()];
    for window in windows {
        for (slot, likelihood) in window.likelihoods.iter().enumerate() {
            totals[slot] += *likelihood;
        }
    }
    // The belief the reading carries is read from the evidence of one
    // window, and not from the evidence of the whole source. A source
    // that carries more speech is read with more evidence, but it is held
    // to the same belief, so the measured bar means the same thing for a
    // short clip and for a long track.
    let count = windows.len().max(1) as f64;
    let averaged: Vec<f64> = totals.iter().map(|value| value / count).collect();
    let probabilities = score::share(&averaged);
    let mut ranked: Vec<usize> = (0..probabilities.len()).collect();
    ranked.sort_by(|a, b| {
        probabilities[*b]
            .partial_cmp(&probabilities[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // A source that carries no speech to measure is given no language.
    let best = if windows.is_empty() {
        None
    } else {
        ranked.first().copied()
    };
    let runner_up = ranked.get(1).copied();
    // The gap between the best language and the one behind it is measured
    // per window, so that a longer stretch of speech is not held to a
    // wider gap than a shorter one.
    let margin = match (best, runner_up) {
        (Some(first), Some(second)) => averaged[first] - averaged[second],
        _ => 0.0,
    };
    let confidence = best.map(|index| probabilities[index]).unwrap_or(0.0);

    let speech_share = if analysis.analyzed_seconds > 0.0 {
        analysis.speech_seconds / analysis.analyzed_seconds
    } else {
        0.0
    };
    let reason = if windows.is_empty() || analysis.speech_seconds < MIN_SPEECH_SECONDS {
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

    let candidates = if windows.is_empty() {
        // No window of the source carried speech to measure, so no
        // language was considered.
        Vec::new()
    } else {
        ranked
            .iter()
            .take(6)
            .map(|index| LanguageCandidate {
                language: models::LANGUAGES[*index].code,
                language_name: models::LANGUAGES[*index].name,
                confidence: probabilities[*index],
            })
            .collect()
    };

    let segments = read_segments(windows, analysis.analyzed_seconds);

    SpokenLanguageReport {
        language: best
            .map(|index| models::LANGUAGES[index].code)
            .unwrap_or("und"),
        language_name: best
            .map(|index| models::LANGUAGES[index].name)
            .unwrap_or("Undetermined"),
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
fn read_segments(windows: &[Window], analyzed_seconds: f64) -> Vec<LanguageSegment> {
    // The stretches of the report cover the audio that was analysed and
    // no more, so no stretch reaches past the reading.
    let analyzed_ms = (analyzed_seconds * 1000.0) as u64;
    let raw: Vec<LanguageSegment> = windows
        .iter()
        .enumerate()
        .filter_map(|(index, window)| {
            let probabilities = score::share(&window.likelihoods);
            let mut ranked: Vec<usize> = (0..probabilities.len()).collect();
            ranked.sort_by(|a, b| {
                probabilities[*b]
                    .partial_cmp(&probabilities[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let best = ranked.first().copied().unwrap_or(0);
            // The windows overlap, so a window answers only for the
            // stretch the next window does not also measure. The stretches
            // of the report then cover the source once, and no stretch of
            // the source carries two languages at once.
            let end_ms = windows
                .get(index + 1)
                .map(|next| next.start_ms.min(window.end_ms))
                .unwrap_or(window.end_ms)
                .min(analyzed_ms);
            let start_ms = window.start_ms.min(end_ms);
            if end_ms <= start_ms {
                return None;
            }
            Some(LanguageSegment {
                start_ms,
                end_ms,
                language: models::LANGUAGES[best].code,
                language_name: models::LANGUAGES[best].name,
                confidence: probabilities[best],
            })
        })
        .collect();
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
        assert_eq!(report.language, "und");
        assert_eq!(report.language_name, "Undetermined");
        assert_eq!(report.confidence, 0.0);
        assert!(report.candidates.is_empty());
    }

    /// A source that carries no speech to measure is given no language.
    #[test]
    fn a_source_without_a_single_window_is_given_no_language() {
        let analysis = voice::VoiceAnalysis {
            classes: Vec::new(),
            tokens: Vec::new(),
            speech_seconds: 0.0,
            music_seconds: 12.0,
            silence_seconds: 8.0,
            analyzed_seconds: 20.0,
        };
        let report = build_report(&analysis, &[], default_minimum_confidence());
        assert_eq!(report.language, "und");
        assert_eq!(report.language_name, "Undetermined");
        assert_eq!(report.confidence, 0.0);
        assert!(report.candidates.is_empty());
        assert!(report.uncertain);
        assert_eq!(report.reason, "not_enough_speech");
    }

    /// The belief a reading carries is read from the evidence of one
    /// window, so that a long stretch of speech is held to the same belief
    /// as a short one and the measured bar means the same thing for every
    /// source.
    #[test]
    fn the_belief_a_reading_carries_does_not_grow_with_the_length_of_the_source() {
        let analysis = voice::VoiceAnalysis {
            classes: Vec::new(),
            tokens: Vec::new(),
            speech_seconds: 60.0,
            music_seconds: 0.0,
            silence_seconds: 0.0,
            analyzed_seconds: 60.0,
        };
        let windows: Vec<Window> = (0..3)
            .map(|_| Window {
                start_ms: 0,
                end_ms: 20_000,
                likelihoods: (0..models::LANGUAGES.len())
                    .map(|index| -8.0 - (index as f64) * 1.5)
                    .collect(),
            })
            .collect();
        let one = build_report(&analysis, &windows[..1], 0.0);
        let three = build_report(&analysis, &windows, 0.0);
        assert_eq!(one.language, three.language);
        assert_eq!(one.language_name, three.language_name);
        assert!(
            (one.confidence - three.confidence).abs() < 1e-9,
            "the belief grew from {} to {} when the source grew",
            one.confidence,
            three.confidence
        );
        assert_eq!(one.segments.len(), three.segments.len());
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
