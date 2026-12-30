//! Offline spoken-language identification.
//!
//! The detector reads the audio itself. It measures active speech in the
//! signal, extracts per-frame log-mel features across CPU cores, encodes
//! speech windows with an embedded multi-scale dilated time-delay neural
//! network and attentive statistics pooling, and scores the resulting unit
//! embedding against twenty modeled language prototypes. Nothing outside the
//! process is consulted: there is no model download, no service call and no
//! metadata shortcut, so a track whose container claims one language and
//! whose audio speaks another is reported as it sounds.
//!
//! The chain is explicit:
//!
//! 1. [`dsp`] resamples and measures the signal.
//! 2. [`features`] turns the signal into per-frame measurements across CPU cores.
//! 3. [`voice`] classifies frames as speech, music or silence and locates vowel nuclei.
//! 4. [`network`] runs the embedded acoustic encoder on speech windows.
//! 5. [`models`] holds the catalog of modeled languages.
//! 6. [`score`] calibrates logits into posterior shares and detects unsupported languages.
//!
//! [`selection`] sits beside the detector: it decides which audio track a
//! delivery leads with when the container's language tag and the spoken
//! language disagree.

#[cfg(test)]
mod calibration;
mod dsp;
mod features;
mod model_data;
pub mod models;
mod network;
#[allow(dead_code)]
mod profile;
mod score;
pub mod selection;
mod voice;

use serde::Serialize;

pub use models::LanguageModel;

/// Name of the detector, reported with every result.
pub const DETECTOR: &str = "in-house multi-scale acoustic time-delay network";

/// Share of the posterior a reading must hold before it may be trusted.
///
/// Kept as a `const fn` so the settings registry and detector share one
/// authoritative default without duplicating the constant.
pub const fn default_minimum_confidence() -> f64 {
    model_data::CONFIDENCE_THRESHOLD
}

/// Shortest stretch of speech that can carry a language answer, in seconds.
pub const MIN_SPEECH_SECONDS: f64 = 2.0;

/// Smallest share of a source that must hold speech.
pub const MIN_SPEECH_SHARE: f64 = 0.15;

/// Default length of one analysis window, in seconds.
///
/// Sources shorter than one window are analyzed in a single window covering
/// all available audio, so short clips down to [`MIN_SPEECH_SECONDS`] are
/// identified rather than discarded.
pub const WINDOW_SECONDS: f64 = 20.0;

/// Default hop between overlapping analysis windows, in seconds.
pub const WINDOW_HOP_SECONDS: f64 = 10.0;

/// Runtime configuration for spoken-language analysis.
#[derive(Clone, Copy, Debug)]
pub struct AnalysisConfig {
    /// Minimum posterior probability required before a reading is trusted.
    pub minimum_confidence: f64,
    /// Analysis window duration in seconds for long tracks.
    pub window_seconds: f64,
    /// Hop between overlapping windows in seconds.
    pub window_hop_seconds: f64,
    /// Minimum seconds of active speech required to produce a language reading.
    pub min_speech_seconds: f64,
    /// Minimum fraction of analyzed audio that must be speech.
    pub min_speech_share: f64,
    /// Requested CPU worker count (`0` = automatic multicore discovery honoring
    /// the active resource mode; `> 0` = honor the exact requested count).
    pub workers: usize,
    /// Optional per-request resource mode override (`Standard`, `Performance`, `Yolo`).
    pub resource_mode: Option<crate::memory_budget::ResourceMode>,
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            minimum_confidence: default_minimum_confidence(),
            window_seconds: WINDOW_SECONDS,
            window_hop_seconds: WINDOW_HOP_SECONDS,
            min_speech_seconds: MIN_SPEECH_SECONDS,
            min_speech_share: MIN_SPEECH_SHARE,
            workers: 0,
            resource_mode: None,
        }
    }
}

/// Resolve the effective CPU worker count for spoken-language analysis.
///
/// An explicit non-zero `requested` count is honored directly without
/// artificial clamping (R16). When `requested == 0`, YOLO mode uses all
/// available host CPU cores, while Standard and Performance modes use the
/// active multicore budget policy.
pub fn resolve_workers(
    requested: usize,
    resource_mode: Option<crate::memory_budget::ResourceMode>,
) -> usize {
    if requested > 0 {
        return requested;
    }
    let policy = match resource_mode {
        Some(mode) => crate::memory_budget::system_policy_for(mode),
        None => crate::memory_budget::shared_system_policy(),
    };
    if policy.mode.is_yolo() {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .max(1)
    } else {
        policy.runtime_limits().parallel_encodes.max(1)
    }
}

/// Return all languages modeled by the embedded acoustic detector.
pub fn supported_languages() -> &'static [LanguageModel] {
    models::LANGUAGES
}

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
    /// ISO 639-2 code of the language the audio supports, or `"und"`.
    pub language: &'static str,
    /// English name of the language the audio supports.
    pub language_name: &'static str,
    /// Share of the posterior the language holds.
    pub confidence: f64,
    /// Whether the detector was not sure enough to name the language.
    pub uncertain: bool,
    /// Whether the spoken audio matched a language in the modeled language set.
    pub supported_language: bool,
    /// Strongest prototype cosine similarity on the unit hypersphere.
    pub in_set_score: f64,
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

/// Read the spoken language out of interleaved samples using default
/// multicore scheduling and window settings.
pub fn analyze_samples(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    minimum_confidence: f64,
) -> SpokenLanguageReport {
    let config = AnalysisConfig {
        minimum_confidence,
        ..AnalysisConfig::default()
    };
    analyze_samples_with_config(samples, channels, sample_rate, config)
}

/// Read the spoken language out of interleaved samples with full runtime
/// configuration.
pub fn analyze_samples_with_config(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    config: AnalysisConfig,
) -> SpokenLanguageReport {
    let mono = dsp::to_mono(samples, channels.max(1));
    analyze_mono(&mono, sample_rate, config)
}

/// Time-aligned voice activity, phonetic hints and gain-invariant spectral shape
/// for locating spoken examples, audio scenes and phonetic matches without
/// decoding the same recording twice.
pub struct SpeechFrame {
    pub start_ms: u64,
    pub speech: bool,
    pub music: bool,
    /// Coarse acoustic class: 0=silence, 1=music, 2=vowel, 3=nasal, 4=fricative, 5=consonant.
    pub phone_hint: u8,
    pub energy_db: f32,
    pub zcr: f32,
    pub flatness: f32,
    pub centroid_hz: f32,
    pub voicing: f32,
    pub f0_hz: f32,
    pub formants: [f32; 2],
    pub spectrum: [f32; features::MEL_BANDS],
}

pub const SPEECH_HOP_MS: u64 = dsp::HOP_MS as u64;

pub fn speech_timeline(
    samples: &[f32],
    channels: usize,
    rate: u32,
    config: AnalysisConfig,
    cancel: &std::sync::atomic::AtomicBool,
) -> Result<(SpokenLanguageReport, Vec<SpeechFrame>, usize), String> {
    let workers = resolve_workers(config.workers, config.resource_mode);
    let samples = dsp::resample(&dsp::to_mono(samples, channels), rate, dsp::ANALYSIS_RATE);
    let set = features::extract_with_cancel(&samples, dsp::ANALYSIS_RATE, workers, Some(cancel));
    if cancel.load(std::sync::atomic::Ordering::Acquire) {
        return Err("Speech analysis cancelled".into());
    }
    let active = workers.min(set.frames.len());
    let analysis = voice::analyze(&set);
    let windows = read_windows(&analysis, &set, samples.len(), config, workers);
    let report = build_report(&analysis, &windows, config);
    let frames = set.frames.into_iter().zip(analysis.classes).map(|(f, class)| {
        let mut spectrum = f.mel_f32;
        let mean = spectrum.iter().sum::<f32>() / spectrum.len() as f32;
        for band in &mut spectrum {
            *band -= mean;
        }
        let norm = spectrum.iter().map(|b| b * b).sum::<f32>().sqrt().max(f32::EPSILON);
        for band in &mut spectrum {
            *band /= norm;
        }
        let phone_hint = match class {
            voice::FrameClass::Silence => 0,
            voice::FrameClass::Music => 1,
            voice::FrameClass::Vowel => 2,
            voice::FrameClass::Nasal => 3,
            voice::FrameClass::Fricative => 4,
            voice::FrameClass::Consonant => 5,
        };
        SpeechFrame {
            start_ms: f.time_ms,
            speech: class.is_speech(),
            music: matches!(class, voice::FrameClass::Music),
            phone_hint,
            energy_db: f.energy_db as f32,
            zcr: f.zcr as f32,
            flatness: f.flatness as f32,
            centroid_hz: f.centroid_hz as f32,
            voicing: f.voicing as f32,
            f0_hz: f.f0_hz as f32,
            formants: [f.formant(0) as f32, f.formant(1) as f32],
            spectrum,
        }
    }).collect();
    Ok((report, frames, active))
}

fn analyze_mono(mono: &[f64], sample_rate: u32, config: AnalysisConfig) -> SpokenLanguageReport {
    let workers = resolve_workers(config.workers, config.resource_mode);
    let resampled = dsp::resample(mono, sample_rate, dsp::ANALYSIS_RATE);
    let set = features::extract_parallel(&resampled, dsp::ANALYSIS_RATE, workers);
    let analysis = voice::analyze(&set);
    let windows = read_windows(&analysis, &set, resampled.len(), config, workers);
    build_report(&analysis, &windows, config)
}

/// One scored window of the source.
struct Window {
    start_ms: u64,
    end_ms: u64,
    embedding: Vec<f32>,
    logits: Vec<f64>,
    in_set_score: f64,
}

/// Build overlapping analysis windows across the source and score them in
/// parallel across `workers` CPU threads with deterministic index order.
///
/// Sources shorter than `config.window_seconds` are read as a single window
/// covering the whole source so short spoken clips down to
/// `config.min_speech_seconds` produce a full language reading.
fn read_windows(
    analysis: &voice::VoiceAnalysis,
    set: &features::FrameSet,
    samples: usize,
    config: AnalysisConfig,
    workers: usize,
) -> Vec<Window> {
    if samples == 0 || set.frames.is_empty() {
        return Vec::new();
    }
    let rate = f64::from(dsp::ANALYSIS_RATE);
    let window = (config.window_seconds.max(1.0) * rate).round() as usize;
    let hop = (config.window_hop_seconds.max(0.5) * rate).round().max(1.0) as usize;
    let min_tail = (config.min_speech_seconds.max(0.5) * rate).round() as usize;

    let mut spans: Vec<(usize, usize)> = Vec::new();
    if samples <= window {
        spans.push((0, samples));
    } else {
        let mut start = 0usize;
        while start + window <= samples {
            spans.push((start, start + window));
            start += hop;
        }
        if let Some(&(_, last_end)) = spans.last() {
            if samples.saturating_sub(last_end) >= min_tail {
                let tail_start = samples.saturating_sub(window);
                if spans.last().map(|(s, _)| *s) != Some(tail_start) {
                    spans.push((tail_start, samples));
                }
            }
        }
    }

    let step = (u64::from(dsp::ANALYSIS_RATE) * u64::from(dsp::HOP_MS.max(1)) / 1000).max(1)
        as usize;

    // Gather active speech log-mel frames for each window deterministically.
    let mut prepared: Vec<(u64, u64, Vec<[f32; features::MEL_BANDS]>)> =
        Vec::with_capacity(spans.len());
    for (start, end) in spans {
        let start_ms = (start as u64 * 1000) / u64::from(dsp::ANALYSIS_RATE);
        let end_ms = (end as u64 * 1000) / u64::from(dsp::ANALYSIS_RATE);
        let first = start / step;
        let last = (end / step).min(set.frames.len());
        if last <= first {
            continue;
        }
        let speech_frames: Vec<[f32; features::MEL_BANDS]> = set.frames[first..last]
            .iter()
            .zip(analysis.classes[first..last].iter())
            .filter(|(_, class)| class.is_speech())
            .map(|(frame, _)| frame.mel_f32)
            .collect();
        if speech_frames.len() < network::MIN_NETWORK_FRAMES {
            continue;
        }
        prepared.push((start_ms, end_ms, speech_frames));
    }

    if prepared.is_empty() {
        return Vec::new();
    }

    let net = network::network();
    let thread_count = workers.max(1).min(prepared.len());
    if thread_count == 1 {
        return prepared
            .into_iter()
            .filter_map(|(start_ms, end_ms, frames)| {
                let scored = net.score_frames(&frames)?;
                Some(Window {
                    start_ms,
                    end_ms,
                    embedding: scored.embedding,
                    logits: scored.logits,
                    in_set_score: scored.in_set_score,
                })
            })
            .collect();
    }

    // Partition windows evenly across worker threads and reassemble in exact order.
    let chunk_size = prepared.len().div_ceil(thread_count);
    let results: Vec<Vec<Option<Window>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(thread_count);
        for chunk in prepared.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                chunk
                    .iter()
                    .map(|(start_ms, end_ms, frames)| {
                        let scored = net.score_frames(frames)?;
                        Some(Window {
                            start_ms: *start_ms,
                            end_ms: *end_ms,
                            embedding: scored.embedding,
                            logits: scored.logits,
                            in_set_score: scored.in_set_score,
                        })
                    })
                    .collect::<Vec<_>>()
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("window scoring worker panicked"))
            .collect()
    });

    results.into_iter().flatten().flatten().collect()
}

fn build_report(
    analysis: &voice::VoiceAnalysis,
    windows: &[Window],
    config: AnalysisConfig,
) -> SpokenLanguageReport {
    let cal = network::calibration();
    let net = network::network();

    let (overall_logits, in_set_score) = if windows.is_empty() {
        (Vec::new(), 0.0)
    } else if windows.iter().all(|w| !w.embedding.is_empty()) {
        let emb_refs: Vec<&[f32]> = windows.iter().map(|w| w.embedding.as_slice()).collect();
        match net.score_averaged_embeddings(&emb_refs) {
            Some(scored) => (scored.logits, scored.in_set_score),
            None => (Vec::new(), 0.0),
        }
    } else {
        // Fallback for unit-test synthetic windows carrying raw logits only.
        let count = windows.len() as f64;
        let len = windows[0].logits.len();
        let mut avg = vec![0.0f64; len];
        let mut score_sum = 0.0f64;
        for w in windows {
            for (slot, val) in avg.iter_mut().zip(w.logits.iter()) {
                *slot += *val;
            }
            score_sum += w.in_set_score;
        }
        for val in &mut avg {
            *val /= count;
        }
        (avg, score_sum / count)
    };

    let probabilities = score::share(&overall_logits);
    let mut ranked: Vec<usize> = (0..probabilities.len()).collect();
    ranked.sort_by(|a, b| {
        probabilities[*b]
            .partial_cmp(&probabilities[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let speech_share = if analysis.analyzed_seconds > 0.0 {
        analysis.speech_seconds / analysis.analyzed_seconds
    } else {
        0.0
    };

    let not_enough_speech =
        windows.is_empty() || overall_logits.is_empty() || analysis.speech_seconds < config.min_speech_seconds;
    let mostly_not_speech = !not_enough_speech && speech_share < config.min_speech_share;
    let unsupported =
        !not_enough_speech && !mostly_not_speech && score::is_unsupported_language(in_set_score);

    let best = if not_enough_speech || mostly_not_speech || unsupported {
        None
    } else {
        ranked.first().copied()
    };
    let runner_up = ranked.get(1).copied();
    let margin = match (ranked.first().copied(), runner_up) {
        (Some(first), Some(second)) if first < overall_logits.len() && second < overall_logits.len() => {
            overall_logits[first] - overall_logits[second]
        }
        _ => 0.0,
    };
    let top_confidence = ranked
        .first()
        .and_then(|index| probabilities.get(*index).copied())
        .unwrap_or(0.0);

    let reason = if not_enough_speech {
        "not_enough_speech"
    } else if mostly_not_speech {
        "mostly_not_speech"
    } else if unsupported {
        "unsupported_language"
    } else if margin < cal.confidence_margin {
        "close_candidates"
    } else if top_confidence < config.minimum_confidence {
        "low_confidence"
    } else {
        "identified"
    };
    let uncertain = reason != "identified";

    let candidates = if not_enough_speech || mostly_not_speech {
        Vec::new()
    } else {
        ranked
            .iter()
            .take(6)
            .filter_map(|index| {
                models::LANGUAGES.get(*index).map(|lang| LanguageCandidate {
                    language: lang.code,
                    language_name: lang.name,
                    confidence: probabilities[*index],
                })
            })
            .collect()
    };

    let segments = if not_enough_speech || mostly_not_speech {
        Vec::new()
    } else {
        read_segments(windows, analysis.analyzed_seconds)
    };

    let (language, language_name, confidence) = if let Some(index) = best {
        (
            models::LANGUAGES[index].code,
            models::LANGUAGES[index].name,
            probabilities[index],
        )
    } else if unsupported {
        ("und", "Unsupported language", 0.0)
    } else {
        ("und", "Undetermined", 0.0)
    };

    SpokenLanguageReport {
        language,
        language_name,
        confidence,
        uncertain,
        supported_language: !unsupported && !not_enough_speech && !mostly_not_speech,
        in_set_score: if not_enough_speech || mostly_not_speech {
            0.0
        } else {
            in_set_score
        },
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
    let analyzed_ms = (analyzed_seconds * 1000.0) as u64;
    let raw: Vec<LanguageSegment> = windows
        .iter()
        .enumerate()
        .filter_map(|(index, window)| {
            let end_ms = windows
                .get(index + 1)
                .map(|next| next.start_ms.min(window.end_ms))
                .unwrap_or(window.end_ms)
                .min(analyzed_ms);
            let start_ms = window.start_ms.min(end_ms);
            if end_ms <= start_ms {
                return None;
            }
            if score::is_unsupported_language(window.in_set_score) {
                return Some(LanguageSegment {
                    start_ms,
                    end_ms,
                    language: "und",
                    language_name: "Unsupported language",
                    confidence: 0.0,
                });
            }
            let probabilities = score::share(&window.logits);
            let mut ranked: Vec<usize> = (0..probabilities.len()).collect();
            ranked.sort_by(|a, b| {
                probabilities[*b]
                    .partial_cmp(&probabilities[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let best = ranked.first().copied().unwrap_or(0);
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
        let report = build_report(&analysis, &[], AnalysisConfig::default());
        assert_eq!(report.language, "und");
        assert_eq!(report.language_name, "Undetermined");
        assert_eq!(report.confidence, 0.0);
        assert!(report.candidates.is_empty());
        assert!(report.uncertain);
        assert_eq!(report.reason, "not_enough_speech");
    }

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
                embedding: Vec::new(),
                logits: (0..models::LANGUAGES.len())
                    .map(|index| 12.0 - (index as f64) * 1.5)
                    .collect(),
                in_set_score: 0.90,
            })
            .collect();
        let config = AnalysisConfig {
            minimum_confidence: 0.0,
            ..AnalysisConfig::default()
        };
        let one = build_report(&analysis, &windows[..1], config);
        let three = build_report(&analysis, &windows, config);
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
    fn low_in_set_cosine_reports_explicit_unsupported_language() {
        let analysis = voice::VoiceAnalysis {
            classes: Vec::new(),
            tokens: Vec::new(),
            speech_seconds: 12.0,
            music_seconds: 0.0,
            silence_seconds: 2.0,
            analyzed_seconds: 14.0,
        };
        let windows = vec![Window {
            start_ms: 0,
            end_ms: 14_000,
            embedding: Vec::new(),
            logits: vec![1.0; models::LANGUAGES.len()],
            in_set_score: 0.02,
        }];
        let report = build_report(&analysis, &windows, AnalysisConfig::default());
        assert_eq!(report.language, "und");
        assert_eq!(report.language_name, "Unsupported language");
        assert_eq!(report.reason, "unsupported_language");
        assert!(report.uncertain);
        assert!(!report.supported_language);
        assert!(!report.candidates.is_empty());
    }

    #[test]
    fn explicit_worker_counts_are_honored_without_clamping() {
        assert_eq!(resolve_workers(1, None), 1);
        assert_eq!(resolve_workers(64, None), 64);
        assert_eq!(resolve_workers(300, None), 300);
        let yolo_auto = resolve_workers(0, Some(crate::memory_budget::ResourceMode::Yolo));
        let host = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .max(1);
        assert_eq!(yolo_auto, host);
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
