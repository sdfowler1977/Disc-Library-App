//! Voice activity, frame classification and syllable extraction.
//!
//! The stage turns raw frame features into the two things the scoring stage
//! needs: a per-frame reading of what the signal holds, and a list of vowel
//! nuclei with the formants that identify them.

use super::dsp;
use super::features::FrameSet;

/// What one analysis window holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameClass {
    /// Below the speech floor.
    Silence,
    /// Sustained sound that moves too little to be speech.
    Music,
    /// A voiced nucleus with stable formants.
    Vowel,
    /// A voiced murmur with a low first formant.
    Nasal,
    /// Unvoiced noise made at a constriction.
    Fricative,
    /// Every other sound, including stops and voiced consonants.
    Consonant,
}

impl FrameClass {
    /// Whether the class carries speech.
    pub fn is_speech(self) -> bool {
        matches!(
            self,
            FrameClass::Vowel | FrameClass::Nasal | FrameClass::Fricative | FrameClass::Consonant
        )
    }
}

/// One vowel nucleus.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct VowelToken {
    /// Start of the nucleus in milliseconds.
    pub start_ms: u64,
    /// End of the nucleus in milliseconds.
    pub end_ms: u64,
    /// First formant in hertz.
    pub f1: f64,
    /// Second formant in hertz.
    pub f2: f64,
    /// Spread of the second formant across the nucleus, in log hertz.
    pub f2_span: f64,
    /// Length of the nucleus in milliseconds.
    pub duration_ms: f64,
    /// Median fundamental frequency in hertz.
    pub f0_hz: f64,
    /// Pitch excursion inside the nucleus, in semitones.
    pub pitch_span_semitones: f64,
    /// Whether a consonant run opens the nucleus.
    pub has_onset: bool,
    /// Whether a consonant run closes the nucleus.
    pub has_coda: bool,
}

/// The reading of one signal.
#[derive(Clone, Debug)]
pub struct VoiceAnalysis {
    /// Class of every analysis window.
    pub classes: Vec<FrameClass>,
    /// The vowel nuclei found in the signal.
    pub tokens: Vec<VowelToken>,
    /// Seconds of signal read as speech.
    pub speech_seconds: f64,
    /// Seconds of signal read as music.
    pub music_seconds: f64,
    /// Seconds of signal below the speech floor.
    pub silence_seconds: f64,
    /// Seconds of signal examined.
    pub analyzed_seconds: f64,
}

/// Energy above the noise floor that a window must clear to be speech.
const SPEECH_FLOOR_DB: f64 = 6.0;
/// Energy below the loud level that still counts as speech.
const SPEECH_CEILING_DB: f64 = 35.0;
/// Harmonic strength above which a window is voiced.
const VOICING_THRESHOLD: f64 = 0.32;
/// Spectral flatness above which a window is noise rather than a voice.
const NOISE_FLATNESS: f64 = 0.22;
/// Zero crossings per second above which a window is noise.
const NOISE_ZCR: f64 = 2600.0;
/// Zero crossings per second above which an unvoiced window is a fricative.
const FRICATIVE_ZCR: f64 = 1600.0;
/// Centroid above which an unvoiced window is a fricative.
const FRICATIVE_CENTROID_HZ: f64 = 2200.0;
/// First formant below which a voiced window reads as a nasal.
const NASAL_F1_HZ: f64 = 320.0;
/// Frame flux below which a voiced window reads as music.
const MUSIC_FLUX_RATIO: f64 = 0.62;
/// Shortest run of music-like frames that counts as music, in milliseconds.
const MUSIC_RUN_MS: u64 = 1500;
/// Shortest vowel nucleus that counts as a syllable, in milliseconds.
const MIN_VOWEL_MS: f64 = 50.0;
/// Longest vowel nucleus that counts as a syllable, in milliseconds.
const MAX_VOWEL_MS: f64 = 1200.0;

/// Read a signal into classes and vowel nuclei.
pub fn analyze(set: &FrameSet) -> VoiceAnalysis {
    let frames = &set.frames;
    let hop_ms = dsp::HOP_MS as f64;
    let analyzed_seconds = frames.len() as f64 * hop_ms / 1000.0;
    if frames.is_empty() {
        return VoiceAnalysis {
            classes: Vec::new(),
            tokens: Vec::new(),
            speech_seconds: 0.0,
            music_seconds: 0.0,
            silence_seconds: 0.0,
            analyzed_seconds,
        };
    }

    let energies: Vec<f64> = frames.iter().map(|frame| frame.energy_db).collect();
    let floor = dsp::percentile(&energies, 0.10);
    let loud = dsp::percentile(&energies, 0.95);
    let threshold = (floor + SPEECH_FLOOR_DB).max(loud - SPEECH_CEILING_DB);

    let mut classes: Vec<FrameClass> = frames
        .iter()
        .map(|frame| {
            if frame.energy_db < threshold {
                return FrameClass::Silence;
            }
            let voiced = frame.voicing >= VOICING_THRESHOLD;
            let noisy = frame.flatness > NOISE_FLATNESS || frame.zcr > NOISE_ZCR;
            let f1 = frame.formant(0);
            let f2 = frame.formant(1);
            let has_formants = f1 > 200.0 && f1 < 1400.0 && f2 > f1 + 200.0;
            if voiced && !noisy {
                if f1 <= NASAL_F1_HZ {
                    return FrameClass::Nasal;
                }
                if has_formants {
                    return FrameClass::Vowel;
                }
                return FrameClass::Consonant;
            }
            if !voiced && frame.zcr > FRICATIVE_ZCR && frame.centroid_hz > FRICATIVE_CENTROID_HZ {
                return FrameClass::Fricative;
            }
            FrameClass::Consonant
        })
        .collect();

    mark_music(frames, &mut classes);

    let mut silence_seconds = 0.0;
    let mut music_seconds = 0.0;
    let mut speech_seconds = 0.0;
    for class in &classes {
        match class {
            FrameClass::Silence => silence_seconds += hop_ms / 1000.0,
            FrameClass::Music => music_seconds += hop_ms / 1000.0,
            _ => speech_seconds += hop_ms / 1000.0,
        }
    }

    let tokens = extract_tokens(frames, &classes, hop_ms);

    VoiceAnalysis {
        classes,
        tokens,
        speech_seconds,
        music_seconds,
        silence_seconds,
        analyzed_seconds,
    }
}

/// Mark the sustained, spectrally still runs of the signal as music.
fn mark_music(frames: &[super::features::FrameFeatures], classes: &mut [FrameClass]) {
    if frames.len() < 3 {
        return;
    }
    let mut flux = vec![0.0f64; frames.len()];
    for index in 1..frames.len() {
        let previous = &frames[index - 1].mel;
        let current = &frames[index].mel;
        if previous.len() != current.len() || previous.is_empty() {
            continue;
        }
        let mut sum = 0.0;
        for band in 0..current.len() {
            sum += (current[band] - previous[band]).abs();
        }
        flux[index] = sum / current.len() as f64;
    }
    let voiced_flux: Vec<f64> = flux
        .iter()
        .enumerate()
        .filter(|(index, value)| **value > 0.0 && classes[*index] != FrameClass::Silence)
        .map(|(_, value)| *value)
        .collect();
    if voiced_flux.len() < 10 {
        return;
    }
    let reference = dsp::median(&voiced_flux);
    if reference <= 0.0 {
        return;
    }
    let mut candidate = vec![false; frames.len()];
    for index in 0..frames.len() {
        candidate[index] = classes[index] != FrameClass::Silence
            && classes[index] != FrameClass::Music
            && flux[index] > 0.0
            && flux[index] < MUSIC_FLUX_RATIO * reference;
    }
    let mut start = 0usize;
    while start < frames.len() {
        if !candidate[start] {
            start += 1;
            continue;
        }
        let mut end = start;
        while end + 1 < frames.len() && candidate[end + 1] {
            end += 1;
        }
        let span_ms = ((end - start + 1) as f64 * dsp::HOP_MS as f64) as u64;
        if span_ms >= MUSIC_RUN_MS {
            for slot in classes.iter_mut().take(end + 1).skip(start) {
                *slot = FrameClass::Music;
            }
        }
        start = end + 1;
    }
}

/// Pull the vowel nuclei out of the classified frames.
fn extract_tokens(
    frames: &[super::features::FrameFeatures],
    classes: &[FrameClass],
    hop_ms: f64,
) -> Vec<VowelToken> {
    let mut tokens = Vec::new();
    let mut index = 0usize;
    while index < classes.len() {
        if classes[index] != FrameClass::Vowel {
            index += 1;
            continue;
        }
        let mut end = index;
        while end + 1 < classes.len() {
            if classes[end + 1] == FrameClass::Vowel {
                end += 1;
                continue;
            }
            // A single dropped frame inside a nucleus is a tracking slip, not
            // a different sound.
            if end + 2 < classes.len()
                && classes[end + 1] != FrameClass::Silence
                && classes[end + 2] == FrameClass::Vowel
            {
                end += 2;
                continue;
            }
            break;
        }
        if let Some(token) = build_token(frames, classes, index, end, hop_ms) {
            tokens.push(token);
        }
        index = end + 1;
    }
    tokens
}

fn build_token(
    frames: &[super::features::FrameFeatures],
    classes: &[FrameClass],
    start: usize,
    end: usize,
    hop_ms: f64,
) -> Option<VowelToken> {
    let count = end - start + 1;
    let duration_ms = count as f64 * hop_ms;
    if duration_ms < MIN_VOWEL_MS || duration_ms > MAX_VOWEL_MS {
        return None;
    }
    let inner_start = start + count / 5;
    let inner_end = end - count / 5;
    let inner: Vec<&super::features::FrameFeatures> =
        frames[inner_start..=inner_end].iter().collect();
    let f1_values: Vec<f64> = inner.iter().map(|frame| frame.formant(0)).filter(|v| *v > 0.0).collect();
    let f2_values: Vec<f64> = inner.iter().map(|frame| frame.formant(1)).filter(|v| *v > 0.0).collect();
    if f1_values.len() * 2 < count || f2_values.len() * 2 < count {
        return None;
    }
    let f1 = dsp::median(&f1_values);
    let f2 = dsp::median(&f2_values);
    if f1 <= 0.0 || f2 <= 0.0 {
        return None;
    }
    let span_values: Vec<f64> = frames[start..=end]
        .iter()
        .map(|frame| frame.formant(1))
        .filter(|value| *value > 0.0)
        .map(|value| value.ln())
        .collect();
    let f2_span = if span_values.len() >= 3 {
        (span_values.iter().cloned().fold(f64::MIN, f64::max)
            - span_values.iter().cloned().fold(f64::MAX, f64::min))
        .max(0.0)
    } else {
        0.0
    };
    let pitches: Vec<f64> = frames[start..=end]
        .iter()
        .map(|frame| frame.f0_hz)
        .filter(|value| *value > 0.0)
        .collect();
    let f0_hz = dsp::median(&pitches);
    let pitch_span_semitones = if pitches.len() >= 3 {
        let low = pitches.iter().cloned().fold(f64::MAX, f64::min);
        let high = pitches.iter().cloned().fold(f64::MIN, f64::max);
        12.0 * (high / low).ln()
    } else {
        0.0
    };
    let has_coda = classes
        .get(end + 1)
        .map(|class| is_consonant(*class))
        .unwrap_or(false);
    let has_onset = if start == 0 {
        false
    } else {
        classes.get(start - 1).map(|class| is_consonant(*class)).unwrap_or(false)
    };
    Some(VowelToken {
        start_ms: frames[start].time_ms,
        end_ms: frames[end].time_ms + hop_ms as u64,
        f1,
        f2,
        f2_span,
        duration_ms,
        f0_hz,
        pitch_span_semitones,
        has_onset,
        has_coda,
    })
}

/// Whether a class is a consonant for the syllable structure counts.
fn is_consonant(class: FrameClass) -> bool {
    matches!(
        class,
        FrameClass::Consonant | FrameClass::Fricative | FrameClass::Nasal
    )
}
