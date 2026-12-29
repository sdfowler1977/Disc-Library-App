//! Utterance-level profile of a stretch of speech.
//!
//! The profile is the vector the language models are compared against. It
//! is built from measurements that survive a change of speaker: the shape
//! of the average spectrum, the spread and the shape of the speaker's
//! vowel space and the rhythm and the prosody of the speech. Nothing in
//! it reads a container tag or a file name.

use super::dsp;
use super::features::FrameFeatures;
use super::voice::{FrameClass, VowelToken};

/// Number of mel cepstral coefficients the profile carries.
pub const MFCC_COUNT: usize = 8;

/// Where the movement of the cepstrum starts in the measurement list.
const DELTA_BASE: usize = 35;

/// Names of the measurements in the profile, in the order they appear.
pub const FEATURE_NAMES: &[&str] = &[
    "mfcc_mean_1",
    "mfcc_mean_2",
    "mfcc_mean_3",
    "mfcc_mean_4",
    "mfcc_mean_5",
    "mfcc_mean_6",
    "mfcc_mean_7",
    "mfcc_mean_8",
    "mfcc_std_1",
    "mfcc_std_2",
    "mfcc_std_3",
    "mfcc_std_4",
    "mfcc_std_5",
    "mfcc_std_6",
    "mfcc_std_7",
    "mfcc_std_8",
    "f1_spread",
    "f2_spread",
    "f1_f2_corr",
    "front_share",
    "low_share",
    "central_share",
    "top_share",
    "syllables_per_second",
    "log_mean_vowel_ms",
    "consonant_ratio",
    "onset_consonant_rate",
    "syllable_final_consonant",
    "diphthong_rate",
    "pitch_range_semitones",
    "pitch_level_stability",
    "fricative_centroid_khz",
    "nasal_rate",
    "speech_share",
    "pitch_log_std",
    "mfcc_delta_1",
    "mfcc_delta_2",
    "mfcc_delta_3",
    "mfcc_delta_4",
    "mfcc_delta_5",
    "mfcc_delta_6",
    "mfcc_delta_7",
    "mfcc_delta_8",
];

/// Number of measurements in the profile.
pub const FEATURE_COUNT: usize = FEATURE_NAMES.len();

/// The measurements of one stretch of speech.
#[derive(Clone, Debug)]
pub struct Profile {
    /// The measurements, in the order of [`FEATURE_NAMES`].
    pub values: Vec<f64>,
}

impl Profile {
    /// The measurement at an index of [`FEATURE_NAMES`].
    pub fn value(&self, index: usize) -> f64 {
        self.values.get(index).copied().unwrap_or(0.0)
    }
}

/// Build the profile of a stretch of speech.
///
/// Returns nothing when the stretch holds no speech to measure.
pub fn profile(
    tokens: &[VowelToken],
    frames: &[FrameFeatures],
    classes: &[FrameClass],
) -> Option<Profile> {
    if tokens.is_empty() || frames.is_empty() {
        return None;
    }
    let speech: Vec<usize> = classes
        .iter()
        .enumerate()
        .filter(|(_, class)| class.is_speech())
        .map(|(index, _)| index)
        .collect();
    if speech.len() < 10 {
        return None;
    }
    let hop_seconds = dsp::HOP_MS as f64 / 1000.0;
    let speech_seconds = speech.len() as f64 * hop_seconds;

    let mut values = vec![0.0; FEATURE_COUNT];

    // The shape of the average spectrum and how much it moves.
    let mut cepstra: Vec<Vec<f64>> = Vec::with_capacity(speech.len());
    for index in &speech {
        if let Some(cepstrum) = mfcc(frames[*index].mel.as_slice()) {
            cepstra.push(cepstrum);
        }
    }
    if cepstra.is_empty() {
        return None;
    }
    // How loud the recording is is a property of the recording and not of
    // the language spoken in it, so the average energy of the stretch is
    // taken out of the cepstrum before anything is measured from it. The
    // first coefficient carries the energy; the rest stand for the shape
    // of the spectrum and are left alone.
    let level = cepstra.iter().map(|cepstrum| cepstrum[0]).sum::<f64>() / cepstra.len() as f64;
    for cepstrum in cepstra.iter_mut() {
        cepstrum[0] -= level;
    }

    let mut mfcc_means = vec![0.0; MFCC_COUNT];
    let mut mfcc_squares = vec![0.0; MFCC_COUNT];
    let mut mfcc_deltas = vec![0.0; MFCC_COUNT];
    let mut delta_count = 0usize;
    let mut previous: Option<&[f64]> = None;
    for cepstrum in &cepstra {
        for slot in 0..MFCC_COUNT {
            let value = cepstrum[slot];
            mfcc_means[slot] += value;
            mfcc_squares[slot] += value * value;
        }
        // How far the envelope moved between one frame and the next. The
        // shape of the envelope says which vowels a language has; how fast
        // it moves says how the mouth gets from one to the next, which is
        // where the articulation of a language shows.
        if let Some(previous) = previous {
            for slot in 0..MFCC_COUNT {
                mfcc_deltas[slot] += (cepstrum[slot] - previous[slot]).abs();
            }
            delta_count += 1;
        }
        previous = Some(cepstrum);
    }
    let count = cepstra.len() as f64;
    for index in 0..MFCC_COUNT {
        let mean = mfcc_means[index] / count;
        let variance = (mfcc_squares[index] / count - mean * mean).max(0.0);
        values[index] = mean;
        values[MFCC_COUNT + index] = variance.sqrt();
        values[DELTA_BASE + index] = if delta_count > 0 {
            mfcc_deltas[index] / delta_count as f64
        } else {
            0.0
        };
    }

    // The shape of the speaker's vowel space, measured against the
    // speaker's own centre so that a different vocal tract does not move
    // the answer.
    let log_f1: Vec<f64> = tokens.iter().map(|token| token.f1.ln()).collect();
    let log_f2: Vec<f64> = tokens.iter().map(|token| token.f2.ln()).collect();
    let weights = vec![1.0; log_f1.len()];
    let centre_f1 = dsp::weighted_median(&log_f1, &weights);
    let centre_f2 = dsp::weighted_median(&log_f2, &weights);
    let offset_f1: Vec<f64> = log_f1.iter().map(|value| value - centre_f1).collect();
    let offset_f2: Vec<f64> = log_f2.iter().map(|value| value - centre_f2).collect();
    values[16] = standard_deviation(&offset_f1);
    values[17] = standard_deviation(&offset_f2);
    values[18] = correlation(&offset_f1, &offset_f2);
    values[19] = share(&offset_f2, |value| value > 0.25);
    values[20] = share(&offset_f1, |value| value < -0.2);
    values[21] = share(&offset_f1, |value| value.abs() < 0.2)
        * share(&offset_f2, |value| value.abs() < 0.2);
    values[22] = share(&offset_f1, |value| value > 0.25) * share(&offset_f2, |value| value > 0.25);

    // The rhythm of the speech.
    values[23] = tokens.len() as f64 / speech_seconds.max(1e-6);
    let mean_vowel_ms = tokens
        .iter()
        .map(|token| token.duration_ms)
        .sum::<f64>()
        / tokens.len() as f64;
    values[24] = mean_vowel_ms.max(1.0).ln();
    let vowel_frames = classes
        .iter()
        .filter(|class| **class == FrameClass::Vowel)
        .count()
        .max(1);
    let consonant_frames = classes
        .iter()
        .filter(|class| {
            matches!(
                class,
                FrameClass::Consonant | FrameClass::Fricative | FrameClass::Nasal
            )
        })
        .count();
    values[25] = consonant_frames as f64 / vowel_frames as f64;
    let nuclei = tokens.len().max(1);
    values[26] = tokens.iter().filter(|token| token.has_onset).count() as f64 / nuclei as f64;
    values[27] = tokens.iter().filter(|token| token.has_coda).count() as f64 / nuclei as f64;
    values[28] = tokens.iter().filter(|token| token.f2_span > 0.16).count() as f64 / nuclei as f64;

    // The prosody of the speech.
    let pitches: Vec<f64> = frames
        .iter()
        .filter(|frame| frame.f0_hz > 0.0)
        .map(|frame| frame.f0_hz)
        .collect();
    if pitches.len() >= 4 {
        let low = dsp::percentile(&pitches, 0.05);
        let high = dsp::percentile(&pitches, 0.95);
        values[29] = if low > 0.0 && high > low {
            12.0 * (high / low).ln()
        } else {
            0.0
        };
        let pitched: Vec<&VowelToken> = tokens
            .iter()
            .filter(|token| token.f0_hz > 0.0 && token.pitch_span_semitones > 0.0)
            .collect();
        values[30] = if pitched.is_empty() {
            0.0
        } else {
            let level = pitched
                .iter()
                .filter(|token| token.pitch_span_semitones < 2.0)
                .count();
            level as f64 / pitched.len() as f64
        };
        let logs: Vec<f64> = pitches.iter().map(|value| value.ln()).collect();
        values[34] = standard_deviation(&logs);
    }

    // The noise the speech holds.
    let fricative_centroid: Vec<f64> = classes
        .iter()
        .enumerate()
        .filter(|(_, class)| **class == FrameClass::Fricative)
        .filter_map(|(index, _)| frames.get(index))
        .map(|frame| frame.centroid_hz)
        .collect();
    values[31] = if fricative_centroid.is_empty() {
        0.0
    } else {
        dsp::median(&fricative_centroid) / 1000.0
    };
    let nasal_frames = classes
        .iter()
        .filter(|class| **class == FrameClass::Nasal)
        .count();
    values[32] = nasal_frames as f64 / speech.len().max(1) as f64;
    values[33] = speech.len() as f64 / frames.len().max(1) as f64;

    Some(Profile { values })
}

/// Mel cepstral coefficients of one frame.
///
/// Returns nothing when the frame holds too few band energies.
fn mfcc(mel: &[f64]) -> Option<Vec<f64>> {
    if mel.len() < MFCC_COUNT + 4 {
        return None;
    }
    let size = mel.len();
    let mut out = Vec::with_capacity(MFCC_COUNT);
    for k in 0..MFCC_COUNT {
        let mut sum = 0.0;
        for (n, value) in mel.iter().enumerate() {
            sum += value
                * (std::f64::consts::PI * k as f64 * (2.0 * n as f64 + 1.0)
                    / (2.0 * size as f64))
                    .cos();
        }
        let scale = if k == 0 {
            (1.0 / size as f64).sqrt()
        } else {
            (2.0 / size as f64).sqrt()
        };
        out.push(sum * scale);
    }
    Some(out)
}

/// Standard deviation of a slice.
fn standard_deviation(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64;
    variance.sqrt()
}

/// Correlation of two slices.
fn correlation(first: &[f64], second: &[f64]) -> f64 {
    if first.len() < 3 || first.len() != second.len() {
        return 0.0;
    }
    let mean_first = first.iter().sum::<f64>() / first.len() as f64;
    let mean_second = second.iter().sum::<f64>() / second.len() as f64;
    let mut covariance = 0.0;
    let mut spread_first = 0.0;
    let mut spread_second = 0.0;
    for index in 0..first.len() {
        let a = first[index] - mean_first;
        let b = second[index] - mean_second;
        covariance += a * b;
        spread_first += a * a;
        spread_second += b * b;
    }
    if spread_first < 1e-12 || spread_second < 1e-12 {
        return 0.0;
    }
    (covariance / (spread_first * spread_second).sqrt()).clamp(-1.0, 1.0)
}

/// Share of a slice that satisfies a condition.
fn share(values: &[f64], condition: impl Fn(f64) -> bool) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let hits = values.iter().filter(|value| condition(**value)).count();
    hits as f64 / values.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_feature_names_match_the_feature_count() {
        assert_eq!(FEATURE_NAMES.len(), FEATURE_COUNT);
        let mut names: Vec<&str> = FEATURE_NAMES.to_vec();
        names.sort_unstable();
        let count = names.len();
        names.dedup();
        assert_eq!(names.len(), count, "feature names must be unique");
    }

    #[test]
    fn the_movement_of_the_cepstrum_sits_where_its_names_say() {
        assert_eq!(DELTA_BASE + MFCC_COUNT, FEATURE_COUNT);
        for index in 0..MFCC_COUNT {
            assert_eq!(
                FEATURE_NAMES[DELTA_BASE + index],
                format!("mfcc_delta_{}", index + 1),
                "the movement measurements are not where their names say"
            );
        }
    }

    #[test]
    fn the_mel_cepstrum_separates_the_bands() {
        let mut mel = vec![0.0; 26];
        mel[0] = 10.0;
        let coefficients = mfcc(&mel).expect("coefficients");
        assert_eq!(coefficients.len(), MFCC_COUNT);
        assert!(coefficients[1].abs() > 0.1, "{:?}", coefficients);
    }
}
