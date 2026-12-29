//! Development tool: fit the language models from recorded speech.
//!
//! The tool reads a folder of recorded speech, measures every window of
//! it, fits one model per language and writes the model constants into
//! `model_data.rs`. It is a development tool: the detector never runs it
//! and never reads the corpus. The corpus it works from is public domain
//! read speech, and every measurement it writes down was measured from
//! that speech.
//!
//! The tool is run by hand:
//!
//! ```text
//! SPOKEN_LANGUAGE_CORPUS=bloat/tmp/corpus_wav \
//!   cargo test --release --lib spoken_language::fit -- --ignored --nocapture
//! ```
//!
//! It holds every recording out of the fit that reads it, so the accuracy
//! it reports is the accuracy the models reach on speech they were not
//! measured from. A change to the measurement stage can therefore be held
//! against the number it produced before.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::dsp;
use super::features::{self, FrontEnd};
use super::profile::{self, FEATURE_COUNT, FEATURE_NAMES};
use super::voice;
use super::{WINDOW_HOP_SECONDS, WINDOW_SECONDS};

/// Smallest number of measurements a model may use.
const MIN_MEASUREMENTS: usize = 4;

/// One measured window of speech.
#[derive(Clone)]
struct Sample {
    /// Language the window was read as.
    language: String,
    /// Recording the window came from.
    file: String,
    /// The measurements of the window.
    values: Vec<f64>,
}

/// How a window is compared with a language.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Distance {
    /// Every language is measured in the spread the whole corpus shows.
    Pooled,
    /// Every language is measured in the spread of its own speech.
    PerLanguage,
    /// Every language is measured in the shape the whole corpus shows,
    /// which takes the way the measurements lean on one another into
    /// account.
    Mahalanobis,
}

impl Distance {
    /// The name the choice is written down under.
    fn name(self) -> &'static str {
        match self {
            Distance::Pooled => "pooled",
            Distance::PerLanguage => "per_language",
            Distance::Mahalanobis => "mahalanobis",
        }
    }
}

/// The models fitted over a set of recordings.
struct Fitted {
    /// The languages, in name order.
    languages: Vec<String>,
    /// The mean of every measurement, one row per language.
    means: Vec<Vec<f64>>,
    /// The spread of every measurement within each language.
    spreads: Vec<Vec<f64>>,
    /// The spread of every measurement across the whole corpus.
    pooled: Vec<f64>,
    /// How many windows each language was measured over.
    counts: Vec<usize>,
}

/// How far a language's own spread is pulled toward the corpus spread.
///
/// A language's spread is measured from a handful of recordings, so it is
/// noisy on its own. Pulling it toward the spread the whole corpus shows
/// keeps the reading of a language that speaks in many voices from being
/// taken over by the noise of a few.
const SHRINKAGE: f64 = 10.0;

impl Fitted {
    /// The spread a measurement is read in.
    fn spread(&self, language: usize, measurement: usize, distance: Distance) -> f64 {
        match distance {
            Distance::Pooled => self.pooled[measurement],
            Distance::Mahalanobis => self.pooled[measurement],
            Distance::PerLanguage => {
                let own = self.spreads[language][measurement];
                let pooled = self.pooled[measurement];
                let count = self.counts[language] as f64;
                let shrunk = (own * own * count + pooled * pooled * SHRINKAGE)
                    / (count + SHRINKAGE);
                shrunk.sqrt().max(1e-9)
            }
        }
    }
}

/// The shape the measurements are compared in.
///
/// The measurements of a voice do not move on their own: a voice that
/// speaks low speaks low in every measurement at once. A language read
/// in the shape the whole corpus shows therefore takes the way the
/// measurements lean on one another into account, which a measurement
/// read in its own spread cannot do.
///
/// The shape is pulled a little toward the spread of the single
/// measurements, so that a measurement the corpus barely moves in cannot
/// carry the reading on its own.
struct Shape {
    /// The lower triangular factor of the shape.
    factor: Vec<Vec<f64>>,
}

/// How much of the shape is taken from the spread of the single
/// measurements.
const SHAPE_SHRINKAGE: f64 = 0.2;

impl Shape {
    /// The shape of the measurements, measured over the training samples.
    fn of(samples: &[Sample], training: &[bool], fitted: &Fitted, selected: &[usize]) -> Shape {
        let size = selected.len();
        let mut covariance = vec![vec![0.0f64; size]; size];
        let mut count = 0usize;
        for (language, name) in fitted.languages.iter().enumerate() {
            let mean = &fitted.means[language];
            for (index, sample) in samples.iter().enumerate() {
                if !training[index] || &sample.language != name {
                    continue;
                }
                let delta: Vec<f64> = selected
                    .iter()
                    .enumerate()
                    .map(|(slot, feature)| sample.values[*feature] - mean[slot])
                    .collect();
                for row in 0..size {
                    for column in 0..size {
                        covariance[row][column] += delta[row] * delta[column];
                    }
                }
                count += 1;
            }
        }
        if count > 0 {
            for row in 0..size {
                for column in 0..size {
                    covariance[row][column] /= count as f64;
                }
            }
        }
        for row in 0..size {
            for column in 0..size {
                if row != column {
                    covariance[row][column] *= 1.0 - SHAPE_SHRINKAGE;
                }
            }
        }
        Shape {
            factor: cholesky(&covariance),
        }
    }

    /// The squared distance between a measurement and a language's mean.
    fn distance(&self, values: &[f64], selected: &[usize], mean: &[f64]) -> f64 {
        let size = selected.len();
        let mut total = 0.0f64;
        let mut solved = vec![0.0f64; size];
        for row in 0..size {
            let mut value = values[selected[row]] - mean[row];
            for index in 0..row {
                value -= self.factor[row][index] * solved[index];
            }
            solved[row] = value / self.factor[row][row].max(1e-9);
            total += solved[row] * solved[row];
        }
        total
    }
}

/// The lower triangular factor of a matrix that is read as positive
/// definite.
fn cholesky(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let size = matrix.len();
    let mut factor = vec![vec![0.0f64; size]; size];
    for row in 0..size {
        for column in 0..=row {
            let mut total = matrix[row][column];
            for index in 0..column {
                total -= factor[row][index] * factor[column][index];
            }
            if row == column {
                factor[row][column] = total.max(1e-12).sqrt();
            } else {
                factor[row][column] = total / factor[column][column].max(1e-9);
            }
        }
    }
    factor
}

/// The result of holding every recording out of the fit that reads it.
struct Validation {
    /// Accuracy reached with every number of measurements, from
    /// [`MIN_MEASUREMENTS`] upwards.
    accuracy: Vec<f64>,
    /// Accuracy reached when the recording is named by the language most
    /// of its windows name, for every number of measurements.
    vote_accuracy: Vec<f64>,
    /// What every held out recording was read as, for every number of
    /// measurements.
    out_of_fold: Vec<Vec<Reading>>,
    /// How many recordings were held out.
    recordings: usize,
}

/// What one held out recording was read as.
struct Reading {
    /// Index of the language the recording was really read in.
    expected: usize,
    /// Log likelihood under every language, with the evidence of the
    /// recording's windows averaged.
    ///
    /// The average is what the detector reads the belief of a reading
    /// from, so a recording that carries more speech is held to the same
    /// belief as a recording that carries less.
    scores: Vec<f64>,
}

/// Read a mono or stereo wave file into samples.
fn read_wave(path: &Path) -> Option<(Vec<f64>, u32)> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut position = 12usize;
    let mut rate = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut data: Option<(usize, usize)> = None;
    while position + 8 <= bytes.len() {
        let id = &bytes[position..position + 4];
        let size = u32::from_le_bytes([
            bytes[position + 4],
            bytes[position + 5],
            bytes[position + 6],
            bytes[position + 7],
        ]) as usize;
        let body = position + 8;
        if id == b"fmt " && body + 16 <= bytes.len() {
            channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]);
            rate = u32::from_le_bytes([
                bytes[body + 4],
                bytes[body + 5],
                bytes[body + 6],
                bytes[body + 7],
            ]);
            bits = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]);
        } else if id == b"data" {
            let available = bytes.len().saturating_sub(body);
            data = Some((body, size.min(available)));
        }
        position = body + size + (size & 1);
    }
    let (body, size) = data?;
    if bits != 16 || channels == 0 || rate == 0 {
        return None;
    }
    let stride = channels as usize;
    let frames = size / 2 / stride;
    let mut mono = Vec::with_capacity(frames);
    for index in 0..frames {
        let mut sum = 0.0f64;
        for channel in 0..stride {
            let offset = body + (index * stride + channel) * 2;
            if offset + 1 >= bytes.len() {
                break;
            }
            let value = i16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as f64 / 32768.0;
            sum += value;
        }
        mono.push(sum / stride as f64);
    }
    Some((mono, rate))
}

/// Measure every window of one recording.
///
/// The windows are the ones the detector reads: the same length and the
/// same hop, so that the measurements the models are fitted on are the
/// ones the detector will take.
fn measure_file(path: &Path, front_end: FrontEnd) -> Vec<(String, String, Vec<f64>)> {
    let name = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_default();
    let language = name.split('_').next().unwrap_or("und").to_string();
    let Some((mono, rate)) = read_wave(path) else {
        return Vec::new();
    };
    let resampled = dsp::resample(&mono, rate, dsp::ANALYSIS_RATE);
    let window = (WINDOW_SECONDS * f64::from(dsp::ANALYSIS_RATE)) as usize;
    let hop = (WINDOW_HOP_SECONDS * f64::from(dsp::ANALYSIS_RATE)).max(1.0) as usize;
    if resampled.len() < window {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start + window <= resampled.len() {
        let slice = &resampled[start..start + window];
        let set = features::extract_with(slice, dsp::ANALYSIS_RATE, front_end);
        let analysis = voice::analyze(&set);
        let Some(measured) = profile::profile(&analysis.tokens, &set.frames, &analysis.classes)
        else {
            start += hop;
            continue;
        };
        out.push((language.clone(), name.clone(), measured.values));
        start += hop;
    }
    out
}

/// Every recording in a folder, in name order.
///
/// The corpus is read to the same depth for every language, so that a
/// language the archive holds many readers of does not carry the fit on
/// its own. The depth is given by
/// `SPOKEN_LANGUAGE_BOOKS_PER_LANGUAGE`.
fn recordings(folder: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(folder)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path())
                .filter(|path| {
                    path.extension()
                        .map(|extension| extension.eq_ignore_ascii_case("wav"))
                        .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    let depth: Option<usize> = std::env::var("SPOKEN_LANGUAGE_BOOKS_PER_LANGUAGE")
        .ok()
        .and_then(|value| value.parse().ok());
    let Some(depth) = depth else {
        return paths;
    };
    let mut kept: Vec<PathBuf> = Vec::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for path in paths {
        let language = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_default()
            .split('_')
            .next()
            .unwrap_or("und")
            .to_string();
        let count = counts.entry(language).or_insert(0);
        if *count >= depth {
            continue;
        }
        *count += 1;
        kept.push(path);
    }
    kept
}

/// The languages of the corpus, in name order.
fn languages_of(samples: &[Sample]) -> Vec<String> {
    let mut languages: Vec<String> = Vec::new();
    for sample in samples {
        if !languages.contains(&sample.language) {
            languages.push(sample.language.clone());
        }
    }
    languages
}

/// The recordings of the corpus, in name order.
fn files_of(samples: &[Sample]) -> Vec<String> {
    let mut files: Vec<String> = Vec::new();
    for sample in samples {
        if !files.contains(&sample.file) {
            files.push(sample.file.clone());
        }
    }
    files
}

/// Rank the measurements by how well they separate the languages.
fn separability(samples: &[Sample], training: &[bool], languages: &[String]) -> Vec<f64> {
    let mut ratios = Vec::with_capacity(FEATURE_COUNT);
    for feature in 0..FEATURE_COUNT {
        let mut means = Vec::new();
        let mut variances = Vec::new();
        for language in languages {
            let values: Vec<f64> = samples
                .iter()
                .zip(training.iter())
                .filter(|(sample, is_training)| **is_training && &sample.language == language)
                .map(|(sample, _)| sample.values[feature])
                .collect();
            if values.len() < 2 {
                means.push(0.0);
                variances.push(1.0);
                continue;
            }
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let variance = values
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f64>()
                / values.len() as f64;
            means.push(mean);
            variances.push(variance);
        }
        let grand = means.iter().sum::<f64>() / means.len().max(1) as f64;
        let between = means
            .iter()
            .map(|mean| (mean - grand) * (mean - grand))
            .sum::<f64>()
            / means.len().max(1) as f64;
        let within = variances.iter().sum::<f64>() / variances.len().max(1) as f64;
        ratios.push(between / (within + 1e-12));
    }
    ratios
}

/// Fit one model per language over the selected measurements.
fn fit_models(
    samples: &[Sample],
    training: &[bool],
    languages: &[String],
    selected: &[usize],
) -> Fitted {
    let mut means = Vec::with_capacity(languages.len());
    let mut spreads = Vec::with_capacity(languages.len());
    let mut counts = Vec::with_capacity(languages.len());
    let mut pooled_squares = vec![0.0f64; selected.len()];
    let mut pooled_count = 0usize;
    for language in languages {
        let mut sums = vec![0.0f64; selected.len()];
        let mut squares = vec![0.0f64; selected.len()];
        let mut count = 0usize;
        for (sample, is_training) in samples.iter().zip(training.iter()) {
            if !*is_training || &sample.language != language {
                continue;
            }
            for (slot, feature) in selected.iter().enumerate() {
                let value = sample.values[*feature];
                sums[slot] += value;
                squares[slot] += value * value;
            }
            count += 1;
        }
        let mut mean = vec![0.0f64; selected.len()];
        let mut spread = vec![0.0f64; selected.len()];
        for slot in 0..selected.len() {
            if count == 0 {
                continue;
            }
            let centre = sums[slot] / count as f64;
            let variance = (squares[slot] / count as f64 - centre * centre).max(0.0);
            mean[slot] = centre;
            spread[slot] = variance.sqrt();
            pooled_squares[slot] += variance * count as f64;
        }
        pooled_count += count;
        means.push(mean);
        spreads.push(spread);
        counts.push(count);
    }
    let pooled = pooled_squares
        .iter()
        .map(|total| (total / pooled_count.max(1) as f64).sqrt().max(1e-6))
        .collect();
    Fitted {
        languages: languages.to_vec(),
        means,
        spreads,
        pooled,
        counts,
    }
}

/// The score of a window under every language.
fn score_window(
    values: &[f64],
    selected: &[usize],
    fitted: &Fitted,
    distance: Distance,
    shape: Option<&Shape>,
) -> Vec<f64> {
    fitted
        .means
        .iter()
        .enumerate()
        .map(|(language, mean)| {
            if let Distance::Mahalanobis = distance {
                let shape = shape.expect("the shape is measured for the reading");
                return -0.5 * shape.distance(values, selected, mean);
            }
            let mut total = 0.0f64;
            for slot in 0..mean.len() {
                let spread = fitted.spread(language, slot, distance).max(1e-9);
                let delta = (values[selected[slot]] - mean[slot]) / spread;
                total += delta * delta + 2.0 * spread.ln();
            }
            -0.5 * total
        })
        .collect()
}

/// The language a set of scores names.
fn best_of(scores: &[f64]) -> usize {
    let mut best = 0usize;
    for (index, value) in scores.iter().enumerate() {
        if *value > scores[best] {
            best = index;
        }
    }
    best
}

/// The numbers of measurements the search tries.
///
/// The search looks at a handful of them rather than at every one, so the
/// whole corpus can be held out recording by recording in a reasonable
/// time. The winning number is measured on its own afterwards.
fn search_counts() -> Vec<usize> {
    let mut counts = Vec::new();
    let mut count = MIN_MEASUREMENTS;
    while count <= FEATURE_COUNT {
        counts.push(count);
        count += 4;
    }
    if counts.last().copied() != Some(FEATURE_COUNT) {
        counts.push(FEATURE_COUNT);
    }
    counts
}

/// A recording is held out whole, because the windows of one recording are
/// the same voice saying the same thing and would otherwise appear on both
/// sides of the hold.
///
/// A held out recording is read the way the detector reads it: the
/// evidence of its windows is added together and the recording is named
/// by the language that evidence points at. The accuracy the validation
/// reports is therefore the accuracy a track of that recording reaches.
///
/// The numbers of measurements to try are given, so the search can look at
/// a few of them while the winning one is measured on its own.
fn validate(
    samples: &[Sample],
    languages: &[String],
    distance: Distance,
    counts: &[usize],
) -> Validation {
    let files = files_of(samples);
    let mut correct = vec![0usize; counts.len()];
    let mut voted_correct = vec![0usize; counts.len()];
    let mut total = 0usize;
    let mut out_of_fold: Vec<Vec<Reading>> = (0..counts.len()).map(|_| Vec::new()).collect();
    for file in &files {
        let training: Vec<bool> = samples.iter().map(|sample| &sample.file != file).collect();
        let ranking = separability(samples, &training, languages);
        let mut order: Vec<usize> = (0..FEATURE_COUNT).collect();
        order.sort_by(|a, b| {
            ranking[*b]
                .partial_cmp(&ranking[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (slot, count) in counts.iter().enumerate() {
            let selected = &order[..*count];
            let fitted = fit_models(samples, &training, languages, selected);
            let shape = if distance == Distance::Mahalanobis {
                Some(Shape::of(samples, &training, &fitted, selected))
            } else {
                None
            };
            let mut totals = vec![0.0f64; languages.len()];
            let mut votes = vec![0usize; languages.len()];
            let mut windows = 0usize;
            let mut expected = usize::MAX;
            for (index, sample) in samples.iter().enumerate() {
                if training[index] {
                    continue;
                }
                let scores = score_window(&sample.values, selected, &fitted, distance, shape.as_ref());
                for (language, score) in scores.iter().enumerate() {
                    totals[language] += *score;
                }
                votes[best_of(&scores)] += 1;
                windows += 1;
                expected = languages
                    .iter()
                    .position(|language| language == &sample.language)
                    .unwrap_or(usize::MAX);
            }
            if windows == 0 {
                continue;
            }
            if best_of(&totals) == expected {
                correct[slot] += 1;
            }
            let mut voted = 0usize;
            for (language, count) in votes.iter().enumerate() {
                if *count > votes[voted] {
                    voted = language;
                }
            }
            if voted == expected {
                voted_correct[slot] += 1;
            }
            // The reading is held to the belief of a single window, so
            // that the confidence the detector reports means the same
            // thing for a short clip and for a long track.
            let averaged: Vec<f64> = totals
                .iter()
                .map(|total| total / windows as f64)
                .collect();
            out_of_fold[slot].push(Reading {
                expected,
                scores: averaged,
            });
        }
        total += 1;
    }
    let accuracy = correct
        .iter()
        .map(|hits| *hits as f64 / total.max(1) as f64)
        .collect();
    let vote_accuracy = voted_correct
        .iter()
        .map(|hits| *hits as f64 / total.max(1) as f64)
        .collect();
    Validation {
        accuracy,
        vote_accuracy,
        out_of_fold,
        recordings: total,
    }
}

/// Choose the temperature of the posterior, the score gap below which an
/// answer is reported as uncertain, and the share of the belief below
/// which an answer is not trusted.
///
/// All three are chosen on the speech the models were not measured from,
/// so the confidence the detector reports is as sharp and as honest as the
/// held back speech allows.
fn calibrate(out_of_fold: &[Reading]) -> (f64, f64, f64) {
    let mut best_temperature = 1.0;
    let mut best_quality = f64::NEG_INFINITY;
    let mut temperature = 0.05;
    while temperature < 400.0 {
        let mut quality = 0.0f64;
        let mut count = 0usize;
        for reading in out_of_fold {
            if reading.scores.len() < 2 {
                continue;
            }
            let top = reading
                .scores
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = reading
                .scores
                .iter()
                .map(|value| ((value - top) / temperature).exp())
                .sum();
            let own = reading.scores[reading.expected];
            let log_likelihood = (own - top) / temperature - total.ln();
            quality += if best_of(&reading.scores) == reading.expected {
                log_likelihood
            } else {
                log_likelihood - 10.0
            };
            count += 1;
        }
        if count > 0 {
            quality /= count as f64;
            if quality > best_quality {
                best_quality = quality;
                best_temperature = temperature;
            }
        }
        temperature *= 1.15;
    }

    // The score gap below which an answer is not trusted: nine of every
    // ten correct answers reach it. The gap is measured per window, so
    // that a recording read from more windows is not held to a wider gap
    // than one read from fewer.
    let mut gaps: Vec<f64> = Vec::new();
    for reading in out_of_fold {
        if reading.scores.len() < 2 || best_of(&reading.scores) != reading.expected {
            continue;
        }
        let mut sorted = reading.scores.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        gaps.push(sorted[0] - sorted[1]);
    }
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let margin = if gaps.is_empty() {
        0.0
    } else {
        let index = (gaps.len() as f64 * 0.1).floor() as usize;
        gaps[index.min(gaps.len() - 1)]
    };
    let threshold = trust_threshold(out_of_fold, best_temperature);
    (best_temperature, margin, threshold)
}

/// The share of the belief a reading must hold before it may be trusted.
///
/// The bar is taken from the held back speech as the point where a right
/// answer is told apart from a wrong one most sharply: the share that
/// keeps the most of the right answers while turning away the most of the
/// wrong ones. A reading under the bar is reported as uncertain, and a
/// track whose reading is under the bar is never allowed to contradict
/// its container tag.
fn trust_threshold(out_of_fold: &[Reading], temperature: f64) -> f64 {
    let mut readings: Vec<(f64, bool)> = Vec::with_capacity(out_of_fold.len());
    for reading in out_of_fold {
        if reading.scores.len() < 2 {
            continue;
        }
        let top = reading
            .scores
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = reading
            .scores
            .iter()
            .map(|value| ((value - top) / temperature).exp())
            .sum();
        if total <= 0.0 || !total.is_finite() {
            continue;
        }
        readings.push((
            1.0 / total,
            best_of(&reading.scores) == reading.expected,
        ));
    }
    let right = readings.iter().filter(|(_, correct)| *correct).count();
    let wrong = readings.len() - right;
    if right == 0 || wrong == 0 {
        return 0.5;
    }
    let mut bars: Vec<f64> = readings.iter().map(|(share, _)| *share).collect();
    bars.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    bars.dedup();
    let mut best_bar = 0.5;
    let mut best_gap = f64::NEG_INFINITY;
    for bar in bars {
        let kept: Vec<&(f64, bool)> = readings
            .iter()
            .filter(|(share, _)| *share >= bar)
            .collect();
        let kept_right = kept.iter().filter(|(_, correct)| *correct).count();
        let hit = kept_right as f64 / right as f64;
        let miss = (kept.len() - kept_right) as f64 / wrong as f64;
        let gap = hit - miss;
        if gap > best_gap {
            best_gap = gap;
            best_bar = bar;
        }
    }
    best_bar
}

/// The language of every recording, and how often each one was named.
fn confusion(out_of_fold: &[Reading], languages: &[String]) -> Vec<Vec<usize>> {
    let mut table = vec![vec![0usize; languages.len()]; languages.len()];
    for reading in out_of_fold {
        if reading.expected >= languages.len() {
            continue;
        }
        table[reading.expected][best_of(&reading.scores)] += 1;
    }
    table
}

/// Write the model constants.
fn write_models(
    path: &Path,
    front_end: FrontEnd,
    distance: Distance,
    fitted: &Fitted,
    selected: &[usize],
    shape: Option<&Shape>,
    temperature: f64,
    margin: f64,
    threshold: f64,
    names: &[String],
) -> std::io::Result<()> {
    let mut out = String::new();
    out.push_str("//! Acoustic model of every language the detector knows.\n");
    out.push_str("//!\n");
    out.push_str("//! The figures were measured from public domain read speech, one\n");
    out.push_str("//! recording per book, and are written down here so that the\n");
    out.push_str("//! detector carries no model file and reads nothing but the audio\n");
    out.push_str("//! it is given. `src/spoken_language/fit.rs` is the development\n");
    out.push_str("//! tool that measured them.\n");
    out.push_str("//!\n");
    out.push_str("//! The measurements were taken through the ");
    out.push_str(front_end.name());
    out.push_str(" front end and compared in the ");
    out.push_str(match distance {
        Distance::Pooled => "spread the whole corpus shows",
        Distance::PerLanguage => "spread of each language's own speech",
        Distance::Mahalanobis => "shape the whole corpus shows",
    });
    out.push_str(".\n");
    out.push('\n');
    out.push_str("use super::models::LanguageModel;\n");
    out.push('\n');
    out.push_str("/// The front end the measurements were taken through.\n");
    out.push_str("///\n");
    out.push_str("/// The detector measures through the same front end, so that the\n");
    out.push_str("/// measurements it takes are the ones the models describe.\n");
    out.push_str(&format!(
        "pub const FRONT_END: &str = \"{}\";\n",
        front_end.name()
    ));
    out.push('\n');
    out.push_str("/// The comparison the models were measured with.\n");
    out.push_str("///\n");
    out.push_str("/// The detector reads the measurements the way the models\n");
    out.push_str("/// were measured, so that the reading it reports is the\n");
    out.push_str("/// reading the measurements describe.\n");
    out.push_str(&format!(
        "pub const DISTANCE: &str = \"{}\";\n",
        distance.name()
    ));
    out.push('\n');
    out.push_str("/// Indexes of the measurements the models use, in the order of\n");
    out.push_str("/// `super::profile::FEATURE_NAMES`.\n");
    out.push_str("pub const FEATURE_INDEXES: &[usize] = &[");
    for (index, feature) in selected.iter().enumerate() {
        if index % 12 == 0 {
            out.push_str("\n    ");
        }
        out.push_str(&format!("{feature}, "));
    }
    out.push_str("\n];\n");
    out.push('\n');
    if let Some(shape) = shape {
        out.push_str("/// The shape the measurements are compared in, row by row.\n");
        out.push_str("///\n");
        out.push_str("/// Only the lower triangle is carried, because the upper\n");
        out.push_str("/// triangle holds the same figures read the other way round.\n");
        out.push_str("pub const SHAPE: &[f64] = &[");
        for row in 0..selected.len() {
            for column in 0..=row {
                if column % 6 == 0 {
                    out.push_str("\n    ");
                }
                out.push_str(&format!("{:.8}, ", shape.factor[row][column]));
            }
        }
        out.push_str("\n];\n");
    } else {
        out.push_str("/// The shape the measurements are compared in, row by row.\n");
        out.push_str("///\n");
        out.push_str("/// The models were measured in the spread of the single\n");
        out.push_str("/// measurements, so no shape is carried.\n");
        out.push_str("pub const SHAPE: &[f64] = &[];\n");
    }
    out.push('\n');
    out.push_str("/// Temperature of the posterior, in nats.\n");
    out.push_str("pub const POSTERIOR_TEMPERATURE: f64 = ");
    out.push_str(&format!("{temperature:.6}"));
    out.push_str(";\n");
    out.push('\n');
    out.push_str("/// Score gap below which the answer is reported as uncertain.\n");
    out.push_str("pub const CONFIDENCE_MARGIN: f64 = ");
    out.push_str(&format!("{margin:.6}"));
    out.push_str(";\n");
    out.push('\n');
    out.push_str("/// Share of the belief a reading must hold before it may be trusted.\n");
    out.push_str("///\n");
    out.push_str("/// The bar was measured on the speech the models were not fitted\n");
    out.push_str("/// to, as the point where a right answer is told apart from a\n");
    out.push_str("/// wrong one most sharply. A reading under the bar is reported as\n");
    out.push_str("/// uncertain and never contradicts a container tag.\n");
    out.push_str("pub const CONFIDENCE_THRESHOLD: f64 = ");
    out.push_str(&format!("{threshold:.6}"));
    out.push_str(";\n");
    out.push('\n');
    out.push_str("/// The acoustic model of every language the detector knows.\n");
    out.push_str("pub const LANGUAGES: &[LanguageModel] = &[\n");
    for (index, language) in fitted.languages.iter().enumerate() {
        out.push_str("    LanguageModel {\n");
        out.push_str(&format!(
            "        code: \"{}\",\n        name: \"{}\",\n        mean: &[",
            language, names[index]
        ));
        for (position, value) in fitted.means[index].iter().enumerate() {
            if position % 8 == 0 {
                out.push_str("\n            ");
            }
            out.push_str(&format!("{value:.8}, "));
        }
        out.push_str("\n        ],\n        spread: &[");
        for (position, _) in selected.iter().enumerate() {
            if position % 8 == 0 {
                out.push_str("\n            ");
            }
            let spread = match shape {
                Some(shape) => {
                    let mut variance = 0.0f64;
                    for part in 0..=position {
                        variance += shape.factor[position][part] * shape.factor[position][part];
                    }
                    variance.sqrt()
                }
                None => fitted.spread(index, position, distance),
            };
            out.push_str(&format!("{spread:.8}, "));
        }
        out.push_str("\n        ],\n    },\n");
    }
    out.push_str("];\n");
    fs::write(path, out)
}

/// Measure a corpus through every front end and keep the one that reads
/// the held back speech best.
#[test]
#[ignore]
fn fit_the_language_models() {
    let corpus = std::env::var("SPOKEN_LANGUAGE_CORPUS")
        .expect("SPOKEN_LANGUAGE_CORPUS must name the folder holding the corpus");
    let out = std::env::var("SPOKEN_LANGUAGE_MODEL_OUT")
        .unwrap_or_else(|_| "src/spoken_language/model_data.rs".to_string());
    let folder = Path::new(&corpus);
    let paths = recordings(folder);
    assert!(!paths.is_empty(), "no recordings in {corpus}");

    let mut names_by_language: BTreeMap<String, String> = BTreeMap::new();
    for path in &paths {
        let stem = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_default();
        let code = stem.split('_').next().unwrap_or("und").to_string();
        names_by_language
            .entry(code.clone())
            .or_insert_with(|| language_name(&code));
    }

    let mut best: Option<(FrontEnd, Distance, usize, f64)> = None;
    let mut best_curve: Vec<(usize, f64)> = Vec::new();
    let mut measured: Vec<(FrontEnd, Vec<Sample>)> = Vec::new();
    // The search finds the front end, the distance and the number of
    // measurements that read the held back speech best. The refit keeps
    // the front end and the distance that are shipped and measures the
    // models again, for a change in the way a source is read.
    let refit = std::env::var("SPOKEN_LANGUAGE_REFIT").is_ok();
    let front_ends: Vec<FrontEnd> = if refit {
        vec![FrontEnd::from_name(super::model_data::FRONT_END)
            .expect("the shipped front end is one the tool knows")]
    } else {
        vec![
            FrontEnd::DoubleDifference,
            FrontEnd::PreEmphasis,
            FrontEnd::Plain,
        ]
    };
    let distances: Vec<Distance> = vec![
        Distance::Pooled,
        Distance::PerLanguage,
        Distance::Mahalanobis,
    ];
    let counts: Vec<usize> = search_counts();
    for front_end in front_ends {
        let mut samples: Vec<Sample> = Vec::new();
        for path in &paths {
            for (language, file, values) in measure_file(path, front_end) {
                samples.push(Sample {
                    language,
                    file,
                    values,
                });
            }
        }
        if samples.is_empty() {
            continue;
        }
        measured.push((front_end, samples.clone()));
        let languages = languages_of(&samples);
        for distance in &distances {
            let validation = validate(&samples, &languages, *distance, &counts);
            let mut reached = 0.0f64;
            let mut chosen = 0usize;
            for (index, accuracy) in validation.accuracy.iter().enumerate() {
                if *accuracy > reached {
                    reached = *accuracy;
                    chosen = index;
                }
            }
            let count = counts[chosen];
            println!(
                "front end {} distance {}: {:.1} on speech held out of the fit, {} measurements, {} recordings, {:.1} by the vote of the windows",
                front_end.name(),
                distance.name(),
                reached * 100.0,
                count,
                validation.recordings,
                validation.vote_accuracy[chosen] * 100.0
            );
            let better = match &best {
                None => true,
                Some((_, _, _, held)) => reached > *held,
            };
            if better {
                best = Some((front_end, *distance, count, reached));
                best_curve = validation
                    .accuracy
                    .iter()
                    .zip(counts.iter())
                    .map(|(accuracy, count)| (*count, *accuracy))
                    .collect();
            }
        }
    }
    let (front_end, distance, count, reached) = best.expect("a fit");
    println!(
        "best: front end {} distance {} with {} measurements reaches {:.1} on speech held out of the fit",
        front_end.name(),
        distance.name(),
        count,
        reached * 100.0
    );
    print!("accuracy by number of measurements:");
    for (count, accuracy) in best_curve.iter() {
        print!(" {count}:{:.1}", accuracy * 100.0);
    }
    println!();

    // Fit the models over the whole corpus, measured through the winning
    // front end.
    let samples = measured
        .into_iter()
        .find(|(candidate, _)| *candidate == front_end)
        .map(|(_, samples)| samples)
        .expect("the winning front end was measured");
    let languages = languages_of(&samples);
    let ranking = separability(&samples, &vec![true; samples.len()], &languages);
    let mut order: Vec<usize> = (0..FEATURE_COUNT).collect();
    order.sort_by(|a, b| {
        ranking[*b]
            .partial_cmp(&ranking[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let selected: Vec<usize> = order[..count].to_vec();
    let fitted = fit_models(&samples, &vec![true; samples.len()], &languages, &selected);

    // The temperature, the gap and the bar are taken from the held back
    // speech, so the confidence the detector reports is honest about what
    // the models can tell apart.
    let validation = validate(&samples, &languages, distance, &[count]);
    let held = &validation.out_of_fold[0];
    println!(
        "the models name {:.1} of the recordings they were not fitted to, {:.1} by the vote of the windows",
        validation.accuracy[0] * 100.0,
        validation.vote_accuracy[0] * 100.0
    );
    let (temperature, margin, threshold) = calibrate(held);
    println!(
        "temperature {temperature:.3}, score gap {margin:.3}, trust bar {threshold:.3}"
    );
    let table = confusion(held, &languages);
    println!("confusion, rows are the language spoken and columns the answer:");
    print!("{:>5}", "");
    for language in &languages {
        print!("{:>6}", language);
    }
    println!();
    for (index, language) in languages.iter().enumerate() {
        print!("{language:>5}");
        for answer in &table[index] {
            print!("{answer:>6}");
        }
        let hits = table[index][index];
        let seen: usize = table[index].iter().sum();
        println!("   {}", format!("{:.0}%", hits as f64 / seen.max(1) as f64 * 100.0));
    }
    for (index, feature) in selected.iter().enumerate() {
        println!(
            "  measurement {:28} pooled spread {:10.5}",
            FEATURE_NAMES[*feature], fitted.pooled[index]
        );
    }

    let names: Vec<String> = languages
        .iter()
        .map(|language| {
            names_by_language
                .get(language)
                .cloned()
                .unwrap_or_else(|| language_name(language))
        })
        .collect();
    let path = Path::new(&out);
    let shape = if distance == Distance::Mahalanobis {
        Some(Shape::of(
            &samples,
            &vec![true; samples.len()],
            &fitted,
            &selected,
        ))
    } else {
        None
    };
    write_models(
        path,
        front_end,
        distance,
        &fitted,
        &selected,
        shape.as_ref(),
        temperature,
        margin,
        threshold,
        &names,
    )
    .expect("write the model constants");
    println!("wrote {out}");
}

/// The English name of a language code.
fn language_name(code: &str) -> String {
    match code {
        "eng" => "English",
        "spa" => "Spanish",
        "fra" => "French",
        "deu" => "German",
        "ita" => "Italian",
        "por" => "Portuguese",
        "rus" => "Russian",
        "nld" => "Dutch",
        "swe" => "Swedish",
        "pol" => "Polish",
        "tur" => "Turkish",
        "jpn" => "Japanese",
        "zho" => "Mandarin Chinese",
        "kor" => "Korean",
        "ara" => "Arabic",
        "hin" => "Hindi",
        "ces" => "Czech",
        "ell" => "Greek",
        "heb" => "Hebrew",
        "dan" => "Danish",
        "fin" => "Finnish",
        "nor" => "Norwegian",
        _ => code,
    }
    .to_string()
}
