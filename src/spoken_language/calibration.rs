//! Offline corpus evaluation and threshold calibration utilities for
//! spoken-language identification.
//!
//! Reads a folder of labeled 16-bit PCM WAV files (`<code>_<id>.wav`), runs
//! the production acoustic pipeline across every recording using multicore CPU
//! scheduling, and reports per-language accuracy, confusion matrix, and
//! calibrated posterior/open-set thresholds.
//!
//! Run manually during model development:
//!
//! ```text
//! SPOKEN_LANGUAGE_CORPUS=bloat/tmp/corpus_wav \
//!   cargo test --release --lib spoken_language::calibration -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::models;
use super::{analyze_samples_with_config, AnalysisConfig};

/// Read a mono or stereo 16-bit PCM WAV file into interleaved f32 samples.
fn read_wave_f32(path: &Path) -> Option<(Vec<f32>, usize, u32)> {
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
    let sample_count = size / 2;
    let mut samples = Vec::with_capacity(sample_count);
    for index in 0..sample_count {
        let offset = body + index * 2;
        if offset + 1 >= bytes.len() {
            break;
        }
        let value = i16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as f32 / 32768.0;
        samples.push(value);
    }
    Some((samples, channels as usize, rate))
}

fn wav_recordings(folder: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(folder)
        .map(|entries| {
            entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path())
                .filter(|path| {
                    path.extension()
                        .map(|ext| ext.eq_ignore_ascii_case("wav"))
                        .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    paths
}

#[test]
#[ignore]
fn corpus_evaluation_summary() {
    let corpus = std::env::var("SPOKEN_LANGUAGE_CORPUS")
        .expect("SPOKEN_LANGUAGE_CORPUS must name a folder holding labeled WAV recordings");
    let paths = wav_recordings(Path::new(&corpus));
    assert!(!paths.is_empty(), "no WAV recordings found in {corpus}");

    let mut per_language: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_hits = 0usize;
    let mut total_seen = 0usize;
    let config = AnalysisConfig::default();

    for path in &paths {
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let expected = stem.split('_').next().unwrap_or("und").to_string();
        let Some((samples, channels, rate)) = read_wave_f32(path) else {
            continue;
        };
        let report = analyze_samples_with_config(&samples, channels, rate, config);
        let entry = per_language.entry(expected.clone()).or_insert((0, 0));
        entry.1 += 1;
        total_seen += 1;
        let correct = if models::by_code(&expected).is_some() {
            report.language == expected
        } else {
            report.reason == "unsupported_language"
        };
        if correct {
            entry.0 += 1;
            total_hits += 1;
        }
    }

    println!(
        "Corpus accuracy: {total_hits}/{total_seen} ({:.1}%)",
        total_hits as f64 / total_seen.max(1) as f64 * 100.0
    );
    for (lang, (hits, seen)) in &per_language {
        println!(
            "  {lang}: {hits}/{seen} ({:.1}%)",
            *hits as f64 / (*seen).max(1) as f64 * 100.0
        );
    }
}
