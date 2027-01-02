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

