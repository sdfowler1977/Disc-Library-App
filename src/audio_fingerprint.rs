//! Acoustic fingerprint matching: in-house audio fingerprints that
//! find the same recording across files and folders even after re-encoding,
//! gain change or trimming.
//!
//! The fingerprint is a spectral-peak constellation computed entirely in
//! this module: the sound is mixed down to one mono channel, resampled to a
//! fixed analysis rate, analysed in Hann-windowed frames by an in-house
//! radix-2 FFT, and every frame's spectral peaks are paired into hashes of
//! normalized frequencies and a quantized time distance. Every file is
//! resampled to the same analysis rate before the transform, and the
//! frequencies are normalized against that rate's Nyquist limit, so copies
//! of the same performance keep their hashes across sample-rate changes,
//! gain changes and lossy re-encodes. Matching accumulates one vote per
//! shared hash into a histogram of time offsets; the strongest bin gives the
//! match offset, the overlap that survives it, and the agreement percentage
//! that the threshold and minimum-duration gates judge.
//!
//! Every fingerprint is stored in a persistent JSONL index the user selects;
//! scans of files and folders update the index in place, and batch work runs
//! on a bounded set of CPU workers. All processing stays local.

use crate::memory_budget::{AccountedVec, BudgetLease, BudgetPolicy};
use crate::settings_registry::FingerprintTrack;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// The marker every index record carries so a foreign JSONL file is refused
/// instead of misread.
pub const FORMAT_MARKER: &str = "audio-fingerprint.constellation";

/// The analysis window the fingerprint runs at unless the user selects
/// another power of two.
pub const DEFAULT_FFT_SIZE: i64 = 4096;
/// The frame hop in samples unless the user selects another.
pub const DEFAULT_HOP_SAMPLES: i64 = 1024;
/// The agreement percentage a match must reach unless the user sets another.
/// The in-house lossy codecs and the double resample a cross-rate copy carries
/// move enough spectral peaks that a true copy of one performance can agree at
/// roughly half its hashes, so the default sits below that floor and well above
/// the few percent an unrelated recording reaches.
pub const DEFAULT_THRESHOLD_PERCENT: f64 = 40.0;
/// The overlap seconds a match must keep unless the user sets another.
pub const DEFAULT_MIN_MATCH_SECONDS: f64 = 3.0;
/// The strongest peaks one frame contributes unless the user sets another
/// (0 retains every detected spectral peak without truncation).
pub const DEFAULT_MAX_PEAKS_PER_FRAME: i64 = 8;
/// The anchor times kept per hash on each alignment side unless the user sets
/// another (0 retains every occurrence without truncation).
pub const DEFAULT_MAX_TIMES_PER_HASH: i64 = 8;

/// The default analysis rate every fingerprint is computed at unless the user
/// selects another sample rate in Hz. Each file is resampled to it before the
/// transform, so a copy of one performance placed in another container or at
/// another sample rate still lands on the same frequency bins and the same
/// time buckets.
pub const ANALYSIS_SAMPLE_RATE: u32 = 16_000;

/// The lowest frequency in Hz the peak picker listens to unless the user sets
/// another: rumble and DC leakage carry no identity.
pub const DEFAULT_MIN_FREQ_HZ: f64 = 70.0;
/// The highest frequency the peak picker listens to, as a fraction of the
/// Nyquist rate, unless the user sets another.
pub const DEFAULT_MAX_FREQ_FRACTION: f64 = 0.92;
/// How far a peak must stand above the local average magnitude to count unless
/// the user sets another. The floor is relative, which keeps the fingerprint
/// gain-invariant.
pub const DEFAULT_RELATIVE_FLOOR: f64 = 0.30;
/// The dynamic floor relative to each frame's strongest spectral bin unless the
/// user sets another (default 1e-3 = -60 dB; 0 disables the frame dynamic
/// floor while still skipping silent frames).
pub const DEFAULT_FRAME_DYNAMIC_FLOOR: f64 = 1e-3;
/// The half-width in bins of the local-maximum neighbourhood unless the user
/// sets another.
pub const DEFAULT_PEAK_NEIGHBOURS: usize = 2;
/// The half-width in bins of the local average magnitude window unless the
/// user sets another.
pub const DEFAULT_FLOOR_WINDOW_BINS: usize = 16;
/// The frame distances ahead each peak is paired with unless the user sets
/// another non-empty list of positive distances.
pub const DEFAULT_PAIR_FRAME_DISTANCES: &[usize] = &[1, 2, 4];
/// The text form of the default pair frame distances for settings storage.
pub const DEFAULT_PAIR_FRAME_DISTANCES_TEXT: &str = "1,2,4";
/// The maximum frame distance ahead a peak is paired unless the user sets
/// another (0 lifts the cap and derives the lookahead from
/// `pair_frame_distances`).
pub const DEFAULT_MAX_PAIR_FRAME_DISTANCE: usize = 4;
/// How many spectral bins one frequency bucket spans unless the user sets
/// another.
pub const DEFAULT_FREQUENCY_BINS_PER_BUCKET: usize = 32;
/// The time-distance quantization grid inside a hash in Hz unless the user
/// sets another (default 16.0 = one step per 1/16 of a second).
pub const DEFAULT_HASH_DT_HZ: f64 = 16.0;
/// The offset grid alignment votes on in Hz unless the user sets another
/// (default 64.0 = one step per 1/64 of a second).
pub const DEFAULT_OFFSET_HZ: f64 = 64.0;

/// The fields a saved operation default may carry. The request-specific
/// fields (the action, the sources and the query) travel with the request.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "audio_track",
    "threshold_percent",
    "min_match_seconds",
    "index_path",
    "analysis_sample_rate",
    "fft_size",
    "hop_samples",
    "max_peaks_per_frame",
    "max_times_per_hash",
    "min_freq_hz",
    "max_freq_fraction",
    "relative_floor",
    "frame_dynamic_floor",
    "peak_neighbours",
    "floor_window_bins",
    "pair_frame_distances",
    "max_pair_frame_distance",
    "frequency_bins_per_bucket",
    "hash_dt_hz",
    "offset_hz",
    "workers",
    "recursive",
];

/// The file names the product's own decoders accept, so a folder scan never
/// spends a worker on a document it cannot decode.
const INPUT_EXTENSIONS: &[&str] = &[
    "wav", "wave", "flac", "alac", "m4a", "m4b", "mp3", "mp2", "aac", "ac3", "aif", "aiff",
    "aifc", "ogg", "oga", "opus", "mp4", "m4v", "mkv", "mka", "mov",
];

// ---------------------------------------------------------------------------
// The operation settings
// ---------------------------------------------------------------------------

fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0f64.to_bits()
    } else {
        value.to_bits()
    }
}

/// Parse a non-empty list of positive pair frame distances from either a JSON
/// array of positive integers or a comma/semicolon/whitespace-separated text
/// list, returning the distances sorted ascending and deduplicated.
pub fn parse_pair_frame_distances(raw: &Value) -> Result<Vec<usize>, String> {
    let mut distances = Vec::new();
    match raw {
        Value::Array(items) => {
            if items.is_empty() {
                return Err(
                    "The pair frame distances list must contain at least one positive whole number"
                        .into(),
                );
            }
            for item in items {
                let Some(val) = item.as_i64() else {
                    return Err(
                        "Every pair frame distance must be a positive whole number".into(),
                    );
                };
                if val < 1 {
                    return Err("Every pair frame distance must be at least one frame".into());
                }
                let dist = usize::try_from(val)
                    .map_err(|_| "A pair frame distance exceeds the supported range".to_owned())?;
                distances.push(dist);
            }
        }
        Value::String(text) => {
            for token in text.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
                let trimmed = token.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let val = trimmed.parse::<i64>().map_err(|_| {
                    format!("Invalid pair frame distance {trimmed:?}: expected a positive whole number")
                })?;
                if val < 1 {
                    return Err("Every pair frame distance must be at least one frame".into());
                }
                let dist = usize::try_from(val)
                    .map_err(|_| "A pair frame distance exceeds the supported range".to_owned())?;
                distances.push(dist);
            }
            if distances.is_empty() {
                return Err(
                    "The pair frame distances list must contain at least one positive whole number"
                        .into(),
                );
            }
        }
        _ => {
            return Err(
                "The pair frame distances must be a non-empty list of positive whole numbers"
                    .into(),
            );
        }
    }
    distances.sort_unstable();
    distances.dedup();
    Ok(distances)
}

/// The analysis parameters that determine the hashes stored inside an index
/// record. Two fingerprints are only comparable when they share the same
/// analysis configuration.
#[derive(Clone, Debug)]
pub struct AnalysisConfig {
    pub analysis_sample_rate: u32,
    pub fft_size: usize,
    pub hop_samples: usize,
    pub max_peaks_per_frame: usize,
    pub min_freq_hz: f64,
    pub max_freq_fraction: f64,
    pub relative_floor: f64,
    pub frame_dynamic_floor: f64,
    pub peak_neighbours: usize,
    pub floor_window_bins: usize,
    pub pair_frame_distances: Vec<usize>,
    pub max_pair_frame_distance: usize,
    pub frequency_bins_per_bucket: usize,
    pub hash_dt_hz: f64,
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            analysis_sample_rate: ANALYSIS_SAMPLE_RATE,
            fft_size: DEFAULT_FFT_SIZE as usize,
            hop_samples: DEFAULT_HOP_SAMPLES as usize,
            max_peaks_per_frame: DEFAULT_MAX_PEAKS_PER_FRAME as usize,
            min_freq_hz: DEFAULT_MIN_FREQ_HZ,
            max_freq_fraction: DEFAULT_MAX_FREQ_FRACTION,
            relative_floor: DEFAULT_RELATIVE_FLOOR,
            frame_dynamic_floor: DEFAULT_FRAME_DYNAMIC_FLOOR,
            peak_neighbours: DEFAULT_PEAK_NEIGHBOURS,
            floor_window_bins: DEFAULT_FLOOR_WINDOW_BINS,
            pair_frame_distances: DEFAULT_PAIR_FRAME_DISTANCES.to_vec(),
            max_pair_frame_distance: DEFAULT_MAX_PAIR_FRAME_DISTANCE,
            frequency_bins_per_bucket: DEFAULT_FREQUENCY_BINS_PER_BUCKET,
            hash_dt_hz: DEFAULT_HASH_DT_HZ,
        }
    }
}

impl PartialEq for AnalysisConfig {
    fn eq(&self, other: &Self) -> bool {
        self.analysis_sample_rate == other.analysis_sample_rate
            && self.fft_size == other.fft_size
            && self.hop_samples == other.hop_samples
            && self.max_peaks_per_frame == other.max_peaks_per_frame
            && canonical_f64_bits(self.min_freq_hz) == canonical_f64_bits(other.min_freq_hz)
            && canonical_f64_bits(self.max_freq_fraction)
                == canonical_f64_bits(other.max_freq_fraction)
            && canonical_f64_bits(self.relative_floor) == canonical_f64_bits(other.relative_floor)
            && canonical_f64_bits(self.frame_dynamic_floor)
                == canonical_f64_bits(other.frame_dynamic_floor)
            && self.peak_neighbours == other.peak_neighbours
            && self.floor_window_bins == other.floor_window_bins
            && self.pair_frame_distances == other.pair_frame_distances
            && self.max_pair_frame_distance == other.max_pair_frame_distance
            && self.frequency_bins_per_bucket == other.frequency_bins_per_bucket
            && canonical_f64_bits(self.hash_dt_hz) == canonical_f64_bits(other.hash_dt_hz)
    }
}

impl Eq for AnalysisConfig {}

impl AnalysisConfig {
    pub fn from_settings(settings: &MatchSettings) -> Self {
        Self {
            analysis_sample_rate: settings.analysis_sample_rate,
            fft_size: settings.fft_size,
            hop_samples: settings.hop_samples,
            max_peaks_per_frame: settings.max_peaks_per_frame,
            min_freq_hz: settings.min_freq_hz,
            max_freq_fraction: settings.max_freq_fraction,
            relative_floor: settings.relative_floor,
            frame_dynamic_floor: settings.frame_dynamic_floor,
            peak_neighbours: settings.peak_neighbours,
            floor_window_bins: settings.floor_window_bins,
            pair_frame_distances: settings.pair_frame_distances.clone(),
            max_pair_frame_distance: settings.max_pair_frame_distance,
            frequency_bins_per_bucket: settings.frequency_bins_per_bucket,
            hash_dt_hz: settings.hash_dt_hz,
        }
    }

    pub fn effective_pair_frame_distances(&self) -> Vec<usize> {
        if self.max_pair_frame_distance == 0 {
            self.pair_frame_distances.clone()
        } else {
            self.pair_frame_distances
                .iter()
                .copied()
                .filter(|&d| d <= self.max_pair_frame_distance)
                .collect()
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "analysis_sample_rate": self.analysis_sample_rate,
            "fft_size": self.fft_size,
            "hop_samples": self.hop_samples,
            "max_peaks_per_frame": self.max_peaks_per_frame,
            "min_freq_hz": self.min_freq_hz,
            "max_freq_fraction": self.max_freq_fraction,
            "relative_floor": self.relative_floor,
            "frame_dynamic_floor": self.frame_dynamic_floor,
            "peak_neighbours": self.peak_neighbours,
            "floor_window_bins": self.floor_window_bins,
            "pair_frame_distances": self.pair_frame_distances,
            "max_pair_frame_distance": self.max_pair_frame_distance,
            "frequency_bins_per_bucket": self.frequency_bins_per_bucket,
            "hash_dt_hz": self.hash_dt_hz,
        })
    }

    fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or("the record analysis configuration must be an object")?;
        let sample_rate_raw = obj
            .get("analysis_sample_rate")
            .and_then(Value::as_u64)
            .ok_or("the record analysis_sample_rate must be a positive integer")?;
        if sample_rate_raw == 0 || sample_rate_raw > u32::MAX as u64 {
            return Err("the record analysis_sample_rate is out of range".into());
        }
        let fft_raw = obj
            .get("fft_size")
            .and_then(Value::as_i64)
            .ok_or("the record fft_size must be a power of two")?;
        let fft_size = valid_fft_size(fft_raw)?;
        let hop_raw = obj
            .get("hop_samples")
            .and_then(Value::as_i64)
            .ok_or("the record hop_samples must be a positive integer")?;
        if hop_raw < 1 {
            return Err("the record hop_samples must be at least one".into());
        }
        let peaks_raw = obj
            .get("max_peaks_per_frame")
            .and_then(Value::as_i64)
            .ok_or("the record max_peaks_per_frame must be zero or more")?;
        if peaks_raw < 0 {
            return Err("the record max_peaks_per_frame must be zero or more".into());
        }
        let min_freq_hz = match obj.get("min_freq_hz").filter(|v| !v.is_null()) {
            None => DEFAULT_MIN_FREQ_HZ,
            Some(raw) => {
                let v = raw
                    .as_f64()
                    .ok_or("the record min_freq_hz must be a non-negative number")?;
                if !v.is_finite() || v < 0.0 {
                    return Err("the record min_freq_hz must be a non-negative number".into());
                }
                v
            }
        };
        let max_freq_fraction = match obj.get("max_freq_fraction").filter(|v| !v.is_null()) {
            None => DEFAULT_MAX_FREQ_FRACTION,
            Some(raw) => {
                let v = raw
                    .as_f64()
                    .ok_or("the record max_freq_fraction must be between 0 and 1")?;
                if !v.is_finite() || v <= 0.0 || v > 1.0 {
                    return Err("the record max_freq_fraction must be greater than 0 and at most 1".into());
                }
                v
            }
        };
        let relative_floor = match obj.get("relative_floor").filter(|v| !v.is_null()) {
            None => DEFAULT_RELATIVE_FLOOR,
            Some(raw) => {
                let v = raw
                    .as_f64()
                    .ok_or("the record relative_floor must be a non-negative number")?;
                if !v.is_finite() || v < 0.0 {
                    return Err("the record relative_floor must be a non-negative number".into());
                }
                v
            }
        };
        let frame_dynamic_floor = match obj.get("frame_dynamic_floor").filter(|v| !v.is_null()) {
            None => DEFAULT_FRAME_DYNAMIC_FLOOR,
            Some(raw) => {
                let v = raw
                    .as_f64()
                    .ok_or("the record frame_dynamic_floor must be between 0 and 1")?;
                if !v.is_finite() || v < 0.0 || v > 1.0 {
                    return Err("the record frame_dynamic_floor must be between 0 and 1".into());
                }
                v
            }
        };
        let peak_neighbours = match obj.get("peak_neighbours").filter(|v| !v.is_null()) {
            None => DEFAULT_PEAK_NEIGHBOURS,
            Some(raw) => {
                let v = raw
                    .as_i64()
                    .ok_or("the record peak_neighbours must be a positive integer")?;
                if v < 1 {
                    return Err("the record peak_neighbours must be at least one".into());
                }
                v as usize
            }
        };
        let floor_window_bins = match obj.get("floor_window_bins").filter(|v| !v.is_null()) {
            None => DEFAULT_FLOOR_WINDOW_BINS,
            Some(raw) => {
                let v = raw
                    .as_i64()
                    .ok_or("the record floor_window_bins must be a positive integer")?;
                if v < 1 {
                    return Err("the record floor_window_bins must be at least one".into());
                }
                v as usize
            }
        };
        let pair_frame_distances = match obj.get("pair_frame_distances").filter(|v| !v.is_null()) {
            None => DEFAULT_PAIR_FRAME_DISTANCES.to_vec(),
            Some(raw) => parse_pair_frame_distances(raw)?,
        };
        let max_pair_frame_distance =
            match obj.get("max_pair_frame_distance").filter(|v| !v.is_null()) {
                None => DEFAULT_MAX_PAIR_FRAME_DISTANCE,
                Some(raw) => {
                    let v = raw
                        .as_i64()
                        .ok_or("the record max_pair_frame_distance must be zero or more")?;
                    if v < 0 {
                        return Err("the record max_pair_frame_distance must be zero or more".into());
                    }
                    v as usize
                }
            };
        let frequency_bins_per_bucket =
            match obj.get("frequency_bins_per_bucket").filter(|v| !v.is_null()) {
                None => DEFAULT_FREQUENCY_BINS_PER_BUCKET,
                Some(raw) => {
                    let v = raw
                        .as_i64()
                        .ok_or("the record frequency_bins_per_bucket must be a positive integer")?;
                    if v < 1 {
                        return Err(
                            "the record frequency_bins_per_bucket must be at least one".into(),
                        );
                    }
                    v as usize
                }
            };
        let hash_dt_hz = match obj.get("hash_dt_hz").filter(|v| !v.is_null()) {
            None => DEFAULT_HASH_DT_HZ,
            Some(raw) => {
                let v = raw
                    .as_f64()
                    .ok_or("the record hash_dt_hz must be a positive number")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("the record hash_dt_hz must be a positive number".into());
                }
                v
            }
        };
        let cfg = Self {
            analysis_sample_rate: sample_rate_raw as u32,
            fft_size,
            hop_samples: hop_raw as usize,
            max_peaks_per_frame: peaks_raw as usize,
            min_freq_hz,
            max_freq_fraction,
            relative_floor,
            frame_dynamic_floor,
            peak_neighbours,
            floor_window_bins,
            pair_frame_distances,
            max_pair_frame_distance,
            frequency_bins_per_bucket,
            hash_dt_hz,
        };
        if cfg.effective_pair_frame_distances().is_empty() {
            return Err(
                "the record pair_frame_distances has no entry within max_pair_frame_distance"
                    .into(),
            );
        }
        Ok(cfg)
    }

    fn describe(&self) -> String {
        let peaks = if self.max_peaks_per_frame == 0 {
            "unlimited".to_owned()
        } else {
            self.max_peaks_per_frame.to_string()
        };
        let max_pair = if self.max_pair_frame_distance == 0 {
            "unlimited".to_owned()
        } else {
            self.max_pair_frame_distance.to_string()
        };
        let distances: Vec<String> = self
            .pair_frame_distances
            .iter()
            .map(usize::to_string)
            .collect();
        format!(
            "analysis_sample_rate={}, fft_size={}, hop_samples={}, max_peaks_per_frame={}, min_freq_hz={}, max_freq_fraction={}, relative_floor={}, frame_dynamic_floor={}, peak_neighbours={}, floor_window_bins={}, pair_frame_distances=[{}], max_pair_frame_distance={}, frequency_bins_per_bucket={}, hash_dt_hz={}",
            self.analysis_sample_rate,
            self.fft_size,
            self.hop_samples,
            peaks,
            self.min_freq_hz,
            self.max_freq_fraction,
            self.relative_floor,
            self.frame_dynamic_floor,
            self.peak_neighbours,
            self.floor_window_bins,
            distances.join(","),
            max_pair,
            self.frequency_bins_per_bucket,
            self.hash_dt_hz,
        )
    }
}

/// The runtime settings one matching session runs at. Every operational
/// parameter is user-configurable through the CLI, the served RPC and the
/// UI; nothing here is a ceiling the program invented.
#[derive(Clone)]
pub struct MatchSettings {
    pub audio_track: FingerprintTrack,
    pub threshold_percent: f64,
    pub min_match_seconds: f64,
    pub index_path: PathBuf,
    pub analysis_sample_rate: u32,
    pub fft_size: usize,
    pub hop_samples: usize,
    pub max_peaks_per_frame: usize,
    pub max_times_per_hash: usize,
    pub min_freq_hz: f64,
    pub max_freq_fraction: f64,
    pub relative_floor: f64,
    pub frame_dynamic_floor: f64,
    pub peak_neighbours: usize,
    pub floor_window_bins: usize,
    pub pair_frame_distances: Vec<usize>,
    pub max_pair_frame_distance: usize,
    pub frequency_bins_per_bucket: usize,
    pub hash_dt_hz: f64,
    pub offset_hz: f64,
    pub workers: usize,
    pub recursive: bool,
}

impl Default for MatchSettings {
    fn default() -> Self {
        Self {
            audio_track: FingerprintTrack::Primary,
            threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            min_match_seconds: DEFAULT_MIN_MATCH_SECONDS,
            index_path: default_index_path(),
            analysis_sample_rate: ANALYSIS_SAMPLE_RATE,
            fft_size: DEFAULT_FFT_SIZE as usize,
            hop_samples: DEFAULT_HOP_SAMPLES as usize,
            max_peaks_per_frame: DEFAULT_MAX_PEAKS_PER_FRAME as usize,
            max_times_per_hash: DEFAULT_MAX_TIMES_PER_HASH as usize,
            min_freq_hz: DEFAULT_MIN_FREQ_HZ,
            max_freq_fraction: DEFAULT_MAX_FREQ_FRACTION,
            relative_floor: DEFAULT_RELATIVE_FLOOR,
            frame_dynamic_floor: DEFAULT_FRAME_DYNAMIC_FLOOR,
            peak_neighbours: DEFAULT_PEAK_NEIGHBOURS,
            floor_window_bins: DEFAULT_FLOOR_WINDOW_BINS,
            pair_frame_distances: DEFAULT_PAIR_FRAME_DISTANCES.to_vec(),
            max_pair_frame_distance: DEFAULT_MAX_PAIR_FRAME_DISTANCE,
            frequency_bins_per_bucket: DEFAULT_FREQUENCY_BINS_PER_BUCKET,
            hash_dt_hz: DEFAULT_HASH_DT_HZ,
            offset_hz: DEFAULT_OFFSET_HZ,
            workers: 0,
            recursive: true,
        }
    }
}

/// The index the product keeps when the user has not selected another one.
fn default_index_path() -> PathBuf {
    crate::queue::home().join("audio-fingerprint-index.jsonl")
}

fn field_str<'a>(fields: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    fields.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
}

fn field_bool(fields: &Map<String, Value>, key: &str) -> Option<bool> {
    fields.get(key).and_then(Value::as_bool)
}

/// Read one operation request into runtime settings, applying the same
/// refusals the settings registry applies to the persisted values.
fn settings_from_request(fields: &Map<String, Value>) -> Result<MatchSettings, String> {
    let mut settings = MatchSettings::default();
    if let Some(raw) = fields.get("audio_track") {
        settings.audio_track = FingerprintTrack::parse(raw)?;
    }
    if let Some(raw) = fields.get("index_path").filter(|v| !v.is_null()) {
        let value = raw.as_str().ok_or("The index path must be text")?.trim();
        if !value.is_empty() {
            settings.index_path = PathBuf::from(value);
        }
    }
    if let Some(raw) = fields.get("threshold_percent").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The match threshold must be a percentage between 0 and 100")?;
        if !value.is_finite() || value < 0.0 || value > 100.0 {
            return Err("The match threshold must be a percentage between 0 and 100".into());
        }
        settings.threshold_percent = value;
    }
    if let Some(raw) = fields.get("min_match_seconds").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The minimum match duration must be zero or more seconds")?;
        if !value.is_finite() || value < 0.0 {
            return Err("The minimum match duration must be zero or more seconds".into());
        }
        settings.min_match_seconds = value;
    }
    if let Some(raw) = fields.get("analysis_sample_rate").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The analysis sample rate must be a positive whole number of Hz")?;
        if value < 1 || value > u32::MAX as i64 {
            return Err("The analysis sample rate must be a positive whole number of Hz".into());
        }
        settings.analysis_sample_rate = value as u32;
    }
    if let Some(raw) = fields.get("fft_size").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The analysis window must be a whole power of two")?;
        settings.fft_size = valid_fft_size(value)?;
    }
    if let Some(raw) = fields.get("hop_samples").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The frame hop must be a whole number of samples")?;
        if value < 1 {
            return Err("The frame hop must be at least one sample".into());
        }
        settings.hop_samples = value as usize;
    }
    if let Some(raw) = fields.get("max_peaks_per_frame").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The maximum peaks per frame must be zero or more")?;
        if value < 0 {
            return Err("The maximum peaks per frame must be zero or more".into());
        }
        settings.max_peaks_per_frame = value as usize;
    }
    if let Some(raw) = fields.get("max_times_per_hash").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The maximum times per hash must be zero or more")?;
        if value < 0 {
            return Err("The maximum times per hash must be zero or more".into());
        }
        settings.max_times_per_hash = value as usize;
    }
    if let Some(raw) = fields.get("min_freq_hz").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The minimum frequency must be zero or more Hz")?;
        if !value.is_finite() || value < 0.0 {
            return Err("The minimum frequency must be zero or more Hz".into());
        }
        settings.min_freq_hz = value;
    }
    if let Some(raw) = fields.get("max_freq_fraction").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The maximum Nyquist frequency fraction must be greater than 0 and at most 1")?;
        if !value.is_finite() || value <= 0.0 || value > 1.0 {
            return Err(
                "The maximum Nyquist frequency fraction must be greater than 0 and at most 1"
                    .into(),
            );
        }
        settings.max_freq_fraction = value;
    }
    if let Some(raw) = fields.get("relative_floor").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The relative peak floor must be a finite number of zero or more")?;
        if !value.is_finite() || value < 0.0 {
            return Err("The relative peak floor must be a finite number of zero or more".into());
        }
        settings.relative_floor = value;
    }
    if let Some(raw) = fields.get("frame_dynamic_floor").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The frame dynamic floor must be a fraction between 0 and 1")?;
        if !value.is_finite() || value < 0.0 || value > 1.0 {
            return Err("The frame dynamic floor must be a fraction between 0 and 1".into());
        }
        settings.frame_dynamic_floor = value;
    }
    if let Some(raw) = fields.get("peak_neighbours").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The peak neighbourhood width must be a positive whole number of bins")?;
        if value < 1 {
            return Err("The peak neighbourhood width must be at least one bin".into());
        }
        settings.peak_neighbours = value as usize;
    }
    if let Some(raw) = fields.get("floor_window_bins").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The floor window width must be a positive whole number of bins")?;
        if value < 1 {
            return Err("The floor window width must be at least one bin".into());
        }
        settings.floor_window_bins = value as usize;
    }
    if let Some(raw) = fields.get("pair_frame_distances").filter(|v| !v.is_null()) {
        settings.pair_frame_distances = parse_pair_frame_distances(raw)?;
    }
    if let Some(raw) = fields.get("max_pair_frame_distance").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The maximum pair frame distance must be zero or more")?;
        if value < 0 {
            return Err("The maximum pair frame distance must be zero or more".into());
        }
        settings.max_pair_frame_distance = value as usize;
    }
    if let Some(raw) = fields.get("frequency_bins_per_bucket").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The frequency bins per bucket must be a positive whole number")?;
        if value < 1 {
            return Err("The frequency bins per bucket must be at least one".into());
        }
        settings.frequency_bins_per_bucket = value as usize;
    }
    if let Some(raw) = fields.get("hash_dt_hz").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The hash time-distance grid must be a positive number of Hz")?;
        if !value.is_finite() || value <= 0.0 {
            return Err("The hash time-distance grid must be a positive number of Hz".into());
        }
        settings.hash_dt_hz = value;
    }
    if let Some(raw) = fields.get("offset_hz").filter(|v| !v.is_null()) {
        let value = raw
            .as_f64()
            .ok_or("The offset voting grid must be a positive number of Hz")?;
        if !value.is_finite() || value <= 0.0 {
            return Err("The offset voting grid must be a positive number of Hz".into());
        }
        settings.offset_hz = value;
    }
    if let Some(raw) = fields.get("workers").filter(|v| !v.is_null()) {
        let value = raw
            .as_i64()
            .ok_or("The worker count must be zero or more")?;
        if value < 0 {
            return Err("The worker count must be zero or more".into());
        }
        settings.workers = value as usize;
    }
    if let Some(raw) = fields.get("recursive").filter(|v| !v.is_null()) {
        settings.recursive = raw
            .as_bool()
            .ok_or("The recursive switch must be true or false")?;
    }
    if AnalysisConfig::from_settings(&settings)
        .effective_pair_frame_distances()
        .is_empty()
    {
        return Err(
            "At least one pair_frame_distances value must not exceed max_pair_frame_distance (or set max_pair_frame_distance to 0 for unlimited)"
                .into(),
        );
    }
    Ok(settings)
}

/// The analysis window must be a power of two large enough for the peak
/// picker to resolve a tone; the power-of-two fact belongs to the transform,
/// not to an invented ceiling.
fn valid_fft_size(value: i64) -> Result<usize, String> {
    if value < 256 {
        return Err("The analysis window must be at least 256 samples".into());
    }
    if value & (value - 1) != 0 {
        return Err(format!("The analysis window must be a power of two, {value} is not"));
    }
    Ok(value as usize)
}

/// One field of a saved default, refused exactly where the operation would
/// refuse it at run time.
pub fn validate_default_field(field: &str, value: Value) -> Result<(), String> {
    match field {
        "audio_track" => {
            FingerprintTrack::parse(&value)?;
        }
        "pair_frame_distances" => {
            parse_pair_frame_distances(&value)?;
        }
        "max_pair_frame_distance" => {
            let v = value
                .as_i64()
                .ok_or("The maximum pair frame distance must be zero or more")?;
            if v < 0 {
                return Err("The maximum pair frame distance must be zero or more".into());
            }
        }
        "threshold_percent"
        | "min_match_seconds"
        | "analysis_sample_rate"
        | "fft_size"
        | "hop_samples"
        | "max_peaks_per_frame"
        | "max_times_per_hash"
        | "min_freq_hz"
        | "max_freq_fraction"
        | "relative_floor"
        | "frame_dynamic_floor"
        | "peak_neighbours"
        | "floor_window_bins"
        | "frequency_bins_per_bucket"
        | "hash_dt_hz"
        | "offset_hz"
        | "workers" => {
            let mut fields = Map::new();
            fields.insert(field.to_owned(), value);
            settings_from_request(&fields)?;
        }
        "recursive" => {
            if !value.is_boolean() {
                return Err("The recursive switch must be true or false".into());
            }
        }
        "index_path" => {
            if !value.is_string() {
                return Err("The index path must be text".into());
            }
        }
        other => return Err(format!("Unknown audio_fingerprint field {other:?}")),
    }
    Ok(())
}

/// A whole saved-defaults document: every key known and every value in
/// range.
pub fn validate_defaults(values: &Map<String, Value>) -> Result<(), String> {
    for key in values.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown audio_fingerprint field {key:?}"));
        }
        validate_default_field(key, values[key].clone())?;
    }
    if values.contains_key("pair_frame_distances") && values.contains_key("max_pair_frame_distance")
    {
        settings_from_request(values)?;
    }
    Ok(())
}

/// The fields one action reads. Every action reads the shared configuration
/// fields: the engine merges the built-in and the saved defaults into each
/// request before the action runs, and `settings_from_request` reads all of
/// them for every action, so a per-action set that dropped one of them would
/// refuse the merged request. The action itself is always among them so the
/// request validator never refuses the discriminator; each action adds only
/// the request fields it alone reads.
pub fn allowed_fields_for_action(action: &str) -> Result<Vec<String>, String> {
    let mut allowed = vec!["action".to_owned()];
    allowed.extend(SAVED_DEFAULT_FIELDS.iter().map(|key| (*key).to_owned()));
    match action {
        "status" => {}
        "fingerprint" => allowed.push("source".to_owned()),
        "scan" | "match" => {
            allowed.push("source".to_owned());
            allowed.push("sources".to_owned());
        }
        "index" => {
            allowed.push("prune".to_owned());
            allowed.push("reindex".to_owned());
        }
        other => return Err(format!("Unknown audio_fingerprint action {other}")),
    }
    Ok(allowed)
}

/// The refusals the operation reports before it runs, kept together with
/// the engine diagnostics so a refused request never produces a run.
pub fn validate_policy(request: &Value) -> Result<(), String> {
    let Some(fields) = request.as_object() else {
        return Err("The audio fingerprint request must be an object".into());
    };
    let action = match fields.get("action") {
        None | Some(Value::Null) => "status",
        Some(v) => v.as_str().ok_or("The audio fingerprint action must be text")?,
    };
    let allowed = allowed_fields_for_action(action)?;
    for key in fields.keys() {
        if !allowed.iter().any(|a| a == key) {
            return Err(format!("Unknown audio_fingerprint field {key:?}"));
        }
    }
    settings_from_request(fields)?;
    if let Some(raw) = fields.get("prune").filter(|v| !v.is_null()) {
        raw.as_bool()
            .ok_or("The prune switch must be true or false")?;
    }
    if let Some(raw) = fields.get("reindex").filter(|v| !v.is_null()) {
        raw.as_bool()
            .ok_or("The reindex switch must be true or false")?;
    }
    if let Some(raw_sources) = fields.get("sources").filter(|v| !v.is_null()) {
        let list = raw_sources
            .as_array()
            .ok_or("The audio fingerprint sources must be a list of paths")?;
        if list.is_empty() {
            return Err("The audio fingerprint sources list must not be empty".into());
        }
        for item in list {
            if item.as_str().map(str::trim).filter(|s| !s.is_empty()).is_none() {
                return Err("Every audio fingerprint source path must be non-empty text".into());
            }
        }
    }
    match action {
        "fingerprint" | "match" => {
            if field_str(fields, "source").is_none() {
                return Err(format!(
                    "The audio fingerprint {action} needs one source file"
                ));
            }
        }
        "scan" => {
            let has_sources = fields
                .get("sources")
                .and_then(Value::as_array)
                .is_some_and(|list| !list.is_empty());
            if !has_sources && field_str(fields, "source").is_none() {
                return Err("The audio fingerprint scan needs sources".into());
            }
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The in-house transform
// ---------------------------------------------------------------------------

/// An in-place iterative radix-2 Cooley-Tukey FFT. The length must be a
/// power of two; every twiddle is computed directly so no drift accumulates
/// across a long session.
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = std::f64::consts::TAU / len as f64;
        let mut i = 0usize;
        while i < n {
            for k in 0..half {
                let angle = -step * k as f64;
                let w_re = angle.cos();
                let w_im = angle.sin();
                let a = i + k;
                let b = a + half;
                let t_re = w_re * re[b] - w_im * im[b];
                let t_im = w_re * im[b] + w_im * re[b];
                re[b] = re[a] - t_re;
                im[b] = im[a] - t_im;
                re[a] += t_re;
                im[a] += t_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// The Hann window of one analysis length.
fn hann_window(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / len as f64).cos())
        .collect()
}

// ---------------------------------------------------------------------------
// The fingerprint
// ---------------------------------------------------------------------------

/// One file's constellation: the anchor hashes with the time of each anchor
/// peak, plus the measurements a report needs.
#[derive(Clone)]
pub struct Fingerprint {
    pub sample_rate: u32,
    pub duration_seconds: f64,
    pub peak_count: usize,
    pub anchors: Vec<(u64, f64)>,
    #[allow(dead_code)]
    anchor_lease: Option<Arc<BudgetLease>>,
}

/// Active R16 system-memory policy for CPU-only audio fingerprinting.
fn active_policy() -> BudgetPolicy {
    crate::memory_budget::shared_system_policy()
}

/// Resolve the worker count for fingerprinting and alignment under R4/R16:
/// - An explicit non-zero `workers` setting is honored directly without clamping.
/// - `workers == 0` in YOLO mode uses all measured usable CPU cores.
/// - `workers == 0` in Standard/Performance uses mode-proportional multicore
///   scaling (at least 2 cores whenever the host exposes more than 1 core).
fn effective_worker_count(requested: usize, policy: &BudgetPolicy) -> usize {
    if requested > 0 {
        requested
    } else if policy.mode.is_yolo() {
        crate::memory_budget::host_cpu_cores()
    } else {
        crate::memory_budget::auto_parallel_encodes(
            policy.mode,
            crate::memory_budget::host_cpu_cores(),
        )
    }
}

/// Remaining resident system-memory headroom under a bounded R16 policy, or
/// `None` in YOLO / unbounded configurations.
fn available_headroom_bytes(policy: &BudgetPolicy) -> Option<u64> {
    if policy.mode.is_yolo() || !policy.bounded() {
        return None;
    }
    let ceiling = policy.system_ceiling();
    let resident = crate::memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .status()
        .resident_system;
    Some(ceiling.saturating_sub(resident))
}

/// Choose a streaming analysis chunk size (in FFT frames) and frame-worker
/// count that stay within any bounded R16 headroom while preserving explicit
/// user worker requests.
fn choose_streaming_plan(
    total_frames: usize,
    fft_size: usize,
    hop: usize,
    src_rate: u32,
    dst_rate: u32,
    max_peaks_per_frame: usize,
    requested_workers: usize,
    explicit_workers: bool,
    headroom: Option<u64>,
) -> (usize, usize) {
    if total_frames == 0 {
        return (0, 1);
    }
    let desired_workers = requested_workers.max(1).min(total_frames);
    let default_chunk = (desired_workers.saturating_mul(64))
        .max(256)
        .min(total_frames);
    let Some(headroom_bytes) = headroom else {
        return (default_chunk, desired_workers);
    };

    let window_bytes = (fft_size as u64).saturating_mul(std::mem::size_of::<f64>() as u64);
    let per_worker_scratch = (fft_size as u64)
        .saturating_mul(3)
        .saturating_mul(std::mem::size_of::<f64>() as u64);
    let target_budget = (headroom_bytes / 2).max(1);

    let frame_workers = if explicit_workers {
        desired_workers
    } else {
        let max_by_mem = target_budget
            .saturating_sub(window_bytes)
            .checked_div(per_worker_scratch.max(1))
            .unwrap_or(1)
            .max(1) as usize;
        desired_workers.min(max_by_mem).max(1)
    };

    let fixed_scratch = window_bytes.saturating_add(per_worker_scratch.saturating_mul(frame_workers as u64));
    let est_peaks_per_frame = if max_peaks_per_frame == 0 {
        24u64
    } else {
        max_peaks_per_frame as u64
    };
    let rate_ratio_ceil = if src_rate > dst_rate && dst_rate > 0 {
        u64::from(src_rate).div_ceil(u64::from(dst_rate))
    } else {
        1
    };
    let per_frame_samples_bytes = (hop as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64)
        .saturating_mul(if src_rate == dst_rate { 1 } else { 1 + rate_ratio_ceil });
    let per_frame_peaks_bytes = (std::mem::size_of::<Vec<(usize, f64)>>() as u64)
        .saturating_add(est_peaks_per_frame.saturating_mul(std::mem::size_of::<(usize, f64)>() as u64));
    let per_frame_bytes = per_frame_samples_bytes
        .saturating_add(per_frame_peaks_bytes)
        .max(1);
    let base_window_samples = (fft_size as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64)
        .saturating_mul(if src_rate == dst_rate { 1 } else { 1 + rate_ratio_ceil });
    let chunk_budget = target_budget
        .saturating_sub(fixed_scratch)
        .saturating_sub(base_window_samples);
    let max_chunk_by_mem = (chunk_budget / per_frame_bytes).max(1) as usize;
    let chunk_frames = default_chunk.min(max_chunk_by_mem).max(1).min(total_frames);
    (chunk_frames, frame_workers.min(chunk_frames).max(1))
}

/// Mono audio source that supports streaming arbitrary sample spans without
/// forcing the full recording into memory.
trait MonoSampleSource {
    fn sample_rate(&self) -> u32;
    fn total_frames(&self) -> usize;
    fn borrowed_slice(&self) -> Option<&[f32]> {
        None
    }
    fn read_range(
        &mut self,
        start_frame: usize,
        end_frame: usize,
        yolo: bool,
    ) -> Result<AccountedVec<f32>, String>;
}

struct SliceMonoSource<'a> {
    samples: &'a [f32],
    sample_rate: u32,
}

impl MonoSampleSource for SliceMonoSource<'_> {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_frames(&self) -> usize {
        self.samples.len()
    }

    fn borrowed_slice(&self) -> Option<&[f32]> {
        Some(self.samples)
    }

    fn read_range(
        &mut self,
        start_frame: usize,
        end_frame: usize,
        yolo: bool,
    ) -> Result<AccountedVec<f32>, String> {
        let slice = &self.samples[start_frame..end_frame];
        let mut out = AccountedVec::try_with_exact_capacity(
            slice.len(),
            "audio_fingerprint.mono_chunk",
            "mono audio slice",
            yolo,
        )?;
        out.extend_from_slice(slice)?;
        Ok(out)
    }
}

/// Streaming uncompressed PCM / IEEE-float WAV reader that seeks and mixes
/// bounded channel blocks directly to mono `f32` without materializing the
/// full file in memory.
struct WavMonoStream {
    file: std::fs::File,
    sample_rate: u32,
    channels: usize,
    bits: u16,
    code: u16,
    stride: usize,
    data_offset: u64,
    total_frames: usize,
}

impl WavMonoStream {
    fn try_open(path: &Path) -> Result<Option<Self>, String> {
        let mut file =
            std::fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|error| format!("{}: {error}", path.display()))?
            .len();
        if file_len < 12 {
            return Ok(None);
        }
        let mut header = [0u8; 12];
        if file.read_exact(&mut header).is_err() {
            return Ok(None);
        }
        let is_rf64 = &header[0..4] == b"RF64";
        if (!is_rf64 && &header[0..4] != b"RIFF") || &header[8..12] != b"WAVE" {
            return Ok(None);
        }

        let mut format: Option<(u16, usize, u32, u16, usize)> = None;
        let mut data_span: Option<(u64, u64)> = None;
        let mut ds64_data_size: Option<u64> = None;

        loop {
            let mut chunk = [0u8; 8];
            if file.read_exact(&mut chunk).is_err() {
                break;
            }
            let raw_size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let size = if is_rf64 && &chunk[0..4] == b"data" && raw_size == u32::MAX {
                match ds64_data_size {
                    Some(v) => v,
                    None => return Ok(None),
                }
            } else {
                u64::from(raw_size)
            };
            let pad = size & 1;
            let body_pos = match file.stream_position() {
                Ok(p) => p,
                Err(_) => return Ok(None),
            };
            if body_pos.saturating_add(size) > file_len {
                return Ok(None);
            }
            match &chunk[0..4] {
                b"ds64" if size >= 28 && size <= 64 * 1024 => {
                    let mut body = vec![0u8; size as usize];
                    if file.read_exact(&mut body).is_err() {
                        return Ok(None);
                    }
                    ds64_data_size = Some(u64::from_le_bytes([
                        body[8], body[9], body[10], body[11], body[12], body[13], body[14],
                        body[15],
                    ]));
                    if pad == 1 {
                        let _ = file.seek(SeekFrom::Current(1));
                    }
                }
                b"fmt " if (16..=64 * 1024).contains(&size) => {
                    let mut body = vec![0u8; size as usize];
                    if file.read_exact(&mut body).is_err() {
                        return Ok(None);
                    }
                    let mut code = u16::from_le_bytes([body[0], body[1]]);
                    let channels = u16::from_le_bytes([body[2], body[3]]) as usize;
                    let sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                    let bits = u16::from_le_bytes([body[14], body[15]]);
                    if code == 0xfffe && body.len() >= 26 {
                        code = u16::from_le_bytes([body[24], body[25]]);
                    }
                    let stride = match (code, bits) {
                        (1, 8) => 1,
                        (1, 16) => 2,
                        (1, 24) => 3,
                        (1, 32) => 4,
                        (3, 32) => 4,
                        (3, 64) => 8,
                        _ => return Ok(None),
                    };
                    if channels == 0 || sample_rate == 0 {
                        return Ok(None);
                    }
                    format = Some((code, channels, sample_rate, bits, stride));
                    if pad == 1 {
                        let _ = file.seek(SeekFrom::Current(1));
                    }
                    if data_span.is_some() {
                        break;
                    }
                }
                b"data" => {
                    data_span = Some((body_pos, size));
                    if format.is_some() {
                        break;
                    }
                    if file
                        .seek(SeekFrom::Start(body_pos.saturating_add(size).saturating_add(pad)))
                        .is_err()
                    {
                        return Ok(None);
                    }
                }
                _ => {
                    if file
                        .seek(SeekFrom::Start(body_pos.saturating_add(size).saturating_add(pad)))
                        .is_err()
                    {
                        return Ok(None);
                    }
                }
            }
        }

        let Some((code, channels, sample_rate, bits, stride)) = format else {
            return Ok(None);
        };
        let Some((data_offset, data_size)) = data_span else {
            return Ok(None);
        };
        let Some(frame_bytes) = stride.checked_mul(channels) else {
            return Ok(None);
        };
        if frame_bytes == 0 {
            return Ok(None);
        }
        let total_frames_u64 = data_size / frame_bytes as u64;
        let Ok(total_frames) = usize::try_from(total_frames_u64) else {
            return Ok(None);
        };
        if total_frames == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            file,
            sample_rate,
            channels,
            bits,
            code,
            stride,
            data_offset,
            total_frames,
        }))
    }

    #[inline]
    fn decode_sample(&self, raw: &[u8]) -> f32 {
        match (self.code, self.bits) {
            (1, 8) => (f32::from(raw[0]) - 128.0) / 128.0,
            (1, 16) => f32::from(i16::from_le_bytes([raw[0], raw[1]])) / 32_768.0,
            (1, 24) => {
                let packed = u32::from_le_bytes([raw[0], raw[1], raw[2], 0]);
                let signed = if packed & 0x0080_0000 != 0 {
                    (packed | 0xFF00_0000) as i32
                } else {
                    packed as i32
                };
                signed as f32 / 8_388_608.0
            }
            (1, 32) => {
                i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f32 / 2_147_483_648.0
            }
            (3, 32) => f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            (3, 64) => {
                f64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]) as f32
            }
            _ => 0.0,
        }
    }
}

impl MonoSampleSource for WavMonoStream {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_frames(&self) -> usize {
        self.total_frames
    }

    fn read_range(
        &mut self,
        start_frame: usize,
        end_frame: usize,
        yolo: bool,
    ) -> Result<AccountedVec<f32>, String> {
        let count = end_frame.saturating_sub(start_frame);
        let mut out = AccountedVec::try_with_exact_capacity(
            count,
            "audio_fingerprint.mono_chunk",
            "streamed WAV mono chunk",
            yolo,
        )?;
        if count == 0 {
            return Ok(out);
        }
        let frame_bytes = self.stride * self.channels;
        let byte_offset = self
            .data_offset
            .checked_add((start_frame as u64).saturating_mul(frame_bytes as u64))
            .ok_or("WAV stream offset overflows file range")?;
        self.file
            .seek(SeekFrom::Start(byte_offset))
            .map_err(|e| format!("Failed to seek WAV stream: {e}"))?;

        const IO_BLOCK_BYTES: usize = 64 * 1024;
        let io_frames = (IO_BLOCK_BYTES / frame_bytes).max(1).min(count);
        let io_bytes = io_frames * frame_bytes;
        let _io_lease = BudgetLease::reserve("audio_fingerprint.wav_io", io_bytes as u64, yolo)?;
        let mut io_buf = Vec::new();
        io_buf
            .try_reserve_exact(io_bytes)
            .map_err(|e| format!("Could not allocate WAV stream I/O buffer: {e}"))?;
        io_buf.resize(io_bytes, 0);

        let inv_channels = 1.0f32 / self.channels as f32;
        let mut remaining = count;
        while remaining > 0 {
            let take_frames = remaining.min(io_frames);
            let need_bytes = take_frames * frame_bytes;
            self.file
                .read_exact(&mut io_buf[..need_bytes])
                .map_err(|e| format!("Failed to read WAV stream: {e}"))?;
            for frame_idx in 0..take_frames {
                let frame_start = frame_idx * frame_bytes;
                let mut mean = 0.0f32;
                for ch in 0..self.channels {
                    let at = frame_start + ch * self.stride;
                    mean += self.decode_sample(&io_buf[at..at + self.stride]);
                }
                out.push(mean * inv_channels)?;
            }
            remaining -= take_frames;
        }
        Ok(out)
    }
}

/// Resample output frames `[dst_start .. dst_end]` using the exact 25-tap
/// windowed-sinc filter of `disc_library::audio_codecs::resample_f32`,
/// reading only the required source window `[src_offset ..]` and optionally
/// parallelizing across `workers` threads.
fn resample_chunk_into(
    src_slice: &[f32],
    src_offset: usize,
    src_total_frames: usize,
    src_rate: u32,
    dst_rate: u32,
    dst_start: usize,
    dst_end: usize,
    workers: usize,
    yolo: bool,
) -> Result<AccountedVec<f32>, String> {
    let dst_len = dst_end.saturating_sub(dst_start);
    let mut out = AccountedVec::try_with_exact_capacity(
        dst_len,
        "audio_fingerprint.resampled_chunk",
        "resampled analysis chunk",
        yolo,
    )?;
    if dst_len == 0 {
        return Ok(out);
    }
    out.resize_filled(dst_len, 0.0f32, "resampled analysis chunk")?;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let cutoff = (f64::from(dst_rate) / f64::from(src_rate)).min(1.0);
    let half_taps: isize = 12;
    let max_src = src_total_frames as isize - 1;

    let resample_slice = |dst_sub: &mut [f32], base_frame: usize| {
        for (local_idx, slot) in dst_sub.iter_mut().enumerate() {
            let frame = base_frame + local_idx;
            let center = frame as f64 * ratio;
            let base = center.floor() as isize;
            let mut weights = [0.0f64; 25];
            let mut weight_sum = 0.0f64;
            for (idx, tap) in (-half_taps..=half_taps).enumerate() {
                let x = (base + tap) as f64 - center;
                let sinc = if x.abs() < 1e-12 {
                    cutoff
                } else {
                    (std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * x)
                };
                let norm = (x / (half_taps as f64 + 1.0)).clamp(-1.0, 1.0);
                let win = 0.54 + 0.46 * (std::f64::consts::PI * norm).cos();
                let w = sinc * win;
                weights[idx] = w;
                weight_sum += w;
            }
            let inv = if weight_sum.abs() > 1e-12 {
                1.0 / weight_sum
            } else {
                1.0
            };
            let mut acc = 0.0f64;
            for (idx, tap) in (-half_taps..=half_taps).enumerate() {
                let s_idx = (base + tap).clamp(0, max_src) as usize;
                acc += f64::from(src_slice[s_idx - src_offset]) * weights[idx];
            }
            *slot = (acc * inv) as f32;
        }
    };

    let active_workers = workers.max(1).min(dst_len / 512);
    if active_workers <= 1 {
        resample_slice(out.as_mut_slice(), dst_start);
    } else {
        let local_cfg = crate::memory_budget::local_config();
        let chunk_sz = dst_len.div_ceil(active_workers);
        std::thread::scope(|scope| {
            let mut offset = dst_start;
            for sub in out.as_mut_slice().chunks_mut(chunk_sz) {
                let sub_start = offset;
                offset += sub.len();
                scope.spawn(move || {
                    let _local_guard = local_cfg.map(crate::memory_budget::enter_local_config);
                    resample_slice(sub, sub_start);
                });
            }
        });
    }
    Ok(out)
}

/// Normalize one spectral bin onto a fixed 0..65535 grid against the Nyquist
/// rate, so the same pitch lands in the same bucket at any sample rate. The
/// bin is first grouped into buckets of `frequency_bins_per_bucket` bins, so a
/// peak that a re-encode or a resample lands a bin or two off still hashes
/// to the same value.
fn normalized_bin(bin: usize, half_bins: usize, frequency_bins_per_bucket: usize) -> u64 {
    let bins_per_bucket = frequency_bins_per_bucket.max(1);
    let buckets = (half_bins / bins_per_bucket).max(1);
    let bucket = (bin / bins_per_bucket).min(buckets.saturating_sub(1));
    let value = (bucket as u64) * 65_535 / buckets as u64;
    value.min(65_535)
}

/// Pack one anchor pair into a hash below 2^48, which an f64 JSON number
/// carries without losing a single unit.
fn pack_hash(f1: u64, f2: u64, dt_bucket: u64) -> u64 {
    (f1 << 32) | (f2 << 16) | dt_bucket.min(65_535)
}

/// The spectral peaks of one magnitude spectrum: local maxima that stand
/// above the configured relative and frame-dynamic floors, strongest first.
/// When `config.max_peaks_per_frame` is zero, every qualifying peak is
/// retained without truncation.
fn frame_peaks(mag: &[f64], config: &AnalysisConfig) -> Vec<(usize, f64)> {
    let half = mag.len() / 2;
    let hz_per_bin = config.analysis_sample_rate as f64 / config.fft_size as f64;
    let lo = ((config.min_freq_hz / hz_per_bin).ceil() as usize).clamp(2, half.saturating_sub(4));
    let hi = ((half as f64 * config.max_freq_fraction).floor() as usize).min(half.saturating_sub(2));
    if hi < lo {
        return Vec::new();
    }
    let frame_max = mag[lo..=hi].iter().copied().fold(0.0f64, f64::max);
    if frame_max <= 0.0 {
        return Vec::new();
    }
    let dynamic_floor = frame_max * config.frame_dynamic_floor;
    let mut peaks: Vec<(usize, f64)> = Vec::new();
    for bin in lo..=hi {
        let value = mag[bin];
        if value <= 0.0 || (dynamic_floor > 0.0 && value <= dynamic_floor) {
            continue;
        }
        let from = bin.saturating_sub(config.peak_neighbours);
        let to = (bin + config.peak_neighbours).min(mag.len() - 1);
        if mag[from..=to].iter().any(|&other| other > value) {
            continue;
        }
        let floor_from = bin.saturating_sub(config.floor_window_bins);
        let floor_to = (bin + config.floor_window_bins).min(mag.len() - 1);
        let floor: f64 = mag[floor_from..=floor_to].iter().sum::<f64>()
            / (floor_to - floor_from + 1) as f64;
        if value > config.relative_floor * floor {
            peaks.push((bin, value));
        }
    }
    peaks.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    if config.max_peaks_per_frame > 0 {
        peaks.truncate(config.max_peaks_per_frame);
    }
    peaks
}

/// Compute the fingerprint of one mono channel at its input sample rate using
/// an explicit `AnalysisConfig`.
#[allow(dead_code)]
pub fn fingerprint_sound_with_config(samples: &[f32], config: &AnalysisConfig) -> Fingerprint {
    let policy = active_policy();
    let workers = effective_worker_count(0, &policy);
    let mut source = SliceMonoSource {
        samples,
        sample_rate: config.analysis_sample_rate,
    };
    fingerprint_stream_budgeted(&mut source, config, workers, false, &policy)
        .expect("in-memory fingerprint fits within active memory budget")
}

/// Compute the fingerprint of one mono channel at its input sample rate,
/// parallelizing independent FFT frames across the active multicore worker
/// pool and streaming peak windows against the active R16 memory budget.
#[allow(dead_code)]
pub fn fingerprint_sound(
    samples: &[f32],
    sample_rate: u32,
    fft_size: usize,
    hop: usize,
    max_peaks_per_frame: usize,
) -> Fingerprint {
    let mut config = AnalysisConfig::default();
    config.analysis_sample_rate = sample_rate;
    config.fft_size = fft_size;
    config.hop_samples = hop;
    config.max_peaks_per_frame = max_peaks_per_frame;
    fingerprint_sound_with_config(samples, &config)
}

/// Budgeted, streaming, multicore fingerprint extraction over an in-memory
/// mono slice.
#[allow(dead_code)]
fn fingerprint_sound_budgeted(
    samples: &[f32],
    sample_rate: u32,
    config: &AnalysisConfig,
    workers: usize,
    explicit_workers: bool,
    policy: &BudgetPolicy,
) -> Result<Fingerprint, String> {
    let mut source = SliceMonoSource {
        samples,
        sample_rate,
    };
    fingerprint_stream_budgeted(&mut source, config, workers, explicit_workers, policy)
}

/// Stream mono samples from `source`, resample bounded chunks to
/// `config.analysis_sample_rate` when needed, process independent FFT frames
/// across `workers` threads, pair peaks over a bounded sliding window sized by
/// the effective pair frame distances, and account every buffer against the
/// active R16 memory budget.
fn fingerprint_stream_budgeted<S: MonoSampleSource + ?Sized>(
    source: &mut S,
    config: &AnalysisConfig,
    workers: usize,
    explicit_workers: bool,
    policy: &BudgetPolicy,
) -> Result<Fingerprint, String> {
    let target_sample_rate = config.analysis_sample_rate;
    let fft_size = config.fft_size;
    let hop = config.hop_samples;
    let max_peaks_per_frame = config.max_peaks_per_frame;
    let active_distances = config.effective_pair_frame_distances();
    let max_pair_distance = active_distances.iter().copied().max().unwrap_or(0);
    let bins_per_bucket = config.frequency_bins_per_bucket;
    let hash_dt_hz = config.hash_dt_hz;

    let src_rate = source.sample_rate();
    let src_frames = source.total_frames();
    let duration = if src_rate == 0 {
        0.0
    } else {
        src_frames as f64 / src_rate as f64
    };
    if src_frames == 0 || src_rate == 0 || target_sample_rate == 0 || active_distances.is_empty() {
        return Ok(Fingerprint {
            sample_rate: target_sample_rate,
            duration_seconds: duration,
            peak_count: 0,
            anchors: Vec::new(),
            anchor_lease: None,
        });
    }
    let dst_frames = if src_rate == target_sample_rate {
        src_frames
    } else {
        (((src_frames as u64) * u64::from(target_sample_rate) + u64::from(src_rate / 2))
            / u64::from(src_rate))
        .max(1) as usize
    };
    if dst_frames < fft_size {
        return Ok(Fingerprint {
            sample_rate: target_sample_rate,
            duration_seconds: duration,
            peak_count: 0,
            anchors: Vec::new(),
            anchor_lease: None,
        });
    }
    let total_frames = (dst_frames - fft_size) / hop + 1;
    let yolo = policy.mode.is_yolo();
    let headroom = available_headroom_bytes(policy);
    let (chunk_frames, frame_workers) = choose_streaming_plan(
        total_frames,
        fft_size,
        hop,
        src_rate,
        target_sample_rate,
        max_peaks_per_frame,
        workers,
        explicit_workers,
        headroom,
    );

    let scratch_bytes = (fft_size as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_mul(1 + 3 * frame_workers as u64);
    let _fft_scratch_lease =
        BudgetLease::reserve("audio_fingerprint.fft_scratch", scratch_bytes, yolo)?;
    let window = hann_window(fft_size);
    let half_bins = fft_size / 2;
    let frame_time = hop as f64 / target_sample_rate as f64;
    let ratio = f64::from(src_rate) / f64::from(target_sample_rate);
    let half_taps: isize = 12;

    let mut anchors = AccountedVec::<(u64, f64)>::new("audio_fingerprint.anchors", yolo);
    let mut sliding_peaks: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut peaks_lease = BudgetLease::empty();
    let mut window_base_frame = 0usize;
    let mut peak_count = 0usize;

    let emit_pairs = |frames_window: &[Vec<(usize, f64)>],
                      base_frame: usize,
                      emit_count: usize,
                      anchors: &mut AccountedVec<(u64, f64)>|
     -> Result<(), String> {
        for local_idx in 0..emit_count {
            let anchor_time = (base_frame + local_idx) as f64 * frame_time;
            for &(bin1, _) in &frames_window[local_idx] {
                for &distance in &active_distances {
                    let Some(partner_frame) = frames_window.get(local_idx + distance) else {
                        continue;
                    };
                    let Some(&(bin2, _)) = partner_frame.first() else {
                        continue;
                    };
                    let dt_bucket = (distance as f64 * frame_time * hash_dt_hz).round() as u64;
                    anchors.push((
                        pack_hash(
                            normalized_bin(bin1, half_bins, bins_per_bucket),
                            normalized_bin(bin2, half_bins, bins_per_bucket),
                            dt_bucket,
                        ),
                        anchor_time,
                    ))?;
                }
            }
        }
        Ok(())
    };

    let mut chunk_start = 0usize;
    while chunk_start < total_frames {
        let chunk_end = (chunk_start + chunk_frames).min(total_frames);
        let chunk_len = chunk_end - chunk_start;
        let dst_start = chunk_start * hop;
        let dst_end = (chunk_end - 1) * hop + fft_size;

        let owned_chunk: Option<AccountedVec<f32>> = if src_rate == target_sample_rate {
            if source.borrowed_slice().is_some() {
                None
            } else {
                Some(source.read_range(dst_start, dst_end, yolo)?)
            }
        } else {
            let src_min = (((dst_start as f64 * ratio).floor() as isize) - half_taps)
                .clamp(0, src_frames as isize - 1) as usize;
            let src_max = ((((dst_end - 1) as f64 * ratio).floor() as isize) + half_taps)
                .clamp(0, src_frames as isize - 1) as usize;
            let src_end = (src_max + 1).min(src_frames);
            if let Some(full) = source.borrowed_slice() {
                Some(resample_chunk_into(
                    &full[src_min..src_end],
                    src_min,
                    src_frames,
                    src_rate,
                    target_sample_rate,
                    dst_start,
                    dst_end,
                    frame_workers,
                    yolo,
                )?)
            } else {
                let src_chunk = source.read_range(src_min, src_end, yolo)?;
                Some(resample_chunk_into(
                    src_chunk.as_slice(),
                    src_min,
                    src_frames,
                    src_rate,
                    target_sample_rate,
                    dst_start,
                    dst_end,
                    frame_workers,
                    yolo,
                )?)
            }
        };
        let analysis_slice: &[f32] = match owned_chunk.as_ref() {
            Some(buf) => buf.as_slice(),
            None => &source.borrowed_slice().unwrap()[dst_start..dst_end],
        };

        let active_workers = frame_workers.min(chunk_len).max(1);
        let chunk_peaks: Vec<Vec<(usize, f64)>> = if active_workers <= 1 {
            let mut re = vec![0.0f64; fft_size];
            let mut im = vec![0.0f64; fft_size];
            let mut mag = vec![0.0f64; fft_size];
            let mut out = Vec::with_capacity(chunk_len);
            for local_frame in 0..chunk_len {
                let start = local_frame * hop;
                for (slot, sample) in analysis_slice[start..start + fft_size].iter().enumerate() {
                    re[slot] = f64::from(*sample) * window[slot];
                    im[slot] = 0.0;
                }
                fft(&mut re, &mut im);
                for slot in 0..fft_size {
                    mag[slot] = (re[slot] * re[slot] + im[slot] * im[slot]).sqrt();
                }
                out.push(frame_peaks(&mag, config));
            }
            out
        } else {
            let local_cfg = crate::memory_budget::local_config();
            let per_worker = chunk_len.div_ceil(active_workers);
            let mut worker_ranges: Vec<(usize, usize)> = Vec::with_capacity(active_workers);
            let mut cursor = 0usize;
            while cursor < chunk_len {
                let end = (cursor + per_worker).min(chunk_len);
                worker_ranges.push((cursor, end));
                cursor = end;
            }
            let window_ref = &window;
            let partial_results: Vec<Vec<Vec<(usize, f64)>>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(worker_ranges.len());
                for (range_start, range_end) in worker_ranges {
                    handles.push(scope.spawn(move || {
                        let _local_guard = local_cfg.map(crate::memory_budget::enter_local_config);
                        let mut re = vec![0.0f64; fft_size];
                        let mut im = vec![0.0f64; fft_size];
                        let mut mag = vec![0.0f64; fft_size];
                        let mut local_out = Vec::with_capacity(range_end - range_start);
                        for local_frame in range_start..range_end {
                            let start = local_frame * hop;
                            for (slot, sample) in
                                analysis_slice[start..start + fft_size].iter().enumerate()
                            {
                                re[slot] = f64::from(*sample) * window_ref[slot];
                                im[slot] = 0.0;
                            }
                            fft(&mut re, &mut im);
                            for slot in 0..fft_size {
                                mag[slot] = (re[slot] * re[slot] + im[slot] * im[slot]).sqrt();
                            }
                            local_out.push(frame_peaks(&mag, config));
                        }
                        local_out
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("frame FFT worker completed"))
                    .collect()
            });
            let mut combined = Vec::with_capacity(chunk_len);
            for mut part in partial_results {
                combined.append(&mut part);
            }
            combined
        };

        // Drop chunk audio buffer before accounting/expanding sliding peaks and anchors.
        drop(owned_chunk);

        for peaks in &chunk_peaks {
            peak_count += peaks.len();
        }
        sliding_peaks.extend(chunk_peaks);

        let peak_bytes: u64 = sliding_peaks
            .iter()
            .map(|p| {
                std::mem::size_of::<Vec<(usize, f64)>>()
                    + p.capacity() * std::mem::size_of::<(usize, f64)>()
            })
            .sum::<usize>() as u64;
        peaks_lease.resize("audio_fingerprint.frame_peaks", peak_bytes, yolo)?;

        let emit_count = sliding_peaks.len().saturating_sub(max_pair_distance);
        if emit_count > 0 {
            emit_pairs(&sliding_peaks, window_base_frame, emit_count, &mut anchors)?;
            sliding_peaks.drain(0..emit_count);
            window_base_frame += emit_count;
            let tail_bytes: u64 = sliding_peaks
                .iter()
                .map(|p| {
                    std::mem::size_of::<Vec<(usize, f64)>>()
                        + p.capacity() * std::mem::size_of::<(usize, f64)>()
                })
                .sum::<usize>() as u64;
            peaks_lease.resize("audio_fingerprint.frame_peaks", tail_bytes, yolo)?;
        }

        chunk_start = chunk_end;
    }

    if !sliding_peaks.is_empty() {
        emit_pairs(
            &sliding_peaks,
            window_base_frame,
            sliding_peaks.len(),
            &mut anchors,
        )?;
        sliding_peaks.clear();
        peaks_lease.release();
    }

    let (anchors_vec, anchor_lease) = anchors.into_parts();
    let anchor_lease = (anchor_lease.reserved_bytes() > 0).then(|| Arc::new(anchor_lease));
    Ok(Fingerprint {
        sample_rate: target_sample_rate,
        duration_seconds: duration,
        peak_count,
        anchors: anchors_vec,
        anchor_lease,
    })
}

/// A decoded source is shared by all selected tracks. Keep failures next to
/// their track number so a silent stream cannot hide a usable sibling.
struct FileFingerprints {
    path: PathBuf,
    primary: usize,
    tracks: BTreeMap<usize, Result<Fingerprint, String>>,
}

impl FileFingerprints {
    fn require_audio(&self) -> Result<(), String> {
        if self.tracks.values().any(Result::is_ok) {
            return Ok(());
        }
        Err(self
            .tracks
            .values()
            .find_map(|r| r.as_ref().err())
            .cloned()
            .unwrap_or_else(|| format!("{}: no audio track found", self.path.display())))
    }
}

fn mono_samples(
    track: &crate::audio_mastering::Soundtrack,
    policy: &BudgetPolicy,
) -> Result<AccountedVec<f32>, String> {
    let mut samples = AccountedVec::try_with_exact_capacity(
        track.frames(),
        "audio_fingerprint.mono_samples",
        "decoded mono audio",
        policy.mode.is_yolo(),
    )?;
    for frame in track.samples.chunks_exact(track.channels) {
        samples.push(frame.iter().sum::<f32>() / track.channels as f32)?;
    }
    Ok(samples)
}

fn fingerprint_file(path: &Path, settings: &MatchSettings) -> Result<FileFingerprints, String> {
    let policy = active_policy();
    let workers = effective_worker_count(settings.workers, &policy);
    let file =
        fingerprint_file_with_workers(path, settings, settings.audio_track, workers, &policy)?;
    file.require_audio()?;
    Ok(file)
}

/// Keep WAV streaming and the same bounded FFT pool for each track. Decode
/// other containers once in physical order, accounting for all resident PCM.
fn fingerprint_file_with_workers(
    path: &Path,
    settings: &MatchSettings,
    selection: FingerprintTrack,
    workers: usize,
    policy: &BudgetPolicy,
) -> Result<FileFingerprints, String> {
    let config = AnalysisConfig::from_settings(settings);
    let mut result = FileFingerprints {
        path: std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
        primary: 1,
        tracks: BTreeMap::new(),
    };
    let check_range = |count: usize| {
        if let FingerprintTrack::Number(n) = selection {
            if n > count {
                return Err(format!(
                    "{}: audio track {n} is out of range ({count} available)",
                    path.display()
                ));
            }
        }
        Ok(())
    };
    let analyze = |source: &mut dyn MonoSampleSource| {
        let mut fp =
            fingerprint_stream_budgeted(source, &config, workers, settings.workers > 0, policy)?;
        if fp.anchors.is_empty() {
            return Err("no spectral peaks found to fingerprint".to_owned());
        }
        fp.sample_rate = source.sample_rate();
        Ok(fp)
    };
    if let Some(mut wav) = WavMonoStream::try_open(path)? {
        check_range(1)?;
        let fp = analyze(&mut wav).map_err(|e| format!("{}: audio track 1: {e}", path.display()));
        result.tracks.insert(1, fp);
        return Ok(result);
    }

    let yolo = policy.mode.is_yolo();
    let file_len = std::fs::metadata(path)
        .map_err(|error| format!("{}: {error}", path.display()))?
        .len();
    let mut lease = BudgetLease::reserve("audio_fingerprint.decode_input", file_len, yolo)?;
    let audio = crate::audio_io::read_media_container_order(path)?.0.audio;
    check_range(audio.len())?;
    // Preserve the previous preferred-language default without changing the
    // track numbers used by explicit requests and by the index.
    let mut order: Vec<_> = audio.iter().enumerate().collect();
    disc_library::audio_codecs::order_english_first(
        &mut order,
        |(_, t)| t.language,
        |(_, t)| t.channels,
        |(_, t)| &t.name,
    );
    result.primary = order
        .first()
        .ok_or_else(|| format!("{}: no audio track found", path.display()))?
        .0
        + 1;
    let selected = match selection {
        FingerprintTrack::Primary => Some(result.primary),
        FingerprintTrack::Number(n) => Some(n),
        FingerprintTrack::All => None,
    };
    let tracks: Vec<_> = audio
        .into_iter()
        .enumerate()
        .filter(|(i, _)| selected.is_none_or(|n| n == i + 1))
        .collect();
    let pcm_bytes = |track: &crate::audio_mastering::Soundtrack| {
        let floats = track.samples.capacity() * std::mem::size_of::<f32>();
        let doubles = track
            .source_f64_samples
            .as_ref()
            .map_or(0, |s| s.capacity() * std::mem::size_of::<f64>());
        (floats + doubles) as u64
    };
    let mut resident = tracks
        .iter()
        .map(|(_, track)| pcm_bytes(track))
        .sum::<u64>();
    for (i, track) in tracks {
        lease.resize("audio_fingerprint.decode_input", resident, yolo)?;
        resident -= pcm_bytes(&track);
        let number = i + 1;
        let fp = (|| {
            let mono;
            let samples = if track.channels == 1 {
                track.samples.as_slice()
            } else {
                mono = mono_samples(&track, policy)?;
                mono.as_slice()
            };
            analyze(&mut SliceMonoSource {
                samples,
                sample_rate: track.sample_rate,
            })
        })()
        .map_err(|e| format!("{}: audio track {number}: {e}", path.display()));
        result.tracks.insert(number, fp);
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// The persistent index
// ---------------------------------------------------------------------------

/// Keyed by canonical path and physical audio track. Older records without
/// track information represent the preferred track, which need not be first.
struct IndexRecord {
    path: PathBuf,
    audio_track: FingerprintTrack,
    sample_rate: u32,
    duration_seconds: f64,
    peak_count: usize,
    analysis_config: Option<AnalysisConfig>,
    fingerprint: Fingerprint,
}

impl IndexRecord {
    fn new(path: PathBuf, number: usize, fingerprint: Fingerprint, config: &AnalysisConfig) -> Self {
        Self {
            path,
            audio_track: FingerprintTrack::Number(number),
            sample_rate: fingerprint.sample_rate,
            duration_seconds: fingerprint.duration_seconds,
            peak_count: fingerprint.peak_count,
            analysis_config: Some(config.clone()),
            fingerprint,
        }
    }

    fn track_number(&self, primary: usize) -> usize {
        match self.audio_track {
            FingerprintTrack::Number(n) => n,
            _ => primary,
        }
    }

    fn to_json(&self) -> Value {
        let mut entry = json!({
            "format": FORMAT_MARKER,
            "path": self.path.to_string_lossy(),
            "audio_track": self.audio_track.to_json(),
            "sample_rate": self.sample_rate,
            "duration_seconds": self.duration_seconds,
            "peak_count": self.peak_count,
            "hash_count": self.fingerprint.anchors.len(),
            "fingerprints": self
                .fingerprint
                .anchors
                .iter()
                .map(|(hash, time)| json!([hash, time]))
                .collect::<Vec<Value>>(),
        });
        if let Some(ref config) = self.analysis_config {
            entry["analysis"] = config.to_json();
        }
        entry
    }

    fn parse_json_fields(
        value: &Value,
    ) -> Result<
        (
            PathBuf,
            FingerprintTrack,
            u32,
            f64,
            usize,
            Option<AnalysisConfig>,
            Vec<(u64, f64)>,
        ),
        String,
    > {
        if value["format"].as_str() != Some(FORMAT_MARKER) {
            return Err("the record does not carry the fingerprint marker".into());
        }
        let path = value["path"]
            .as_str()
            .ok_or("the record carries no path")?;
        let audio_track = match value.get("audio_track") {
            None => FingerprintTrack::Primary,
            Some(raw) => match FingerprintTrack::parse(raw)? {
                FingerprintTrack::All => return Err("An index record needs one audio track".into()),
                track => track,
            },
        };
        let sample_rate = value["sample_rate"].as_u64().unwrap_or(0) as u32;
        let duration_seconds = value["duration_seconds"].as_f64().unwrap_or(0.0);
        let peak_count = value["peak_count"].as_u64().unwrap_or(0) as usize;
        let analysis_config = match value.get("analysis") {
            None | Some(Value::Null) => None,
            Some(raw) => Some(AnalysisConfig::from_json(raw)?),
        };
        let entries = value["fingerprints"]
            .as_array()
            .ok_or("the record carries no fingerprints")?;
        let mut anchors = Vec::with_capacity(entries.len());
        for entry in entries {
            let pair = entry
                .as_array()
                .filter(|p| p.len() == 2)
                .ok_or("a fingerprint entry is not a pair")?;
            let hash = pair[0]
                .as_u64()
                .ok_or("a fingerprint hash is not a whole number")?;
            let time = pair[1]
                .as_f64()
                .ok_or("a fingerprint time is not a number")?;
            anchors.push((hash, time));
        }
        Ok((
            PathBuf::from(path),
            audio_track,
            sample_rate,
            duration_seconds,
            peak_count,
            analysis_config,
            anchors,
        ))
    }
}

/// Summarize the analysis configuration shared by every record in an index,
/// or `Null` when the index is empty, legacy, or mixed.
fn index_analysis_summary(records: &[IndexRecord]) -> Value {
    let Some(first) = records.first().and_then(|record| record.analysis_config.as_ref()) else {
        return Value::Null;
    };
    if records
        .iter()
        .all(|record| record.analysis_config.as_ref() == Some(first))
    {
        first.to_json()
    } else {
        Value::Null
    }
}

/// Describe why an index cannot be matched under `expected` without reindexing,
/// or `None` when every record matches `expected`.
fn index_incompatibility_error(
    index_path: &Path,
    records: &[IndexRecord],
    expected: &AnalysisConfig,
) -> Option<String> {
    let incompatible: Vec<Option<&AnalysisConfig>> = records
        .iter()
        .filter(|record| record.analysis_config.as_ref() != Some(expected))
        .map(|record| record.analysis_config.as_ref())
        .collect();
    if incompatible.is_empty() {
        return None;
    }
    let count = incompatible.len();
    let first = incompatible[0];
    if incompatible.iter().all(|cfg| *cfg == first) {
        match first {
            Some(recorded) => Some(format!(
                "Index {} has {count} incompatible record(s) indexed with {}, which does not match the current settings ({}). Reindex with action \"index\" (reindex: true), re-scan the sources, or match with matching settings.",
                index_path.display(),
                recorded.describe(),
                expected.describe()
            )),
            None => Some(format!(
                "Index {} has {count} incompatible record(s) without saved analysis configuration; current settings require {}. Reindex with action \"index\" (reindex: true) or re-scan the sources.",
                index_path.display(),
                expected.describe()
            )),
        }
    } else {
        Some(format!(
            "Index {} has {count} incompatible record(s) whose analysis configuration does not match the current settings ({}). Reindex with action \"index\" (reindex: true) or re-scan the sources.",
            index_path.display(),
            expected.describe()
        ))
    }
}

/// The records of one index file, streamed line by line and admitted against
/// the active R16 memory budget. A corrupt line is skipped and counted so one
/// damaged entry never costs the whole index, while I/O or memory-budget
/// failures propagate truthfully.
fn read_index(path: &Path) -> Result<(Vec<IndexRecord>, usize), String> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(fault) if fault.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(fault) => return Err(format!("{}: {fault}", path.display())),
    };
    let policy = active_policy();
    let yolo = policy.mode.is_yolo();
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut records = Vec::new();
    let mut skipped = 0usize;
    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|fault| format!("{}: {fault}", path.display()))?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = match serde_json::from_str::<Value>(trimmed)
            .map_err(|fault| fault.to_string())
            .and_then(|value| IndexRecord::parse_json_fields(&value))
        {
            Ok(fields) => fields,
            Err(_) => {
                skipped += 1;
                continue;
            }
        };
        let (rec_path, audio_track, sample_rate, duration_seconds, peak_count, analysis_config, entries) =
            parsed;
        let mut anchors = AccountedVec::try_with_exact_capacity(
            entries.len(),
            "audio_fingerprint.index_anchors",
            "index fingerprint anchors",
            yolo,
        )?;
        for entry in entries {
            anchors.push(entry)?;
        }
        let (anchors_vec, anchor_lease) = anchors.into_parts();
        let anchor_lease = (anchor_lease.reserved_bytes() > 0).then(|| Arc::new(anchor_lease));
        records.push(IndexRecord {
            path: rec_path,
            audio_track,
            sample_rate,
            duration_seconds,
            peak_count,
            analysis_config,
            fingerprint: Fingerprint {
                sample_rate,
                duration_seconds,
                peak_count,
                anchors: anchors_vec,
                anchor_lease,
            },
        });
    }
    Ok((records, skipped))
}

/// Replace the index file in one step: each record is streamed directly into a
/// sibling temp file and renamed over the old one, so an interrupted write
/// never leaves a half index behind and the whole serialized document is never
/// materialized in memory.
fn write_index(path: &Path, records: &[IndexRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|fault| format!("{}: {fault}", parent.display()))?;
        }
    }
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let write_result = (|| -> Result<(), String> {
        let file = std::fs::File::create(&temporary)
            .map_err(|fault| format!("{}: {fault}", temporary.display()))?;
        let mut writer = BufWriter::new(file);
        for record in records {
            serde_json::to_writer(&mut writer, &record.to_json())
                .map_err(|fault| fault.to_string())?;
            writer
                .write_all(b"\n")
                .map_err(|fault| format!("{}: {fault}", temporary.display()))?;
        }
        writer
            .flush()
            .map_err(|fault| format!("{}: {fault}", temporary.display()))?;
        Ok(())
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    if let Err(fault) = std::fs::rename(&temporary, path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(format!("{}: {fault}", path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The alignment
// ---------------------------------------------------------------------------

/// One candidate alignment between a query and a stored fingerprint.
pub struct Alignment {
    pub path: String,
    pub audio_track: FingerprintTrack,
    pub offset_seconds: f64,
    pub overlap_seconds: f64,
    pub confidence_percent: f64,
    pub agreements: usize,
    pub query_hashes: usize,
    pub matched: bool,
}

fn build_hash_index(
    fingerprint: &Fingerprint,
    max_times_per_hash: usize,
    scope: &str,
    yolo: bool,
) -> Result<(HashMap<u64, Vec<f64>>, BudgetLease), String> {
    let est_bytes = (fingerprint.anchors.len() as u64).saturating_mul(
        (std::mem::size_of::<u64>()
            + std::mem::size_of::<f64>()
            + std::mem::size_of::<Vec<f64>>()) as u64,
    );
    let mut lease = BudgetLease::reserve(scope, est_bytes, yolo)?;
    let mut by_hash: HashMap<u64, Vec<f64>> = HashMap::new();
    for (hash, time) in &fingerprint.anchors {
        let entry = by_hash.entry(*hash).or_default();
        if max_times_per_hash == 0 || entry.len() < max_times_per_hash {
            entry.push(*time);
        }
    }
    let live_bytes = (by_hash.capacity() as u64)
        .saturating_mul(
            (std::mem::size_of::<u64>() + std::mem::size_of::<Vec<f64>>() + 1) as u64,
        )
        .saturating_add(
            by_hash
                .values()
                .map(|times| (times.capacity() * std::mem::size_of::<f64>()) as u64)
                .sum::<u64>(),
        );
    lease.resize(scope, live_bytes, yolo)?;
    Ok((by_hash, lease))
}

fn align_with_query_index(
    query_by_hash: &HashMap<u64, Vec<f64>>,
    query_duration_seconds: f64,
    reference: &Fingerprint,
    max_times_per_hash: usize,
    offset_hz: f64,
    yolo: bool,
) -> Result<Alignment, String> {
    let (reference_by_hash, _ref_lease) = build_hash_index(
        reference,
        max_times_per_hash,
        "audio_fingerprint.align_reference",
        yolo,
    )?;
    // The confidence counts distinct query hashes, so its denominator is the
    // distinct-hash count too. Dividing by the raw anchor total would punish
    // a tonal recording, where one hash repeats in every frame of a segment,
    // long before the threshold.
    let query_hashes: usize = query_by_hash.len();
    // The offset is measured query_time - reference_time, so a positive
    // offset reports the mark in the query where the matched recording
    // lines up: a candidate holding the query's [2s..10s] votes at +2s.
    // BTreeMap keeps vote accumulation and iteration completely deterministic.
    let mut votes: BTreeMap<i64, usize> = BTreeMap::new();
    let mut votes_lease = BudgetLease::empty();
    let mut last_vote_accounting = 0usize;
    for (hash, times) in query_by_hash {
        if let Some(reference_times) = reference_by_hash.get(hash) {
            for &query_time in times {
                for &reference_time in reference_times {
                    let bin = ((query_time - reference_time) * offset_hz).round() as i64;
                    *votes.entry(bin).or_default() += 1;
                }
            }
            if votes.len().saturating_sub(last_vote_accounting) >= 1024 {
                let bytes = (votes.len() as u64)
                    .saturating_mul((std::mem::size_of::<i64>() + std::mem::size_of::<usize>() + 16) as u64);
                votes_lease.resize("audio_fingerprint.align_votes", bytes, yolo)?;
                last_vote_accounting = votes.len();
            }
        }
    }
    if votes.len() > last_vote_accounting {
        let bytes = (votes.len() as u64)
            .saturating_mul((std::mem::size_of::<i64>() + std::mem::size_of::<usize>() + 16) as u64);
        votes_lease.resize("audio_fingerprint.align_votes", bytes, yolo)?;
    }
    // Strict total order for deterministic tie-breaking:
    // 1. Higher vote count wins.
    // 2. Smaller absolute offset wins (using `unsigned_abs` to avoid i64::MIN overflow).
    // 3. Larger signed offset wins so `+N` deterministically beats `-N` on exact ties.
    let best = votes
        .iter()
        .max_by(|left, right| {
            left.1
                .cmp(right.1)
                .then_with(|| right.0.unsigned_abs().cmp(&left.0.unsigned_abs()))
                .then_with(|| left.0.cmp(right.0))
        })
        .map(|(bin, count)| (*bin, *count));
    let (best_bin, agreements) = match best {
        Some((bin, count)) => (bin, count),
        None => (0, 0),
    };
    // The confidence counts the distinct query hashes that agree on the
    // winning offset, so a chord repeated through a song cannot inflate it.
    let mut agreeing_hashes = 0usize;
    for (hash, times) in query_by_hash {
        if let Some(reference_times) = reference_by_hash.get(hash) {
            if times.iter().any(|&query_time| {
                reference_times.iter().any(|&reference_time| {
                    ((query_time - reference_time) * offset_hz).round() as i64 == best_bin
                })
            }) {
                agreeing_hashes += 1;
            }
        }
    }
    let confidence_percent = if query_hashes == 0 {
        0.0
    } else {
        (100.0 * agreeing_hashes as f64 / query_hashes as f64).min(100.0)
    };
    let offset_seconds = best_bin as f64 / offset_hz;
    let overlap_seconds =
        (query_duration_seconds.min(reference.duration_seconds) - offset_seconds.abs()).max(0.0);
    let _ = agreements;
    Ok(Alignment {
        path: String::new(),
        audio_track: FingerprintTrack::Primary,
        offset_seconds,
        overlap_seconds,
        confidence_percent,
        agreements: agreeing_hashes,
        query_hashes,
        matched: false,
    })
}

#[allow(dead_code)]
fn align_with_offset_hz(
    query: &Fingerprint,
    reference: &Fingerprint,
    max_times_per_hash: usize,
    offset_hz: f64,
) -> Alignment {
    let yolo = active_policy().mode.is_yolo();
    let (query_by_hash, _query_lease) = build_hash_index(
        query,
        max_times_per_hash,
        "audio_fingerprint.align_query",
        yolo,
    )
    .expect("in-memory alignment query index fits within active memory budget");
    align_with_query_index(
        &query_by_hash,
        query.duration_seconds,
        reference,
        max_times_per_hash,
        offset_hz,
        yolo,
    )
    .expect("in-memory alignment fits within active memory budget")
}

#[allow(dead_code)]
fn align(query: &Fingerprint, reference: &Fingerprint, max_times_per_hash: usize) -> Alignment {
    align_with_offset_hz(query, reference, max_times_per_hash, DEFAULT_OFFSET_HZ)
}

/// Align every candidate against `query` across the configured worker pool,
/// reusing one shared query hash index and preserving deterministic ordering.
fn align_candidates_parallel(
    query: &Fingerprint,
    candidates: &[(String, FingerprintTrack, Fingerprint)],
    settings: &MatchSettings,
    policy: &BudgetPolicy,
) -> Result<Vec<Alignment>, String> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let yolo = policy.mode.is_yolo();
    let (query_by_hash, _query_lease) = build_hash_index(
        query,
        settings.max_times_per_hash,
        "audio_fingerprint.align_query",
        yolo,
    )?;
    let worker_count = effective_worker_count(settings.workers, policy)
        .min(candidates.len())
        .max(1);
    let alignments: Vec<Alignment> = if worker_count <= 1 {
        let mut out = Vec::with_capacity(candidates.len());
        for (path, track, reference) in candidates {
            let mut alignment = align_with_query_index(
                &query_by_hash,
                query.duration_seconds,
                reference,
                settings.max_times_per_hash,
                settings.offset_hz,
                yolo,
            )?;
            alignment.path = path.clone();
            alignment.audio_track = *track;
            alignment.matched = alignment.confidence_percent >= settings.threshold_percent
                && alignment.overlap_seconds >= settings.min_match_seconds;
            out.push(alignment);
        }
        out
    } else {
        let local_cfg = crate::memory_budget::local_config();
        let next_index = AtomicUsize::new(0);
        let query_ref = &query_by_hash;
        let query_dur = query.duration_seconds;
        let max_times = settings.max_times_per_hash;
        let offset_hz = settings.offset_hz;
        let threshold = settings.threshold_percent;
        let min_match = settings.min_match_seconds;
        let worker_batches: Vec<Vec<(usize, Result<Alignment, String>)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(worker_count);
                for _ in 0..worker_count {
                    handles.push(scope.spawn(|| {
                        let _local_guard =
                            local_cfg.map(crate::memory_budget::enter_local_config);
                        let mut local_out = Vec::new();
                        loop {
                            let idx = next_index.fetch_add(1, Ordering::Relaxed);
                            if idx >= candidates.len() {
                                break;
                            }
                            let (ref path, track, ref reference) = candidates[idx];
                            let res = align_with_query_index(
                                query_ref,
                                query_dur,
                                reference,
                                max_times,
                                offset_hz,
                                yolo,
                            )
                            .map(|mut alignment| {
                                alignment.path = path.clone();
                                alignment.audio_track = track;
                                alignment.matched = alignment.confidence_percent >= threshold
                                    && alignment.overlap_seconds >= min_match;
                                alignment
                            });
                            local_out.push((idx, res));
                        }
                        local_out
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("candidate alignment worker completed"))
                    .collect()
            });
        let mut slots: Vec<Option<Alignment>> = (0..candidates.len()).map(|_| None).collect();
        for batch in worker_batches {
            for (idx, result) in batch {
                slots[idx] = Some(result?);
            }
        }
        slots.into_iter().map(|slot| slot.unwrap()).collect()
    };
    Ok(alignments)
}

// ---------------------------------------------------------------------------
// The batch inputs
// ---------------------------------------------------------------------------

/// Read every entry path of one directory without dropping per-entry
/// `ReadDir` errors.
fn read_dir_paths(
    dir: &Path,
) -> std::io::Result<impl Iterator<Item = std::io::Result<PathBuf>>> {
    std::fs::read_dir(dir).map(|entries| entries.map(|entry| entry.map(|item| item.path())))
}

/// Expand the request's files and folders into the concrete files the scan
/// or the match runs over, in a stable order. Filesystem enumeration errors
/// (folder open, per-entry ReadDir failures, and unreadable entry metadata)
/// are propagated rather than silently discarded.
fn expand_inputs_with<F, I>(
    inputs: &[String],
    recursive: bool,
    read_dir: &F,
) -> Result<Vec<PathBuf>, String>
where
    F: Fn(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    let mut files: Vec<PathBuf> = Vec::new();
    for input in inputs {
        expand_path_with(Path::new(input), recursive, read_dir, &mut files)?;
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn expand_path_with<F, I>(
    path: &Path,
    recursive: bool,
    read_dir: &F,
    files: &mut Vec<PathBuf>,
) -> Result<(), String>
where
    F: Fn(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    let metadata = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(fault) if fault.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!("{}: no such file or folder", path.display()));
        }
        Err(fault) => {
            return Err(format!("{}: {fault}", path.display()));
        }
    };
    if metadata.is_dir() {
        let reader =
            read_dir(path).map_err(|fault| format!("{}: {fault}", path.display()))?;
        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in reader {
            let entry_path =
                entry.map_err(|fault| format!("{}: {fault}", path.display()))?;
            entries.push(entry_path);
        }
        let mut names: Vec<PathBuf> = Vec::new();
        let mut subdirectories: Vec<PathBuf> = Vec::new();
        for entry_path in entries {
            let entry_meta = std::fs::metadata(&entry_path)
                .map_err(|fault| format!("{}: {fault}", entry_path.display()))?;
            if entry_meta.is_file() {
                if entry_path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| {
                        INPUT_EXTENSIONS
                            .iter()
                            .any(|known| ext.eq_ignore_ascii_case(known))
                    })
                {
                    names.push(entry_path);
                }
            } else if recursive && entry_meta.is_dir() {
                subdirectories.push(entry_path);
            }
        }
        names.sort();
        files.extend(names);
        if recursive {
            subdirectories.sort();
            for directory in subdirectories {
                expand_path_with(&directory, recursive, read_dir, files)?;
            }
        }
    } else if metadata.is_file() {
        files.push(path.to_path_buf());
    } else {
        return Err(format!("{}: not a file or folder", path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// The operation surface shared by the CLI, the served RPC and the UI.
pub fn operation(x: &Value) -> Result<Value, String> {
    let Some(fields) = x.as_object() else {
        return Err("The audio fingerprint request must be an object".into());
    };
    validate_policy(&Value::Object(fields.clone()))?;
    let settings = settings_from_request(fields)?;
    let action = match fields.get("action") {
        None | Some(Value::Null) => "status",
        Some(v) => v.as_str().ok_or("The audio fingerprint action must be text")?,
    };
    match action {
        "status" => status_report(&settings),
        "fingerprint" => fingerprint_action(fields, &settings),
        "scan" => scan_action(fields, &settings),
        "match" => match_action(fields, &settings),
        "index" => index_action(fields, &settings),
        other => Err(format!("Unknown audio_fingerprint action {other}")),
    }
}

fn status_report(settings: &MatchSettings) -> Result<Value, String> {
    let (records, skipped) = read_index(&settings.index_path)?;
    let expected = AnalysisConfig::from_settings(settings);
    let incompatible = records
        .iter()
        .filter(|record| record.analysis_config.as_ref() != Some(&expected))
        .count();
    let index_analysis = index_analysis_summary(&records);
    Ok(json!({
        "action": "status",
        "audio_track": settings.audio_track.to_json(),
        "index_path": settings.index_path.to_string_lossy(),
        "records": records.len(),
        "skipped_records": skipped,
        "incompatible_records": incompatible,
        "compatible": incompatible == 0,
        "index_analysis": index_analysis,
        "threshold_percent": settings.threshold_percent,
        "min_match_seconds": settings.min_match_seconds,
        "analysis_sample_rate": settings.analysis_sample_rate,
        "fft_size": settings.fft_size,
        "hop_samples": settings.hop_samples,
        "max_peaks_per_frame": settings.max_peaks_per_frame,
        "max_times_per_hash": settings.max_times_per_hash,
        "min_freq_hz": settings.min_freq_hz,
        "max_freq_fraction": settings.max_freq_fraction,
        "relative_floor": settings.relative_floor,
        "frame_dynamic_floor": settings.frame_dynamic_floor,
        "peak_neighbours": settings.peak_neighbours,
        "floor_window_bins": settings.floor_window_bins,
        "pair_frame_distances": settings.pair_frame_distances,
        "max_pair_frame_distance": settings.max_pair_frame_distance,
        "frequency_bins_per_bucket": settings.frequency_bins_per_bucket,
        "hash_dt_hz": settings.hash_dt_hz,
        "offset_hz": settings.offset_hz,
        "workers": settings.workers,
        "recursive": settings.recursive,
        "format": FORMAT_MARKER,
    }))
}

fn fingerprint_action(
    fields: &Map<String, Value>,
    settings: &MatchSettings,
) -> Result<Value, String> {
    let source =
        field_str(fields, "source").ok_or("The audio fingerprint needs one source file")?;
    let file = fingerprint_file(Path::new(source), settings)?;
    let tracks: Vec<_> = file
        .tracks
        .iter()
        .map(|(&number, result)| match result {
            Ok(fp) => json!({
                "audio_track": number,
                "sample_rate": fp.sample_rate,
                "duration_seconds": fp.duration_seconds,
                "peak_count": fp.peak_count,
                "hash_count": fp.anchors.len(),
            }),
            Err(error) => json!({"audio_track": number, "error": error}),
        })
        .collect();
    let mut report = json!({
        "action": "fingerprint",
        "source": source,
        "audio_track": settings.audio_track.to_json(),
        "analysis": AnalysisConfig::from_settings(settings).to_json(),
        "failed": file.tracks.values().filter(|r| r.is_err()).count(),
    });
    // Preserve the original single-track measurements for existing clients.
    if tracks.len() == 1 {
        report
            .as_object_mut()
            .unwrap()
            .extend(tracks[0].as_object().unwrap().clone());
    }
    report["tracks"] = Value::Array(tracks);
    Ok(report)
}

fn scan_action(fields: &Map<String, Value>, settings: &MatchSettings) -> Result<Value, String> {
    scan_action_with(fields, settings, &read_dir_paths)
}

fn scan_action_with<F, I>(
    fields: &Map<String, Value>,
    settings: &MatchSettings,
    read_dir: &F,
) -> Result<Value, String>
where
    F: Fn(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    let inputs = input_list(fields);
    if inputs.is_empty() {
        return Err("The audio fingerprint scan needs sources".into());
    }
    let files = expand_inputs_with(&inputs, settings.recursive, read_dir)?;
    let (mut records, skipped_records) = read_index(&settings.index_path)?;
    let expected = AnalysisConfig::from_settings(settings);
    let mut results = Vec::new();
    let mut indexed = 0usize;
    let outcomes = scan_files(&files, settings);
    for (file, outcome) in files.iter().zip(outcomes) {
        let batch = match outcome {
            Ok(batch) => batch,
            Err(error) => {
                results.push(scan_failure(file, settings.audio_track, error));
                continue;
            }
        };
        // Only replace the selected identities. A complete rescan also
        // retires streams no longer present in a replaced container.
        let complete = settings.audio_track == FingerprintTrack::All
            && batch.tracks.values().all(Result::is_ok);
        records.retain(|record| {
            if record.path != batch.path {
                return true;
            }
            let number = record.track_number(batch.primary);
            !complete && !batch.tracks.get(&number).is_some_and(Result::is_ok)
        });
        for (number, result) in batch.tracks {
            let fp = match result {
                Ok(fp) => fp,
                Err(error) => {
                    results.push(scan_failure(file, FingerprintTrack::Number(number), error));
                    continue;
                }
            };
            results.push(json!({
                "source": file.to_string_lossy(),
                "audio_track": number,
                "duration_seconds": fp.duration_seconds,
                "sample_rate": fp.sample_rate,
                "hash_count": fp.anchors.len(),
                "indexed": true,
                "error": Value::Null,
            }));
            records.push(IndexRecord::new(batch.path.clone(), number, fp, &expected));
            indexed += 1;
        }
    }
    let mut reindexed = 0;
    if indexed > 0 || results.is_empty() {
        reindexed = reindex_incompatible(&mut records, settings, &expected)?;
        records.sort_by(|a, b| a.path.cmp(&b.path).then(a.audio_track.cmp(&b.audio_track)));
        write_index(&settings.index_path, &records)?;
    }
    Ok(json!({
        "action": "scan",
        "index_path": settings.index_path.to_string_lossy(),
        "audio_track": settings.audio_track.to_json(),
        "scanned": files.len(),
        "indexed": indexed,
        "reindexed": reindexed,
        "failed": results.len() - indexed,
        "records": records.len(),
        "skipped_records": skipped_records,
        "analysis": expected.to_json(),
        "results": results,
    }))
}

fn scan_failure(file: &Path, track: FingerprintTrack, error: String) -> Value {
    json!({
        "source": file.to_string_lossy(),
        "audio_track": track.to_json(),
        "duration_seconds": Value::Null,
        "sample_rate": Value::Null,
        "hash_count": 0,
        "indexed": false,
        "error": error,
    })
}

/// Rebuild the original tracks, independent of the active scan selector.
/// Group siblings so one container decode serves every stale record. The
/// caller publishes only when every required replacement succeeded.
fn reindex_incompatible(
    records: &mut [IndexRecord],
    settings: &MatchSettings,
    expected: &AnalysisConfig,
) -> Result<usize, String> {
    let mut stale = BTreeMap::<PathBuf, Vec<usize>>::new();
    for (idx, record) in records.iter().enumerate() {
        if record.analysis_config.as_ref() != Some(expected) {
            stale.entry(record.path.clone()).or_default().push(idx);
        }
    }
    let jobs: Vec<_> = stale
        .iter()
        .map(|(path, indices)| {
            let selection = if indices.len() == 1 {
                records[indices[0]].audio_track
            } else {
                FingerprintTrack::All
            };
            (path.as_path(), selection)
        })
        .collect();
    let mut count = 0;
    for ((path, indices), result) in stale.iter().zip(scan_jobs(&jobs, settings)) {
        let mut batch = result.map_err(|e| format!("Failed to reindex {}: {e}", path.display()))?;
        for &idx in indices {
            let number = records[idx].track_number(batch.primary);
            let fp = batch
                .tracks
                .remove(&number)
                .ok_or_else(|| format!("{}: audio track {number} is missing", path.display()))??;
            records[idx] = IndexRecord::new(batch.path.clone(), number, fp, expected);
            count += 1;
        }
    }
    Ok(count)
}

/// The files and folders of one request, from `sources` and `source` alike.
fn input_list(fields: &Map<String, Value>) -> Vec<String> {
    let mut inputs: Vec<String> = Vec::new();
    if let Some(list) = fields.get("sources").and_then(Value::as_array) {
        for value in list {
            if let Some(text) = value.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                inputs.push(text.to_owned());
            }
        }
    }
    if let Some(source) = field_str(fields, "source") {
        inputs.push(source.to_owned());
    }
    inputs
}

/// Fingerprint every file across the worker pool while respecting R16
/// memory-budget admission and preserving deterministic input order.
/// When only one file is scanned (or tight memory headroom admits fewer
/// concurrent file decoders), the remaining workers accelerate per-file FFT
/// frame work instead of staying idle.
fn scan_files(
    files: &[PathBuf],
    settings: &MatchSettings,
) -> Vec<Result<FileFingerprints, String>> {
    let jobs: Vec<_> = files.iter().map(|p| (p.as_path(), settings.audio_track)).collect();
    scan_jobs(&jobs, settings)
}

fn scan_jobs(
    files: &[(&Path, FingerprintTrack)],
    settings: &MatchSettings,
) -> Vec<Result<FileFingerprints, String>> {
    if files.is_empty() {
        return Vec::new();
    }
    let policy = active_policy();
    let total_workers = effective_worker_count(settings.workers, &policy);
    if files.len() == 1 || total_workers <= 1 {
        return files
            .iter()
            .map(|&(file, track)| fingerprint_file_with_workers(file, settings, track, total_workers, &policy))
            .collect();
    }
    let max_concurrent_files = total_workers.min(files.len()).max(1);
    let concurrent_files = if let Some(headroom) = available_headroom_bytes(&policy) {
        let min_file_working_set = (settings.fft_size as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64)
            .saturating_mul(4)
            .saturating_add(
                (settings.fft_size as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64)
                    .saturating_mul(2),
            );
        let max_non_wav_bytes = files
            .iter()
            .filter_map(|(p, _)| {
                let is_wav = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("wav") || e.eq_ignore_ascii_case("wave"));
                if is_wav {
                    Some(min_file_working_set)
                } else {
                    std::fs::metadata(p).ok().map(|m| m.len().max(min_file_working_set))
                }
            })
            .max()
            .unwrap_or(min_file_working_set)
            .max(1);
        let admitted = (headroom / 2)
            .checked_div(max_non_wav_bytes)
            .unwrap_or(1)
            .max(1) as usize;
        max_concurrent_files.min(admitted).max(1)
    } else {
        max_concurrent_files
    };
    let per_file_workers = (total_workers / concurrent_files).max(1);
    if concurrent_files <= 1 {
        return files
            .iter()
            .map(|&(file, track)| fingerprint_file_with_workers(file, settings, track, per_file_workers, &policy))
            .collect();
    }
    let local_cfg = crate::memory_budget::local_config();
    let next_index = AtomicUsize::new(0);
    let worker_batches: Vec<Vec<(usize, Result<FileFingerprints, String>)>> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(concurrent_files);
            for _ in 0..concurrent_files {
                handles.push(scope.spawn(|| {
                    let _local_guard = local_cfg.map(crate::memory_budget::enter_local_config);
                    let mut local_out = Vec::new();
                    loop {
                        let idx = next_index.fetch_add(1, Ordering::Relaxed);
                        if idx >= files.len() {
                            break;
                        }
                        let outcome = fingerprint_file_with_workers(
                            files[idx].0,
                            settings,
                            files[idx].1,
                            per_file_workers,
                            &policy,
                        );
                        local_out.push((idx, outcome));
                    }
                    local_out
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("file scan worker completed"))
                .collect()
        });
    let mut slots: Vec<Option<Result<FileFingerprints, String>>> =
        (0..files.len()).map(|_| None).collect();
    for batch in worker_batches {
        for (idx, outcome) in batch {
            slots[idx] = Some(outcome);
        }
    }
    slots
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| Err("A fingerprint worker stopped".into())))
        .collect()
}

fn match_action(fields: &Map<String, Value>, settings: &MatchSettings) -> Result<Value, String> {
    match_action_with(fields, settings, &read_dir_paths)
}

fn match_action_with<F, I>(
    fields: &Map<String, Value>,
    settings: &MatchSettings,
    read_dir: &F,
) -> Result<Value, String>
where
    F: Fn(&Path) -> std::io::Result<I>,
    I: IntoIterator<Item = std::io::Result<PathBuf>>,
{
    let source = field_str(fields, "source").ok_or("The audio fingerprint match needs one source file")?;
    let query = fingerprint_file(Path::new(source), settings)?;
    let inputs: Vec<String> = fields
        .get("sources")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    // Search every reference track, whether read from the index or supplied
    // directly. Its position does not have to match the query's position.
    let mut candidate_errors: Vec<Value> = Vec::new();
    let mut skipped_records = 0usize;
    let candidates: Vec<(String, FingerprintTrack, Fingerprint)> = if !inputs.is_empty() {
        let mut files = expand_inputs_with(&inputs, settings.recursive, read_dir)?;
        files.retain(|file| std::fs::canonicalize(file).as_ref().unwrap_or(file) != &query.path);
        let jobs: Vec<_> = files.iter().map(|p| (p.as_path(), FingerprintTrack::All)).collect();
        let mut usable = Vec::new();
        for (file, outcome) in files.iter().zip(scan_jobs(&jobs, settings)) {
            let path = file.to_string_lossy();
            match outcome {
                Ok(batch) => {
                    for (number, track) in batch.tracks {
                        match track {
                            Ok(fp) => usable.push((path.to_string(), FingerprintTrack::Number(number), fp)),
                            Err(error) => candidate_errors.push(json!({
                                "source": path, "audio_track": number, "error": error,
                            })),
                        }
                    }
                }
                Err(error) => candidate_errors.push(json!({"source": path, "error": error})),
            }
        }
        usable
    } else {
        let (records, skipped) = read_index(&settings.index_path)?;
        skipped_records = skipped;
        let expected = AnalysisConfig::from_settings(settings);
        if let Some(incompat) =
            index_incompatibility_error(&settings.index_path, &records, &expected)
        {
            return Err(incompat);
        }
        records
            .into_iter()
            .filter(|record| record.path != query.path)
            .map(|record| (record.path.to_string_lossy().into_owned(), record.audio_track, record.fingerprint))
            .collect()
    };
    if candidates.is_empty() && !candidate_errors.is_empty() {
        let first_source = candidate_errors[0]["source"].as_str().unwrap_or("");
        let first_error = candidate_errors[0]["error"]
            .as_str()
            .unwrap_or("unreadable candidate");
        return Err(if candidate_errors.len() == 1 {
            format!("Match candidate failed ({first_source}): {first_error}")
        } else {
            format!(
                "All {} match candidates failed; first failure ({first_source}): {first_error}",
                candidate_errors.len()
            )
        });
    }
    let policy = active_policy();
    let mut alignments = Vec::new();
    for (number, result) in query.tracks {
        match result {
            Ok(fp) => {
                let rows = align_candidates_parallel(&fp, &candidates, settings, &policy)?;
                alignments.extend(rows.into_iter().map(|row| (number, row)));
            }
            Err(error) => candidate_errors.push(json!({
                "source": source, "query_audio_track": number, "error": error,
            })),
        }
    }
    alignments.sort_by(|(a, left), (b, right)| {
        right.confidence_percent.total_cmp(&left.confidence_percent)
            .then_with(|| left.path.cmp(&right.path))
            .then_with(|| left.audio_track.cmp(&right.audio_track))
            .then_with(|| a.cmp(b))
            .then_with(|| left.offset_seconds.total_cmp(&right.offset_seconds))
            .then_with(|| right.overlap_seconds.total_cmp(&left.overlap_seconds))
    });
    let matches: Vec<Value> = alignments
        .iter()
        .map(|(number, alignment)| {
            json!({
                "record": alignment.path,
                "query_audio_track": number,
                "audio_track": alignment.audio_track.to_json(),
                "offset_seconds": alignment.offset_seconds,
                "overlap_seconds": alignment.overlap_seconds,
                "confidence_percent": alignment.confidence_percent,
                "agreements": alignment.agreements,
                "query_hashes": alignment.query_hashes,
                "matched": alignment.matched,
            })
        })
        .collect();
    let match_count = matches.iter().filter(|m| m["matched"] == true).count();
    Ok(json!({
        "action": "match",
        "source": source,
        "audio_track": settings.audio_track.to_json(),
        "candidates": candidates.len(),
        "comparisons": alignments.len(),
        "failed": candidate_errors.len(),
        "errors": candidate_errors,
        "skipped_records": skipped_records,
        "matches": matches,
        "matched": match_count,
        "threshold_percent": settings.threshold_percent,
        "min_match_seconds": settings.min_match_seconds,
        "max_peaks_per_frame": settings.max_peaks_per_frame,
        "max_times_per_hash": settings.max_times_per_hash,
        "offset_hz": settings.offset_hz,
        "analysis": AnalysisConfig::from_settings(settings).to_json(),
    }))
}

fn index_action(fields: &Map<String, Value>, settings: &MatchSettings) -> Result<Value, String> {
    let (mut records, skipped) = read_index(&settings.index_path)?;
    let expected = AnalysisConfig::from_settings(settings);
    let prune = field_bool(fields, "prune").unwrap_or(false);
    let reindex = field_bool(fields, "reindex").unwrap_or(false);
    let mut removed = 0usize;
    if prune {
        let before = records.len();
        records.retain(|record| record.path.exists());
        removed = before - records.len();
    }
    let reindexed = if reindex {
        reindex_incompatible(&mut records, settings, &expected)?
    } else {
        0
    };
    if removed > 0 || reindexed > 0 {
        write_index(&settings.index_path, &records)?;
    }
    let incompatible = records
        .iter()
        .filter(|record| record.analysis_config.as_ref() != Some(&expected))
        .count();
    let entries: Vec<Value> = records
        .iter()
        .map(|record| {
            json!({
                "path": record.path.to_string_lossy(),
                "audio_track": record.audio_track.to_json(),
                "sample_rate": record.sample_rate,
                "duration_seconds": record.duration_seconds,
                "hash_count": record.fingerprint.anchors.len(),
                "analysis": record.analysis_config.as_ref().map(AnalysisConfig::to_json).unwrap_or(Value::Null),
                "compatible": record.analysis_config.as_ref() == Some(&expected),
            })
        })
        .collect();
    Ok(json!({
        "action": "index",
        "index_path": settings.index_path.to_string_lossy(),
        "records": entries,
        "skipped_records": skipped,
        "incompatible_records": incompatible,
        "compatible": incompatible == 0,
        "removed": removed,
        "reindexed": reindexed,
    }))
}

#[cfg(test)]
pub(crate) fn normalize_junction_target_names(target_path: &str) -> (String, String) {
    let normalized = target_path.replace('/', "\\");
    if let Some(rest) = normalized.strip_prefix(r"\\?\UNC\") {
        (format!(r"\??\UNC\{rest}"), format!(r"\\{rest}"))
    } else if let Some(rest) = normalized.strip_prefix(r"\\?\") {
        (format!(r"\??\{rest}"), rest.to_owned())
    } else if let Some(rest) = normalized.strip_prefix(r"\??\") {
        let print = if let Some(unc) = rest.strip_prefix(r"UNC\") {
            format!(r"\\{unc}")
        } else {
            rest.to_owned()
        };
        (normalized, print)
    } else if let Some(rest) = normalized.strip_prefix(r"\\") {
        (format!(r"\??\UNC\{rest}"), normalized)
    } else {
        (format!(r"\??\{normalized}"), normalized)
    }
}

#[cfg(test)]
pub(crate) fn build_mount_point_reparse_buffer(target_path: &str) -> Vec<u8> {
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    let (substitute_name, print_name) = normalize_junction_target_names(target_path);
    let sub_u16: Vec<u16> = substitute_name.encode_utf16().collect();
    let print_u16: Vec<u16> = print_name.encode_utf16().collect();
    let sub_bytes = (sub_u16.len() * 2) as u16;
    let print_bytes = (print_u16.len() * 2) as u16;
    let sub_offset = 0u16;
    let print_offset = sub_bytes + 2;
    let reparse_data_length = 8u16 + sub_bytes + 2 + print_bytes + 2;
    let mut buf = Vec::with_capacity(8 + reparse_data_length as usize);
    buf.extend_from_slice(&IO_REPARSE_TAG_MOUNT_POINT.to_le_bytes());
    buf.extend_from_slice(&reparse_data_length.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&sub_offset.to_le_bytes());
    buf.extend_from_slice(&sub_bytes.to_le_bytes());
    buf.extend_from_slice(&print_offset.to_le_bytes());
    buf.extend_from_slice(&print_bytes.to_le_bytes());
    for unit in &sub_u16 {
        buf.extend_from_slice(&unit.to_le_bytes());
    }
    buf.extend_from_slice(&0u16.to_le_bytes());
    for unit in &print_u16 {
        buf.extend_from_slice(&unit.to_le_bytes());
    }
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf
}

#[cfg(all(test, windows))]
pub(crate) fn create_windows_junction(junction: &Path, target: &Path) -> Result<(), String> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FSCTL_SET_REPARSE_POINT: u32 = 0x0009_00A4;
    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn DeviceIoControl(
            h_device: *mut c_void,
            dw_io_control_code: u32,
            lp_in_buffer: *const c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    let resolved_target = std::fs::canonicalize(target)
        .map_err(|e| format!("canonicalize junction target {}: {e}", target.display()))?;
    let target_text = resolved_target.to_string_lossy();
    let reparse_buf = build_mount_point_reparse_buffer(&target_text);

    std::fs::create_dir(junction)
        .map_err(|e| format!("create junction directory {}: {e}", junction.display()))?;

    let wide_junction: Vec<u16> = junction
        .as_os_str()
        .encode_wide()
        .map(|u| if u == b'/' as u16 { b'\\' as u16 } else { u })
        .chain(std::iter::once(0))
        .collect();
    let handle = unsafe {
        CreateFileW(
            wide_junction.as_ptr(),
            GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        let err = std::io::Error::last_os_error();
        let _ = std::fs::remove_dir(junction);
        return Err(format!("open junction directory {}: {err}", junction.display()));
    }

    let mut bytes_returned: u32 = 0;
    let ok = unsafe {
        DeviceIoControl(
            handle,
            FSCTL_SET_REPARSE_POINT,
            reparse_buf.as_ptr() as *const c_void,
            reparse_buf.len() as u32,
            std::ptr::null_mut(),
            0,
            &mut bytes_returned,
            std::ptr::null_mut(),
        )
    };
    unsafe {
        CloseHandle(handle);
    }
    if ok == 0 {
        let err = std::io::Error::last_os_error();
        let _ = std::fs::remove_dir(junction);
        return Err(format!(
            "FSCTL_SET_REPARSE_POINT on {} -> {}: {err}",
            junction.display(),
            resolved_target.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_dir(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "audio-fingerprint-unit-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).expect("unit scratch directory");
        root
    }

    fn tone_signal(sample_rate: u32, seconds: usize) -> Vec<f32> {
        let total = sample_rate as usize * seconds;
        let mut samples = vec![0.0f32; total];
        let segments: [(f64, f64, [(f64, f64); 2]); 4] = [
            (0.0, 2.5, [(440.0, 0.55), (1320.0, 0.22)]),
            (2.5, 5.0, [(660.0, 0.50), (990.0, 0.25)]),
            (5.0, 7.5, [(880.0, 0.45), (1760.0, 0.18)]),
            (7.5, 10.0, [(550.0, 0.50), (1100.0, 0.24)]),
        ];
        for (start, end, tones) in segments {
            let from = ((start * sample_rate as f64) as usize).min(total);
            let to = ((end * sample_rate as f64) as usize).min(total);
            for (index, slot) in samples[from..to].iter_mut().enumerate() {
                let t = (from + index) as f64 / sample_rate as f64;
                let mut acc = 0.0f64;
                for &(hz, amp) in &tones {
                    acc += (std::f64::consts::TAU * hz * t).sin() * amp;
                }
                *slot = acc as f32;
            }
        }
        samples
    }

    fn noise_signal(len: usize) -> Vec<f32> {
        let mut state = 0xD1B54A32D192ED03u64;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 33) as f32 / 268_435_456.0) * 2.0 - 1.0
            })
            .collect()
    }

    fn write_pcm16_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
        let data_len = (samples.len() * 2) as u32;
        let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            let q = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
            bytes.extend_from_slice(&q.to_le_bytes());
        }
        std::fs::write(path, bytes).expect("write wav");
    }

    #[test]
    fn fft_recovers_single_sine_bin() {
        let n = 1024usize;
        let bin = 37usize;
        let mut re: Vec<f64> = (0..n)
            .map(|i| (std::f64::consts::TAU * bin as f64 * i as f64 / n as f64).sin())
            .collect();
        let mut im = vec![0.0f64; n];
        fft(&mut re, &mut im);
        let mags: Vec<f64> = re
            .iter()
            .zip(im.iter())
            .map(|(r, i)| (r * r + i * i).sqrt())
            .collect();
        let (peak_bin, peak_mag) = mags[..n / 2]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(peak_bin, bin);
        assert!((peak_mag - (n as f64 / 2.0)).abs() < 1e-6);
    }

    #[test]
    fn hann_window_is_symmetric_and_zero_at_start() {
        let window = hann_window(256);
        assert_eq!(window.len(), 256);
        assert!(window[0].abs() < 1e-12);
        assert!((window[128] - 1.0).abs() < 1e-12);
        for i in 1..128 {
            assert!((window[i] - window[256 - i]).abs() < 1e-12);
        }
    }

    #[test]
    fn pack_hash_and_normalized_bin_fit_in_48_bits() {
        let half = DEFAULT_FFT_SIZE as usize / 2;
        for bin in [0, 1, 31, 32, 512, half - 1, half * 2] {
            let norm = normalized_bin(bin, half, DEFAULT_FREQUENCY_BINS_PER_BUCKET);
            assert!(norm <= 65_535);
            let hash = pack_hash(norm, norm, 70_000);
            assert!(hash < (1u64 << 48));
        }
    }

    #[test]
    fn fingerprint_sound_and_align_handle_gain_trim_and_noise() {
        let base = tone_signal(ANALYSIS_SAMPLE_RATE, 10);
        let fp_base = fingerprint_sound(
            &base,
            ANALYSIS_SAMPLE_RATE,
            DEFAULT_FFT_SIZE as usize,
            DEFAULT_HOP_SAMPLES as usize,
            DEFAULT_MAX_PEAKS_PER_FRAME as usize,
        );
        assert!(fp_base.peak_count > 50);
        assert!(fp_base.anchors.len() > 50);
        assert!((fp_base.duration_seconds - 10.0).abs() < 1e-6);

        let gained: Vec<f32> = base.iter().map(|s| s * 0.25).collect();
        let fp_gain = fingerprint_sound(
            &gained,
            ANALYSIS_SAMPLE_RATE,
            DEFAULT_FFT_SIZE as usize,
            DEFAULT_HOP_SAMPLES as usize,
            DEFAULT_MAX_PEAKS_PER_FRAME as usize,
        );
        let gain_align = align(&fp_base, &fp_gain, DEFAULT_MAX_TIMES_PER_HASH as usize);
        assert!(gain_align.confidence_percent >= 80.0, "gain confidence: {}", gain_align.confidence_percent);
        assert!(gain_align.offset_seconds.abs() <= 0.05);
        assert!(gain_align.overlap_seconds >= 9.5);

        let from = 2 * ANALYSIS_SAMPLE_RATE as usize;
        let to = 8 * ANALYSIS_SAMPLE_RATE as usize;
        let fp_trim = fingerprint_sound(
            &base[from..to],
            ANALYSIS_SAMPLE_RATE,
            DEFAULT_FFT_SIZE as usize,
            DEFAULT_HOP_SAMPLES as usize,
            DEFAULT_MAX_PEAKS_PER_FRAME as usize,
        );
        let trim_align = align(&fp_base, &fp_trim, DEFAULT_MAX_TIMES_PER_HASH as usize);
        assert!(trim_align.confidence_percent >= 40.0, "trim confidence: {}", trim_align.confidence_percent);
        assert!((trim_align.offset_seconds - 2.0).abs() <= 0.15, "trim offset: {}", trim_align.offset_seconds);
        assert!((trim_align.overlap_seconds - 4.0).abs() <= 0.25, "trim overlap: {}", trim_align.overlap_seconds);

        let noise = noise_signal(base.len());
        let fp_noise = fingerprint_sound(
            &noise,
            ANALYSIS_SAMPLE_RATE,
            DEFAULT_FFT_SIZE as usize,
            DEFAULT_HOP_SAMPLES as usize,
            DEFAULT_MAX_PEAKS_PER_FRAME as usize,
        );
        let noise_align = align(&fp_base, &fp_noise, DEFAULT_MAX_TIMES_PER_HASH as usize);
        assert!(noise_align.confidence_percent < DEFAULT_THRESHOLD_PERCENT);

        let silent = vec![0.0f32; ANALYSIS_SAMPLE_RATE as usize * 2];
        let fp_silent = fingerprint_sound(
            &silent,
            ANALYSIS_SAMPLE_RATE,
            DEFAULT_FFT_SIZE as usize,
            DEFAULT_HOP_SAMPLES as usize,
            DEFAULT_MAX_PEAKS_PER_FRAME as usize,
        );
        assert_eq!(fp_silent.peak_count, 0);
        assert!(fp_silent.anchors.is_empty());
    }

    #[test]
    fn status_and_read_index_propagate_io_errors_and_count_corrupt_lines() {
        let dir = test_dir("index-io");
        let missing_index = dir.join("missing.jsonl");

        // A nonexistent index is legitimately empty.
        let status = operation(&json!({
            "action": "status",
            "index_path": missing_index.to_string_lossy(),
        }))
        .expect("missing index status succeeds");
        assert_eq!(status["records"], json!(0));
        assert_eq!(status["skipped_records"], json!(0));

        // A directory supplied as index_path must return an I/O error, never an empty index.
        let err = operation(&json!({
            "action": "status",
            "index_path": dir.to_string_lossy(),
        }))
        .expect_err("directory index_path must fail status");
        assert!(
            err.contains(&dir.to_string_lossy().to_string()),
            "error names path: {err}"
        );

        // A non-UTF-8 binary file supplied as index_path must fail status.
        let binary_index = dir.join("binary.jsonl");
        std::fs::write(&binary_index, [0xffu8, 0xfe, 0x00, 0x80]).unwrap();
        let bin_err = operation(&json!({
            "action": "status",
            "index_path": binary_index.to_string_lossy(),
        }))
        .expect_err("non-utf8 index_path must fail status");
        assert!(
            bin_err.contains("binary.jsonl"),
            "binary error names file: {bin_err}"
        );

        // Valid records round-trip and corrupt/foreign lines are counted as skipped.
        let valid_index = dir.join("valid.jsonl");
        let sample_fp = Fingerprint {
            sample_rate: 44_100,
            duration_seconds: 5.0,
            peak_count: 12,
            anchors: vec![(100, 0.25), (200, 0.5)],
            anchor_lease: None,
        };
        let default_cfg = AnalysisConfig::from_settings(&MatchSettings::default());
        let record = IndexRecord {
            path: dir.join("clip.wav"),
            audio_track: FingerprintTrack::Number(1),
            sample_rate: 44_100,
            duration_seconds: 5.0,
            peak_count: 12,
            analysis_config: Some(default_cfg.clone()),
            fingerprint: sample_fp,
        };
        write_index(&valid_index, &[record]).expect("write index");
        let mut raw = std::fs::read_to_string(&valid_index).unwrap();
        raw.push_str("{broken json}\n");
        raw.push_str("{\"format\":\"foreign.marker\",\"path\":\"x\",\"fingerprints\":[]}\n");
        std::fs::write(&valid_index, raw).unwrap();

        let (records, skipped) = read_index(&valid_index).expect("read valid index with skips");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].analysis_config, Some(default_cfg));
        assert_eq!(records[0].fingerprint.anchors, vec![(100, 0.25), (200, 0.5)]);
        assert_eq!(skipped, 2);

        let status_with_skips = operation(&json!({
            "action": "status",
            "index_path": valid_index.to_string_lossy(),
        }))
        .expect("status with valid index");
        assert_eq!(status_with_skips["records"], json!(1));
        assert_eq!(status_with_skips["skipped_records"], json!(2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn match_reports_malformed_candidates_and_skipped_index_records() {
        let dir = test_dir("match-errors");
        let samples = tone_signal(16_000, 10);
        let gained: Vec<f32> = samples.iter().map(|s| s * 0.4).collect();
        let query_wav = dir.join("query.wav");
        let copy_wav = dir.join("copy.wav");
        let bad_wav = dir.join("malformed-candidate.wav");
        write_pcm16_wav(&query_wav, 16_000, &samples);
        write_pcm16_wav(&copy_wav, 16_000, &gained);
        std::fs::write(&bad_wav, b"RIFF....not-actually-wave-audio").unwrap();

        // When every explicit candidate fails to decode, match must return an error.
        let err = operation(&json!({
            "action": "match",
            "source": query_wav.to_string_lossy(),
            "sources": [bad_wav.to_string_lossy()],
        }))
        .expect_err("all malformed candidates must fail match");
        assert!(
            err.contains("malformed-candidate.wav"),
            "error names malformed candidate: {err}"
        );

        // When valid and malformed candidates are mixed, valid candidates match
        // and the malformed candidate is truthfully reported in `failed` and `errors`.
        let mixed = operation(&json!({
            "action": "match",
            "source": query_wav.to_string_lossy(),
            "sources": [copy_wav.to_string_lossy(), bad_wav.to_string_lossy()],
        }))
        .expect("mixed candidates preserve valid matches and report failures");
        assert_eq!(mixed["candidates"], json!(1));
        assert_eq!(mixed["matched"], json!(1));
        assert_eq!(mixed["failed"], json!(1));
        let errors = mixed["errors"].as_array().expect("errors array");
        assert_eq!(errors.len(), 1);
        assert!(
            errors[0]["source"]
                .as_str()
                .is_some_and(|s| s.ends_with("malformed-candidate.wav"))
        );
        assert!(
            errors[0]["error"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty())
        );

        // Matching against an index containing a corrupt line reports `skipped_records`.
        let index = dir.join("index.jsonl");
        let _ = operation(&json!({
            "action": "scan",
            "sources": [copy_wav.to_string_lossy()],
            "index_path": index.to_string_lossy(),
        }))
        .expect("scan valid copy");
        let mut text = std::fs::read_to_string(&index).unwrap();
        text.push_str("{corrupt index line}\n");
        std::fs::write(&index, text).unwrap();

        let from_index = operation(&json!({
            "action": "match",
            "source": query_wav.to_string_lossy(),
            "index_path": index.to_string_lossy(),
        }))
        .expect("index match succeeds");
        assert_eq!(from_index["candidates"], json!(1));
        assert_eq!(from_index["matched"], json!(1));
        assert_eq!(from_index["failed"], json!(0));
        assert_eq!(from_index["skipped_records"], json!(1));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn track_selection_is_shared_by_requests_defaults_and_index_migration() {
        for (raw, selected) in [
            (json!("primary"), FingerprintTrack::Primary),
            (json!("all"), FingerprintTrack::All),
            (json!(2), FingerprintTrack::Number(2)),
            (json!("12"), FingerprintTrack::Number(12)),
        ] {
            let values = json!({"audio_track": raw});
            let fields = values.as_object().unwrap();
            validate_defaults(fields).unwrap();
            assert_eq!(settings_from_request(fields).unwrap().audio_track, selected);
        }
        for raw in [json!(0), json!(null), json!(false), json!("-1"), json!(1.25), json!([1])] {
            assert!(validate_default_field("audio_track", raw.clone()).is_err());
            assert!(validate_policy(&json!({"audio_track": raw})).is_err());
        }
        let dir = test_dir("track-migration");
        let wav = dir.join("excerpt.wav");
        let index = dir.join("tracks.jsonl");
        write_pcm16_wav(&wav, 16_000, &tone_signal(16_000, 4));
        let request = json!({"action":"scan", "source":wav, "index_path":index});
        operation(&request).unwrap();
        let mut legacy: Value = serde_json::from_slice(&std::fs::read(&index).unwrap()).unwrap();
        legacy.as_object_mut().unwrap().remove("audio_track");
        let mut corrupt = legacy.clone();
        corrupt["audio_track"] = json!("all");
        std::fs::write(&index, format!("{legacy}\n{corrupt}\n")).unwrap();
        let (records, skipped) = read_index(&index).unwrap();
        assert_eq!(skipped, 1);
        assert_eq!(records[0].audio_track, FingerprintTrack::Primary);
        assert_eq!(operation(&request).unwrap()["records"], 1);
        assert_eq!(read_index(&index).unwrap().0[0].audio_track, FingerprintTrack::Number(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn policy_and_default_validation_cover_valid_and_invalid_inputs() {
        assert!(allowed_fields_for_action("status").is_ok());
        assert!(allowed_fields_for_action("fingerprint").is_ok());
        assert!(allowed_fields_for_action("scan").is_ok());
        assert!(allowed_fields_for_action("match").is_ok());
        assert!(allowed_fields_for_action("index").is_ok());
        assert!(allowed_fields_for_action("unknown").is_err());

        assert!(valid_fft_size(256).is_ok());
        assert!(valid_fft_size(4096).is_ok());
        assert!(valid_fft_size(128).is_err());
        assert!(valid_fft_size(3000).is_err());

        assert!(validate_default_field("threshold_percent", json!(55.0)).is_ok());
        assert!(validate_default_field("threshold_percent", json!(101.0)).is_err());
        assert!(validate_default_field("threshold_percent", json!("high")).is_err());
        assert!(validate_default_field("min_match_seconds", json!(-0.1)).is_err());
        assert!(validate_default_field("analysis_sample_rate", json!(8_000)).is_ok());
        assert!(validate_default_field("analysis_sample_rate", json!(48_000)).is_ok());
        assert!(validate_default_field("analysis_sample_rate", json!(0)).is_err());
        assert!(validate_default_field("analysis_sample_rate", json!(-16_000)).is_err());
        assert!(validate_default_field("analysis_sample_rate", json!("16000")).is_err());
        assert!(validate_default_field("analysis_sample_rate", json!(u32::MAX as i64 + 1)).is_err());
        assert!(validate_default_field("fft_size", json!(3000)).is_err());
        assert!(validate_default_field("fft_size", json!("4096")).is_err());
        assert!(validate_default_field("hop_samples", json!(0)).is_err());
        assert!(validate_default_field("max_peaks_per_frame", json!(0)).is_ok());
        assert!(validate_default_field("max_peaks_per_frame", json!(32)).is_ok());
        assert!(validate_default_field("max_peaks_per_frame", json!(-1)).is_err());
        assert!(validate_default_field("max_peaks_per_frame", json!("all")).is_err());
        assert!(validate_default_field("max_times_per_hash", json!(0)).is_ok());
        assert!(validate_default_field("max_times_per_hash", json!(64)).is_ok());
        assert!(validate_default_field("max_times_per_hash", json!(-1)).is_err());
        assert!(validate_default_field("max_times_per_hash", json!("all")).is_err());
        assert!(validate_default_field("workers", json!(-1)).is_err());
        assert!(validate_default_field("recursive", json!("yes")).is_err());
        assert!(validate_default_field("index_path", json!(42)).is_err());
        assert!(validate_default_field("bogus", json!(1)).is_err());

        assert!(validate_policy(&json!({"action": "status"})).is_ok());
        assert!(validate_policy(&json!({"action": "index", "reindex": true})).is_ok());
        assert!(validate_policy(&json!({"action": "index", "reindex": "yes"})).is_err());
        assert!(validate_policy(&json!({"action": "status", "reindex": true})).is_err());
        assert!(validate_policy(&json!({"action": "match"})).is_err());
        assert!(validate_policy(&json!({"action": "scan"})).is_err());
        assert!(validate_policy(&json!({"action": "scan", "sources": []})).is_err());
        assert!(validate_policy(&json!({"action": "scan", "sources": [""]})).is_err());
        assert!(validate_policy(&json!({"action": "match", "source": "a.wav", "sources": []})).is_err());
        assert!(validate_policy(&json!({"action": "status", "prune": true})).is_err());
    }

    #[test]
    fn scan_files_preserves_order_across_worker_counts() {
        let dir = test_dir("workers");
        let samples = tone_signal(16_000, 6);
        let mut files = Vec::new();
        for idx in 0..3 {
            let scaled: Vec<f32> = samples
                .iter()
                .map(|s| s * (0.3 + 0.2 * idx as f32))
                .collect();
            let path = dir.join(format!("clip-{idx}.wav"));
            write_pcm16_wav(&path, 16_000, &scaled);
            files.push(path);
        }

        let mut base = MatchSettings::default();
        base.workers = 1;
        let single = scan_files(&files, &base);
        assert_eq!(single.len(), 3);

        for workers in [0usize, 2, 8] {
            let mut settings = MatchSettings::default();
            settings.workers = workers;
            let parallel = scan_files(&files, &settings);
            assert_eq!(parallel.len(), 3);
            for (lhs, rhs) in single.iter().zip(parallel.iter()) {
                let left = lhs.as_ref().expect("single ok");
                let right = rhs.as_ref().expect("parallel ok");
                assert_eq!(left.path, right.path);
                let fp_l = left.tracks[&1].as_ref().unwrap();
                let fp_r = right.tracks[&1].as_ref().unwrap();
                assert_eq!(fp_l.anchors.len(), fp_r.anchors.len());
                assert_eq!(fp_l.peak_count, fp_r.peak_count);
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn folder_expansion_surfaces_readdir_item_errors_for_scan_and_match() {
        let dir = test_dir("readdir-errors");
        let query_wav = dir.join("query.wav");
        let library_dir = dir.join("library");
        let nested_dir = library_dir.join("nested");
        std::fs::create_dir_all(&nested_dir).expect("nested folder");

        let samples = tone_signal(16_000, 8);
        let gained: Vec<f32> = samples.iter().map(|s| s * 0.45).collect();
        write_pcm16_wav(&query_wav, 16_000, &samples);
        let top_copy = library_dir.join("copy.wav");
        let nested_copy = nested_dir.join("nested-copy.wav");
        write_pcm16_wav(&top_copy, 16_000, &gained);
        write_pcm16_wav(&nested_copy, 16_000, &gained);

        // Simulate ReadDir opening `library_dir`, yielding one valid file, and
        // then returning an I/O error on the next directory entry.
        let top_copy_for_closure = top_copy.clone();
        let top_item_error_reader = move |_dir: &Path| -> std::io::Result<Vec<std::io::Result<PathBuf>>> {
            Ok(vec![
                Ok(top_copy_for_closure.clone()),
                Err(std::io::Error::new(
                    std::io::ErrorKind::Other,
                    "simulated readdir item failure",
                )),
            ])
        };

        let index_path = dir.join("should-not-exist.jsonl");
        let mut settings = MatchSettings::default();
        settings.index_path = index_path.clone();

        let expand_err = expand_inputs_with(
            &[library_dir.to_string_lossy().into_owned()],
            true,
            &top_item_error_reader,
        )
        .expect_err("expand_inputs_with must surface ReadDir item errors");
        assert!(
            expand_err.contains(&library_dir.to_string_lossy().to_string())
                && expand_err.contains("simulated readdir item failure"),
            "expand error names folder and fault: {expand_err}"
        );

        let scan_fields = json!({
            "action": "scan",
            "sources": [library_dir.to_string_lossy()],
            "index_path": index_path.to_string_lossy(),
        });
        let scan_err = scan_action_with(
            scan_fields.as_object().unwrap(),
            &settings,
            &top_item_error_reader,
        )
        .expect_err("scan must fail when ReadDir drops an entry");
        assert!(
            scan_err.contains("simulated readdir item failure"),
            "scan error preserves fault: {scan_err}"
        );
        assert!(
            !index_path.exists(),
            "failed folder enumeration must not write a partial index"
        );

        let match_fields = json!({
            "action": "match",
            "source": query_wav.to_string_lossy(),
            "sources": [library_dir.to_string_lossy()],
        });
        let match_err = match_action_with(
            match_fields.as_object().unwrap(),
            &settings,
            &top_item_error_reader,
        )
        .expect_err("match must fail when ReadDir drops an entry");
        assert!(
            match_err.contains("simulated readdir item failure"),
            "match error preserves fault: {match_err}"
        );

        // Simulate ReadDir succeeding on the parent folder and returning a
        // per-entry ReadDir error inside a recursive subdirectory.
        let library_for_nested = library_dir.clone();
        let top_copy_for_nested = top_copy.clone();
        let nested_for_closure = nested_dir.clone();
        let nested_copy_for_closure = nested_copy.clone();
        let nested_item_error_reader =
            move |dir: &Path| -> std::io::Result<Vec<std::io::Result<PathBuf>>> {
                if dir == library_for_nested {
                    Ok(vec![
                        Ok(top_copy_for_nested.clone()),
                        Ok(nested_for_closure.clone()),
                    ])
                } else if dir == nested_for_closure {
                    Ok(vec![
                        Ok(nested_copy_for_closure.clone()),
                        Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            "simulated nested readdir denial",
                        )),
                    ])
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "unexpected directory",
                    ))
                }
            };

        let nested_scan_err = scan_action_with(
            scan_fields.as_object().unwrap(),
            &settings,
            &nested_item_error_reader,
        )
        .expect_err("recursive scan must surface nested ReadDir item error");
        assert!(
            nested_scan_err.contains("nested")
                && nested_scan_err.contains("simulated nested readdir denial"),
            "nested scan error names subfolder and fault: {nested_scan_err}"
        );

        let nested_match_err = match_action_with(
            match_fields.as_object().unwrap(),
            &settings,
            &nested_item_error_reader,
        )
        .expect_err("recursive match must surface nested ReadDir item error");
        assert!(
            nested_match_err.contains("nested")
                && nested_match_err.contains("simulated nested readdir denial"),
            "nested match error names subfolder and fault: {nested_match_err}"
        );

        // Non-recursive expansion ignores subdirectories, so top-level match
        // succeeds when the fault lives only inside the unvisited subfolder.
        let mut non_recursive = MatchSettings::default();
        non_recursive.index_path = index_path.clone();
        non_recursive.recursive = false;
        let non_rec_match = match_action_with(
            match_fields.as_object().unwrap(),
            &non_recursive,
            &nested_item_error_reader,
        )
        .expect("non-recursive match succeeds when subfolder is not traversed");
        assert_eq!(non_rec_match["candidates"], json!(1));
        assert_eq!(non_rec_match["matched"], json!(1));

        // Real filesystem unreadable entry (broken symlink) inside a folder
        // also fails both scan and match instead of being silently skipped.
        #[cfg(unix)]
        {
            let broken_link = library_dir.join("dangling.wav");
            std::os::unix::fs::symlink(dir.join("missing-target.wav"), &broken_link)
                .expect("create dangling symlink");
            let real_scan_err = operation(&json!({
                "action": "scan",
                "sources": [library_dir.to_string_lossy()],
                "index_path": index_path.to_string_lossy(),
            }))
            .expect_err("real scan must surface broken symlink metadata error");
            assert!(
                real_scan_err.contains("dangling.wav"),
                "real scan error names broken entry: {real_scan_err}"
            );
            let real_match_err = operation(&json!({
                "action": "match",
                "source": query_wav.to_string_lossy(),
                "sources": [library_dir.to_string_lossy()],
            }))
            .expect_err("real match must surface broken symlink metadata error");
            assert!(
                real_match_err.contains("dangling.wav"),
                "real match error names broken entry: {real_match_err}"
            );
        }

        #[cfg(windows)]
        {
            let doomed_target = dir.join("doomed-junction-target");
            std::fs::create_dir_all(&doomed_target).expect("create junction target");
            let broken_junction = library_dir.join("dangling-junction");
            create_windows_junction(&broken_junction, &doomed_target)
                .expect("create native NTFS directory junction");
            std::fs::remove_dir(&doomed_target).expect("remove junction target");

            let real_scan_err = operation(&json!({
                "action": "scan",
                "sources": [library_dir.to_string_lossy()],
                "index_path": index_path.to_string_lossy(),
            }))
            .expect_err("real Windows scan must surface dangling junction metadata error");
            assert!(
                real_scan_err.contains("dangling-junction"),
                "real Windows scan error names dangling junction: {real_scan_err}"
            );
            let real_match_err = operation(&json!({
                "action": "match",
                "source": query_wav.to_string_lossy(),
                "sources": [library_dir.to_string_lossy()],
            }))
            .expect_err("real Windows match must surface dangling junction metadata error");
            assert!(
                real_match_err.contains("dangling-junction"),
                "real Windows match error names dangling junction: {real_match_err}"
            );
            let _ = std::fs::remove_dir(&broken_junction);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_persists_analysis_config_detects_incompatibility_and_reindexes() {
        let dir = test_dir("index-compat");
        let samples = tone_signal(16_000, 10);
        let gained: Vec<f32> = samples.iter().map(|s| s * 0.35).collect();
        let orig_wav = dir.join("performance.wav");
        let gain_wav = dir.join("performance-gain.wav");
        let other_wav = dir.join("performance-other.wav");
        write_pcm16_wav(&orig_wav, 16_000, &samples);
        write_pcm16_wav(&gain_wav, 16_000, &gained);
        write_pcm16_wav(&other_wav, 16_000, &gained);
        let index = dir.join("index.jsonl");

        // Scan at hop_samples=1024 and confirm persisted analysis metadata.
        let scanned = operation(&json!({
            "action": "scan",
            "sources": [orig_wav.to_string_lossy()],
            "index_path": index.to_string_lossy(),
            "hop_samples": 1024,
        }))
        .expect("scan at 1024 succeeds");
        assert_eq!(scanned["indexed"], json!(1));
        assert_eq!(scanned["reindexed"], json!(0));
        assert_eq!(scanned["analysis"]["hop_samples"], json!(1024));
        assert_eq!(scanned["analysis"]["fft_size"], json!(4096));
        assert_eq!(scanned["analysis"]["max_peaks_per_frame"], json!(8));

        let line: Value = serde_json::from_str(
            std::fs::read_to_string(&index)
                .unwrap()
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(line["analysis"]["analysis_sample_rate"], json!(ANALYSIS_SAMPLE_RATE));
        assert_eq!(line["analysis"]["fft_size"], json!(4096));
        assert_eq!(line["analysis"]["hop_samples"], json!(1024));
        assert_eq!(line["analysis"]["max_peaks_per_frame"], json!(8));

        // Matching at the same analysis settings succeeds (including when only
        // alignment-time max_times_per_hash changes).
        let matched = operation(&json!({
            "action": "match",
            "source": gain_wav.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "hop_samples": 1024,
            "max_times_per_hash": 0,
        }))
        .expect("match at same analysis config succeeds even when max_times_per_hash changes");
        assert_eq!(matched["matched"], json!(1));

        // Status at different hop_samples reports incompatibility without failing.
        let mismatch_status = operation(&json!({
            "action": "status",
            "index_path": index.to_string_lossy(),
            "hop_samples": 4096,
        }))
        .expect("status reports incompatibility");
        assert_eq!(mismatch_status["compatible"], json!(false));
        assert_eq!(mismatch_status["incompatible_records"], json!(1));
        assert_eq!(mismatch_status["index_analysis"]["hop_samples"], json!(1024));

        // Match at different hop_samples, fft_size, or max_peaks_per_frame
        // refuses instead of returning a silent false negative.
        for changed in [
            json!({"hop_samples": 4096}),
            json!({"fft_size": 2048}),
            json!({"max_peaks_per_frame": 16}),
            json!({"max_peaks_per_frame": 0}),
        ] {
            let mut req = json!({
                "action": "match",
                "source": gain_wav.to_string_lossy(),
                "index_path": index.to_string_lossy(),
            });
            for (k, v) in changed.as_object().unwrap() {
                req[k] = v.clone();
            }
            let err = operation(&req).expect_err("mismatched analysis settings must fail match");
            assert!(
                err.contains("incompatible") && err.contains("reindex"),
                "incompatibility error explains cause and fix: {err}"
            );
        }

        // Explicit reindex under hop_samples=4096 updates the index and restores matching.
        let reindexed = operation(&json!({
            "action": "index",
            "index_path": index.to_string_lossy(),
            "hop_samples": 4096,
            "reindex": true,
        }))
        .expect("index reindex succeeds");
        assert_eq!(reindexed["reindexed"], json!(1));
        assert_eq!(reindexed["incompatible_records"], json!(0));
        assert_eq!(reindexed["compatible"], json!(true));

        let matched_4096 = operation(&json!({
            "action": "match",
            "source": gain_wav.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "hop_samples": 4096,
        }))
        .expect("match at 4096 succeeds after reindex");
        assert_eq!(matched_4096["matched"], json!(1));

        // Scanning another file into the same index under hop_samples=2048
        // automatically reindexes the earlier record so the index stays uniform.
        let rescanned = operation(&json!({
            "action": "scan",
            "sources": [other_wav.to_string_lossy()],
            "index_path": index.to_string_lossy(),
            "hop_samples": 2048,
        }))
        .expect("scan with changed settings reindexes existing compatible sources");
        assert_eq!(rescanned["indexed"], json!(1));
        assert_eq!(rescanned["reindexed"], json!(1));
        assert_eq!(rescanned["records"], json!(2));

        let matched_2048 = operation(&json!({
            "action": "match",
            "source": gain_wav.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "hop_samples": 2048,
        }))
        .expect("match at 2048 succeeds against both reindexed records");
        assert_eq!(matched_2048["matched"], json!(2));

        // A legacy index record without an `analysis` object is flagged as
        // incompatible rather than silently trusted.
        let legacy_index = dir.join("legacy.jsonl");
        let legacy_line = json!({
            "format": FORMAT_MARKER,
            "path": orig_wav.to_string_lossy(),
            "sample_rate": 16_000,
            "duration_seconds": 10.0,
            "peak_count": 10,
            "hash_count": 1,
            "fingerprints": [[42, 0.5]],
        });
        std::fs::write(&legacy_index, format!("{legacy_line}\n")).unwrap();
        let legacy_err = operation(&json!({
            "action": "match",
            "source": gain_wav.to_string_lossy(),
            "index_path": legacy_index.to_string_lossy(),
        }))
        .expect_err("legacy record without analysis config must report incompatibility");
        assert!(
            legacy_err.contains("without saved analysis configuration"),
            "legacy error explains missing analysis config: {legacy_err}"
        );

        // Reindexing the legacy index upgrades it cleanly.
        let upgraded = operation(&json!({
            "action": "index",
            "index_path": legacy_index.to_string_lossy(),
            "reindex": true,
        }))
        .expect("legacy index upgrades via reindex");
        assert_eq!(upgraded["reindexed"], json!(1));
        assert_eq!(upgraded["compatible"], json!(true));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn max_peaks_per_frame_and_max_times_per_hash_are_runtime_configurable() {
        // Multi-harmonic signal with 14 well-separated tones per frame so
        // frame peak caps of 2, 8, and 0 (unlimited) produce strictly increasing
        // peak and anchor counts.
        let sr = ANALYSIS_SAMPLE_RATE;
        let len = sr as usize * 4;
        let freqs = [
            220.0, 410.0, 650.0, 920.0, 1230.0, 1580.0, 1970.0,
            2410.0, 2890.0, 3420.0, 4010.0, 4650.0, 5350.0, 6110.0,
        ];
        let mut rich = vec![0.0f32; len];
        for (i, slot) in rich.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            let mut acc = 0.0f64;
            for (k, &hz) in freqs.iter().enumerate() {
                let amp = 0.05 + 0.004 * (freqs.len() - k) as f64;
                acc += (std::f64::consts::TAU * hz * t).sin() * amp;
            }
            *slot = acc as f32;
        }

        let fp_2 = fingerprint_sound(&rich, sr, 4096, 1024, 2);
        let fp_8 = fingerprint_sound(&rich, sr, 4096, 1024, 8);
        let fp_all = fingerprint_sound(&rich, sr, 4096, 1024, 0);
        assert!(
            fp_2.peak_count < fp_8.peak_count && fp_8.peak_count < fp_all.peak_count,
            "peak counts should increase with limit: 2={}, 8={}, unlimited={}",
            fp_2.peak_count,
            fp_8.peak_count,
            fp_all.peak_count
        );
        assert!(
            fp_2.anchors.len() < fp_8.anchors.len() && fp_8.anchors.len() < fp_all.anchors.len(),
            "anchor counts should increase with limit: 2={}, 8={}, unlimited={}",
            fp_2.anchors.len(),
            fp_8.anchors.len(),
            fp_all.anchors.len()
        );

        // Alignment occurrence retention: reference carries 16 occurrences of the
        // same hashes (0..15 s), while the query matches specifically at offset
        // -12.0 s (reference time 12.0..15.0). With max_times_per_hash = 8 the
        // later occurrences are truncated; with 16 or 0 (unlimited) they align.
        let mut ref_anchors = Vec::new();
        for step in 0..16 {
            let t = step as f64;
            for h in 1u64..=6 {
                ref_anchors.push((h, t));
            }
        }
        let mut query_anchors = Vec::new();
        for step in 0..4 {
            let t = step as f64;
            for h in 1u64..=6 {
                query_anchors.push((h, t + 0.0));
            }
        }
        // Add a single unique anchor at reference t=12.0 / query t=0.0 to break
        // ties specifically at offset -12.0s when the repeated hashes also vote
        // at -12.0s.
        ref_anchors.push((999, 12.0));
        query_anchors.push((999, 0.0));
        let reference = Fingerprint {
            sample_rate: sr,
            duration_seconds: 20.0,
            peak_count: ref_anchors.len(),
            anchors: ref_anchors,
            anchor_lease: None,
        };
        let query = Fingerprint {
            sample_rate: sr,
            duration_seconds: 4.0,
            peak_count: query_anchors.len(),
            anchors: query_anchors,
            anchor_lease: None,
        };

        let capped = align(&query, &reference, 8);
        assert!(
            (capped.offset_seconds - (-12.0)).abs() > 0.5 || capped.agreements < 7,
            "capped alignment must not retain occurrences past 8: offset={}, agreements={}",
            capped.offset_seconds,
            capped.agreements
        );

        for limit in [16usize, 0usize] {
            let retained = align(&query, &reference, limit);
            assert!(
                (retained.offset_seconds - (-12.0)).abs() < 1e-6,
                "limit={limit} should align at -12.0s, got {}",
                retained.offset_seconds
            );
            assert_eq!(
                retained.agreements, 7,
                "limit={limit} should agree on all 7 hashes"
            );
        }
    }

    #[test]
    fn align_tie_breaking_is_deterministic_on_equal_opposite_offsets() {
        // Construct a query and reference with exact equal votes at +2.0s and -2.0s.
        let reference = Fingerprint {
            sample_rate: ANALYSIS_SAMPLE_RATE,
            duration_seconds: 12.0,
            peak_count: 8,
            anchors: vec![
                (10, 1.0),
                (11, 2.0),
                (12, 3.0),
                (20, 5.0),
                (21, 6.0),
                (22, 7.0),
            ],
            anchor_lease: None,
        };
        let query = Fingerprint {
            sample_rate: ANALYSIS_SAMPLE_RATE,
            duration_seconds: 12.0,
            peak_count: 8,
            anchors: vec![
                // Matches hashes 10..12 at query - ref = +2.0s (3 votes).
                (10, 3.0),
                (11, 4.0),
                (12, 5.0),
                // Matches hashes 20..22 at query - ref = -2.0s (3 votes).
                (20, 3.0),
                (21, 4.0),
                (22, 5.0),
            ],
            anchor_lease: None,
        };
        let mut reversed_query = query.clone();
        reversed_query.anchors.reverse();
        let mut reversed_reference = reference.clone();
        reversed_reference.anchors.reverse();

        // Across many iterations and anchor permutations, tie-breaking must
        // always pick +2.0s deterministically (never hash-order dependent).
        for _ in 0..64 {
            let a = align(&query, &reference, 0);
            let b = align(&reversed_query, &reference, 0);
            let c = align(&query, &reversed_reference, 0);
            assert_eq!(a.offset_seconds, 2.0, "exact +N/-N tie must pick +N");
            assert_eq!(b.offset_seconds, 2.0, "reversed query must pick +N");
            assert_eq!(c.offset_seconds, 2.0, "reversed reference must pick +N");
            assert_eq!(a.agreements, 3);
        }

        // Smaller absolute offset still beats larger absolute offset on equal votes
        // even when the smaller magnitude is negative (-1.0s beats +3.0s).
        let mag_ref = Fingerprint {
            sample_rate: ANALYSIS_SAMPLE_RATE,
            duration_seconds: 12.0,
            peak_count: 4,
            anchors: vec![(100, 4.0), (101, 5.0), (200, 1.0), (201, 2.0)],
            anchor_lease: None,
        };
        let mag_query = Fingerprint {
            sample_rate: ANALYSIS_SAMPLE_RATE,
            duration_seconds: 12.0,
            peak_count: 4,
            anchors: vec![
                // -1.0s (2 votes)
                (100, 3.0),
                (101, 4.0),
                // +3.0s (2 votes)
                (200, 4.0),
                (201, 5.0),
            ],
            anchor_lease: None,
        };
        for _ in 0..32 {
            let res = align(&mag_query, &mag_ref, 0);
            assert_eq!(res.offset_seconds, -1.0, "smaller |offset| beats larger |offset|");
        }
    }

    #[test]
    fn parallel_single_file_and_candidate_alignment_match_serial_across_worker_counts() {
        let _budget_guard = crate::memory_budget::SharedBudgetTestGuard::lock();
        let dir = test_dir("parallel-single-and-align");
        let samples_44k = tone_signal(44_100, 8);
        let wav_path = dir.join("single-44k.wav");
        write_pcm16_wav(&wav_path, 44_100, &samples_44k);

        // 1. Streaming WAV + chunked sinc resampling matches full-buffer resample_f32 bit-for-bit.
        let policy = active_policy();
        let mut settings_1 = MatchSettings::default();
        settings_1.workers = 1;
        settings_1.analysis_sample_rate = 16_000;
        let serial = fingerprint_file(&wav_path, &settings_1)
            .expect("serial single-file fingerprint succeeds");
        let fp_serial = serial.tracks[&1].as_ref().unwrap();

        // Compare against explicit full-buffer resample_f32 + serial fingerprint_sound_budgeted.
        let full = crate::audio_io::read_media(&wav_path).expect("read mono");
        let mono_full = mono_samples(&full.audio[0], &policy).unwrap();
        let sr_full = full.audio[0].sample_rate;
        let resampled_full = disc_library::audio_codecs::resample_f32(
            mono_full.as_slice(),
            1,
            sr_full,
            16_000,
        );
        let ref_config = AnalysisConfig::from_settings(&settings_1);
        let fp_ref = fingerprint_sound_budgeted(
            &resampled_full,
            16_000,
            &ref_config,
            1,
            true,
            &policy,
        )
        .expect("reference fingerprint succeeds");
        assert_eq!(fp_serial.peak_count, fp_ref.peak_count);
        assert_eq!(fp_serial.anchors, fp_ref.anchors);

        // 2. Single-file parallel workers (2, 4, 12, and auto=0) match serial bit-for-bit.
        for workers in [2usize, 4, 12, 0] {
            let mut s = MatchSettings::default();
            s.workers = workers;
            s.analysis_sample_rate = 16_000;
            let resolved = effective_worker_count(workers, &policy);
            if workers > 0 {
                assert_eq!(resolved, workers, "explicit worker count must not be clamped");
            }
            let parallel = fingerprint_file(&wav_path, &s)
                .expect("parallel single-file fingerprint succeeds");
            let fp_par = parallel.tracks[&1].as_ref().unwrap();
            assert_eq!(fp_par.peak_count, fp_serial.peak_count, "workers={workers}");
            assert_eq!(fp_par.anchors, fp_serial.anchors, "workers={workers}");
        }

        // 3. Multi-candidate alignment across worker counts (1, 2, 4, 12, 0) is identical.
        let base_16k = tone_signal(16_000, 8);
        let query_fp = fingerprint_sound(&base_16k, 16_000, 4096, 1024, 8);
        let mut candidates = Vec::new();
        for idx in 0..8usize {
            let sig = if idx % 2 == 0 {
                let offset = (idx / 2) * 8_000;
                base_16k[offset..].iter().map(|s| s * (0.3 + 0.1 * idx as f32)).collect::<Vec<f32>>()
            } else {
                noise_signal(16_000 * 6 + idx * 100)
            };
            let fp = fingerprint_sound(&sig, 16_000, 4096, 1024, 8);
            candidates.push((format!("candidate-{idx:02}.wav"), FingerprintTrack::Number(idx + 1), fp));
        }

        let mut serial_settings = MatchSettings::default();
        serial_settings.workers = 1;
        let serial_aligns =
            align_candidates_parallel(&query_fp, &candidates, &serial_settings, &policy)
                .expect("serial candidate alignment succeeds");
        for workers in [2usize, 4, 12, 0] {
            let mut par_settings = MatchSettings::default();
            par_settings.workers = workers;
            let par_aligns =
                align_candidates_parallel(&query_fp, &candidates, &par_settings, &policy)
                    .expect("parallel candidate alignment succeeds");
            assert_eq!(par_aligns.len(), serial_aligns.len());
            for (lhs, rhs) in serial_aligns.iter().zip(par_aligns.iter()) {
                assert_eq!(lhs.path, rhs.path, "workers={workers}");
                assert_eq!(lhs.audio_track, rhs.audio_track, "workers={workers}");
                assert_eq!(lhs.offset_seconds, rhs.offset_seconds, "workers={workers}");
                assert_eq!(lhs.overlap_seconds, rhs.overlap_seconds, "workers={workers}");
                assert_eq!(lhs.confidence_percent, rhs.confidence_percent, "workers={workers}");
                assert_eq!(lhs.agreements, rhs.agreements, "workers={workers}");
                assert_eq!(lhs.matched, rhs.matched, "workers={workers}");
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn analysis_sample_rate_is_configurable_and_enforces_index_compatibility() {
        let dir = test_dir("analysis-rate");
        let samples = tone_signal(44_100, 8);
        let gained: Vec<f32> = samples.iter().map(|s| s * 0.4).collect();
        let orig = dir.join("orig.wav");
        let copy = dir.join("copy.wav");
        let index = dir.join("index.jsonl");
        write_pcm16_wav(&orig, 44_100, &samples);
        write_pcm16_wav(&copy, 44_100, &gained);

        let scanned = operation(&json!({
            "action": "scan",
            "sources": [orig.to_string_lossy()],
            "index_path": index.to_string_lossy(),
            "analysis_sample_rate": 22_050,
        }))
        .expect("scan at 22050 Hz succeeds");
        assert_eq!(scanned["indexed"], json!(1));
        assert_eq!(scanned["analysis"]["analysis_sample_rate"], json!(22_050));

        let status_same = operation(&json!({
            "action": "status",
            "index_path": index.to_string_lossy(),
            "analysis_sample_rate": 22_050,
        }))
        .expect("status at 22050 Hz succeeds");
        assert_eq!(status_same["analysis_sample_rate"], json!(22_050));
        assert_eq!(status_same["compatible"], json!(true));

        let matched = operation(&json!({
            "action": "match",
            "source": copy.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "analysis_sample_rate": 22_050,
        }))
        .expect("match at 22050 Hz succeeds");
        assert_eq!(matched["matched"], json!(1));
        assert_eq!(matched["analysis"]["analysis_sample_rate"], json!(22_050));

        // Mismatched analysis_sample_rate refuses match cleanly.
        let mismatch = operation(&json!({
            "action": "match",
            "source": copy.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "analysis_sample_rate": 8_000,
        }))
        .expect_err("match at mismatched analysis_sample_rate must fail");
        assert!(
            mismatch.contains("incompatible") && mismatch.contains("analysis_sample_rate=22050"),
            "error explains analysis_sample_rate mismatch: {mismatch}"
        );

        // Reindex under 8000 Hz updates index and restores matching.
        let reindexed = operation(&json!({
            "action": "index",
            "index_path": index.to_string_lossy(),
            "analysis_sample_rate": 8_000,
            "reindex": true,
        }))
        .expect("reindex at 8000 Hz succeeds");
        assert_eq!(reindexed["reindexed"], json!(1));
        assert_eq!(reindexed["compatible"], json!(true));

        let matched_8k = operation(&json!({
            "action": "match",
            "source": copy.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "analysis_sample_rate": 8_000,
        }))
        .expect("match at 8000 Hz succeeds after reindex");
        assert_eq!(matched_8k["matched"], json!(1));
        assert_eq!(matched_8k["analysis"]["analysis_sample_rate"], json!(8_000));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_budget_admits_streams_and_enforces_standard_vs_yolo() {
        use crate::memory_budget::{
            enter_local_config, shared_ledger, BudgetConfig, Ceiling, ResourceMode,
            SharedBudgetTestGuard,
        };

        // Follow memory_budget.rs lock hierarchy: test_env_lock BEFORE SharedBudgetTestGuard.
        let _env_lock = crate::overrides::test_env_lock();
        let _budget_guard = SharedBudgetTestGuard::lock();
        let dir = test_dir("memory-budget");
        // Write a 24-second 48 kHz mono 16-bit WAV (~2.30 MB on disk; decoded
        // f32 PCM would be ~4.61 MB plus ~1.54 MB resampled = ~6.15 MB if
        // materialized all at once).
        let samples = tone_signal(48_000, 24);
        let wav = dir.join("long-48k.wav");
        write_pcm16_wav(&wav, 48_000, &samples);

        // 1. Standard mode with ceiling smaller than the minimum FFT scratch refuses cleanly.
        {
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(16 * 1024),
                reserve: Some(0),
            });
            let err = operation(&json!({
                "action": "fingerprint",
                "source": wav.to_string_lossy(),
            }))
            .expect_err("tiny Standard ceiling must refuse fingerprint");
            assert!(
                err.contains("resident memory") || err.contains("memory budget"),
                "budget error explains memory limit: {err}"
            );
        }

        // 2. Standard mode with a 2.0 MB streaming headroom (< 6.15 MB full
        //    materialized decoded + resampled buffers) succeeds via WAV streaming
        //    and bounded chunk processing.
        {
            let baseline_resident = shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .status()
                .resident_system;
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(baseline_resident.saturating_add(2_000_000)),
                reserve: Some(0),
            });
            let streamed = operation(&json!({
                "action": "fingerprint",
                "source": wav.to_string_lossy(),
                "workers": 2,
            }))
            .expect("streaming WAV fingerprint fits inside 2.0 MB Standard headroom");
            assert!(streamed["hash_count"].as_u64().unwrap_or(0) > 100);
        }

        // 3. YOLO mode lifts software memory ceilings even when ceiling_bytes is tiny.
        {
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Yolo,
                ceiling: Ceiling::Bytes(16 * 1024),
                reserve: Some(0),
            });
            let yolo_fp = operation(&json!({
                "action": "fingerprint",
                "source": wav.to_string_lossy(),
            }))
            .expect("YOLO mode lifts software memory ceiling");
            assert!(yolo_fp["hash_count"].as_u64().unwrap_or(0) > 100);
            assert_eq!(
                effective_worker_count(0, &active_policy()),
                crate::memory_budget::host_cpu_cores(),
                "YOLO with workers=0 uses all available cores"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn windows_junction_reparse_buffer_encodes_native_mount_point() {
        assert_eq!(
            normalize_junction_target_names("C:/Users/test/doomed-target"),
            (
                r"\??\C:\Users\test\doomed-target".to_owned(),
                r"C:\Users\test\doomed-target".to_owned(),
            )
        );
        assert_eq!(
            normalize_junction_target_names(r"\\?\C:\Users\test\doomed-target"),
            (
                r"\??\C:\Users\test\doomed-target".to_owned(),
                r"C:\Users\test\doomed-target".to_owned(),
            )
        );
        assert_eq!(
            normalize_junction_target_names(r"\\?\UNC\server\share\dir"),
            (
                r"\??\UNC\server\share\dir".to_owned(),
                r"\\server\share\dir".to_owned(),
            )
        );

        let buf = build_mount_point_reparse_buffer("C:/tmp/doomed");
        let tag = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let data_len = u16::from_le_bytes([buf[4], buf[5]]) as usize;
        let reserved = u16::from_le_bytes([buf[6], buf[7]]);
        let sub_off = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        let sub_len = u16::from_le_bytes([buf[10], buf[11]]) as usize;
        let print_off = u16::from_le_bytes([buf[12], buf[13]]) as usize;
        let print_len = u16::from_le_bytes([buf[14], buf[15]]) as usize;

        assert_eq!(tag, 0xA000_0003);
        assert_eq!(reserved, 0);
        assert_eq!(buf.len(), 8 + data_len);
        assert_eq!(sub_off, 0);
        assert_eq!(print_off, sub_len + 2);
        assert_eq!(data_len, 8 + sub_len + 2 + print_len + 2);

        let path_buf = &buf[16..];
        let decode_u16 = |slice: &[u8]| -> String {
            let units: Vec<u16> = slice
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16(&units).unwrap()
        };
        assert_eq!(
            decode_u16(&path_buf[sub_off..sub_off + sub_len]),
            r"\??\C:\tmp\doomed"
        );
        assert_eq!(&path_buf[sub_off + sub_len..sub_off + sub_len + 2], &[0, 0]);
        assert_eq!(
            decode_u16(&path_buf[print_off..print_off + print_len]),
            r"C:\tmp\doomed"
        );
        assert_eq!(
            &path_buf[print_off + print_len..print_off + print_len + 2],
            &[0, 0]
        );
    }

    #[test]
    fn all_eleven_exposed_parameters_validate_and_govern_runtime_behavior() {
        let _budget_guard = crate::memory_budget::SharedBudgetTestGuard::lock();

        // 1. Standalone default validation for all 11 newly exposed parameters.
        for (field, valid, invalid) in [
            ("min_freq_hz", json!(120.0), json!(-1.0)),
            ("max_freq_fraction", json!(0.75), json!(0.0)),
            ("max_freq_fraction", json!(1.0), json!(1.05)),
            ("relative_floor", json!(0.0), json!(-0.1)),
            ("frame_dynamic_floor", json!(0.0), json!(-0.01)),
            ("frame_dynamic_floor", json!(0.05), json!(1.2)),
            ("peak_neighbours", json!(4), json!(0)),
            ("floor_window_bins", json!(8), json!(0)),
            ("pair_frame_distances", json!([1, 3, 6]), json!([])),
            ("pair_frame_distances", json!("1, 3, 6"), json!("0,2")),
            ("max_pair_frame_distance", json!(0), json!(-1)),
            ("frequency_bins_per_bucket", json!(16), json!(0)),
            ("hash_dt_hz", json!(32.0), json!(0.0)),
            ("offset_hz", json!(32.0), json!(0.0)),
        ] {
            assert!(
                validate_default_field(field, valid.clone()).is_ok(),
                "{field}={valid} must be accepted"
            );
            assert!(
                validate_default_field(field, invalid.clone()).is_err(),
                "{field}={invalid} must be rejected"
            );
        }

        // Cross-field policy check: pair_frame_distances with no entry <= max_pair_frame_distance fails.
        let incompatible_pair_err = validate_policy(&json!({
            "action": "status",
            "pair_frame_distances": [6, 8],
            "max_pair_frame_distance": 4,
        }))
        .expect_err("distances all above max_pair_frame_distance must be refused");
        assert!(incompatible_pair_err.contains("max_pair_frame_distance"));
        assert!(validate_policy(&json!({
            "action": "status",
            "pair_frame_distances": [6, 8],
            "max_pair_frame_distance": 0,
        }))
        .is_ok());

        // 2. Build a controlled multi-tone signal with low, mid, close-spaced, quiet,
        //    and high-frequency tones plus gentle broadband noise so each parameter
        //    measurably governs peak selection, hashing, or alignment.
        let sr = ANALYSIS_SAMPLE_RATE;
        let len = sr as usize * 6;
        let mut signal = vec![0.0f32; len];
        let noise = noise_signal(len);
        // 120 Hz (low), 500 Hz + 516 Hz (4 bins apart at 16k/4096 = 3.90625 Hz/bin),
        // 1200 Hz (strong), 2400 Hz (quiet: 0.015), 5500 Hz (high: 0.6875 * Nyquist).
        let tones: [(f64, f64); 6] = [
            (120.0, 0.35),
            (500.0, 0.45),
            (516.0, 0.38),
            (1200.0, 0.55),
            (2400.0, 0.015),
            (5500.0, 0.40),
        ];
        for (i, slot) in signal.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            let mut acc = f64::from(noise[i]) * 0.004;
            for &(hz, amp) in &tones {
                acc += (std::f64::consts::TAU * hz * t).sin() * amp;
            }
            *slot = acc as f32;
        }

        let mut base_cfg = AnalysisConfig::default();
        base_cfg.max_peaks_per_frame = 0;
        let fp_base = fingerprint_sound_with_config(&signal, &base_cfg);
        assert!(fp_base.peak_count > 0 && !fp_base.anchors.is_empty());

        // min_freq_hz: raising above 600 Hz removes 120/500/516 Hz peaks.
        let mut cfg_min_freq = base_cfg.clone();
        cfg_min_freq.min_freq_hz = 600.0;
        let fp_min_freq = fingerprint_sound_with_config(&signal, &cfg_min_freq);
        assert!(
            fp_min_freq.peak_count < fp_base.peak_count,
            "raising min_freq_hz must drop low-frequency peaks: {} vs {}",
            fp_min_freq.peak_count,
            fp_base.peak_count
        );
        assert_ne!(fp_min_freq.anchors, fp_base.anchors);

        // max_freq_fraction: lowering to 0.50 (4000 Hz at 16 kHz) drops the 5500 Hz peak.
        let mut cfg_max_frac = base_cfg.clone();
        cfg_max_frac.max_freq_fraction = 0.50;
        let fp_max_frac = fingerprint_sound_with_config(&signal, &cfg_max_frac);
        assert!(
            fp_max_frac.peak_count < fp_base.peak_count,
            "lowering max_freq_fraction must drop high-frequency peaks: {} vs {}",
            fp_max_frac.peak_count,
            fp_base.peak_count
        );
        assert_ne!(fp_max_frac.anchors, fp_base.anchors);

        // relative_floor: raising sharply removes weaker peaks near the local floor.
        let mut cfg_rel_floor = base_cfg.clone();
        cfg_rel_floor.relative_floor = 8.0;
        let fp_rel_floor = fingerprint_sound_with_config(&signal, &cfg_rel_floor);
        assert!(
            fp_rel_floor.peak_count < fp_base.peak_count,
            "raising relative_floor must prune weaker peaks: {} vs {}",
            fp_rel_floor.peak_count,
            fp_base.peak_count
        );

        // frame_dynamic_floor: 0.0 retains faint peaks while 0.5 retains only the loudest tone.
        let mut cfg_dyn_zero = base_cfg.clone();
        cfg_dyn_zero.frame_dynamic_floor = 0.0;
        cfg_dyn_zero.max_peaks_per_frame = 0;
        let mut cfg_dyn_strict = cfg_dyn_zero.clone();
        cfg_dyn_strict.frame_dynamic_floor = 0.5;
        let fp_dyn_zero = fingerprint_sound_with_config(&signal, &cfg_dyn_zero);
        let fp_dyn_strict = fingerprint_sound_with_config(&signal, &cfg_dyn_strict);
        assert!(
            fp_dyn_strict.peak_count < fp_dyn_zero.peak_count,
            "higher frame_dynamic_floor must retain fewer peaks: {} vs {}",
            fp_dyn_strict.peak_count,
            fp_dyn_zero.peak_count
        );

        // peak_neighbours: increasing from 1 to 10 suppresses the adjacent 516 Hz peak (4 bins from 500 Hz).
        let mut cfg_nb_small = base_cfg.clone();
        cfg_nb_small.peak_neighbours = 1;
        cfg_nb_small.max_peaks_per_frame = 0;
        let mut cfg_nb_wide = cfg_nb_small.clone();
        cfg_nb_wide.peak_neighbours = 10;
        let fp_nb_small = fingerprint_sound_with_config(&signal, &cfg_nb_small);
        let fp_nb_wide = fingerprint_sound_with_config(&signal, &cfg_nb_wide);
        assert!(
            fp_nb_wide.peak_count < fp_nb_small.peak_count,
            "wider peak_neighbours must suppress close peaks: {} vs {}",
            fp_nb_wide.peak_count,
            fp_nb_small.peak_count
        );

        // floor_window_bins: a narrow window around the 500/516 Hz pair raises its local floor
        // relative to a wide window, changing peak selection under a moderate relative_floor.
        let mut cfg_fw_narrow = base_cfg.clone();
        cfg_fw_narrow.relative_floor = 2.2;
        cfg_fw_narrow.floor_window_bins = 2;
        cfg_fw_narrow.max_peaks_per_frame = 0;
        let mut cfg_fw_wide = cfg_fw_narrow.clone();
        cfg_fw_wide.floor_window_bins = 64;
        let fp_fw_narrow = fingerprint_sound_with_config(&signal, &cfg_fw_narrow);
        let fp_fw_wide = fingerprint_sound_with_config(&signal, &cfg_fw_wide);
        assert_ne!(
            fp_fw_narrow.peak_count, fp_fw_wide.peak_count,
            "changing floor_window_bins must change peak selection"
        );

        // pair_frame_distances and max_pair_frame_distance:
        // - Lowering max_pair_frame_distance from 4 to 1 leaves only distance 1 (~1/3 the anchors).
        let mut cfg_max_pair_1 = base_cfg.clone();
        cfg_max_pair_1.max_pair_frame_distance = 1;
        let fp_max_pair_1 = fingerprint_sound_with_config(&signal, &cfg_max_pair_1);
        assert!(
            fp_max_pair_1.anchors.len() < fp_base.anchors.len() / 2,
            "max_pair_frame_distance=1 must drop distances > 1: {} vs {}",
            fp_max_pair_1.anchors.len(),
            fp_base.anchors.len()
        );
        // - Adding distances [1, 2, 4, 6] with max_pair_frame_distance=0 increases anchor count.
        let mut cfg_more_pairs = base_cfg.clone();
        cfg_more_pairs.pair_frame_distances = vec![1, 2, 4, 6];
        cfg_more_pairs.max_pair_frame_distance = 0;
        let fp_more_pairs = fingerprint_sound_with_config(&signal, &cfg_more_pairs);
        assert!(
            fp_more_pairs.anchors.len() > fp_base.anchors.len(),
            "adding pair distance 6 with unlimited max_pair_frame_distance must emit more anchors: {} vs {}",
            fp_more_pairs.anchors.len(),
            fp_base.anchors.len()
        );

        // frequency_bins_per_bucket: finer bucketing (4 vs 32) changes packed frequency hashes.
        let mut cfg_fine_bucket = base_cfg.clone();
        cfg_fine_bucket.frequency_bins_per_bucket = 4;
        let fp_fine_bucket = fingerprint_sound_with_config(&signal, &cfg_fine_bucket);
        assert_ne!(
            fp_fine_bucket.anchors, fp_base.anchors,
            "changing frequency_bins_per_bucket must change anchor hashes"
        );

        // hash_dt_hz: finer time-distance grid (64 Hz vs 16 Hz) changes packed dt_bucket bits.
        let mut cfg_dt = base_cfg.clone();
        cfg_dt.hash_dt_hz = 64.0;
        let fp_dt = fingerprint_sound_with_config(&signal, &cfg_dt);
        assert_ne!(
            fp_dt.anchors, fp_base.anchors,
            "changing hash_dt_hz must change packed dt buckets"
        );

        // offset_hz: coarse voting grid (2 Hz -> 0.5s steps) quantizes a 0.30s shift to 0.5s,
        // while fine voting grid (100 Hz -> 0.01s steps) recovers 0.30s exactly.
        let ref_fp = Fingerprint {
            sample_rate: sr,
            duration_seconds: 10.0,
            peak_count: 5,
            anchors: (0..5).map(|i| (100 + i as u64, 1.0 + i as f64)).collect(),
            anchor_lease: None,
        };
        let qry_fp = Fingerprint {
            sample_rate: sr,
            duration_seconds: 10.0,
            peak_count: 5,
            anchors: (0..5).map(|i| (100 + i as u64, 1.30 + i as f64)).collect(),
            anchor_lease: None,
        };
        let coarse_align = align_with_offset_hz(&qry_fp, &ref_fp, 8, 2.0);
        let fine_align = align_with_offset_hz(&qry_fp, &ref_fp, 8, 100.0);
        assert!((coarse_align.offset_seconds - 0.5).abs() < 1e-6);
        assert!((fine_align.offset_seconds - 0.30).abs() < 1e-6);

        // 3. Index compatibility check for every one of the 10 analysis-affecting
        //    parameters, while offset_hz stays freely adjustable at match time.
        let dir = test_dir("all-11-params");
        let match_signal = tone_signal(sr, 10);
        let orig_wav = dir.join("orig.wav");
        let copy_wav = dir.join("copy.wav");
        let index = dir.join("index.jsonl");
        write_pcm16_wav(&orig_wav, sr, &match_signal);
        let scaled: Vec<f32> = match_signal.iter().map(|s| s * 0.4).collect();
        write_pcm16_wav(&copy_wav, sr, &scaled);

        let scanned = operation(&json!({
            "action": "scan",
            "sources": [orig_wav.to_string_lossy()],
            "index_path": index.to_string_lossy(),
        }))
        .expect("default scan succeeds");
        assert_eq!(scanned["indexed"], json!(1));

        // Varying offset_hz alone does NOT invalidate the index.
        let matched_offset = operation(&json!({
            "action": "match",
            "source": copy_wav.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "offset_hz": 32.0,
        }))
        .expect("offset_hz change remains compatible with existing index");
        assert_eq!(matched_offset["matched"], json!(1));
        assert_eq!(matched_offset["offset_hz"], json!(32.0));

        // Varying ANY of the 10 analysis parameters triggers an incompatibility refusal.
        for change in [
            json!({"min_freq_hz": 120.0}),
            json!({"max_freq_fraction": 0.75}),
            json!({"relative_floor": 0.5}),
            json!({"frame_dynamic_floor": 0.005}),
            json!({"peak_neighbours": 3}),
            json!({"floor_window_bins": 12}),
            json!({"pair_frame_distances": "1,3"}),
            json!({"max_pair_frame_distance": 2}),
            json!({"frequency_bins_per_bucket": 16}),
            json!({"hash_dt_hz": 32.0}),
        ] {
            let mut req = json!({
                "action": "match",
                "source": copy_wav.to_string_lossy(),
                "index_path": index.to_string_lossy(),
            });
            for (k, v) in change.as_object().unwrap() {
                req[k] = v.clone();
            }
            let err = operation(&req)
                .expect_err(&format!("changing {change} must detect index incompatibility"));
            assert!(
                err.contains("incompatible") && err.contains("reindex"),
                "incompatibility error for {change}: {err}"
            );
        }

        // Reindexing under custom values of all 10 analysis parameters succeeds and matches.
        let reindexed = operation(&json!({
            "action": "index",
            "index_path": index.to_string_lossy(),
            "reindex": true,
            "min_freq_hz": 100.0,
            "max_freq_fraction": 0.85,
            "relative_floor": 0.25,
            "frame_dynamic_floor": 0.002,
            "peak_neighbours": 3,
            "floor_window_bins": 12,
            "pair_frame_distances": "1, 2, 5",
            "max_pair_frame_distance": 0,
            "frequency_bins_per_bucket": 16,
            "hash_dt_hz": 32.0,
        }))
        .expect("reindex with custom parameters succeeds");
        assert_eq!(reindexed["reindexed"], json!(1));
        assert_eq!(reindexed["compatible"], json!(true));

        let matched_custom = operation(&json!({
            "action": "match",
            "source": copy_wav.to_string_lossy(),
            "index_path": index.to_string_lossy(),
            "min_freq_hz": 100.0,
            "max_freq_fraction": 0.85,
            "relative_floor": 0.25,
            "frame_dynamic_floor": 0.002,
            "peak_neighbours": 3,
            "floor_window_bins": 12,
            "pair_frame_distances": [1, 2, 5],
            "max_pair_frame_distance": 0,
            "frequency_bins_per_bucket": 16,
            "hash_dt_hz": 32.0,
            "offset_hz": 128.0,
        }))
        .expect("match with matching custom parameters succeeds");
        assert_eq!(matched_custom["matched"], json!(1));
        assert_eq!(matched_custom["offset_hz"], json!(128.0));
        assert_eq!(
            matched_custom["analysis"]["pair_frame_distances"],
            json!([1, 2, 5])
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
