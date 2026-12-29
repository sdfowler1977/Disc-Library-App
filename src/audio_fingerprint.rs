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

use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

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

/// The fixed analysis rate every fingerprint is computed at. Each file is
/// resampled to it before the transform, so a copy of one performance placed
/// in another container or at another sample rate still lands on the same
/// frequency bins and the same time buckets.
pub const ANALYSIS_SAMPLE_RATE: u32 = 16_000;

/// The fields a saved operation default may carry. The request-specific
/// fields (the action, the sources and the query) travel with the request.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "threshold_percent",
    "min_match_seconds",
    "index_path",
    "fft_size",
    "hop_samples",
    "max_peaks_per_frame",
    "max_times_per_hash",
    "workers",
    "recursive",
];

/// The file names the product's own decoders accept, so a folder scan never
/// spends a worker on a document it cannot decode.
const INPUT_EXTENSIONS: &[&str] = &[
    "wav", "wave", "flac", "alac", "m4a", "m4b", "mp3", "mp2", "aac", "ac3", "aif", "aiff",
    "aifc", "ogg", "oga", "opus", "mp4", "m4v", "mkv", "mka", "mov",
];

/// The lowest frequency the peak picker listens to: rumble and DC leakage
/// carry no identity.
const MIN_FREQ_HZ: f64 = 70.0;
/// The highest frequency the peak picker listens to, as a fraction of the
/// Nyquist rate, so the top octave of anti-alias rolloff is skipped.
const MAX_FREQ_FRACTION: f64 = 0.92;
/// A peak must stand this far above the local average magnitude to count.
/// The floor is relative, which is what makes the fingerprint gain-invariant.
const RELATIVE_FLOOR: f64 = 0.30;
/// The half-width of the local-maximum neighbourhood and of the local
/// average, in bins.
const PEAK_NEIGHBOURS: usize = 2;
const FLOOR_WINDOW_BINS: usize = 16;
/// How many frames ahead each peak is paired, and the frame distances the
/// pairing uses. A constant frame distance keeps the time distance in the
/// hash stable across copies.
const PAIR_FRAME_DISTANCES: [usize; 3] = [1, 2, 4];
/// How many spectral bins one frequency bucket spans. A lossy re-encode or a
/// second resampling can land the same peak a bin or two away from where the
/// source placed it; a bucket wide enough to absorb that keeps the hash
/// stable, while the pitches that must be told apart sit many buckets apart,
/// so distinct tones never share one.
const FREQUENCY_BINS_PER_BUCKET: usize = 32;
/// The time-distance grid inside a hash: one step per 1/16 of a second.
const HASH_DT_HZ: f64 = 16.0;
/// The offset grid matching votes on: one step per 1/64 of a second.
const OFFSET_HZ: f64 = 64.0;

// ---------------------------------------------------------------------------
// The operation settings
// ---------------------------------------------------------------------------

/// The analysis parameters that determine the hashes stored inside an index
/// record. Two fingerprints are only comparable when they share the same
/// analysis configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnalysisConfig {
    pub analysis_sample_rate: u32,
    pub fft_size: usize,
    pub hop_samples: usize,
    pub max_peaks_per_frame: usize,
}

impl AnalysisConfig {
    pub fn from_settings(settings: &MatchSettings) -> Self {
        Self {
            analysis_sample_rate: ANALYSIS_SAMPLE_RATE,
            fft_size: settings.fft_size,
            hop_samples: settings.hop_samples,
            max_peaks_per_frame: settings.max_peaks_per_frame,
        }
    }

    fn to_json(self) -> Value {
        json!({
            "analysis_sample_rate": self.analysis_sample_rate,
            "fft_size": self.fft_size,
            "hop_samples": self.hop_samples,
            "max_peaks_per_frame": self.max_peaks_per_frame,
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
        Ok(Self {
            analysis_sample_rate: sample_rate_raw as u32,
            fft_size,
            hop_samples: hop_raw as usize,
            max_peaks_per_frame: peaks_raw as usize,
        })
    }

    fn describe(self) -> String {
        let peaks = if self.max_peaks_per_frame == 0 {
            "unlimited".to_owned()
        } else {
            self.max_peaks_per_frame.to_string()
        };
        format!(
            "analysis_sample_rate={}, fft_size={}, hop_samples={}, max_peaks_per_frame={}",
            self.analysis_sample_rate, self.fft_size, self.hop_samples, peaks
        )
    }
}

/// The runtime settings one matching session runs at. Every operational
/// parameter is user-configurable through the CLI, the served RPC and the
/// UI; nothing here is a ceiling the program invented.
#[derive(Clone)]
pub struct MatchSettings {
    pub threshold_percent: f64,
    pub min_match_seconds: f64,
    pub index_path: PathBuf,
    pub fft_size: usize,
    pub hop_samples: usize,
    pub max_peaks_per_frame: usize,
    pub max_times_per_hash: usize,
    pub workers: usize,
    pub recursive: bool,
}

impl Default for MatchSettings {
    fn default() -> Self {
        Self {
            threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            min_match_seconds: DEFAULT_MIN_MATCH_SECONDS,
            index_path: default_index_path(),
            fft_size: DEFAULT_FFT_SIZE as usize,
            hop_samples: DEFAULT_HOP_SAMPLES as usize,
            max_peaks_per_frame: DEFAULT_MAX_PEAKS_PER_FRAME as usize,
            max_times_per_hash: DEFAULT_MAX_TIMES_PER_HASH as usize,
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
    let mut fields = Map::new();
    fields.insert(field.to_owned(), value.clone());
    match field {
        "threshold_percent"
        | "min_match_seconds"
        | "fft_size"
        | "hop_samples"
        | "max_peaks_per_frame"
        | "max_times_per_hash"
        | "workers" => {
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
    let mut allowed = vec![
        "action".to_owned(),
        "threshold_percent".to_owned(),
        "min_match_seconds".to_owned(),
        "index_path".to_owned(),
        "fft_size".to_owned(),
        "hop_samples".to_owned(),
        "max_peaks_per_frame".to_owned(),
        "max_times_per_hash".to_owned(),
        "workers".to_owned(),
        "recursive".to_owned(),
    ];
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
}

/// Normalize one spectral bin onto a fixed 0..65535 grid against the Nyquist
/// rate, so the same pitch lands in the same bucket at any sample rate. The
/// bin is first grouped into buckets of FREQUENCY_BINS_PER_BUCKET bins, so a
/// peak that a re-encode or a resample lands a bin or two off still hashes
/// to the same value.
fn normalized_bin(bin: usize, half_bins: usize) -> u64 {
    let buckets = (half_bins / FREQUENCY_BINS_PER_BUCKET).max(1);
    let bucket = (bin / FREQUENCY_BINS_PER_BUCKET).min(buckets.saturating_sub(1));
    let value = (bucket as u64) * 65_535 / buckets as u64;
    value.min(65_535)
}

/// Pack one anchor pair into a hash below 2^48, which an f64 JSON number
/// carries without losing a single unit.
fn pack_hash(f1: u64, f2: u64, dt_bucket: u64) -> u64 {
    (f1 << 32) | (f2 << 16) | dt_bucket.min(65_535)
}

/// The spectral peaks of one magnitude spectrum: local maxima that stand
/// above a relative floor, strongest first. When `max_peaks_per_frame` is
/// zero, every qualifying peak is retained without truncation.
fn frame_peaks(
    mag: &[f64],
    sample_rate: u32,
    fft_size: usize,
    max_peaks_per_frame: usize,
) -> Vec<(usize, f64)> {
    let half = mag.len() / 2;
    let hz_per_bin = sample_rate as f64 / fft_size as f64;
    let lo = ((MIN_FREQ_HZ / hz_per_bin).ceil() as usize).clamp(2, half.saturating_sub(4));
    let hi = ((sample_rate as f64 * MAX_FREQ_FRACTION / hz_per_bin).floor() as usize)
        .clamp(lo + 1, half - 2);
    let mut peaks: Vec<(usize, f64)> = Vec::new();
    for bin in lo..=hi {
        let value = mag[bin];
        if value <= 0.0 {
            continue;
        }
        let from = bin.saturating_sub(PEAK_NEIGHBOURS);
        let to = (bin + PEAK_NEIGHBOURS).min(mag.len() - 1);
        if mag[from..=to].iter().any(|&other| other > value) {
            continue;
        }
        let floor_from = bin.saturating_sub(FLOOR_WINDOW_BINS);
        let floor_to = (bin + FLOOR_WINDOW_BINS).min(mag.len() - 1);
        let floor: f64 = mag[floor_from..=floor_to].iter().sum::<f64>()
            / (floor_to - floor_from + 1) as f64;
        if value > RELATIVE_FLOOR * floor {
            peaks.push((bin, value));
        }
    }
    peaks.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    if max_peaks_per_frame > 0 {
        peaks.truncate(max_peaks_per_frame);
    }
    peaks
}

/// Compute the fingerprint of one mono channel at its input sample rate.
pub fn fingerprint_sound(
    samples: &[f32],
    sample_rate: u32,
    fft_size: usize,
    hop: usize,
    max_peaks_per_frame: usize,
) -> Fingerprint {
    let duration = if sample_rate == 0 {
        0.0
    } else {
        samples.len() as f64 / sample_rate as f64
    };
    let window = hann_window(fft_size);
    let mut re = vec![0.0f64; fft_size];
    let mut im = vec![0.0f64; fft_size];
    let half_bins = fft_size / 2;
    let frame_time = hop as f64 / sample_rate as f64;
    // The peaks of every frame, kept so the pairing step can reach forward.
    let mut frames: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut peak_count = 0usize;
    let mut start = 0usize;
    while start + fft_size <= samples.len() {
        for (slot, sample) in samples[start..start + fft_size].iter().enumerate() {
            re[slot] = f64::from(*sample) * window[slot];
            im[slot] = 0.0;
        }
        fft(&mut re, &mut im);
        let mag: Vec<f64> = re
            .iter()
            .zip(im.iter())
            .map(|(r, i)| (r * r + i * i).sqrt())
            .collect();
        let peaks = frame_peaks(&mag, sample_rate, fft_size, max_peaks_per_frame);
        peak_count += peaks.len();
        frames.push(peaks);
        start += hop;
    }
    // Pair every peak with the strongest peak the given frame distances
    // ahead, and hash the normalized frequencies with the quantized time
    // distance between them.
    let mut anchors: Vec<(u64, f64)> = Vec::with_capacity(frames.len() * PAIR_FRAME_DISTANCES.len());
    for (frame_index, peaks) in frames.iter().enumerate() {
        let anchor_time = frame_index as f64 * frame_time;
        for &(bin1, _) in peaks {
            for distance in PAIR_FRAME_DISTANCES {
                let Some(partner_frame) = frames.get(frame_index + distance) else {
                    continue;
                };
                let Some(&(bin2, _)) = partner_frame.first() else {
                    continue;
                };
                let dt_bucket =
                    (distance as f64 * frame_time * HASH_DT_HZ).round() as u64;
                anchors.push((
                    pack_hash(
                        normalized_bin(bin1, half_bins),
                        normalized_bin(bin2, half_bins),
                        dt_bucket,
                    ),
                    anchor_time,
                ));
            }
        }
    }
    Fingerprint {
        sample_rate,
        duration_seconds: duration,
        peak_count,
        anchors,
    }
}

/// The primary sound track of any supported audio or media file, mixed down
/// to one mono channel.
fn read_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let program = crate::audio_io::read_media(path)?;
    let track = program
        .audio
        .into_iter()
        .next()
        .ok_or_else(|| format!("{}: no audio track found", path.display()))?;
    let channels = track.channels.max(1);
    let mut samples = Vec::with_capacity(track.samples.len() / channels);
    for block in track.samples.chunks(channels) {
        let mut mean = 0.0f32;
        for sample in block {
            mean += *sample;
        }
        samples.push(mean / channels as f32);
    }
    Ok((samples, track.sample_rate))
}

/// Compute the fingerprint of one file. The audio is resampled to the fixed
/// analysis rate before the transform so copies of one performance placed at
/// another sample rate still share their hashes; the report keeps the file's
/// own sample rate.
fn fingerprint_file(
    path: &Path,
    settings: &MatchSettings,
) -> Result<(Fingerprint, PathBuf), String> {
    let (samples, sample_rate) = read_mono(path)?;
    if samples.is_empty() {
        return Err(format!("{}: the audio track is empty", path.display()));
    }
    let analysis =
        disc_library::audio_codecs::resample_f32(&samples, 1, sample_rate, ANALYSIS_SAMPLE_RATE);
    let mut fingerprint = fingerprint_sound(
        &analysis,
        ANALYSIS_SAMPLE_RATE,
        settings.fft_size,
        settings.hop_samples,
        settings.max_peaks_per_frame,
    );
    fingerprint.sample_rate = sample_rate;
    if fingerprint.anchors.is_empty() {
        return Err(format!(
            "{}: no spectral peaks found to fingerprint",
            path.display()
        ));
    }
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Ok((fingerprint, canonical))
}

// ---------------------------------------------------------------------------
// The persistent index
// ---------------------------------------------------------------------------

/// One stored fingerprint, keyed by the absolute path it was computed from.
struct IndexRecord {
    path: PathBuf,
    sample_rate: u32,
    duration_seconds: f64,
    peak_count: usize,
    analysis_config: Option<AnalysisConfig>,
    fingerprint: Fingerprint,
}

impl IndexRecord {
    fn to_json(&self) -> Value {
        let mut entry = json!({
            "format": FORMAT_MARKER,
            "path": self.path.to_string_lossy(),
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
        if let Some(config) = self.analysis_config {
            entry["analysis"] = config.to_json();
        }
        entry
    }

    fn from_json(value: &Value) -> Result<IndexRecord, String> {
        if value["format"].as_str() != Some(FORMAT_MARKER) {
            return Err("the record does not carry the fingerprint marker".into());
        }
        let path = value["path"]
            .as_str()
            .ok_or("the record carries no path")?;
        let sample_rate = value["sample_rate"].as_u64().unwrap_or(0) as u32;
        let duration_seconds = value["duration_seconds"].as_f64().unwrap_or(0.0);
        let peak_count = value["peak_count"].as_u64().unwrap_or(0) as usize;
        let analysis_config = match value.get("analysis") {
            None | Some(Value::Null) => None,
            Some(raw) => Some(AnalysisConfig::from_json(raw)?),
        };
        let entries = value["fingerprints"].as_array().ok_or("the record carries no fingerprints")?;
        let mut anchors = Vec::with_capacity(entries.len());
        for entry in entries {
            let pair = entry.as_array().filter(|p| p.len() == 2).ok_or("a fingerprint entry is not a pair")?;
            let hash = pair[0].as_u64().ok_or("a fingerprint hash is not a whole number")?;
            let time = pair[1].as_f64().ok_or("a fingerprint time is not a number")?;
            anchors.push((hash, time));
        }
        Ok(IndexRecord {
            path: PathBuf::from(path),
            sample_rate,
            duration_seconds,
            peak_count,
            analysis_config,
            fingerprint: Fingerprint {
                sample_rate,
                duration_seconds,
                peak_count,
                anchors,
            },
        })
    }
}

/// Summarize the analysis configuration shared by every record in an index,
/// or `Null` when the index is empty, legacy, or mixed.
fn index_analysis_summary(records: &[IndexRecord]) -> Value {
    let Some(first) = records.first().and_then(|record| record.analysis_config) else {
        return Value::Null;
    };
    if records.iter().all(|record| record.analysis_config == Some(first)) {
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
    expected: AnalysisConfig,
) -> Option<String> {
    let incompatible: Vec<Option<AnalysisConfig>> = records
        .iter()
        .filter(|record| record.analysis_config != Some(expected))
        .map(|record| record.analysis_config)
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

/// The records of one index file. A corrupt line is skipped and counted so
/// one damaged entry never costs the whole index.
fn read_index(path: &Path) -> Result<(Vec<IndexRecord>, usize), String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(fault) if fault.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(fault) => return Err(format!("{}: {fault}", path.display())),
    };
    let mut records = Vec::new();
    let mut skipped = 0usize;
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        match serde_json::from_str::<Value>(line)
            .map_err(|fault| fault.to_string())
            .and_then(|value| IndexRecord::from_json(&value))
        {
            Ok(record) => records.push(record),
            Err(_) => skipped += 1,
        }
    }
    Ok((records, skipped))
}

/// Replace the index file in one step: the whole document is written beside
/// it and renamed over the old one, so an interrupted write never leaves a
/// half index behind.
fn write_index(path: &Path, records: &[IndexRecord]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|fault| format!("{}: {fault}", parent.display()))?;
        }
    }
    let mut document = String::new();
    for record in records {
        let line = serde_json::to_string(&record.to_json()).map_err(|fault| fault.to_string())?;
        document.push_str(&line);
        document.push('\n');
    }
    let temporary = path.with_extension(format!(
        "{}.tmp",
        std::process::id()
    ));
    std::fs::write(&temporary, document.as_bytes())
        .map_err(|fault| format!("{}: {fault}", temporary.display()))?;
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
    pub offset_seconds: f64,
    pub overlap_seconds: f64,
    pub confidence_percent: f64,
    pub agreements: usize,
    pub query_hashes: usize,
    pub matched: bool,
}

fn align(query: &Fingerprint, reference: &Fingerprint, max_times_per_hash: usize) -> Alignment {
    let mut reference_by_hash: HashMap<u64, Vec<f64>> = HashMap::new();
    for (hash, time) in &reference.anchors {
        let entry = reference_by_hash.entry(*hash).or_default();
        if max_times_per_hash == 0 || entry.len() < max_times_per_hash {
            entry.push(*time);
        }
    }
    let mut query_by_hash: HashMap<u64, Vec<f64>> = HashMap::new();
    for (hash, time) in &query.anchors {
        let entry = query_by_hash.entry(*hash).or_default();
        if max_times_per_hash == 0 || entry.len() < max_times_per_hash {
            entry.push(*time);
        }
    }
    // The confidence counts distinct query hashes, so its denominator is the
    // distinct-hash count too. Dividing by the raw anchor total would punish
    // a tonal recording, where one hash repeats in every frame of a segment,
    // long before the threshold.
    let query_hashes: usize = query_by_hash.len();
    // The offset is measured query_time - reference_time, so a positive
    // offset reports the mark in the query where the matched recording
    // lines up: a candidate holding the query's [2s..10s] votes at +2s.
    let mut votes: HashMap<i64, usize> = HashMap::new();
    for (hash, times) in &query_by_hash {
        if let Some(reference_times) = reference_by_hash.get(hash) {
            for &query_time in times {
                for &reference_time in reference_times {
                    let bin = ((query_time - reference_time) * OFFSET_HZ).round() as i64;
                    *votes.entry(bin).or_default() += 1;
                }
            }
        }
    }
    // The strongest bin wins; a tie prefers the smaller absolute offset so
    // the answer is deterministic.
    let best = votes
        .iter()
        .max_by(|left, right| {
            left.1
                .cmp(right.1)
                .then(right.0.abs().cmp(&left.0.abs()))
        })
        .map(|(bin, count)| (*bin, *count));
    let (best_bin, agreements) = match best {
        Some((bin, count)) => (bin, count),
        None => (0, 0),
    };
    // The confidence counts the distinct query hashes that agree on the
    // winning offset, so a chord repeated through a song cannot inflate it.
    let mut agreeing_hashes = 0usize;
    for (hash, times) in &query_by_hash {
        if let Some(reference_times) = reference_by_hash.get(hash) {
            if times.iter().any(|&query_time| {
                reference_times
                    .iter()
                    .any(|&reference_time| ((query_time - reference_time) * OFFSET_HZ).round() as i64 == best_bin)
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
    let offset_seconds = best_bin as f64 / OFFSET_HZ as f64;
    let overlap_seconds =
        (query.duration_seconds.min(reference.duration_seconds) - offset_seconds.abs()).max(0.0);
    let _ = agreements;
    Alignment {
        path: String::new(),
        offset_seconds,
        overlap_seconds,
        confidence_percent,
        agreements: agreeing_hashes,
        query_hashes,
        matched: false,
    }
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
        .filter(|record| record.analysis_config != Some(expected))
        .count();
    let index_analysis = index_analysis_summary(&records);
    Ok(json!({
        "action": "status",
        "index_path": settings.index_path.to_string_lossy(),
        "records": records.len(),
        "skipped_records": skipped,
        "incompatible_records": incompatible,
        "compatible": incompatible == 0,
        "index_analysis": index_analysis,
        "threshold_percent": settings.threshold_percent,
        "min_match_seconds": settings.min_match_seconds,
        "fft_size": settings.fft_size,
        "hop_samples": settings.hop_samples,
        "max_peaks_per_frame": settings.max_peaks_per_frame,
        "max_times_per_hash": settings.max_times_per_hash,
        "workers": settings.workers,
        "recursive": settings.recursive,
        "format": FORMAT_MARKER,
    }))
}

fn fingerprint_action(fields: &Map<String, Value>, settings: &MatchSettings) -> Result<Value, String> {
    let source = field_str(fields, "source").ok_or("The audio fingerprint needs one source file")?;
    let (fingerprint, _) = fingerprint_file(Path::new(source), settings)?;
    Ok(json!({
        "action": "fingerprint",
        "source": source,
        "sample_rate": fingerprint.sample_rate,
        "duration_seconds": fingerprint.duration_seconds,
        "peak_count": fingerprint.peak_count,
        "hash_count": fingerprint.anchors.len(),
        "analysis": AnalysisConfig::from_settings(settings).to_json(),
    }))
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
    let mut results = Vec::with_capacity(files.len());
    // The scans run on the bounded worker pool; the index is written once,
    // in the stable input order, so two scans of one folder cannot race.
    let outcomes = scan_files(&files, settings);
    for (file, outcome) in files.into_iter().zip(outcomes) {
        match outcome {
            Ok((fingerprint, canonical)) => {
                let shown = file.to_string_lossy().into_owned();
                records.retain(|record| record.path != canonical);
                records.push(IndexRecord {
                    path: canonical.clone(),
                    sample_rate: fingerprint.sample_rate,
                    duration_seconds: fingerprint.duration_seconds,
                    peak_count: fingerprint.peak_count,
                    analysis_config: Some(expected),
                    fingerprint: fingerprint.clone(),
                });
                results.push(json!({
                    "source": shown,
                    "duration_seconds": fingerprint.duration_seconds,
                    "sample_rate": fingerprint.sample_rate,
                    "hash_count": fingerprint.anchors.len(),
                    "indexed": true,
                    "error": Value::Null,
                }));
            }
            Err(error) => {
                results.push(json!({
                    "source": file.to_string_lossy(),
                    "duration_seconds": Value::Null,
                    "sample_rate": Value::Null,
                    "hash_count": 0,
                    "indexed": false,
                    "error": error,
                }));
            }
        }
    }
    // Keep the index internally consistent when settings changed since earlier
    // records were written: reindex any remaining incompatible records under
    // the current analysis settings before persisting, or refuse without
    // modifying the index if any existing record cannot be reindexed.
    let stale_indices: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, record)| record.analysis_config != Some(expected))
        .map(|(idx, _)| idx)
        .collect();
    let mut reindexed = 0usize;
    if !stale_indices.is_empty() {
        let stale_paths: Vec<PathBuf> = stale_indices
            .iter()
            .map(|&idx| records[idx].path.clone())
            .collect();
        let reindex_outcomes = scan_files(&stale_paths, settings);
        for (&idx, outcome) in stale_indices.iter().zip(reindex_outcomes) {
            match outcome {
                Ok((fingerprint, canonical)) => {
                    records[idx] = IndexRecord {
                        path: canonical,
                        sample_rate: fingerprint.sample_rate,
                        duration_seconds: fingerprint.duration_seconds,
                        peak_count: fingerprint.peak_count,
                        analysis_config: Some(expected),
                        fingerprint,
                    };
                    reindexed += 1;
                }
                Err(error) => {
                    return Err(format!(
                        "Index {} has {} existing incompatible record(s) that could not be reindexed under {} (failed on {}: {}). Prune missing records with action \"index\" (prune: true) or use a separate index_path.",
                        settings.index_path.display(),
                        stale_indices.len(),
                        expected.describe(),
                        records[idx].path.display(),
                        error
                    ));
                }
            }
        }
    }
    write_index(&settings.index_path, &records)?;
    let indexed = results
        .iter()
        .filter(|result| result["indexed"] == true)
        .count();
    Ok(json!({
        "action": "scan",
        "index_path": settings.index_path.to_string_lossy(),
        "scanned": results.len(),
        "indexed": indexed,
        "reindexed": reindexed,
        "failed": results.len() - indexed,
        "records": records.len(),
        "skipped_records": skipped_records,
        "analysis": expected.to_json(),
        "results": results,
    }))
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

/// Fingerprint every file across the bounded worker pool, keeping the input
/// order in the answers.
fn scan_files(
    files: &[PathBuf],
    settings: &MatchSettings,
) -> Vec<Result<(Fingerprint, PathBuf), String>> {
    let worker_count = if settings.workers == 0 {
        std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
    } else {
        settings.workers
    };
    let worker_count = worker_count.clamp(1, files.len().max(1));
    if worker_count == 1 || files.len() <= 1 {
        return files
            .iter()
            .map(|file| fingerprint_file(file, settings))
            .collect();
    }
    let chunks: Vec<&[PathBuf]> = files
        .chunks(files.len().div_ceil(worker_count))
        .collect();
    let mut handles = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let owned: Vec<PathBuf> = chunk.to_vec();
        let settings = settings.clone();
        handles.push(std::thread::spawn(move || {
            owned
                .iter()
                .map(|file| fingerprint_file(file, &settings))
                .collect::<Vec<Result<(Fingerprint, PathBuf), String>>>()
        }));
    }
    let mut outcomes = Vec::with_capacity(files.len());
    for handle in handles {
        match handle.join() {
            Ok(mut chunk) => outcomes.append(&mut chunk),
            Err(_) => outcomes.push(Err("A fingerprint worker stopped".into())),
        }
    }
    outcomes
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
    let (query, _) = fingerprint_file(Path::new(source), settings)?;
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
    let query_path = std::fs::canonicalize(Path::new(source)).unwrap_or_else(|_| PathBuf::from(source));
    // The explicit sources replace the index: the match runs against the
    // files named in the request, computed on the spot, and never against
    // the query itself. Candidate decode or fingerprint failures are preserved
    // and reported rather than silently discarded.
    let mut candidate_errors: Vec<Value> = Vec::new();
    let mut skipped_records = 0usize;
    let candidates: Vec<(String, Fingerprint)> = if !inputs.is_empty() {
        let files = expand_inputs_with(&inputs, settings.recursive, read_dir)?;
        let outcomes = scan_files(&files, settings);
        let mut usable = Vec::new();
        for (file, outcome) in files.into_iter().zip(outcomes) {
            match outcome {
                Ok((fingerprint, canonical)) => {
                    if canonical == query_path {
                        continue;
                    }
                    usable.push((file.to_string_lossy().into_owned(), fingerprint));
                }
                Err(error) => {
                    candidate_errors.push(json!({
                        "source": file.to_string_lossy(),
                        "error": error,
                    }));
                }
            }
        }
        usable
    } else {
        let (records, skipped) = read_index(&settings.index_path)?;
        skipped_records = skipped;
        let expected = AnalysisConfig::from_settings(settings);
        if let Some(incompat) = index_incompatibility_error(&settings.index_path, &records, expected) {
            return Err(incompat);
        }
        records
            .into_iter()
            .filter(|record| record.path != query_path)
            .map(|record| (record.path.to_string_lossy().into_owned(), record.fingerprint))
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
    let mut alignments: Vec<Alignment> = Vec::new();
    for (path, reference) in &candidates {
        let mut alignment = align(&query, reference, settings.max_times_per_hash);
        alignment.path = path.clone();
        alignment.matched = alignment.confidence_percent >= settings.threshold_percent
            && alignment.overlap_seconds >= settings.min_match_seconds;
        alignments.push(alignment);
    }
    alignments.sort_by(|left, right| {
        right
            .confidence_percent
            .total_cmp(&left.confidence_percent)
            .then(left.path.cmp(&right.path))
    });
    let matches: Vec<Value> = alignments
        .iter()
        .map(|alignment| {
            json!({
                "record": alignment.path,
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
        "candidates": alignments.len(),
        "failed": candidate_errors.len(),
        "errors": candidate_errors,
        "skipped_records": skipped_records,
        "matches": matches,
        "matched": match_count,
        "threshold_percent": settings.threshold_percent,
        "min_match_seconds": settings.min_match_seconds,
        "max_peaks_per_frame": settings.max_peaks_per_frame,
        "max_times_per_hash": settings.max_times_per_hash,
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
    let mut reindexed = 0usize;
    if reindex {
        let stale_indices: Vec<usize> = records
            .iter()
            .enumerate()
            .filter(|(_, record)| record.analysis_config != Some(expected))
            .map(|(idx, _)| idx)
            .collect();
        if !stale_indices.is_empty() {
            let stale_paths: Vec<PathBuf> = stale_indices
                .iter()
                .map(|&idx| records[idx].path.clone())
                .collect();
            let outcomes = scan_files(&stale_paths, settings);
            for (&idx, outcome) in stale_indices.iter().zip(outcomes) {
                match outcome {
                    Ok((fingerprint, canonical)) => {
                        records[idx] = IndexRecord {
                            path: canonical,
                            sample_rate: fingerprint.sample_rate,
                            duration_seconds: fingerprint.duration_seconds,
                            peak_count: fingerprint.peak_count,
                            analysis_config: Some(expected),
                            fingerprint,
                        };
                        reindexed += 1;
                    }
                    Err(error) => {
                        return Err(format!(
                            "Failed to reindex {}: {error}",
                            records[idx].path.display()
                        ));
                    }
                }
            }
        }
    }
    if removed > 0 || reindexed > 0 {
        write_index(&settings.index_path, &records)?;
    }
    let incompatible = records
        .iter()
        .filter(|record| record.analysis_config != Some(expected))
        .count();
    let entries: Vec<Value> = records
        .iter()
        .map(|record| {
            json!({
                "path": record.path.to_string_lossy(),
                "sample_rate": record.sample_rate,
                "duration_seconds": record.duration_seconds,
                "hash_count": record.fingerprint.anchors.len(),
                "analysis": record.analysis_config.map(AnalysisConfig::to_json).unwrap_or(Value::Null),
                "compatible": record.analysis_config == Some(expected),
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
            let norm = normalized_bin(bin, half);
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
        };
        let default_cfg = AnalysisConfig::from_settings(&MatchSettings::default());
        let record = IndexRecord {
            path: dir.join("clip.wav"),
            sample_rate: 44_100,
            duration_seconds: 5.0,
            peak_count: 12,
            analysis_config: Some(default_cfg),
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
                let (fp_l, path_l) = lhs.as_ref().expect("single ok");
                let (fp_r, path_r) = rhs.as_ref().expect("parallel ok");
                assert_eq!(path_l, path_r);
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
        };
        let query = Fingerprint {
            sample_rate: sr,
            duration_seconds: 4.0,
            peak_count: query_anchors.len(),
            anchors: query_anchors,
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
}
