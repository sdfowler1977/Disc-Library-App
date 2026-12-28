//! Acoustic fingerprint matching: robust in-house audio fingerprints that
//! find the same recording across files and folders even after re-encoding,
//! gain change or trimming.
//!
//! The fingerprint is a Shazam-style constellation computed entirely in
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
/// The strongest peaks one frame contributes. Keeping the count low makes the
/// constellation tonal-dominated: the loud pitch peaks survive a re-encode or a
/// resample, while the weak peaks between them do not, so a sparse set agrees
/// across copies instead of being diluted by peaks that drift apart.
const MAX_PEAKS_PER_FRAME: usize = 8;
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
/// The anchor times kept per hash on each side, so a chord repeated through
/// a song cannot blow the comparison up.
const MAX_TIMES_PER_HASH: usize = 8;

// ---------------------------------------------------------------------------
// The operation settings
// ---------------------------------------------------------------------------

/// The runtime settings one matching session runs at. Every operational
/// parameter is user-configurable through the CLI, the served RPC and the
/// native UI; nothing here is a ceiling the program invented.
pub struct MatchSettings {
    pub threshold_percent: f64,
    pub min_match_seconds: f64,
    pub index_path: PathBuf,
    pub fft_size: usize,
    pub hop_samples: usize,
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

fn field_f64(fields: &Map<String, Value>, key: &str) -> Option<f64> {
    fields.get(key).and_then(Value::as_f64)
}

fn field_bool(fields: &Map<String, Value>, key: &str) -> Option<bool> {
    fields.get(key).and_then(Value::as_bool)
}

/// Read one operation request into runtime settings, applying the same
/// refusals the settings registry applies to the persisted values.
fn settings_from_request(fields: &Map<String, Value>) -> Result<MatchSettings, String> {
    let mut settings = MatchSettings::default();
    if let Some(value) = field_str(fields, "index_path") {
        settings.index_path = PathBuf::from(value);
    }
    if let Some(value) = field_f64(fields, "threshold_percent") {
        if !value.is_finite() || value < 0.0 || value > 100.0 {
            return Err("The match threshold must be a percentage between 0 and 100".into());
        }
        settings.threshold_percent = value;
    }
    if let Some(value) = field_f64(fields, "min_match_seconds") {
        if !value.is_finite() || value < 0.0 {
            return Err("The minimum match duration must be zero or more seconds".into());
        }
        settings.min_match_seconds = value;
    }
    if let Some(value) = fields.get("fft_size").and_then(Value::as_i64) {
        settings.fft_size = valid_fft_size(value)?;
    }
    if let Some(value) = fields.get("hop_samples").and_then(Value::as_i64) {
        if value < 1 {
            return Err("The frame hop must be at least one sample".into());
        }
        settings.hop_samples = value as usize;
    }
    if let Some(value) = fields.get("workers").and_then(Value::as_i64) {
        if value < 0 {
            return Err("The worker count must be zero or more".into());
        }
        settings.workers = value as usize;
    }
    if let Some(value) = field_bool(fields, "recursive") {
        settings.recursive = value;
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
        "threshold_percent" | "min_match_seconds" | "fft_size" | "hop_samples" | "workers" => {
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
/// above a relative floor, strongest first.
fn frame_peaks(mag: &[f64], sample_rate: u32, fft_size: usize) -> Vec<(usize, f64)> {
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
    peaks.truncate(MAX_PEAKS_PER_FRAME);
    peaks
}

/// Compute the fingerprint of one mono channel at its native sample rate.
pub fn fingerprint_sound(samples: &[f32], sample_rate: u32, fft_size: usize, hop: usize) -> Fingerprint {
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
        let peaks = frame_peaks(&mag, sample_rate, fft_size);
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
    let mut fingerprint =
        fingerprint_sound(&analysis, ANALYSIS_SAMPLE_RATE, settings.fft_size, settings.hop_samples);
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
    fingerprint: Fingerprint,
}

impl IndexRecord {
    fn to_json(&self) -> Value {
        json!({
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
        })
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
            fingerprint: Fingerprint {
                sample_rate,
                duration_seconds,
                peak_count,
                anchors,
            },
        })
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
    std::fs::rename(&temporary, path)
        .map_err(|fault| format!("{}: {fault}", path.display()))?;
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

fn align(query: &Fingerprint, reference: &Fingerprint) -> Alignment {
    let mut reference_by_hash: HashMap<u64, Vec<f64>> = HashMap::new();
    for (hash, time) in &reference.anchors {
        let entry = reference_by_hash.entry(*hash).or_default();
        if entry.len() < MAX_TIMES_PER_HASH {
            entry.push(*time);
        }
    }
    let mut query_by_hash: HashMap<u64, Vec<f64>> = HashMap::new();
    for (hash, time) in &query.anchors {
        let entry = query_by_hash.entry(*hash).or_default();
        if entry.len() < MAX_TIMES_PER_HASH {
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

/// Expand the request's files and folders into the concrete files the scan
/// or the match runs over, in a stable order.
fn expand_inputs(inputs: &[String], recursive: bool) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    for input in inputs {
        let path = PathBuf::from(input);
        if path.is_dir() {
            let entries: Vec<std::fs::DirEntry> = std::fs::read_dir(&path)
                .map_err(|fault| format!("{}: {fault}", path.display()))?
                .filter_map(|entry| entry.ok())
                .collect();
            let mut names: Vec<PathBuf> = entries
                .iter()
                .map(|entry| entry.path())
                .filter(|entry| {
                    entry.is_file()
                        && entry
                            .extension()
                            .and_then(|ext| ext.to_str())
                            .is_some_and(|ext| {
                                INPUT_EXTENSIONS
                                    .iter()
                                    .any(|known| ext.eq_ignore_ascii_case(known))
                            })
                })
                .collect();
            names.sort();
            files.extend(names);
            if recursive {
                let mut subdirectories: Vec<PathBuf> = entries
                    .iter()
                    .map(|entry| entry.path())
                    .filter(|entry| entry.is_dir())
                    .collect();
                subdirectories.sort();
                for directory in subdirectories {
                    let nested: Vec<String> = vec![directory.to_string_lossy().into_owned()];
                    let expanded = expand_inputs(&nested, recursive)?;
                    files.extend(expanded);
                }
            }
        } else if path.is_file() {
            files.push(path);
        } else {
            return Err(format!("{}: no such file or folder", path.display()));
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// The operation surface shared by the CLI, the served RPC and the native UI.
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
        "status" => Ok(status_report(&settings)),
        "fingerprint" => fingerprint_action(fields, &settings),
        "scan" => scan_action(fields, &settings),
        "match" => match_action(fields, &settings),
        "index" => index_action(fields, &settings),
        other => Err(format!("Unknown audio_fingerprint action {other}")),
    }
}

fn status_report(settings: &MatchSettings) -> Value {
    let (records, skipped) = read_index(&settings.index_path).unwrap_or_default();
    json!({
        "action": "status",
        "index_path": settings.index_path.to_string_lossy(),
        "records": records.len(),
        "skipped_records": skipped,
        "threshold_percent": settings.threshold_percent,
        "min_match_seconds": settings.min_match_seconds,
        "fft_size": settings.fft_size,
        "hop_samples": settings.hop_samples,
        "workers": settings.workers,
        "recursive": settings.recursive,
        "format": FORMAT_MARKER,
    })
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
    }))
}

fn scan_action(fields: &Map<String, Value>, settings: &MatchSettings) -> Result<Value, String> {
    let inputs = input_list(fields);
    if inputs.is_empty() {
        return Err("The audio fingerprint scan needs sources".into());
    }
    let files = expand_inputs(&inputs, settings.recursive)?;
    let mut records = read_index(&settings.index_path)?.0;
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
        "failed": results.len() - indexed,
        "records": records.len(),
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
        let settings = MatchSettings {
            threshold_percent: settings.threshold_percent,
            min_match_seconds: settings.min_match_seconds,
            index_path: settings.index_path.clone(),
            fft_size: settings.fft_size,
            hop_samples: settings.hop_samples,
            workers: settings.workers,
            recursive: settings.recursive,
        };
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
    // the query itself.
    let candidates: Vec<(String, Fingerprint)> = if !inputs.is_empty() {
        let files = expand_inputs(&inputs, settings.recursive)?;
        let outcomes = scan_files(&files, settings);
        files
            .into_iter()
            .zip(outcomes)
            .filter_map(|(file, outcome)| match outcome {
                Ok((fingerprint, canonical)) => {
                    if canonical == query_path {
                        return None;
                    }
                    Some((file.to_string_lossy().into_owned(), fingerprint))
                }
                Err(_) => None,
            })
            .collect()
    } else {
        read_index(&settings.index_path)?
            .0
            .into_iter()
            .filter(|record| record.path != query_path)
            .map(|record| (record.path.to_string_lossy().into_owned(), record.fingerprint))
            .collect()
    };
    let mut alignments: Vec<Alignment> = Vec::new();
    for (path, reference) in &candidates {
        let mut alignment = align(&query, reference);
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
        "matches": matches,
        "matched": match_count,
        "threshold_percent": settings.threshold_percent,
        "min_match_seconds": settings.min_match_seconds,
    }))
}

fn index_action(fields: &Map<String, Value>, settings: &MatchSettings) -> Result<Value, String> {
    let (mut records, skipped) = read_index(&settings.index_path)?;
    let prune = field_bool(fields, "prune").unwrap_or(false);
    let mut removed = 0usize;
    if prune {
        let before = records.len();
        records.retain(|record| record.path.exists());
        removed = before - records.len();
        if removed > 0 {
            write_index(&settings.index_path, &records)?;
        }
    }
    let entries: Vec<Value> = records
        .iter()
        .map(|record| {
            json!({
                "path": record.path.to_string_lossy(),
                "sample_rate": record.sample_rate,
                "duration_seconds": record.duration_seconds,
                "hash_count": record.fingerprint.anchors.len(),
            })
        })
        .collect();
    Ok(json!({
        "action": "index",
        "index_path": settings.index_path.to_string_lossy(),
        "records": entries,
        "skipped_records": skipped,
        "removed": removed,
    }))
}