//! Music beat and tempo analysis with beat-locked export and audio splitting.
//!
//! The detector reads an audio or video source entirely inside this process
//! across the in-house readers (WAV, AIFF, FLAC, Ogg, ISOBMFF, and the legacy
//! containers the media program carries). The first soundtrack is mixed down
//! to mono and reduced to a spectral-flux onset envelope through an in-house
//! iterative radix-2 fast Fourier transform over Hann-windowed frames, and
//! three measurements follow from that envelope:
//!
//! * an onset is declared when the envelope clears a rolling adaptive
//!   threshold set by the local mean plus a local standard deviation scaled
//!   by `2.0 / sensitivity`, rises above its neighbour, and stays outside the
//!   refractory period implied by the upper tempo bound,
//! * the tempo is the mode of an interval histogram built from every onset
//!   pair inside the configured tempo range, refined by the median interval
//!   of its supporting class and reported with the share of pairs that
//!   support it as its confidence,
//! * the timeline is segmented into tempo runs: the file is estimated in
//!   `tempo_window_seconds` chunks and consecutive chunks whose tempos sit
//!   within `tempo_change_tolerance_percent` merge into one run, so a tempo
//!   change surfaces as a run boundary rather than a blurred average.
//!
//! Every beat is then fitted on the grid of its tempo run: the grid phase is
//! chosen by the envelope energy the grid points carry, every grid beat snaps
//! to the nearest onset inside a short snap window, and downbeats are found
//! by rotating the bar phase over the beat strengths so the rotation with the
//! greatest accent energy opens the bar.
//!
//! Three actions are provided:
//! * `analyze` — runs the detection and returns the structured JSON report,
//!   optionally writing a BPM sidecar tag next to the source.
//! * `export` — writes `report.json`, `beats.csv`, `onsets.csv`, `tempo.csv`,
//!   and `chapters.txt` (one chapter per bar) with atomic staged publication.
//! * `split` — splits the source audio into playable per-beat or per-bar WAV
//!   segments (`split_mode = "beats"` or `"bars"`) in the configured sample
//!   encoding, using the same staged publication.
//!
//! The spectral flux runs in parallel across CPU cores on contiguous frame
//! chunks while results assemble in deterministic frame order, keeping the
//! detection independent of the worker count.

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::{write_wave, Soundtrack, WaveFormat};
use crate::disc::R;
use serde_json::{json, Map, Value};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The actions the operation answers.
pub const ACTIONS: [&str; 3] = ["analyze", "export", "split"];

/// The split boundaries the `split` action answers.
pub const SPLIT_MODES: [&str; 2] = ["beats", "bars"];

/// The sample encodings the `split` action writes.
pub const SPLIT_FORMATS: [&str; 2] = ["pcm16", "float32"];

/// The fields a request carries and a persisted default never does: the
/// action, the source, the destination and the replace switch name one run
/// and not the product's standing settings.
const REQUEST_ONLY_FIELDS: [&str; 4] = ["action", "input", "output", "overwrite"];

/// The smallest tempo the range accepts.
pub const MIN_TEMPO_BPM: u64 = 1;
/// The largest tempo the range accepts.
pub const MAX_TEMPO_BPM: u64 = 10000;
/// The smallest analysis window in milliseconds.
pub const MIN_WINDOW_MS: f64 = 1.0;
/// The largest analysis window in milliseconds.
pub const MAX_WINDOW_MS: f64 = 10000.0;
/// The smallest bar.
pub const MIN_BEATS_PER_BAR: u64 = 1;
/// The largest bar.
pub const MAX_BEATS_PER_BAR: u64 = 64;
/// The smallest tempo estimation window in seconds.
pub const MIN_TEMPO_WINDOW_SECONDS: f64 = 0.25;
/// The largest tempo estimation window in seconds.
pub const MAX_TEMPO_WINDOW_SECONDS: f64 = 600.0;
/// The smallest tempo-change tolerance in percent.
pub const MIN_TOLERANCE_PERCENT: u64 = 0;
/// The largest tempo-change tolerance in percent.
pub const MAX_TOLERANCE_PERCENT: u64 = 100;

/// The default detection sensitivity.
const DEFAULT_SENSITIVITY: f64 = 1.0;
/// The default lower tempo bound.
const DEFAULT_TEMPO_MIN_BPM: u64 = 40;
/// The default upper tempo bound.
const DEFAULT_TEMPO_MAX_BPM: u64 = 220;
/// The default analysis window in milliseconds.
const DEFAULT_WINDOW_MS: f64 = 46.0;
/// The default bar length.
const DEFAULT_BEATS_PER_BAR: u64 = 4;
/// The default tempo estimation window in seconds.
const DEFAULT_TEMPO_WINDOW_SECONDS: f64 = 5.0;
/// The default tempo-change tolerance in percent.
const DEFAULT_TOLERANCE_PERCENT: u64 = 5;
/// The default split boundary source.
const DEFAULT_SPLIT_MODE: &str = "beats";
/// The default split sample encoding.
const DEFAULT_SPLIT_FORMAT: &str = "pcm16";
/// Whether the BPM sidecar tag is written by default.
const DEFAULT_WRITE_BPM_TAG: bool = false;

// ---------------------------------------------------------------------------
// The settings one request carries
// ---------------------------------------------------------------------------

/// The settings one analysis runs with: every value the request named, the
/// persisted default, or the product default, after validation.
#[derive(Clone, Debug)]
struct Settings {
    action: String,
    input: PathBuf,
    output: Option<PathBuf>,
    overwrite: bool,
    sensitivity: f64,
    tempo_min_bpm: u64,
    tempo_max_bpm: u64,
    window_ms: f64,
    beats_per_bar: u64,
    tempo_window_seconds: f64,
    tempo_change_tolerance_percent: u64,
    split_mode: String,
    split_format: String,
    write_bpm_tag: bool,
    workers: u64,
}

/// The fields the `analyze` action reads.
const ANALYZE_FIELDS: [&str; 11] = [
    "action",
    "input",
    "sensitivity",
    "tempo_min_bpm",
    "tempo_max_bpm",
    "window_ms",
    "beats_per_bar",
    "tempo_window_seconds",
    "tempo_change_tolerance_percent",
    "write_bpm_tag",
    "workers",
];

/// The fields the `export` action reads: everything `analyze` reads, plus
/// the destination folder and the replace switch.
const EXPORT_FIELDS: [&str; 13] = [
    "action",
    "input",
    "sensitivity",
    "tempo_min_bpm",
    "tempo_max_bpm",
    "window_ms",
    "beats_per_bar",
    "tempo_window_seconds",
    "tempo_change_tolerance_percent",
    "write_bpm_tag",
    "workers",
    "output",
    "overwrite",
];

/// The fields the `split` action reads: everything `export` reads, plus the
/// split boundary source and the split sample encoding.
const SPLIT_FIELDS: [&str; 15] = [
    "action",
    "input",
    "sensitivity",
    "tempo_min_bpm",
    "tempo_max_bpm",
    "window_ms",
    "beats_per_bar",
    "tempo_window_seconds",
    "tempo_change_tolerance_percent",
    "write_bpm_tag",
    "workers",
    "output",
    "overwrite",
    "split_mode",
    "split_format",
];

/// Standing default fields permitted in persisted settings (everything except
/// per-request `action`, `input`, `output`, `overwrite`).
pub const SAVED_DEFAULT_FIELDS: [&str; 11] = [
    "sensitivity",
    "tempo_min_bpm",
    "tempo_max_bpm",
    "window_ms",
    "beats_per_bar",
    "tempo_window_seconds",
    "tempo_change_tolerance_percent",
    "split_mode",
    "split_format",
    "write_bpm_tag",
    "workers",
];

/// The fields the named action reads. An unknown action is an error.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "analyze" => Ok(&ANALYZE_FIELDS),
        "export" => Ok(&EXPORT_FIELDS),
        "split" => Ok(&SPLIT_FIELDS),
        other => Err(format!("Unknown beat_analysis action {other}")),
    }
}

/// The action a request or a persisted default names, with the product
/// default standing in when nothing names one.
fn normalize_action(value: Option<&Value>) -> R<String> {
    let raw = match value {
        None | Some(Value::Null) => "analyze".to_owned(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!(
                "The beat_analysis action must be text and carries {}",
                type_name(other)
            ))
        }
    };
    if !ACTIONS.contains(&raw.as_str()) {
        return Err(format!(
            "Unknown beat_analysis action {raw}; the operation answers {}",
            ACTIONS.join(", ")
        ));
    }
    Ok(raw)
}

/// Normalizes one choice field against its valid values.
fn normalize_choice(
    value: Option<&Value>,
    field: &str,
    choices: &[&str],
    default: &str,
) -> R<String> {
    let raw = match value {
        None | Some(Value::Null) => default.to_owned(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!(
                "The beat_analysis field {field} must be text and carries {}",
                type_name(other)
            ))
        }
    };
    if !choices.contains(&raw.as_str()) {
        return Err(format!(
            "Unknown beat_analysis {field} {raw}; valid choices are {}",
            choices.join(" and ")
        ));
    }
    Ok(raw)
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Reads one whole-number field, checks it against its range, and reports
/// the field by name when the request carries the wrong shape.
fn field_u64(fields: &Map<String, Value>, name: &str, default: u64, min: u64, max: u64) -> R<u64> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("The beat_analysis field {name} must be a whole number"))?;
            if number < min || number > max {
                return Err(format!(
                    "The beat_analysis field {name} carries {number}, which sits outside {min}..={max}"
                ));
            }
            Ok(number)
        }
    }
}

/// Reads one floating-point field, checks it against its range, and reports
/// the field by name when the request carries the wrong shape.
fn field_f64(fields: &Map<String, Value>, name: &str, default: f64, min: f64, max: f64) -> R<f64> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("The beat_analysis field {name} must be a number"))?;
            if !number.is_finite() || number < min || number > max {
                return Err(format!(
                    "The beat_analysis field {name} carries {number}, which sits outside {min}..={max}"
                ));
            }
            Ok(number)
        }
    }
}

/// Reads one strictly positive finite floating-point field without an
/// artificial upper ceiling.
fn field_positive_f64(fields: &Map<String, Value>, name: &str, default: f64) -> R<f64> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("The beat_analysis field {name} must be a number"))?;
            if !number.is_finite() || number <= 0.0 {
                return Err(format!(
                    "The beat_analysis field {name} carries {number}, which must be greater than 0"
                ));
            }
            Ok(number)
        }
    }
}

/// Reads one boolean field.
fn field_bool(fields: &Map<String, Value>, name: &str, default: bool) -> R<bool> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(format!(
            "The beat_analysis field {name} must be a switch and carries {}",
            type_name(other)
        )),
    }
}

/// Reads one path field.
fn field_path(fields: &Map<String, Value>, name: &str, required: bool) -> R<Option<PathBuf>> {
    match fields.get(name) {
        None | Some(Value::Null) if !required => Ok(None),
        None | Some(Value::Null) => Err(format!("The beat_analysis field {name} is required")),
        Some(Value::String(text)) if text.trim().is_empty() => {
            if required {
                Err(format!("The beat_analysis field {name} is empty"))
            } else {
                Ok(None)
            }
        }
        Some(Value::String(text)) => Ok(Some(PathBuf::from(text))),
        Some(other) => Err(format!(
            "The beat_analysis field {name} must be a path and carries {}",
            type_name(other)
        )),
    }
}

/// Validates one field map against the action it names (or against the full
/// standing-default set when `require_request` is false and no action is named)
/// and reads every value into a [`Settings`].
fn settings_from(fields: &Map<String, Value>, require_request: bool) -> R<Settings> {
    let action = normalize_action(fields.get("action"))?;
    let allowed: &[&str] = if !require_request && !fields.contains_key("action") {
        &SAVED_DEFAULT_FIELDS
    } else {
        allowed_fields_for_action(&action)?
    };
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "The beat_analysis action {action} does not read the field {key:?}"
            ));
        }
    }
    let input = field_path(fields, "input", require_request)?;
    if input.is_none() && require_request {
        return Err("The beat_analysis field input is required".to_owned());
    }
    let input = input.unwrap_or_default();
    let needs_output = matches!(action.as_str(), "export" | "split");
    let output = if needs_output {
        let output = field_path(fields, "output", require_request)?;
        if output.is_none() && require_request {
            return Err("The beat_analysis field output is required".to_owned());
        }
        output
    } else {
        field_path(fields, "output", false)?
    };
    let overwrite = field_bool(fields, "overwrite", false)?;
    let sensitivity = field_positive_f64(fields, "sensitivity", DEFAULT_SENSITIVITY)?;
    let tempo_min_bpm = field_u64(
        fields,
        "tempo_min_bpm",
        DEFAULT_TEMPO_MIN_BPM,
        MIN_TEMPO_BPM,
        MAX_TEMPO_BPM,
    )?;
    let tempo_max_bpm = field_u64(
        fields,
        "tempo_max_bpm",
        DEFAULT_TEMPO_MAX_BPM,
        MIN_TEMPO_BPM,
        MAX_TEMPO_BPM,
    )?;
    if tempo_min_bpm >= tempo_max_bpm {
        return Err(format!(
            "The beat_analysis tempo range carries tempo_min_bpm {tempo_min_bpm} and tempo_max_bpm {tempo_max_bpm}; the lower bound must sit below the upper bound"
        ));
    }
    let window_ms = field_f64(
        fields,
        "window_ms",
        DEFAULT_WINDOW_MS,
        MIN_WINDOW_MS,
        MAX_WINDOW_MS,
    )?;
    let beats_per_bar = field_u64(
        fields,
        "beats_per_bar",
        DEFAULT_BEATS_PER_BAR,
        MIN_BEATS_PER_BAR,
        MAX_BEATS_PER_BAR,
    )?;
    let tempo_window_seconds = field_f64(
        fields,
        "tempo_window_seconds",
        DEFAULT_TEMPO_WINDOW_SECONDS,
        MIN_TEMPO_WINDOW_SECONDS,
        MAX_TEMPO_WINDOW_SECONDS,
    )?;
    let tempo_change_tolerance_percent = field_u64(
        fields,
        "tempo_change_tolerance_percent",
        DEFAULT_TOLERANCE_PERCENT,
        MIN_TOLERANCE_PERCENT,
        MAX_TOLERANCE_PERCENT,
    )?;
    let split_mode = normalize_choice(
        fields.get("split_mode"),
        "split_mode",
        &SPLIT_MODES,
        DEFAULT_SPLIT_MODE,
    )?;
    let split_format = normalize_choice(
        fields.get("split_format"),
        "split_format",
        &SPLIT_FORMATS,
        DEFAULT_SPLIT_FORMAT,
    )?;
    let write_bpm_tag = field_bool(fields, "write_bpm_tag", DEFAULT_WRITE_BPM_TAG)?;
    Ok(Settings {
        action,
        input,
        output,
        overwrite,
        sensitivity,
        tempo_min_bpm,
        tempo_max_bpm,
        window_ms,
        beats_per_bar,
        tempo_window_seconds,
        tempo_change_tolerance_percent,
        split_mode,
        split_format,
        write_bpm_tag,
        workers: field_u64(fields, "workers", 0, 0, i64::MAX as u64)?,
    })
}

/// Validates one field map against the action it names (or standing defaults
/// when no action is present).
fn validate_fields(fields: &Map<String, Value>) -> R<()> {
    let _ = settings_from(fields, false)?;
    Ok(())
}

/// Validates one field map of a request, which is what the command line and
/// the bridge hand over before the operation runs.
pub fn validate_request_fields(fields: &Map<String, Value>) -> R<()> {
    let _ = settings_from(fields, true)?;
    Ok(())
}

/// Validates the persisted defaults of the operation: every field must
/// belong to the standing defaults and sit inside its range, and the
/// request-only fields never belong to a saved default.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if REQUEST_ONLY_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "The beat_analysis field {key:?} belongs to a request and never to a saved default"
            ));
        }
    }
    validate_fields(values)
}

/// Validate one saved setting of this operation on its own, exactly as the
/// document it belongs to would be validated. The settings registry calls
/// this for every `beat_analysis.` key it stores.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut document = Map::new();
    document.insert(field.to_owned(), value);
    validate_defaults(&document)
}

// ---------------------------------------------------------------------------
// The fast Fourier transform
// ---------------------------------------------------------------------------

/// The twiddle factors of one radix-2 transform, one `(cos, sin)` pair per
/// frequency bin of the first half of the spectrum.
struct FftPlan {
    twiddles: Vec<(f64, f64)>,
}

/// Builds the twiddle table for a power-of-two transform.
fn fft_plan(size: usize) -> FftPlan {
    let half = size / 2;
    let scale = 2.0 * std::f64::consts::PI / size as f64;
    let twiddles = (0..half)
        .map(|k| {
            let angle = scale * k as f64;
            (angle.cos(), angle.sin())
        })
        .collect();
    FftPlan { twiddles }
}

/// One in-place iterative radix-2 fast Fourier transform over a real signal
/// held in separate real and imaginary parts. The transform runs on every
/// chunk independently, so the detection never depends on the worker count.
fn fft(plan: &FftPlan, re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        loop {
            if j & bit == 0 {
                j |= bit;
                break;
            }
            j &= !bit;
            bit >>= 1;
        }
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        for start in (0..n).step_by(len) {
            let mut k = 0usize;
            for pair in start..start + half {
                let (wr, wi) = plan.twiddles[k * step];
                let other = pair + half;
                let tr = re[other] * wr + im[other] * wi;
                let ti = im[other] * wr - re[other] * wi;
                re[other] = re[pair] - tr;
                im[other] = im[pair] - ti;
                re[pair] += tr;
                im[pair] += ti;
                k += 1;
            }
        }
        len <<= 1;
    }
}

/// The Hann analysis window of one transform size.
fn hann_window(size: usize) -> Vec<f64> {
    if size <= 1 {
        return vec![1.0; size];
    }
    let denom = (size - 1) as f64;
    (0..size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / denom).cos()))
        .collect()
}

// ---------------------------------------------------------------------------
// The detection
// ---------------------------------------------------------------------------

/// One detected onset: its time and its strength normalized against the
/// strongest onset envelope value in the file.
#[derive(Clone, Copy, Debug)]
struct Onset {
    time_seconds: f64,
    strength: f64,
}

/// One beat of the fitted grid, with its bar position filled in once the
/// downbeat rotation is known.
#[derive(Clone, Copy, Debug)]
struct Beat {
    index: usize,
    time_seconds: f64,
    strength: f64,
    bar: u64,
    beat_in_bar: u64,
    downbeat: bool,
}

/// One stretch of the timeline that shares a single tempo.
#[derive(Clone, Copy, Debug)]
struct TempoRun {
    start: f64,
    end: f64,
    bpm: f64,
    onset_count: usize,
}

/// One tempo change between two neighbouring runs.
#[derive(Clone, Copy, Debug)]
struct TempoChange {
    at_seconds: f64,
    from_bpm: f64,
    to_bpm: f64,
}

/// The tempo of one estimation: its refined beats per minute and the share
/// of in-range onset pairs that support it.
#[derive(Clone, Copy, Debug)]
struct TempoFit {
    bpm: f64,
    confidence: f64,
}

/// The whole detection result of one source.
struct Analysis {
    sample_rate: u32,
    channels: usize,
    frames: usize,
    duration_seconds: f64,
    window_samples: usize,
    hop_samples: usize,
    frame_count: usize,
    onsets: Vec<Onset>,
    beats: Vec<Beat>,
    downbeats: Vec<usize>,
    tempo_bpm: Option<f64>,
    tempo_confidence: f64,
    tempo_runs: Vec<TempoRun>,
    tempo_changes: Vec<TempoChange>,
    workers: usize,
}

/// Mixes the first soundtrack of a media program down to one mono channel.
fn mono_mixdown(program: &MediaProgram) -> R<Soundtrack> {
    let track = program
        .audio
        .first()
        .ok_or_else(|| "The beat_analysis input carries no audio track".to_owned())?;
    if track.channels <= 1 {
        return Ok(track.clone());
    }
    let frames = track.frames();
    let stride = track.channels.max(1);
    let samples = (0..frames)
        .map(|frame| {
            let start = frame * stride;
            track.samples[start..start + stride].iter().sum::<f32>() / stride as f32
        })
        .collect();
    Ok(Soundtrack::new(track.sample_rate, 1, samples))
}

/// Computes the spectral flux for a contiguous frame slice `[start, end)`.
fn spectral_flux_chunk(
    mono: &[f32],
    plan: &FftPlan,
    hann: &[f64],
    window_samples: usize,
    hop_samples: usize,
    start: usize,
    end: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; end.saturating_sub(start)];
    if start >= end {
        return out;
    }
    let bins = window_samples / 2 + 1;
    let mut prev = vec![0.0f64; bins];
    let mut mags = vec![0.0f64; bins];
    let mut re = vec![0.0f64; window_samples];
    let mut im = vec![0.0f64; window_samples];
    if start > 0 {
        let seed = (start - 1) * hop_samples;
        for i in 0..window_samples {
            re[i] = f64::from(mono[seed + i]) * hann[i];
            im[i] = 0.0;
        }
        fft(plan, &mut re, &mut im);
        for k in 0..bins {
            prev[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
        }
    }
    for (slot, t) in (start..end).enumerate() {
        let base = t * hop_samples;
        for i in 0..window_samples {
            re[i] = f64::from(mono[base + i]) * hann[i];
            im[i] = 0.0;
        }
        fft(plan, &mut re, &mut im);
        let mut sum = 0.0f64;
        for k in 0..bins {
            let mag = (re[k] * re[k] + im[k] * im[k]).sqrt();
            let delta = mag - prev[k];
            if delta > 0.0 {
                sum += delta;
            }
            mags[k] = mag;
        }
        std::mem::swap(&mut prev, &mut mags);
        out[slot] = sum;
    }
    out
}

/// The spectral flux onset envelope of one mono signal: the sum of the
/// positive magnitude rises between neighbouring analysis frames.
///
/// The frames are split across `actual_workers = workers.clamp(1, frame_count)`
/// non-empty contiguous chunks without clamping explicit worker counts to host
/// CPUs; every chunk seeds its own previous-frame spectrum so the envelope is
/// bit-for-bit identical whatever the worker count, and returns both the
/// assembled flux envelope and the exact number of workers executed.
fn spectral_flux(
    mono: &[f32],
    plan: &FftPlan,
    hann: &[f64],
    window_samples: usize,
    hop_samples: usize,
    frame_count: usize,
    workers: usize,
) -> R<(Vec<f64>, usize)> {
    if frame_count == 0 {
        return Ok((Vec::new(), 0));
    }
    let actual_workers = workers.clamp(1, frame_count);
    if actual_workers == 1 {
        let flux = spectral_flux_chunk(
            mono,
            plan,
            hann,
            window_samples,
            hop_samples,
            0,
            frame_count,
        );
        return Ok((flux, 1));
    }
    let mut flux = vec![0.0f64; frame_count];
    let base = frame_count / actual_workers;
    let remainder = frame_count % actual_workers;
    let mut executed_workers = 0usize;
    std::thread::scope(|scope| -> R<()> {
        let mut handles = Vec::with_capacity(actual_workers);
        let mut unscheduled_start = frame_count;
        for worker in 0..actual_workers {
            let start = worker * base + worker.min(remainder);
            let len = base + usize::from(worker < remainder);
            let end = start + len;
            match std::thread::Builder::new()
                .stack_size(256 * 1024)
                .spawn_scoped(scope, move || {
                    spectral_flux_chunk(mono, plan, hann, window_samples, hop_samples, start, end)
                }) {
                Ok(handle) => {
                    handles.push((start, end, handle));
                }
                Err(_) => {
                    unscheduled_start = start;
                    break;
                }
            }
        }
        executed_workers = handles.len();
        if unscheduled_start < frame_count {
            let tail = spectral_flux_chunk(
                mono,
                plan,
                hann,
                window_samples,
                hop_samples,
                unscheduled_start,
                frame_count,
            );
            flux[unscheduled_start..frame_count].copy_from_slice(&tail);
            executed_workers += 1;
        }
        for (start, end, handle) in handles {
            let part = handle
                .join()
                .map_err(|_| "A beat_analysis worker thread panicked".to_owned())?;
            flux[start..end].copy_from_slice(&part);
        }
        Ok(())
    })?;
    Ok((flux, executed_workers))
}

/// Picks the onsets of one spectral flux envelope: every frame whose
/// envelope clears its rolling adaptive threshold, rises above its
/// predecessor, and stays outside the refractory period of the upper tempo
/// bound.
fn detect_onsets(
    flux: &[f64],
    sensitivity: f64,
    tempo_max_bpm: u64,
    sample_rate: u32,
    hop_samples: usize,
) -> Vec<Onset> {
    let frame_count = flux.len();
    if frame_count == 0 {
        return Vec::new();
    }
    let hop_rate = sample_rate as f64 / hop_samples as f64;
    let max_flux = flux.iter().copied().fold(0.0f64, f64::max);
    let refractory = ((0.35 * 60.0 / tempo_max_bpm as f64) * hop_rate)
        .ceil()
        .max(2.0) as usize;
    let mut prefix = vec![0.0f64; frame_count + 1];
    let mut prefix_sq = vec![0.0f64; frame_count + 1];
    for t in 0..frame_count {
        prefix[t + 1] = prefix[t] + flux[t];
        prefix_sq[t + 1] = prefix_sq[t] + flux[t] * flux[t];
    }
    let reach = 21usize.min(frame_count / 2).max(1);
    let margin = 2.0 / sensitivity;
    let mut onsets = Vec::new();
    let mut last = usize::MAX;
    for t in 0..frame_count {
        let predecessor = if t == 0 {
            f64::NEG_INFINITY
        } else {
            flux[t - 1]
        };
        let successor = flux.get(t + 1).copied().unwrap_or(f64::NEG_INFINITY);
        if !(flux[t] > predecessor && flux[t] >= successor) {
            continue;
        }
        let lo = t.saturating_sub(reach);
        let hi = (t + reach).min(frame_count - 1);
        let count = (hi - lo + 1) as f64;
        let mean = (prefix[hi + 1] - prefix[lo]) / count;
        let variance = ((prefix_sq[hi + 1] - prefix_sq[lo]) / count - mean * mean).max(0.0);
        let threshold = if variance == 0.0 {
            mean
        } else if margin.is_finite() {
            mean + variance.sqrt() * margin
        } else {
            f64::INFINITY
        };
        if !(flux[t] > threshold) {
            continue;
        }
        if last != usize::MAX && t - last < refractory {
            continue;
        }
        let strength = if max_flux > 0.0 {
            flux[t] / max_flux
        } else {
            0.0
        };
        onsets.push(Onset {
            time_seconds: t as f64 / hop_rate,
            strength,
        });
        last = t;
    }
    onsets
}

/// Estimates the tempo of one sorted list of onset times: the mode of an
/// interval histogram refined by the median of its supporting interval class,
/// reported with the share of in-range pairs that support it.
fn estimate_tempo(times: &[f64], min_bpm: u64, max_bpm: u64) -> Option<TempoFit> {
    if times.len() < 2 || max_bpm <= min_bpm {
        return None;
    }
    let bin_width = 0.05f64;
    let bins = ((max_bpm as f64 - min_bpm as f64) / bin_width).ceil() as usize + 1;
    let min_dt = 60.0 / max_bpm as f64;
    let max_dt = 60.0 / min_bpm as f64;
    let mut counts = vec![0u32; bins];
    let mut total_pairs = 0usize;
    for i in 0..times.len() {
        for j in (i + 1)..times.len() {
            let dt = times[j] - times[i];
            if dt < min_dt {
                continue;
            }
            if dt > max_dt {
                break;
            }
            total_pairs += 1;
            let bpm = 60.0 / dt;
            let bin = ((bpm - min_bpm as f64) / bin_width).round() as usize;
            if bin < bins {
                counts[bin] += 1;
            }
        }
    }
    let mut peak = 0usize;
    for bin in 1..bins {
        if counts[bin] > counts[peak] {
            peak = bin;
        }
    }
    if counts[peak] == 0 || total_pairs == 0 {
        return None;
    }
    let mut chosen = peak;
    for bin in 0..bins {
        if counts[bin] == counts[peak] {
            let candidate = min_bpm as f64 + bin as f64 * bin_width;
            let incumbent = min_bpm as f64 + chosen as f64 * bin_width;
            if (candidate - 120.0).abs() < (incumbent - 120.0).abs() {
                chosen = bin;
            }
        }
    }
    let mode_bpm = min_bpm as f64 + chosen as f64 * bin_width;
    let tolerance = mode_bpm * 0.02;
    let mut intervals: Vec<f64> = Vec::new();
    for i in 0..times.len() {
        for j in (i + 1)..times.len() {
            let dt = times[j] - times[i];
            if dt < min_dt {
                continue;
            }
            if dt > max_dt {
                break;
            }
            let bpm = 60.0 / dt;
            if (bpm - mode_bpm).abs() <= tolerance {
                intervals.push(dt);
            }
        }
    }
    if intervals.is_empty() {
        return None;
    }
    intervals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = intervals[intervals.len() / 2];
    let bpm = (60.0 / median).clamp(min_bpm as f64, max_bpm as f64);
    let confidence = (intervals.len() as f64 / total_pairs as f64).min(1.0);
    Some(TempoFit { bpm, confidence })
}

/// Segments the onset timeline into tempo runs: every `tempo_window_seconds`
/// chunk is estimated on its own, unresolved chunks inherit the nearest
/// resolved estimate, and consecutive chunks whose tempos sit within
/// `tempo_change_tolerance_percent` merge into one run. The second half of
/// the result is the confidence of the dominant run: the median confidence
/// of the chunk estimates that merged into it.
fn segment_tempo(onsets: &[Onset], duration: f64, settings: &Settings) -> (Vec<TempoRun>, f64) {
    let window = settings.tempo_window_seconds;
    let chunk_count = ((duration / window).ceil() as usize).max(1);
    let mut fits: Vec<Option<TempoFit>> = vec![None; chunk_count];
    for k in 0..chunk_count {
        let start = k as f64 * window;
        let end = ((k + 1) as f64 * window).min(duration);
        let times: Vec<f64> = onsets
            .iter()
            .filter(|onset| onset.time_seconds >= start && onset.time_seconds < end)
            .map(|onset| onset.time_seconds)
            .collect();
        if times.len() >= 2 {
            fits[k] = estimate_tempo(&times, settings.tempo_min_bpm, settings.tempo_max_bpm);
        }
    }
    for k in 1..chunk_count {
        if fits[k].is_none() {
            fits[k] = fits[k - 1];
        }
    }
    for k in (0..chunk_count.saturating_sub(1)).rev() {
        if fits[k].is_none() {
            fits[k] = fits[k + 1];
        }
    }
    if fits.iter().all(|entry| entry.is_none()) {
        return (Vec::new(), 0.0);
    }
    let tolerance = settings.tempo_change_tolerance_percent as f64;
    let mut runs: Vec<TempoRun> = Vec::new();
    let mut members: Vec<Vec<(f64, f64)>> = Vec::new();
    for k in 0..chunk_count {
        let fit = fits[k].unwrap_or(TempoFit {
            bpm: 0.0,
            confidence: 0.0,
        });
        let start = k as f64 * window;
        let end = ((k + 1) as f64 * window).min(duration.max(start + 1e-9));
        let count = onsets
            .iter()
            .filter(|onset| onset.time_seconds >= start && onset.time_seconds < end)
            .count();
        let mergeable = match runs.last() {
            Some(run) if fit.bpm > 0.0 && run.bpm > 0.0 => {
                ((run.bpm - fit.bpm).abs() / run.bpm.max(fit.bpm) * 100.0) <= tolerance
            }
            _ => false,
        };
        if mergeable {
            let last = runs.len() - 1;
            runs[last].end = end;
            runs[last].onset_count += count;
            members[last].push((fit.bpm, fit.confidence));
        } else {
            runs.push(TempoRun {
                start,
                end,
                bpm: fit.bpm,
                onset_count: count,
            });
            members.push(vec![(fit.bpm, fit.confidence)]);
        }
    }
    let mut dominant = 0usize;
    for index in 1..runs.len() {
        let stronger = runs[index].onset_count > runs[dominant].onset_count
            || (runs[index].onset_count == runs[dominant].onset_count
                && (runs[index].end - runs[index].start)
                    > (runs[dominant].end - runs[dominant].start));
        if stronger {
            dominant = index;
        }
    }
    let mut confidences: Vec<f64> = members[dominant]
        .iter()
        .filter(|(bpm, _)| *bpm > 0.0)
        .map(|(_, confidence)| *confidence)
        .collect();
    confidences.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let confidence = match confidences.len() {
        0 => 0.0,
        length => confidences[length / 2],
    };
    for (run, group) in runs.iter_mut().zip(members.into_iter()) {
        let mut bpms: Vec<f64> = group.iter().map(|(bpm, _)| *bpm).collect();
        bpms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        bpms.retain(|bpm| *bpm > 0.0);
        if let Some(median) = bpms.pop() {
            run.bpm = median;
        }
    }
    (runs, confidence)
}

/// Fits the beat grid of every tempo run: the grid phase is the one whose
/// points carry the most envelope energy, every grid beat snaps to the
/// nearest onset inside a short snap window, and beats that fall inside one
/// another across a run boundary are dropped.
fn fit_beats(
    runs: &[TempoRun],
    onsets: &[Onset],
    flux: &[f64],
    sample_rate: u32,
    hop_samples: usize,
    frame_count: usize,
) -> Vec<Beat> {
    let hop_rate = sample_rate as f64 / hop_samples as f64;
    let snap_frames = (0.04 * hop_rate).max(3.0);
    let snap_seconds = snap_frames / hop_rate;
    let peak = flux.iter().copied().fold(0.0f64, f64::max);
    let mut beats: Vec<Beat> = Vec::new();
    let mut last_time = f64::NEG_INFINITY;
    for run in runs {
        if run.bpm <= 0.0 {
            continue;
        }
        let period_frames = 60.0 / run.bpm * hop_rate;
        if !period_frames.is_finite() || period_frames < 1.0 {
            continue;
        }
        let start_frame = ((run.start * hop_rate).round() as usize).clamp(0, frame_count);
        let end_frame = ((run.end * hop_rate).round() as usize).clamp(start_frame, frame_count);
        if end_frame <= start_frame {
            continue;
        }
        let phase_steps = (period_frames.ceil() as usize).clamp(1, 8192);
        let stride = (phase_steps / 2048).max(1);
        let mut best_phase = 0.0f64;
        let mut best_score = f64::NEG_INFINITY;
        for phase in (0..phase_steps).step_by(stride) {
            let mut score = 0.0f64;
            let mut position = start_frame as f64 + phase as f64;
            let preceding = position - period_frames;
            if phase > 0 && preceding >= start_frame as f64 - snap_frames {
                let frame = (preceding.round().max(0.0) as usize).min(frame_count - 1);
                score += flux[frame];
            }
            while position < end_frame as f64 {
                let frame = (position.round() as usize).min(frame_count - 1);
                score += flux[frame];
                position += period_frames;
            }
            if score > best_score {
                best_score = score;
                best_phase = phase as f64;
            }
        }
        let mut position = start_frame as f64 + best_phase;
        let preceding = position - period_frames;
        if best_phase > 0.0 && preceding >= start_frame as f64 - snap_frames {
            position = preceding;
        }
        while position < end_frame as f64 {
            let time = position / hop_rate;
            let lower = onsets.partition_point(|onset| onset.time_seconds < time - snap_seconds);
            let mut snapped: Option<&Onset> = None;
            let mut nearest = f64::MAX;
            for onset in &onsets[lower..] {
                if onset.time_seconds >= time + snap_seconds {
                    break;
                }
                let distance = (onset.time_seconds - time).abs();
                if distance < nearest {
                    nearest = distance;
                    snapped = Some(onset);
                }
            }
            let emitted = match snapped {
                Some(onset) if nearest <= snap_seconds => {
                    Some((onset.time_seconds, onset.strength))
                }
                _ if time >= 0.0 => {
                    let frame = (position.round().max(0.0) as usize).min(frame_count - 1);
                    let strength = if peak > 0.0 { flux[frame] / peak } else { 0.0 };
                    Some((time, strength))
                }
                _ => None,
            };
            if let Some((beat_time, strength)) = emitted {
                if beat_time > last_time + 0.02 {
                    beats.push(Beat {
                        index: beats.len(),
                        time_seconds: beat_time,
                        strength,
                        bar: 0,
                        beat_in_bar: 0,
                        downbeat: false,
                    });
                    last_time = beat_time;
                }
            }
            position += period_frames;
        }
    }
    beats
}

/// Marks the downbeats: the bar rotation is the one whose beats carry the
/// greatest accent energy, and the beat that opens each bar is a downbeat.
fn mark_downbeats(beats: &mut [Beat], beats_per_bar: usize) -> Vec<usize> {
    let beats_per_bar = beats_per_bar.max(1);
    let mut energies = vec![0.0f64; beats_per_bar];
    for beat in beats.iter() {
        energies[beat.index % beats_per_bar] += beat.strength;
    }
    let mut rotation = 0usize;
    for candidate in 1..beats_per_bar {
        if energies[candidate] > energies[rotation] {
            rotation = candidate;
        }
    }
    let mut downbeats = Vec::new();
    for (position, beat) in beats.iter_mut().enumerate() {
        let position_in_bar = (position + beats_per_bar - rotation) % beats_per_bar;
        beat.beat_in_bar = position_in_bar as u64 + 1;
        beat.downbeat = position_in_bar == 0;
        let offset = position as i64 - rotation as i64;
        beat.bar = (offset / beats_per_bar as i64).max(0) as u64 + 1;
        if beat.downbeat {
            downbeats.push(beat.index);
        }
    }
    downbeats
}

/// Resolves the power-of-two FFT window size in samples from the requested
/// millisecond window and audio sample rate, without any artificial sample cap.
fn resolve_window_samples(sample_rate: u32, window_ms: f64) -> R<usize> {
    let raw_target = (sample_rate as f64 * window_ms / 1000.0).round();
    if !raw_target.is_finite() || raw_target < 0.0 || raw_target > (usize::MAX / 2) as f64 {
        return Err(format!(
            "The beat_analysis window_ms {window_ms} at {sample_rate} Hz exceeds addressable sample capacity"
        ));
    }
    let target = (raw_target as usize).max(4);
    target.checked_next_power_of_two().ok_or_else(|| {
        format!(
            "The beat_analysis window_ms {window_ms} at {sample_rate} Hz exceeds power-of-two transform size"
        )
    })
}

/// Runs the whole detection on one source.
fn analyze_source(settings: &Settings) -> R<Analysis> {
    let program = audio_io::read_media(&settings.input)?;
    let track = mono_mixdown(&program)?;
    let sample_rate = track.sample_rate;
    let channels = track.channels;
    let frames = track.frames();
    if frames == 0 {
        return Err("The beat_analysis input carries no audio frames".to_owned());
    }
    let window_samples = resolve_window_samples(sample_rate, settings.window_ms)?;
    let hop_samples = (window_samples / 4).max(1);
    let frame_count = if frames >= window_samples {
        (frames - window_samples) / hop_samples + 1
    } else {
        0
    };
    if frame_count == 0 {
        return Err(format!(
            "The beat_analysis input carries {} frame(s) of audio, which the {} sample analysis window does not cover",
            frames, window_samples
        ));
    }
    let parallelism = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let requested_workers = if settings.workers == 0 {
        parallelism
    } else {
        settings.workers.min(usize::MAX as u64) as usize
    };
    let plan = fft_plan(window_samples);
    let hann = hann_window(window_samples);
    let (flux, actual_workers) = spectral_flux(
        &track.samples,
        &plan,
        &hann,
        window_samples,
        hop_samples,
        frame_count,
        requested_workers,
    )?;
    let onsets = detect_onsets(
        &flux,
        settings.sensitivity,
        settings.tempo_max_bpm,
        sample_rate,
        hop_samples,
    );
    let duration = track.duration();
    let (runs, run_confidence) = segment_tempo(&onsets, duration, settings);
    let mut beats = fit_beats(&runs, &onsets, &flux, sample_rate, hop_samples, frame_count);
    let downbeats = mark_downbeats(&mut beats, settings.beats_per_bar as usize);
    let (tempo_bpm, tempo_confidence) = match runs.first() {
        Some(run) => (Some(run.bpm), run_confidence),
        None => (None, 0.0),
    };
    let tempo_changes = runs
        .windows(2)
        .map(|pair| TempoChange {
            at_seconds: pair[1].start,
            from_bpm: pair[0].bpm,
            to_bpm: pair[1].bpm,
        })
        .collect();
    Ok(Analysis {
        sample_rate,
        channels,
        frames,
        duration_seconds: duration,
        window_samples,
        hop_samples,
        frame_count,
        onsets,
        beats,
        downbeats,
        tempo_bpm,
        tempo_confidence,
        tempo_runs: runs,
        tempo_changes,
        workers: actual_workers,
    })
}

// ---------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------

/// Formats one duration as an `HH:MM:SS.mmm` timecode.
fn seconds_to_timecode(seconds: f64) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as i64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms / 60_000) % 60;
    let secs = (total_ms / 1_000) % 60;
    let millis = total_ms % 1_000;
    format!("{hours:02}:{minutes:02}:{secs:02}.{millis:03}")
}

/// Builds the structured report of one analysis.
fn report_json(
    analysis: &Analysis,
    settings: &Settings,
    written: &[(String, u64)],
    segments: &[SegmentOutput],
) -> Value {
    let mut out = json!({
        "operation": "beat_analysis",
        "action": settings.action,
        "input": settings.input.display().to_string(),
        "sample_rate": analysis.sample_rate,
        "channels": analysis.channels,
        "frames": analysis.frames,
        "duration_seconds": analysis.duration_seconds,
        "window_samples": analysis.window_samples,
        "hop_samples": analysis.hop_samples,
        "frame_count": analysis.frame_count,
        "sensitivity": settings.sensitivity,
        "tempo_min_bpm": settings.tempo_min_bpm,
        "tempo_max_bpm": settings.tempo_max_bpm,
        "beats_per_bar": settings.beats_per_bar,
        "tempo_window_seconds": settings.tempo_window_seconds,
        "tempo_change_tolerance_percent": settings.tempo_change_tolerance_percent,
        "workers": analysis.workers,
        "tempo_bpm": analysis.tempo_bpm,
        "tempo_confidence": analysis.tempo_confidence,
        "onset_count": analysis.onsets.len(),
        "beat_count": analysis.beats.len(),
        "downbeat_count": analysis.downbeats.len(),
        "onsets": analysis.onsets.iter().enumerate().map(|(index, onset)| json!({
            "index": index,
            "time_seconds": onset.time_seconds,
            "timecode": seconds_to_timecode(onset.time_seconds),
            "strength": onset.strength,
        })).collect::<Vec<_>>(),
        "beats": analysis.beats.iter().map(|beat| json!({
            "index": beat.index,
            "time_seconds": beat.time_seconds,
            "timecode": seconds_to_timecode(beat.time_seconds),
            "bar": beat.bar,
            "beat_in_bar": beat.beat_in_bar,
            "downbeat": beat.downbeat,
            "strength": beat.strength,
        })).collect::<Vec<_>>(),
        "tempo_runs": analysis.tempo_runs.iter().enumerate().map(|(index, run)| json!({
            "index": index,
            "start_seconds": run.start,
            "end_seconds": run.end,
            "bpm": run.bpm,
            "onset_count": run.onset_count,
        })).collect::<Vec<_>>(),
        "tempo_changes": analysis.tempo_changes.iter().enumerate().map(|(index, change)| json!({
            "index": index,
            "at_seconds": change.at_seconds,
            "from_bpm": change.from_bpm,
            "to_bpm": change.to_bpm,
        })).collect::<Vec<_>>(),
    });
    if !written.is_empty() {
        out["exports"] = json!(written
            .iter()
            .map(|(name, bytes)| json!({
                "file": name,
                "bytes": bytes,
            }))
            .collect::<Vec<_>>());
    }
    if !segments.is_empty() || settings.action == "split" {
        out["split_mode"] = json!(settings.split_mode);
        out["split_format"] = json!(settings.split_format);
        out["files"] = json!(segments
            .iter()
            .map(|segment| json!({
                "index": segment.index,
                "file": segment.file,
                "path": segment.path.display().to_string(),
                "start_seconds": segment.start,
                "end_seconds": segment.end,
                "samples": segment.samples,
                "bytes": segment.bytes,
            }))
            .collect::<Vec<_>>());
    }
    out
}

/// The BPM sidecar tag path of one source: a sibling of the source carrying
/// the `.bpm.txt` extension.
fn bpm_sidecar_path(input: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "source".to_owned());
    let parent = input
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    parent.join(format!("{stem}.bpm.txt"))
}

/// Writes the BPM sidecar tag next to the source when the switch names it and
/// a tempo was found.
fn write_bpm_tag(analysis: &Analysis, settings: &Settings) -> R<Option<PathBuf>> {
    if !settings.write_bpm_tag {
        return Ok(None);
    }
    let bpm = match analysis.tempo_bpm {
        Some(bpm) => bpm,
        None => return Ok(None),
    };
    let path = bpm_sidecar_path(&settings.input);
    refuse_parent_traversal(&path, "input")?;
    if let Ok(meta) = fs::symlink_metadata(&path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "The beat_analysis BPM sidecar {} is a symbolic link, which is refused",
                path.display()
            ));
        }
        if !settings.overwrite {
            return Err(format!(
                "The beat_analysis BPM sidecar {} already exists; the overwrite switch is off",
                path.display()
            ));
        }
    }
    fs::write(&path, format!("{bpm:.2}\n")).map_err(|error| {
        format!(
            "The beat_analysis BPM sidecar {} could not be written: {error}",
            path.display()
        )
    })?;
    Ok(Some(path))
}

/// The export file names the `export` action writes, in publication order.
const EXPORT_NAMES: [&str; 5] = [
    "report.json",
    "beats.csv",
    "onsets.csv",
    "tempo.csv",
    "chapters.txt",
];

/// The beat list as a CSV document.
fn beats_csv(beats: &[Beat]) -> String {
    let mut out = String::from("index,time_seconds,timecode,bar,beat_in_bar,downbeat,strength\n");
    for beat in beats {
        out.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            beat.index,
            beat.time_seconds,
            seconds_to_timecode(beat.time_seconds),
            beat.bar,
            beat.beat_in_bar,
            beat.downbeat,
            beat.strength,
        ));
    }
    out
}

/// The onset list as a CSV document.
fn onsets_csv(onsets: &[Onset]) -> String {
    let mut out = String::from("index,time_seconds,timecode,strength\n");
    for (index, onset) in onsets.iter().enumerate() {
        out.push_str(&format!(
            "{},{},{},{}\n",
            index,
            onset.time_seconds,
            seconds_to_timecode(onset.time_seconds),
            onset.strength,
        ));
    }
    out
}

/// The tempo runs and the tempo changes between them as one CSV document.
fn tempo_csv(runs: &[TempoRun], changes: &[TempoChange]) -> String {
    let mut out = String::from("kind,index,start_seconds,end_seconds,bpm,onset_count\n");
    for (index, run) in runs.iter().enumerate() {
        out.push_str(&format!(
            "run,{},{},{},{},{}\n",
            index, run.start, run.end, run.bpm, run.onset_count
        ));
    }
    for (index, change) in changes.iter().enumerate() {
        out.push_str(&format!(
            "change,{},{},{},{},\n",
            index, change.at_seconds, change.at_seconds, change.to_bpm
        ));
    }
    out
}

/// The bar list as a chapter document: one chapter per bar, carrying its
/// label, its start timecode, and its end timecode.
fn chapters_txt(analysis: &Analysis) -> String {
    let mut out = String::from("number\tlabel\tstart_timecode\tend_timecode\n");
    let downbeat_times: Vec<f64> = analysis
        .beats
        .iter()
        .filter(|beat| beat.downbeat)
        .map(|beat| beat.time_seconds)
        .collect();
    for (index, start) in downbeat_times.iter().enumerate() {
        let end = downbeat_times
            .get(index + 1)
            .copied()
            .unwrap_or(analysis.duration_seconds);
        let bpm = analysis
            .tempo_runs
            .iter()
            .find(|run| *start >= run.start && *start < run.end)
            .map(|run| run.bpm)
            .or(analysis.tempo_bpm)
            .unwrap_or(0.0);
        let last = (end - 0.001).max(*start);
        out.push_str(&format!(
            "{}\tBar {} @ {:.2} BPM\t{}\t{}\n",
            index + 1,
            index + 1,
            bpm,
            seconds_to_timecode(*start),
            seconds_to_timecode(last),
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Atomic staged publication
// ---------------------------------------------------------------------------

/// Refuses parent-directory traversal in a destination path before any file
/// is created or written.
fn refuse_parent_traversal(path: &Path, key: &str) -> R<()> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "The beat_analysis {key} carries parent-directory traversal ('..'), which is refused: {}",
            path.display()
        ));
    }
    Ok(())
}

/// The backup of one target, kept for the rollback of a failed publish.
struct PublishState {
    backups: Vec<(PathBuf, PathBuf)>,
    fresh: Vec<PathBuf>,
}

/// Checks collision and symlink safety for a batch of targets before any
/// staging file is written.
fn check_targets_writable(targets: &[PathBuf], overwrite: bool) -> R<()> {
    for target in targets {
        match fs::symlink_metadata(target) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "The beat_analysis output {} is a symbolic link, which is refused",
                    target.display()
                ));
            }
            Ok(_) if overwrite => {}
            Ok(_) => {
                return Err(format!(
                    "The beat_analysis output {} already exists; the overwrite switch is off",
                    target.display()
                ))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "The beat_analysis output {} could not be inspected: {error}",
                    target.display()
                ));
            }
        }
    }
    Ok(())
}

/// Allocates a unique sibling file in `directory` via `create_new(true)` so
/// staging and backup operations never clobber or delete pre-existing user
/// files at predictable names.
fn create_unique_sibling_file(
    directory: &Path,
    target_name: &str,
    role: &str,
) -> R<(PathBuf, fs::File)> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    static SIBLING_SEQ: AtomicU64 = AtomicU64::new(1);

    let pid = std::process::id();
    for attempt in 0u64..64 {
        let seq = SIBLING_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mut h1 = RandomState::new().build_hasher();
        h1.write_u32(pid);
        h1.write_u64(seq);
        h1.write_u128(nanos);
        h1.write_u64(attempt);
        let r1 = h1.finish();
        let mut h2 = RandomState::new().build_hasher();
        h2.write_u64(r1 ^ 0x9E37_79B9_7F4A_7C15);
        h2.write(role.as_bytes());
        h2.write(target_name.as_bytes());
        let r2 = h2.finish();

        // The target name comes last so the sibling keeps the target's file
        // extension; staged wave segments must still read as ".wav" for the
        // wave writer.
        let candidate = directory.join(format!(
            ".beat-analysis-{role}-{pid:x}-{seq:x}-{r1:016x}{r2:016x}-{target_name}"
        ));
        if fs::symlink_metadata(&candidate).is_ok() {
            continue;
        }
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "The beat_analysis {role} file {} could not be created: {error}",
                    candidate.display()
                ));
            }
        }
    }
    Err(format!(
        "Could not allocate a unique beat_analysis {role} file in {}",
        directory.display()
    ))
}

/// Atomically publishes staged files over their targets, rolling back cleanly
/// on any error.
fn commit_staged(staged: &[(PathBuf, PathBuf)]) -> R<()> {
    let mut state = PublishState {
        backups: Vec::new(),
        fresh: Vec::new(),
    };
    let outcome = publish_staged(staged, &mut state);
    if let Err(error) = outcome {
        rollback(staged, &state);
        return Err(error);
    }
    for (backup, _) in &state.backups {
        let _ = fs::remove_file(backup);
    }
    Ok(())
}

/// Publishes every staged file over its target, keeping an exclusively-owned
/// unique backup of every replaced target for rollback without ever removing
/// pre-existing files at predictable names.
fn publish_staged(staged: &[(PathBuf, PathBuf)], state: &mut PublishState) -> R<()> {
    for (staging, target) in staged {
        let mut backed_up_current = false;
        match fs::symlink_metadata(target) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "The beat_analysis target {} is a symbolic link, which is refused",
                    target.display()
                ));
            }
            Ok(_) => {
                let parent = target
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let (backup, placeholder) =
                    create_unique_sibling_file(parent, &target_display(target), "backup")?;
                drop(placeholder);
                if let Err(error) = fs::rename(target, &backup) {
                    let _ = fs::remove_file(&backup);
                    return Err(format!(
                        "The beat_analysis target {} could not be backed up: {error}",
                        target.display()
                    ));
                }
                state.backups.push((backup, target.clone()));
                backed_up_current = true;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                state.fresh.push(target.clone());
            }
            Err(error) => {
                return Err(format!(
                    "The beat_analysis target {} could not be inspected: {error}",
                    target.display()
                ));
            }
        }
        if let Err(error) = fs::rename(staging, target) {
            if backed_up_current {
                if let Some((backup, original)) = state.backups.pop() {
                    let _ = fs::rename(&backup, &original);
                }
            } else {
                state.fresh.pop();
            }
            return Err(format!(
                "The beat_analysis output {} could not be published: {error}",
                target.display()
            ));
        }
    }
    Ok(())
}

/// The file name of one path, for a staging or backup name.
fn target_display(target: &Path) -> String {
    target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "beat-analysis".to_owned())
}

/// Rolls a failed publish back: every replaced target is restored from its
/// backup, every fresh target is removed, and every staging file is cleared.
fn rollback(staged: &[(PathBuf, PathBuf)], state: &PublishState) {
    for (backup, target) in state.backups.iter().rev() {
        let _ = fs::rename(backup, target);
    }
    for target in state.fresh.iter().rev() {
        let _ = fs::remove_file(target);
    }
    for (staging, _) in staged {
        let _ = fs::remove_file(staging);
    }
}

/// Writes a batch of files into the destination folder by a staged publish:
/// the collision check runs before any file is touched, every file is written
/// to a unique exclusively-created sibling first, and a failure part-way
/// through rolls every published file back without touching unrelated files
/// in the folder.
fn write_exports(
    directory: &Path,
    overwrite: bool,
    files: &[(String, Vec<u8>)],
) -> R<Vec<(String, u64)>> {
    refuse_parent_traversal(directory, "output")?;
    if !directory.is_dir() {
        fs::create_dir_all(directory).map_err(|error| {
            format!(
                "The beat_analysis output {} could not be created: {error}",
                directory.display()
            )
        })?;
    }
    let targets: Vec<PathBuf> = files.iter().map(|(name, _)| directory.join(name)).collect();
    check_targets_writable(&targets, overwrite)?;
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (name, bytes) in files {
        let target = directory.join(name);
        let (staging, mut file) = match create_unique_sibling_file(directory, name, "staging") {
            Ok(pair) => pair,
            Err(error) => {
                for (previous, _) in &staged {
                    let _ = fs::remove_file(previous);
                }
                return Err(error);
            }
        };
        if let Err(error) = file.write_all(bytes).and_then(|_| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&staging);
            for (previous, _) in &staged {
                let _ = fs::remove_file(previous);
            }
            return Err(format!(
                "The beat_analysis staging file {} could not be written: {error}",
                staging.display()
            ));
        }
        drop(file);
        staged.push((staging, target));
    }
    commit_staged(&staged)?;
    Ok(files
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.len() as u64))
        .collect())
}

// ---------------------------------------------------------------------------
// The media split
// ---------------------------------------------------------------------------

/// One written audio segment produced by the `split` action.
struct SegmentOutput {
    index: usize,
    file: String,
    path: PathBuf,
    start: f64,
    end: f64,
    samples: usize,
    bytes: u64,
}

/// The split boundaries of one analysis: every beat or every downbeat, closed
/// by the start and the end of the timeline.
fn split_bounds(analysis: &Analysis, mode: &str) -> Vec<f64> {
    let mut bounds: Vec<f64> = analysis
        .beats
        .iter()
        .filter(|beat| if mode == "bars" { beat.downbeat } else { true })
        .map(|beat| beat.time_seconds)
        .filter(|time| *time > 1e-9 && *time < analysis.duration_seconds - 1e-9)
        .collect();
    bounds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    bounds.dedup_by(|a, b| (*b - *a).abs() < 1e-6);
    let mut edges = vec![0.0f64];
    edges.extend(bounds);
    edges.push(analysis.duration_seconds);
    edges
}

/// Splits the source audio into the segments the boundaries name, publishing
/// every segment by the staged publication.
fn split_media(
    analysis: &Analysis,
    settings: &Settings,
    track: &Soundtrack,
) -> R<(Vec<SegmentOutput>, Vec<(String, u64)>)> {
    let directory = settings
        .output
        .as_deref()
        .ok_or("The beat_analysis field output is required")?;
    refuse_parent_traversal(directory, "output")?;
    let edges = split_bounds(analysis, &settings.split_mode);
    let format = match settings.split_format.as_str() {
        "float32" => WaveFormat::Float32,
        _ => WaveFormat::Pcm16,
    };
    let stride = track.channels.max(1);
    let frames = track.frames();
    let mut plan: Vec<(usize, usize, String)> = Vec::new();
    for pair in edges.windows(2) {
        let (start, end) = (pair[0], pair[1]);
        if end <= start {
            continue;
        }
        let first = (start * track.sample_rate as f64).round() as usize;
        let last = (end * track.sample_rate as f64).round() as usize;
        let first = first.min(frames);
        let last = last.max(first + 1).min(frames);
        if last <= first {
            continue;
        }
        plan.push((first, last, format!("segment_{:04}.wav", plan.len())));
    }
    if plan.is_empty() {
        return Err("The beat_analysis analysis found no beats or bars to split on".to_owned());
    }
    if !directory.is_dir() {
        fs::create_dir_all(directory).map_err(|error| {
            format!(
                "The beat_analysis output {} could not be created: {error}",
                directory.display()
            )
        })?;
    }
    let targets: Vec<PathBuf> = plan
        .iter()
        .map(|(_, _, name)| directory.join(name))
        .collect();
    check_targets_writable(&targets, settings.overwrite)?;
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::new();
    let mut outputs: Vec<SegmentOutput> = Vec::new();
    for (index, (first, last, name)) in plan.into_iter().enumerate() {
        let target = directory.join(&name);
        let (staging, _) = create_unique_sibling_file(directory, &name, "staging")?;
        let segment = Soundtrack::new(
            track.sample_rate,
            stride,
            track.samples[first * stride..last * stride].to_vec(),
        );
        if let Err(error) = write_wave(&staging, &segment, format) {
            let _ = fs::remove_file(&staging);
            for (previous, _) in &staged {
                let _ = fs::remove_file(previous);
            }
            return Err(error);
        }
        let bytes = fs::metadata(&staging).map(|meta| meta.len()).unwrap_or(0);
        staged.push((staging, target.clone()));
        outputs.push(SegmentOutput {
            index,
            file: name.clone(),
            path: target,
            start: first as f64 / track.sample_rate as f64,
            end: last as f64 / track.sample_rate as f64,
            samples: last - first,
            bytes,
        });
    }
    commit_staged(&staged)?;
    let written: Vec<(String, u64)> = outputs
        .iter()
        .map(|segment| (segment.file.clone(), segment.bytes))
        .collect();
    Ok((outputs, written))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs the `analyze` action: the detection and its report, with the optional
/// BPM sidecar tag, and no other files written.
fn analyse(analysis: &Analysis, settings: &Settings) -> R<Value> {
    let sidecar = write_bpm_tag(analysis, settings)?;
    let mut report = report_json(analysis, settings, &[], &[]);
    if let Some(path) = sidecar {
        report["bpm_sidecar"] = json!(path.display().to_string());
    }
    Ok(report)
}

/// Runs the `export` action: the detection, the five export files, and the
/// report that carries them.
fn export(analysis: &Analysis, settings: &Settings) -> R<Value> {
    let directory = settings
        .output
        .as_deref()
        .ok_or("The beat_analysis field output is required")?;
    let report = report_json(analysis, settings, &[], &[]);
    let files: Vec<(String, Vec<u8>)> = vec![
        (
            EXPORT_NAMES[0].to_owned(),
            serde_json::to_vec_pretty(&report).map_err(|error| {
                format!("The beat_analysis report could not be encoded: {error}")
            })?,
        ),
        (
            EXPORT_NAMES[1].to_owned(),
            beats_csv(&analysis.beats).into_bytes(),
        ),
        (
            EXPORT_NAMES[2].to_owned(),
            onsets_csv(&analysis.onsets).into_bytes(),
        ),
        (
            EXPORT_NAMES[3].to_owned(),
            tempo_csv(&analysis.tempo_runs, &analysis.tempo_changes).into_bytes(),
        ),
        (
            EXPORT_NAMES[4].to_owned(),
            chapters_txt(analysis).into_bytes(),
        ),
    ];
    let written = write_exports(directory, settings.overwrite, &files)?;
    let sidecar = write_bpm_tag(analysis, settings)?;
    let mut report = report_json(analysis, settings, &written, &[]);
    if let Some(path) = sidecar {
        report["bpm_sidecar"] = json!(path.display().to_string());
    }
    Ok(report)
}

/// Runs the `split` action: the detection, the audio segments, and the report
/// that carries them.
fn split(analysis: &Analysis, settings: &Settings) -> R<Value> {
    let program = audio_io::read_media(&settings.input)?;
    let track = mono_mixdown(&program)?;
    let (outputs, written) = split_media(analysis, settings, &track)?;
    let sidecar = write_bpm_tag(analysis, settings)?;
    let mut report = report_json(analysis, settings, &written, &outputs);
    if let Some(path) = sidecar {
        report["bpm_sidecar"] = json!(path.display().to_string());
    }
    Ok(report)
}

/// Runs the operation on one request: the detection, and the report, export
/// publication, or audio split the action names.
pub fn operation(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or_else(|| "The beat_analysis request must be an object".to_owned())?;
    let settings = settings_from(fields, true)?;
    let analysis = analyze_source(&settings)?;
    match settings.action.as_str() {
        "analyze" => analyse(&analysis, &settings),
        "export" => export(&analysis, &settings),
        "split" => split(&analysis, &settings),
        other => Err(format!("Unknown beat_analysis action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_window_uses_cosine_and_is_symmetric() {
        assert!(hann_window(0).is_empty());
        assert_eq!(hann_window(1), vec![1.0]);

        for size in [4usize, 17, 256, 2048] {
            let window = hann_window(size);
            assert_eq!(window.len(), size);
            assert!(
                window[0].abs() < 1e-12,
                "hann[{size}][0] must be 0, got {}",
                window[0]
            );
            assert!(
                window[size - 1].abs() < 1e-12,
                "hann[{size}][end] must be 0, got {}",
                window[size - 1]
            );
            for i in 0..size {
                let expected =
                    0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / (size - 1) as f64).cos());
                assert!(
                    (window[i] - expected).abs() < 1e-12,
                    "hann[{size}][{i}] = {}, expected {expected}",
                    window[i]
                );
                assert!(
                    (0.0..=1.0).contains(&window[i]),
                    "hann[{size}][{i}] outside [0, 1]: {}",
                    window[i]
                );
                assert!(
                    (window[i] - window[size - 1 - i]).abs() < 1e-12,
                    "hann[{size}] must be symmetric at {i}"
                );
            }
            if size % 2 == 1 {
                assert!(
                    (window[size / 2] - 1.0).abs() < 1e-12,
                    "odd Hann window peaks at 1.0"
                );
            } else {
                assert!(window[size / 2] > 0.7, "even Hann window peaks near center");
            }
        }
    }

    #[test]
    fn fit_beats_preserves_initial_downbeat_when_phase_is_near_period() {
        let sample_rate = 44_100u32;
        let hop_samples = 512usize;
        let hop_rate = sample_rate as f64 / hop_samples as f64;
        let frame_count = 1030usize;
        let mut flux = vec![0.0f64; frame_count];
        let mut onsets = Vec::new();

        // Click 0 at t=0.0s (frame 0), clicks 1..23 at 0.5*k s whose STFT peaks
        // land two frames early (~41, 84, 127, ...) so best_phase is near period_frames.
        flux[0] = 0.05;
        onsets.push(Onset {
            time_seconds: 0.0,
            strength: 0.05,
        });
        for k in 1..24usize {
            let click_time = 0.5 * k as f64;
            let frame = ((click_time * hop_rate).round() as usize).saturating_sub(2);
            let strength = if k % 4 == 0 { 1.0 } else { 0.5 };
            flux[frame] = strength;
            onsets.push(Onset {
                time_seconds: frame as f64 / hop_rate,
                strength,
            });
        }
        let runs = vec![TempoRun {
            start: 0.0,
            end: 12.0,
            bpm: 120.0,
            onset_count: onsets.len(),
        }];
        let mut beats = fit_beats(&runs, &onsets, &flux, sample_rate, hop_samples, frame_count);
        let downbeats = mark_downbeats(&mut beats, 4);

        assert_eq!(beats.len(), 24, "all 24 beats must be preserved: {beats:?}");
        assert!(
            beats[0].time_seconds.abs() < 1e-9,
            "first beat must preserve t=0.0s onset, got {:?}",
            beats[0]
        );
        assert_eq!(beats[0].bar, 1);
        assert_eq!(beats[0].beat_in_bar, 1);
        assert!(beats[0].downbeat, "beat 0 must be the bar-1 downbeat");
        assert_eq!(downbeats, vec![0, 4, 8, 12, 16, 20]);
    }

    #[test]
    fn fit_beats_skips_preceding_grid_point_before_zero_without_onset() {
        let sample_rate = 44_100u32;
        let hop_samples = 512usize;
        let hop_rate = sample_rate as f64 / hop_samples as f64;
        let frame_count = 1030usize;
        let mut flux = vec![0.0f64; frame_count];
        let mut onsets = Vec::new();

        // Silence at t=0.0s; first click is at 0.5s (frame 41).
        for k in 1..24usize {
            let click_time = 0.5 * k as f64;
            let frame = ((click_time * hop_rate).round() as usize).saturating_sub(2);
            let strength = if (k - 1) % 4 == 0 { 1.0 } else { 0.5 };
            flux[frame] = strength;
            onsets.push(Onset {
                time_seconds: frame as f64 / hop_rate,
                strength,
            });
        }
        let runs = vec![TempoRun {
            start: 0.0,
            end: 12.0,
            bpm: 120.0,
            onset_count: onsets.len(),
        }];
        let beats = fit_beats(&runs, &onsets, &flux, sample_rate, hop_samples, frame_count);

        assert!(!beats.is_empty());
        assert!(
            beats.iter().all(|b| b.time_seconds >= 0.0),
            "no negative beat timestamps: {beats:?}"
        );
        assert!(
            (beats[0].time_seconds - 0.5).abs() < 0.05,
            "first beat must start near 0.5s when t=0.0s is silent, got {:?}",
            beats[0]
        );
    }

    #[test]
    fn window_samples_honors_large_windows_without_32768_cap() {
        assert_eq!(resolve_window_samples(44_100, 46.0).unwrap(), 2048);
        assert_eq!(resolve_window_samples(44_100, 1.0).unwrap(), 64);
        assert_eq!(resolve_window_samples(44_100, 1000.0).unwrap(), 65_536);
        assert_eq!(resolve_window_samples(44_100, 10_000.0).unwrap(), 524_288);
        assert_eq!(resolve_window_samples(96_000, 10_000.0).unwrap(), 1_048_576);
    }

    #[test]
    fn sensitivity_validation_has_no_1000_ceiling_and_rejects_non_positive() {
        for valid in [1e-6, 0.001, 0.01, 1.0, 1000.0, 1001.0, 50_000.0, 1e9] {
            let mut req = Map::new();
            req.insert("action".into(), json!("analyze"));
            req.insert("input".into(), json!("sample.wav"));
            req.insert("sensitivity".into(), json!(valid));
            assert!(
                validate_request_fields(&req).is_ok(),
                "sensitivity {valid} must be accepted"
            );
            assert!(
                validate_default_field("sensitivity", json!(valid)).is_ok(),
                "default sensitivity {valid} must be accepted"
            );
        }
        for invalid in [json!(0.0), json!(-0.01), json!(-100.0), json!("high")] {
            let mut req = Map::new();
            req.insert("action".into(), json!("analyze"));
            req.insert("input".into(), json!("sample.wav"));
            req.insert("sensitivity".into(), invalid.clone());
            assert!(
                validate_request_fields(&req).is_err(),
                "sensitivity {invalid} must be rejected"
            );
            assert!(
                validate_default_field("sensitivity", invalid.clone()).is_err(),
                "default sensitivity {invalid} must be rejected"
            );
        }

        // Subnormal / extreme sensitivities do not produce NaN or panic in onset detection.
        let flux = vec![0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0, 0.0];
        let high = detect_onsets(&flux, 50_000.0, 220, 44_100, 512);
        assert!(!high.is_empty());
        let tiny = detect_onsets(&flux, 1e-320, 220, 44_100, 512);
        assert!(tiny.is_empty());
    }

    #[test]
    fn spectral_flux_reports_actual_workers_without_clamping_to_host_cpus() {
        let host_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let window_samples = 64usize;
        let hop_samples = 16usize;
        let frame_count = host_cpus + 12;
        let sample_count = window_samples + (frame_count - 1) * hop_samples;
        let mono: Vec<f32> = (0..sample_count)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let plan = fft_plan(window_samples);
        let hann = hann_window(window_samples);

        let (baseline, w1) = spectral_flux(
            &mono,
            &plan,
            &hann,
            window_samples,
            hop_samples,
            frame_count,
            1,
        )
        .unwrap();
        assert_eq!(w1, 1);

        let above_cpus = host_cpus + 4;
        let (over_cpu_flux, w_above) = spectral_flux(
            &mono,
            &plan,
            &hann,
            window_samples,
            hop_samples,
            frame_count,
            above_cpus,
        )
        .unwrap();
        assert_eq!(
            w_above, above_cpus,
            "explicit worker count above host CPUs must not be clamped to host CPUs"
        );
        assert_eq!(over_cpu_flux, baseline);

        let (over_frames_flux, w_capped_by_frames) = spectral_flux(
            &mono,
            &plan,
            &hann,
            window_samples,
            hop_samples,
            frame_count,
            frame_count + 100,
        )
        .unwrap();
        assert_eq!(
            w_capped_by_frames, frame_count,
            "reported worker count must reflect actual active workers bounded only by frame_count"
        );
        assert_eq!(over_frames_flux, baseline);

        let (_, w_single_frame) =
            spectral_flux(&mono, &plan, &hann, window_samples, hop_samples, 1, 8).unwrap();
        assert_eq!(w_single_frame, 1);
    }
}
