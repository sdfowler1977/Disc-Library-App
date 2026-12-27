//! Audio stem separation and voice isolation.
//!
//! One audio file becomes the stems it is built from: the voice, the harmonic
//! accompaniment, the percussive part, and what is left of the mix. The
//! separation is spectral masking over a short-time transform. A median filter
//! along time keeps the sustaining pitches and reads them as harmonic; a median
//! filter along frequency keeps the interrupts and reads them as percussive;
//! spectral flatness reads tonality against noise; the centre of a stereo pair
//! reads a front-anchored voice. Four gains per frame and bin come from those
//! measurements and sum to one, so the stems add back to the source sample for
//! sample and no energy is invented or lost.
//!
//! The same measurements run live. [`filter::VoiceIsolateFilter`] holds the
//! frames the harmonic median still reads and the overlap-add carry the
//! synthesis needs, and turns each block of a stream that has not finished
//! arriving into the voice that block carries. Its output agrees with the
//! whole-file path on every sample both of them cover.
//!
//! Nothing here calls outside the program. The transform, the windows, the
//! median filters, the masks and the synthesis are in this module and its two
//! siblings; the container reading and writing comes from the audio track
//! splitter's own codecs, which this operation reuses rather than replaces.
//! The encoders write no vendor string and no provenance, so an output carries
//! nothing about who made it.
//!
//! Every parameter is a setting: the transform length and hop, the window and
//! its shape, the mask strength, both median widths, the voice band and its two
//! evidence weights, the share of the residual left in the harmonic and
//! percussive stems, the output container, bit depth, float layout and bitrate,
//! the file-name template, the peak policy, the tag policy, the live block
//! size, and the worker count. The resource mode sets the memory and worker
//! ceilings and the uncapped mode lifts them.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::audio_track_splitter::audio_codecs::{self, PcmTrack};
use crate::audio_track_splitter::mkv_audio;
use crate::audio_track_splitter::mp4_audio;
use crate::audio_track_splitter::stream::{
    self, decode_input, detect_format, render_output, resolve_output_format, InputFormat,
    OutputFormat,
};
use crate::audio_track_splitter::tags::{read_input_tags, TrackTags};
use crate::memory_budget::{
    self, unload_shared, BudgetPolicy, LoadFailure, ResourceMode, UNBOUNDED_CEILING,
};

use filter::VoiceIsolateFilter;
use stems::{Separation, SeparationPolicy, Stem};
use stft::WindowKind;

pub mod filter;
pub mod stft;
pub mod stems;

pub use crate::audio_track_splitter::stream::OUTPUT_FORMAT_CHOICES;
pub use stft::WINDOW_CHOICES;
pub use stems::STEM_CHOICES;

/// The result type every failure in this operation reports through.
pub type R<T> = Result<T, String>;

/// The transform length a separation starts from.
const DEFAULT_FFT_SIZE: usize = 4096;
/// The hop a separation starts from: a quarter of the transform length.
const DEFAULT_HOP_SIZE: usize = 1024;
/// The window family a separation starts from.
const DEFAULT_WINDOW: &str = "hann";
/// The Kaiser shape parameter a separation starts from.
const DEFAULT_KAISER_BETA: f64 = 8.0;
/// The mask sharpness a separation starts from: one leaves every cue linear.
const DEFAULT_MASK_STRENGTH: f64 = 1.0;
/// The harmonic median width a separation starts from, in frames.
const DEFAULT_HPSS_TIME_WIDTH: usize = 31;
/// The percussive median width a separation starts from, in bins.
const DEFAULT_HPSS_FREQ_WIDTH: usize = 13;
/// The bottom of the voice band a separation starts from, in hertz.
const DEFAULT_VOICE_BAND_LOW_HZ: f64 = 120.0;
/// The top of the voice band a separation starts from, in hertz.
const DEFAULT_VOICE_BAND_HIGH_HZ: f64 = 8000.0;
/// The weight the stereo centre carries in the voice evidence.
const DEFAULT_VOICE_CENTER_WEIGHT: f64 = 1.0;
/// The weight tonality carries in the voice evidence.
const DEFAULT_VOICE_TONALITY_WEIGHT: f64 = 1.0;
/// The share of the noise-like remainder the harmonic and percussive stems
/// keep: one leaves all of it in them, zero moves all of it to the residual.
const DEFAULT_RESIDUAL_SHARE: f64 = 1.0;
/// The container stems are written to.
const DEFAULT_OUTPUT_FORMAT: &str = "wav";
/// The PCM width stems are written at.
const DEFAULT_OUTPUT_BIT_DEPTH: u8 = 24;
/// Whether stems are written as float rather than integer PCM.
const DEFAULT_OUTPUT_FLOAT: bool = false;
/// The compressed bitrate stems are written at; zero leaves the encoder's own.
const DEFAULT_BITRATE_KBPS: u32 = 0;
/// The file-name template a stem is written under.
const DEFAULT_STEM_TEMPLATE: &str = "{source} - {stem}";
/// Whether a stem is scaled to a peak level rather than left at its own.
const DEFAULT_STEM_PEAK_NORMALIZE: bool = false;
/// The peak level a normalized stem is scaled to.
const DEFAULT_STEM_PEAK_TARGET: f64 = 1.0;
/// Whether stems copy non-playback input tags and add track-number comments.
/// Off by default so outputs carry only metadata required for playback.
const DEFAULT_WRITE_TAGS: bool = false;
/// The block size the live filter is fed; zero derives one from the transform.
const DEFAULT_STREAM_BLOCK_SAMPLES: usize = 0;
/// The worker count a run starts from; zero takes the resource mode's.
const DEFAULT_WORKERS: usize = 0;

/// The counter that keeps staged temporary file names distinct.
static RESOURCE_SEQ: AtomicUsize = AtomicUsize::new(0);

/// One stem separation or voice isolate request.
///
/// The fields a saved default may carry are the ones
/// [`SAVED_DEFAULT_FIELDS`] names; `action`, `input`, `output_dir` and `stems`
/// belong to the run and are not persisted.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct StemRequest {
    /// The action to run.
    action: Option<String>,
    /// The audio file to read.
    input: Option<String>,
    /// The folder the stems are written to.
    output_dir: Option<String>,
    /// The stems to write; every stem when absent.
    stems: Option<Vec<String>>,
    /// The transform length one frame covers.
    fft_size: Option<usize>,
    /// The step between the starts of two frames.
    hop_size: Option<usize>,
    /// The window family every frame uses.
    window: Option<String>,
    /// The shape parameter of the Kaiser window.
    kaiser_beta: Option<f64>,
    /// How hard the mask is sharpened around each cue.
    mask_strength: Option<f64>,
    /// The width of the harmonic median, in frames.
    hpss_time_width: Option<usize>,
    /// The width of the percussive median, in bins.
    hpss_freq_width: Option<usize>,
    /// The bottom of the voice band, in hertz.
    voice_band_low_hz: Option<f64>,
    /// The top of the voice band, in hertz.
    voice_band_high_hz: Option<f64>,
    /// The weight the stereo centre carries in the voice evidence.
    voice_center_weight: Option<f64>,
    /// The weight tonality carries in the voice evidence.
    voice_tonality_weight: Option<f64>,
    /// The share of the noise-like remainder the harmonic and percussive stems
    /// keep.
    residual_share: Option<f64>,
    /// The container the stems are written to.
    output_format: Option<String>,
    /// The PCM width the stems are written at.
    output_bit_depth: Option<u8>,
    /// Whether the stems are written as float rather than integer PCM.
    output_float: Option<bool>,
    /// The compressed bitrate the stems are written at; zero leaves the
    /// encoder's own.
    bitrate_kbps: Option<u32>,
    /// The file-name template a stem is written under.
    stem_template: Option<String>,
    /// Whether a stem is scaled to a peak level rather than left at its own.
    stem_peak_normalize: Option<bool>,
    /// The peak level a normalized stem is scaled to.
    stem_peak_target: Option<f64>,
    /// Whether stems carry the playback tags of their input.
    write_tags: Option<bool>,
    /// The block size the live filter is fed; zero derives one from the
    /// transform.
    stream_block_samples: Option<usize>,
    /// The worker count a run uses; zero takes the resource mode's.
    workers: Option<usize>,
}

/// The fields a saved default may carry.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "fft_size",
    "hop_size",
    "window",
    "kaiser_beta",
    "mask_strength",
    "hpss_time_width",
    "hpss_freq_width",
    "voice_band_low_hz",
    "voice_band_high_hz",
    "voice_center_weight",
    "voice_tonality_weight",
    "residual_share",
    "output_format",
    "output_bit_depth",
    "output_float",
    "bitrate_kbps",
    "stem_template",
    "stem_peak_normalize",
    "stem_peak_target",
    "write_tags",
    "stream_block_samples",
    "workers",
];

/// Run one stem separation action.
pub fn operation(input: &Value) -> R<Value> {
    let request: StemRequest = serde_json::from_value(input.clone())
        .map_err(|e| format!("audio_stem_separation: {e}"))?;
    match request
        .action
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("status")
        .to_ascii_lowercase()
        .as_str()
    {
        "analyze" | "analyse" => analyze(&request),
        "separate" | "stems" => separate(&request),
        "voice_isolate" | "isolate" | "voice" => voice_isolate(&request),
        "status" => status(),
        other => Err(format!(
            "audio_stem_separation: unknown action {other:?}; use analyze, separate, voice_isolate or status"
        )),
    }
}

/// The built-in defaults every layer of the registry falls back to.
fn builtin_defaults() -> Value {
    json!({
        "fft_size": DEFAULT_FFT_SIZE,
        "hop_size": DEFAULT_HOP_SIZE,
        "window": DEFAULT_WINDOW,
        "kaiser_beta": DEFAULT_KAISER_BETA,
        "mask_strength": DEFAULT_MASK_STRENGTH,
        "hpss_time_width": DEFAULT_HPSS_TIME_WIDTH,
        "hpss_freq_width": DEFAULT_HPSS_FREQ_WIDTH,
        "voice_band_low_hz": DEFAULT_VOICE_BAND_LOW_HZ,
        "voice_band_high_hz": DEFAULT_VOICE_BAND_HIGH_HZ,
        "voice_center_weight": DEFAULT_VOICE_CENTER_WEIGHT,
        "voice_tonality_weight": DEFAULT_VOICE_TONALITY_WEIGHT,
        "residual_share": DEFAULT_RESIDUAL_SHARE,
        "output_format": DEFAULT_OUTPUT_FORMAT,
        "output_bit_depth": DEFAULT_OUTPUT_BIT_DEPTH,
        "output_float": DEFAULT_OUTPUT_FLOAT,
        "bitrate_kbps": DEFAULT_BITRATE_KBPS,
        "stem_template": DEFAULT_STEM_TEMPLATE,
        "stem_peak_normalize": DEFAULT_STEM_PEAK_NORMALIZE,
        "stem_peak_target": DEFAULT_STEM_PEAK_TARGET,
        "write_tags": DEFAULT_WRITE_TAGS,
        "stream_block_samples": DEFAULT_STREAM_BLOCK_SAMPLES,
        "workers": DEFAULT_WORKERS,
    })
}

/// Check a whole request JSON value for schema and action validity, used to
/// attach specific rejection reasons when a contract check fails.
pub fn validate_request_value(input: &Value) -> R<()> {
    let request: StemRequest = serde_json::from_value(input.clone())
        .map_err(|e| format!("audio_stem_separation: {e}"))?;
    match request
        .action
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("status")
        .to_ascii_lowercase()
        .as_str()
    {
        "analyze" | "analyse" | "separate" | "stems" | "voice_isolate" | "isolate" | "voice"
        | "status" => {}
        other => {
            return Err(format!(
                "audio_stem_separation: unknown action {other:?}; use analyze, separate, voice_isolate or status"
            ));
        }
    }
    requested_stems(&request)?;
    validate_request(&request, 0)
}

/// Check a map of saved defaults against the operation's own bounds.
pub fn validate_defaults(saved: &Map<String, Value>) -> R<()> {
    let mut map = builtin_defaults();
    if let Some(object) = map.as_object_mut() {
        for (key, value) in saved {
            object.insert(key.clone(), value.clone());
        }
    }
    let request: StemRequest = serde_json::from_value(map)
        .map_err(|e| format!("audio_stem_separation: {e}"))?;
    validate_request(&request, 0)
}

/// Check one saved default field against the operation's own bounds.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut map = builtin_defaults();
    if let Some(object) = map.as_object_mut() {
        object.insert(field.to_owned(), value);
    }
    let request: StemRequest = serde_json::from_value(map)
        .map_err(|e| format!("audio_stem_separation: {e}"))?;
    validate_request(&request, 0)
}

/// Check a whole request against the operation's bounds.
///
/// A sample rate of zero means no signal has been read yet, so the rate
/// bound on the voice band is left to the run that reads a real input.
fn validate_request(request: &StemRequest, sample_rate: u32) -> R<()> {
    policy_from(request, sample_rate)?;
    if let Some(value) = request.output_format.as_deref() {
        OutputFormat::from_option(value)?;
    }
    if let Some(depth) = request.output_bit_depth {
        if !(8..=32).contains(&depth) {
            return Err(format!(
                "audio_stem_separation: output_bit_depth {depth} is not a carried PCM width; use 8, 16, 24 or 32"
            ));
        }
    }
    if let Some(target) = request.stem_peak_target {
        if !target.is_finite() || target <= 0.0 || target > 1.0 {
            return Err(format!(
                "audio_stem_separation: stem_peak_target {target} is not a peak level between 0 and 1"
            ));
        }
    }
    if let Some(template) = request.stem_template.as_deref() {
        validate_stem_template(template)?;
    }
    if let Some(count) = request.bitrate_kbps {
        if count > 0 && (count < 8 || count > 2304) {
            return Err(format!(
                "audio_stem_separation: bitrate_kbps {count} is outside the 8 to 2304 kilobits per second a compressed stem carries"
            ));
        }
    }
    Ok(())
}

/// Build the validated separation policy one request asks for.
fn policy_from(request: &StemRequest, sample_rate: u32) -> R<SeparationPolicy> {
    let fft_size = request.fft_size.unwrap_or(DEFAULT_FFT_SIZE);
    let hop_size = request.hop_size.unwrap_or((fft_size / 4).clamp(1, fft_size));
    let window = WindowKind::from_option(
        request
            .window
            .as_deref()
            .unwrap_or(DEFAULT_WINDOW),
    )?;
    stems::validate_policy(
        fft_size,
        hop_size,
        window,
        request.kaiser_beta.unwrap_or(DEFAULT_KAISER_BETA),
        request.mask_strength.unwrap_or(DEFAULT_MASK_STRENGTH),
        request.hpss_time_width.unwrap_or(DEFAULT_HPSS_TIME_WIDTH),
        request.hpss_freq_width.unwrap_or(DEFAULT_HPSS_FREQ_WIDTH),
        request
            .voice_band_low_hz
            .unwrap_or(DEFAULT_VOICE_BAND_LOW_HZ),
        request
            .voice_band_high_hz
            .unwrap_or(DEFAULT_VOICE_BAND_HIGH_HZ),
        request
            .voice_center_weight
            .unwrap_or(DEFAULT_VOICE_CENTER_WEIGHT),
        request
            .voice_tonality_weight
            .unwrap_or(DEFAULT_VOICE_TONALITY_WEIGHT),
        request.residual_share.unwrap_or(DEFAULT_RESIDUAL_SHARE),
        sample_rate,
    )
}

/// How many workers the active resource mode allows for `frames` of work.
///
/// A count the request names is used as it stands: asking for a worker count
/// is the caller taking the ceiling into its own hands. Otherwise the mode
/// decides - the parallel encode count in Standard, half the cores in
/// Performance, and every core the host reports in the uncapped mode.
fn worker_count(budget: &BudgetPolicy, requested: Option<usize>, frames: usize) -> usize {
    if let Some(count) = requested {
        if count > 0 {
            return count;
        }
    }
    if frames <= 1 {
        return 1;
    }
    let limits = budget.runtime_limits();
    let allowed = match budget.mode {
        ResourceMode::Standard => limits.parallel_encodes,
        ResourceMode::Performance => (limits.cpu_cores / 2).max(limits.parallel_encodes),
        ResourceMode::Yolo => limits.cpu_cores,
    };
    allowed.min(frames).max(1)
}

/// The R16 resource budget summary every action reports.
fn resource_budget_summary(policy: &BudgetPolicy, workers: usize) -> Value {
    let limits = policy.runtime_limits();
    let ceiling = policy.system_ceiling();
    let mut obj = Map::new();
    obj.insert("mode".into(), json!(policy.mode.key()));
    obj.insert(
        "ceiling_bytes".into(),
        if ceiling == UNBOUNDED_CEILING {
            Value::Null
        } else {
            json!(ceiling)
        },
    );
    obj.insert(
        "software_caps_lifted".into(),
        json!(limits.software_caps_lifted),
    );
    obj.insert("workers".into(), json!(workers));
    Value::Object(obj)
}

/// Retained working-set bytes a completed [`Separation`] holds in memory:
/// every channel's f64 real and imaginary STFT planes, its analysis window,
/// and the four f32 evidence maps.
pub fn estimate_separation_retained_bytes(
    channels: usize,
    stft_frames: usize,
    bins: usize,
    fft_size: usize,
) -> u64 {
    let channels = channels.max(1) as u64;
    let plane = (stft_frames.max(1) as u64).saturating_mul(bins as u64);
    // Each channel stores two f64 spectral planes (re + im = 16 bytes/cell)
    // plus its f64 analysis window.
    let spectra_bytes = plane
        .saturating_mul(channels)
        .saturating_mul(16)
        .saturating_add(channels.saturating_mul(fft_size as u64).saturating_mul(8));
    // Four f32 evidence maps: harmonic, percussive, voice, flatness.
    let evidence_bytes = plane.saturating_mul(4 * 4);
    spectra_bytes.saturating_add(evidence_bytes)
}

/// Peak transient bytes held during [`Separation::analyse`] above the retained
/// [`Separation`] footprint: `mid` plus three f64 evidence planes (net +16
/// bytes/cell above the four retained f32 maps), the harmonic median strip
/// buffer, local flatness scratch, and per-worker FFT buffers.
pub fn estimate_separation_scratch_bytes(
    stft_frames: usize,
    bins: usize,
    fft_size: usize,
    workers: usize,
) -> u64 {
    let frames = stft_frames.max(1) as u64;
    let bins_u64 = bins as u64;
    let plane = frames.saturating_mul(bins_u64);
    let workers_u64 = workers.max(1) as u64;
    // Peak evidence planes hold 4 * f64 (32 B/cell) vs 4 * f32 retained (16 B/cell).
    let f64_evidence_overhead = plane.saturating_mul(16);
    // `median_harmonic` processes strips of at most `workers * 16` bins at once.
    let strip_bins = workers_u64.saturating_mul(16).min(bins_u64).max(1);
    let median_scratch = strip_bins
        .saturating_mul(frames)
        .saturating_mul(8)
        .saturating_add(workers_u64.saturating_mul(frames).saturating_mul(16));
    let flatness_scratch = bins_u64.saturating_mul(4 * 8);
    let fft_scratch = workers_u64.saturating_mul(fft_size as u64).saturating_mul(16);
    f64_evidence_overhead
        .saturating_add(median_scratch)
        .saturating_add(flatness_scratch)
        .saturating_add(fft_scratch)
}

/// True peak working-set bytes held while [`Separation::analyse`] runs:
/// retained spectra and evidence planes plus transient analysis scratch.
pub fn estimate_separation_bytes(
    channels: usize,
    stft_frames: usize,
    bins: usize,
    fft_size: usize,
    workers: usize,
) -> u64 {
    estimate_separation_retained_bytes(channels, stft_frames, bins, fft_size).saturating_add(
        estimate_separation_scratch_bytes(stft_frames, bins, fft_size, workers),
    )
}

/// Peak scratch bytes held by one chunked overlap-add synthesis wave.
pub fn estimate_resynth_chunk_bytes(fft_size: usize, hop_size: usize, workers: usize) -> u64 {
    let workers_u64 = workers.max(1) as u64;
    let chunk_frames = workers_u64.saturating_mul(32);
    let wave_samples = chunk_frames
        .saturating_mul(hop_size.max(1) as u64)
        .saturating_add(fft_size as u64);
    // Each worker allocates `local` + `energy` f64 buffers covering the wave
    // plus two f64 FFT scratch arrays.
    wave_samples
        .saturating_mul(16)
        .saturating_add(workers_u64.saturating_mul(fft_size as u64).saturating_mul(16))
}

/// Peak working-set bytes held while rendering, encoding, and verifying one
/// output stem.
pub fn estimate_stem_working_bytes(
    frames: usize,
    channels: usize,
    bytes_per_sample: u64,
    out_format: OutputFormat,
    fft_size: usize,
    hop_size: usize,
    workers: usize,
) -> u64 {
    let pcm_samples = (frames as u64).saturating_mul(channels.max(1) as u64);
    // Rendered interleaved f32 samples held across normalization and encode.
    let rendered_pcm = pcm_samples.saturating_mul(4);
    let synth_scratch = estimate_resynth_chunk_bytes(fft_size, hop_size, workers);
    // Container encode + structural verify peak (`write_wav` holds `data` +
    // container; compressed/lossless codecs hold encoded bytes plus the
    // verification decode PCM buffer).
    let raw_payload = pcm_samples.saturating_mul(bytes_per_sample.max(1));
    let encode_verify_peak = match out_format {
        OutputFormat::Wav => raw_payload.saturating_mul(2).saturating_add(4096),
        _ => raw_payload.saturating_add(rendered_pcm).saturating_add(65_536),
    };
    rendered_pcm.saturating_add(synth_scratch.max(encode_verify_peak))
}

/// Peak working-set bytes held while running the live voice isolate filter and
/// encoding its output stem.
fn estimate_live_working_bytes(
    frames: usize,
    channels: usize,
    policy: &SeparationPolicy,
    bytes_per_sample: u64,
    out_format: OutputFormat,
) -> u64 {
    let stft_frames = stft::ceil_div(frames.max(1), policy.hop_size).max(1);
    let pcm_samples = (frames as u64).saturating_mul(channels.max(1) as u64);
    let output_pcm = pcm_samples.saturating_mul(4);
    let filter_peak = VoiceIsolateFilter::estimated_peak_bytes(policy, channels, stft_frames);
    let raw_payload = pcm_samples.saturating_mul(bytes_per_sample.max(1));
    let encode_verify_peak = match out_format {
        OutputFormat::Wav => raw_payload.saturating_mul(2).saturating_add(4096),
        _ => raw_payload.saturating_add(output_pcm).saturating_add(65_536),
    };
    // The filter is dropped before encoding starts, so the peak is the output
    // buffer plus the larger of the live filter state and the encode/verify peak.
    output_pcm.saturating_add(filter_peak.max(encode_verify_peak))
}

/// A pinned memory lease held for one active phase and released when dropped.
struct BudgetLease {
    name: String,
}

impl Drop for BudgetLease {
    fn drop(&mut self) {
        unload_shared(&self.name);
    }
}

/// Take a pinned share of the active R16 memory budget for `phase`.
///
/// Each active phase gets its own pinned ledger entry so overlapping phases
/// accumulate truthfully and cannot evict or overwrite each other. In YOLO
/// mode the system ceiling is unbounded, so no software cap refuses the run.
fn acquire_budget(policy: &BudgetPolicy, phase: &'static str, bytes: u64) -> R<BudgetLease> {
    let seq = RESOURCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = format!("audio_stem_separation.{phase}.{seq}");
    let fresh = memory_budget::measure_system();
    let mut ledger = memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    ledger.refresh_host_capacity(fresh);
    match ledger.load(&name, bytes, 0) {
        Ok(_) => {
            ledger.pin(&name);
            Ok(BudgetLease { name })
        }
        Err(LoadFailure {
            ceiling,
            resident,
            system_bytes,
            ..
        }) => Err(format!(
            "audio_stem_separation: the {phase} phase needs {system_bytes} bytes and the {} ceiling with {resident} already resident allows {ceiling}",
            policy.mode.label()
        )),
    }
}

/// Refuse any path carrying a parent-directory component before it can escape
/// the directory the caller asked for.
fn reject_parent_dir(path: &Path) -> R<()> {
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(format!(
            "audio_stem_separation: refusing the path {} because it contains '..'",
            path.display()
        ));
    }
    Ok(())
}

/// Resolve one path to an absolute form without requiring the leaf to exist.
fn resolved_path(path: &Path) -> R<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Cannot resolve the current directory: {e}"))?
            .join(path)
    };
    let mut cleaned = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    let mut existing = cleaned.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        match existing.parent() {
            Some(parent) => existing = parent,
            None => break,
        }
    }
    let mut resolved = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for name in tail.iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

/// Whether two paths resolve to the same file.
fn resolves_to_same_file(first: &Path, second: &Path) -> bool {
    match (resolved_path(first), resolved_path(second)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Refuse a destination that is a symlink, an existing file the caller did not
/// ask to replace, or the source file itself.
fn ensure_writable_output(target: &Path, source: &Path) -> R<()> {
    reject_parent_dir(target)?;
    match std::fs::symlink_metadata(target) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "audio_stem_separation: refusing to write through the symlink {}",
                    target.display()
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Cannot inspect {}: {error}", target.display())),
    }
    if resolves_to_same_file(target, source) {
        return Err(format!(
            "audio_stem_separation: refusing to overwrite the source file {}",
            source.display()
        ));
    }
    if std::fs::symlink_metadata(target).is_ok() {
        return Err(format!(
            "audio_stem_separation: refusing to overwrite the existing file {}",
            target.display()
        ));
    }
    Ok(())
}

/// Refuse an output directory that is a symlink or not a directory.
fn ensure_output_dir(dir: &Path) -> R<()> {
    reject_parent_dir(dir)?;
    match std::fs::symlink_metadata(dir) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "audio_stem_separation: refusing to write into the symlink {}",
                    dir.display()
                ));
            }
            if !metadata.is_dir() {
                return Err(format!(
                    "Cannot create {}: the path is not a directory",
                    dir.display()
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Cannot inspect {}: {error}", dir.display())),
    }
    Ok(())
}

/// Create a unique sibling temp file beside `target`, write `bytes`, call
/// `sync_all`, and return the temp path for the atomic rename on commit.
fn stage_sibling_temp(target: &Path, bytes: &[u8]) -> R<PathBuf> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let leaf = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "stem".to_owned());
    let pid = std::process::id();
    for _ in 0..128 {
        let seq = RESOURCE_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{leaf}.tmp.{pid}.{seq}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut file) => {
                if let Err(err) = file.write_all(bytes).and_then(|_| file.sync_all()) {
                    drop(file);
                    let _ = std::fs::remove_file(&candidate);
                    return Err(format!("Cannot write {}: {err}", target.display()));
                }
                return Ok(candidate);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!(
                    "Cannot stage temp file for {}: {err}",
                    target.display()
                ))
            }
        }
    }
    Err(format!(
        "Cannot allocate unique temporary file for {}",
        target.display()
    ))
}

/// Atomically write `bytes` to `target` through a sibling temp file, a
/// `sync_all` and a `rename`, so an existing file is never truncated or
/// corrupted on failure.
fn write_atomic(target: &Path, bytes: &[u8]) -> R<()> {
    let tmp = stage_sibling_temp(target, bytes)?;
    if let Err(err) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("Cannot commit {}: {err}", target.display()));
    }
    Ok(())
}

/// Guard tracking staged sibling temp files across a multi-stem write so any
/// error during rendering, encoding or commit cleans up every temporary and
/// partially committed output without leaving a broken set behind.
struct StagedSet {
    pairs: Vec<(PathBuf, PathBuf)>,
    committed: Vec<PathBuf>,
}

impl StagedSet {
    fn new(capacity: usize) -> Self {
        Self {
            pairs: Vec::with_capacity(capacity),
            committed: Vec::new(),
        }
    }

    fn push(&mut self, tmp: PathBuf, final_path: PathBuf) {
        self.pairs.push((tmp, final_path));
    }

    fn commit(mut self) -> R<()> {
        let pairs = std::mem::take(&mut self.pairs);
        let mut iter = pairs.into_iter();
        while let Some((tmp, final_path)) = iter.next() {
            if let Err(err) = std::fs::rename(&tmp, &final_path) {
                let _ = std::fs::remove_file(&tmp);
                for (rem_tmp, _) in iter {
                    let _ = std::fs::remove_file(&rem_tmp);
                }
                for done in self.committed.drain(..) {
                    let _ = std::fs::remove_file(&done);
                }
                return Err(format!(
                    "Cannot commit {}: {err}",
                    final_path.display()
                ));
            }
            self.committed.push(final_path);
        }
        self.committed.clear();
        Ok(())
    }
}

impl Drop for StagedSet {
    fn drop(&mut self) {
        for (tmp, _) in self.pairs.drain(..) {
            let _ = std::fs::remove_file(&tmp);
        }
        for done in self.committed.drain(..) {
            let _ = std::fs::remove_file(&done);
        }
    }
}

/// The placeholder names a stem file-name template may carry.
const STEM_TEMPLATE_PLACEHOLDERS: [&str; 3] = ["stem", "index", "source"];

/// Read the placeholders one stem file-name template carries.
fn stem_template_placeholders(template: &str) -> R<Vec<(String, Option<String>)>> {
    let mut found = Vec::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        let after = &rest[start + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!(
                "audio_stem_separation: the stem template {template:?} has a placeholder that is never closed"
            )
        })?;
        let (name, width) = match after[..close].split_once(':') {
            Some((name, width)) => (name.trim().to_owned(), Some(width.trim().to_owned())),
            None => (after[..close].trim().to_owned(), None),
        };
        if !STEM_TEMPLATE_PLACEHOLDERS.contains(&name.as_str()) {
            return Err(format!(
                "audio_stem_separation: unknown placeholder {{{name}}} in the stem template; use stem, index or source"
            ));
        }
        if let Some(width) = &width {
            let digits = width.strip_prefix('0').unwrap_or(width);
            let digits: usize = digits.parse().map_err(|_| {
                format!(
                    "audio_stem_separation: the stem template placeholder {{{name}:{width}}} needs a numeric width"
                )
            })?;
            if !(1..=6).contains(&digits) {
                return Err(format!(
                    "audio_stem_separation: the stem template placeholder {{{name}:{width}}} needs a width between 1 and 6"
                ));
            }
        }
        found.push((name, width));
        rest = &after[close + 1..];
    }
    Ok(found)
}

/// Refuse a stem file-name template the operation cannot render.
fn validate_stem_template(template: &str) -> R<()> {
    if template.trim().is_empty() {
        return Err("audio_stem_separation: the stem template names no file".to_owned());
    }
    stem_template_placeholders(template)?;
    Ok(())
}

/// Render the file name one stem is written under.
///
/// `{stem}` is the stem's own name, `{index}` its position in the selection,
/// and `{source}` the file name the input arrived under. A width may be given
/// as `{index:03}`, and a leading zero zero-pads.
fn render_stem_name(template: &str, stem: Stem, index: usize, source: &str) -> R<String> {
    let mut out = String::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!(
                "audio_stem_separation: the stem template {template:?} has a placeholder that is never closed"
            )
        })?;
        let (name, width) = match after[..close].split_once(':') {
            Some((name, width)) => (name.trim(), Some(width.trim())),
            None => (after[..close].trim(), None),
        };
        let (zero_padded, digits) = match width {
            Some(width) => (width.starts_with('0'), width.trim_start_matches('0')),
            None => (false, ""),
        };
        let width: usize = if digits.is_empty() {
            0
        } else {
            digits.parse().map_err(|_| {
                format!(
                    "audio_stem_separation: the stem template {template:?} needs a numeric placeholder width"
                )
            })?
        };
        match name {
            "stem" => push_padded(&mut out, stem.name(), zero_padded, width),
            "index" => push_padded(&mut out, &index.to_string(), zero_padded, width),
            "source" => push_padded(&mut out, source, zero_padded, width),
            other => {
                return Err(format!(
                    "audio_stem_separation: unknown placeholder {{{other}}} in the stem template; use stem, index or source"
                ))
            }
        }
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    let cleaned = sanitize_name(&out);
    if cleaned.is_empty() {
        return Err(format!(
            "audio_stem_separation: the stem template {template:?} names no file"
        ));
    }
    Ok(cleaned)
}

/// Append one rendered placeholder value, padded to the width it asked for.
fn push_padded(out: &mut String, value: &str, zero_padded: bool, width: usize) {
    if width == 0 {
        out.push_str(value);
        return;
    }
    let padding = width.saturating_sub(value.chars().count());
    if zero_padded {
        for _ in 0..padding {
            out.push('0');
        }
    } else {
        for _ in 0..padding {
            out.push(' ');
        }
    }
    out.push_str(value);
}

/// Make one rendered name safe to use as a file name.
fn sanitize_name(name: &str) -> String {
    let mut cleaned = String::with_capacity(name.len());
    for character in name.chars() {
        cleaned.push(if character.is_control()
            || matches!(
                character,
                '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
            ) {
            ' '
        } else {
            character
        });
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The file name of one path without its container.
fn file_stem(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.trim().is_empty())
        .unwrap_or_else(|| "input".to_owned())
}

/// One input file read and decoded under the active memory budget.
struct Loaded {
    path: String,
    format: InputFormat,
    codec: Option<String>,
    tags: TrackTags,
    track: PcmTrack,
    pcm_bytes: u64,
    _pcm_lease: BudgetLease,
}

/// Streaming WAV header geometry parsed without loading the sample payload.
struct StreamingWav {
    file: std::fs::File,
    format_code: u16,
    channels: usize,
    sample_rate: u32,
    bit_depth: u8,
    float: bool,
    sample_bytes: usize,
    frame_bytes: usize,
    complete_frames: usize,
}

const STREAM_READ_BUFFER_BYTES: usize = 64 * 1024;

/// Parse the RIFF WAVE header and locate the `data` chunk by seeking through
/// chunk headers, never reading the audio payload into memory.
fn open_streaming_wav(path: &str) -> R<StreamingWav> {
    const KSDATAFORMAT_TAIL: [u8; 14] = [
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Cannot read {path}: {e}"))?
        .len();
    let mut riff = [0u8; 12];
    file.read_exact(&mut riff)
        .map_err(|e| format!("Cannot read {path}: {e}"))?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return Err("File is not a RIFF WAVE container".into());
    }

    let mut pos = 12u64;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data_span: Option<(u64, u64)> = None;
    while pos.saturating_add(8) <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Cannot seek {path}: {e}"))?;
        let mut hdr = [0u8; 8];
        if file.read_exact(&mut hdr).is_err() {
            break;
        }
        let id = &hdr[0..4];
        let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as u64;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(file_len);
        let avail = (body_end - body_start) as usize;
        if id == b"fmt " {
            let read_len = avail.min(64);
            let mut chunk = vec![0u8; read_len];
            file.read_exact(&mut chunk)
                .map_err(|e| format!("Cannot read {path}: {e}"))?;
            if chunk.len() < 16 {
                return Err("WAVE fmt chunk is truncated".into());
            }
            let mut format_code = u16::from_le_bytes([chunk[0], chunk[1]]);
            let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
            if format_code == 0xFFFE {
                if chunk.len() < 40 {
                    return Err("Extensible WAVE fmt chunk is truncated".into());
                }
                if chunk[26..40] != KSDATAFORMAT_TAIL {
                    return Err("Unsupported extensible WAVE subformat GUID".into());
                }
                format_code = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
            fmt = Some((format_code, channels, sample_rate, bits));
        } else if id == b"data" {
            data_span = Some((body_start, body_end - body_start));
        }
        pos = body_end.saturating_add(size & 1);
    }

    let (format_code, channels_u16, sample_rate, bits) =
        fmt.ok_or("WAVE file carries no fmt chunk")?;
    let (data_offset, data_len) = data_span.ok_or("WAVE file carries no data chunk")?;
    if channels_u16 == 0 {
        return Err("WAVE fmt chunk declares zero channels".into());
    }
    if sample_rate == 0 {
        return Err("WAVE fmt chunk declares zero sample rate".into());
    }
    let float = match (format_code, bits) {
        (1, 8 | 16 | 24 | 32) => false,
        (3, 32 | 64) => true,
        (1, bits) => return Err(format!("Unsupported WAVE PCM bit depth {bits}")),
        (3, bits) => return Err(format!("Unsupported float WAVE bit depth {bits}")),
        (code, _) => {
            return Err(format!(
                "Unsupported WAVE format code {code} (0x{code:04x}); only linear PCM (1) and IEEE float (3) are supported"
            ))
        }
    };
    let channels = usize::from(channels_u16);
    let sample_bytes = usize::from(bits) / 8;
    let frame_bytes = channels
        .checked_mul(sample_bytes)
        .ok_or("WAVE frame size overflow")?;
    let complete_frames_u64 = data_len / (frame_bytes as u64);
    let complete_frames =
        usize::try_from(complete_frames_u64).map_err(|_| "WAVE frame count overflow")?;
    if complete_frames == 0 {
        return Err(format!("{path}: the file decoded to zero audio frames"));
    }
    file.seek(SeekFrom::Start(data_offset))
        .map_err(|e| format!("Cannot seek {path}: {e}"))?;
    Ok(StreamingWav {
        file,
        format_code,
        channels,
        sample_rate,
        bit_depth: bits as u8,
        float,
        sample_bytes,
        frame_bytes,
        complete_frames,
    })
}

/// Convert one raw WAVE sample slice into normalized `f32`.
fn decode_wav_sample(format_code: u16, bits: u8, raw: &[u8]) -> R<f32> {
    if format_code == 3 {
        return match (bits, raw.len()) {
            (32, 4) => Ok(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
            (64, 8) => Ok(f64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]) as f32),
            (bits, width) => Err(format!(
                "Unsupported float WAVE bit depth {bits} at {width} bytes"
            )),
        };
    }
    match (bits, raw.len()) {
        (8, 1) => Ok((f32::from(raw[0]) - 128.0) / 128.0),
        (16, 2) => Ok(f32::from(i16::from_le_bytes([raw[0], raw[1]])) / 32768.0),
        (24, 3) => {
            let mut buf = [0u8; 4];
            buf[..3].copy_from_slice(&raw[..3]);
            let v = i32::from_le_bytes(buf);
            let signed = if v & 0x0080_0000 != 0 {
                v | !0x00FF_FFFF
            } else {
                v
            };
            Ok(signed as f32 / 8388608.0)
        }
        (32, 4) => Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f32 / 2147483648.0),
        (bits, width) => Err(format!(
            "Unsupported WAVE PCM bit depth {bits} at {width} bytes"
        )),
    }
}

/// Stream-decode a RIFF WAVE file directly into a budgeted `PcmTrack` without
/// loading the raw container bytes into memory.
fn load_wav_streaming(path: &str, policy: &BudgetPolicy) -> R<Loaded> {
    let mut wav = open_streaming_wav(path)?;
    let total_samples = wav
        .complete_frames
        .checked_mul(wav.channels)
        .ok_or("WAVE sample count overflow")?;
    let pcm_bytes = (total_samples as u64).saturating_mul(4);
    let _read_buf_lease = acquire_budget(policy, "input", STREAM_READ_BUFFER_BYTES as u64)?;
    let pcm_lease = acquire_budget(policy, "pcm", pcm_bytes)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(total_samples)
        .map_err(|_| format!("Cannot allocate {total_samples} PCM samples for WAVE decode"))?;

    let frames_per_chunk = (STREAM_READ_BUFFER_BYTES / wav.frame_bytes).max(1);
    let mut buf = vec![0u8; frames_per_chunk * wav.frame_bytes];
    let mut remaining = wav.complete_frames;
    while remaining > 0 {
        let take_frames = remaining.min(frames_per_chunk);
        let byte_count = take_frames * wav.frame_bytes;
        wav.file
            .read_exact(&mut buf[..byte_count])
            .map_err(|e| format!("Cannot read {path}: {e}"))?;
        for frame in buf[..byte_count].chunks_exact(wav.frame_bytes) {
            for ch in frame.chunks_exact(wav.sample_bytes) {
                samples.push(decode_wav_sample(wav.format_code, wav.bit_depth, ch)?);
            }
        }
        remaining -= take_frames;
    }

    let mut track = PcmTrack::new(wav.sample_rate, wav.channels, samples);
    track.bit_depth = wav.bit_depth;
    track.float = wav.float;
    Ok(Loaded {
        path: path.to_owned(),
        format: InputFormat::Wav,
        codec: None,
        tags: TrackTags::default(),
        track,
        pcm_bytes,
        _pcm_lease: pcm_lease,
    })
}

/// Inspect a FLAC STREAMINFO block from the leading bytes of a file to compute
/// the exact decoded f32 PCM footprint before loading or decoding the file.
fn probe_flac_pcm_bytes(head: &[u8]) -> Option<u64> {
    if head.len() < 42 || &head[0..4] != b"fLaC" {
        return None;
    }
    let block_type = head[4] & 0x7f;
    let block_len = ((head[5] as usize) << 16) | ((head[6] as usize) << 8) | (head[7] as usize);
    if block_type != 0 || block_len < 34 {
        return None;
    }
    let info = &head[8..42];
    let channels = (((info[12] >> 1) & 0x07) as u64) + 1;
    let total_samples = (((info[13] & 0x0f) as u64) << 32)
        | ((info[14] as u64) << 24)
        | ((info[15] as u64) << 16)
        | ((info[16] as u64) << 8)
        | (info[17] as u64);
    if total_samples == 0 {
        return None;
    }
    Some(total_samples.saturating_mul(channels).saturating_mul(4))
}

/// Scan an AIFF/AIFC `COMM` chunk via seeking to compute exact decoded f32 PCM
/// bytes before reading the container into memory.
fn probe_aiff_pcm_bytes(path: &str) -> Option<u64> {
    let mut file = std::fs::File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut pos = 12u64;
    while pos.saturating_add(8) <= file_len {
        file.seek(SeekFrom::Start(pos)).ok()?;
        let mut hdr = [0u8; 8];
        file.read_exact(&mut hdr).ok()?;
        let size = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as u64;
        if &hdr[0..4] == b"COMM" && size >= 6 {
            let mut body = [0u8; 6];
            file.read_exact(&mut body).ok()?;
            let channels = u16::from_be_bytes([body[0], body[1]]) as u64;
            let frames = u32::from_be_bytes([body[2], body[3], body[4], body[5]]) as u64;
            if channels > 0 && frames > 0 {
                return Some(frames.saturating_mul(channels).saturating_mul(4));
            }
            return None;
        }
        pos = pos.saturating_add(8).saturating_add(size).saturating_add(size & 1);
    }
    None
}

/// Read and decode one input file under the active R16 memory budget.
///
/// RIFF WAVE inputs are stream-decoded directly from disk so the raw container
/// is never held alongside decoded PCM. Container formats whose codecs decode
/// from an in-memory buffer reserve both the raw container and the decoded PCM
/// working set while both buffers are simultaneously resident, releasing the
/// raw container lease immediately once decoding finishes.
fn load(path: &str, policy: &BudgetPolicy) -> R<Loaded> {
    reject_parent_dir(Path::new(path))?;
    let meta = std::fs::metadata(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let mut probe_file =
        std::fs::File::open(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let mut head = [0u8; 4096];
    let head_len = probe_file
        .read(&mut head)
        .map_err(|e| format!("Cannot read {path}: {e}"))?;
    drop(probe_file);
    let head = &head[..head_len];
    let probed_format = detect_format(head);

    if probed_format == Some(InputFormat::Wav) {
        return load_wav_streaming(path, policy);
    }

    let known_pcm_bytes = match probed_format {
        Some(InputFormat::Flac) => probe_flac_pcm_bytes(head),
        Some(InputFormat::Aiff) => probe_aiff_pcm_bytes(path),
        _ => None,
    };

    // Reserve both the raw container bytes and the decoded PCM working set
    // while both will be simultaneously resident during decoding.
    let input_lease = acquire_budget(policy, "input", meta.len())?;
    let provisional_decode_lease = if let Some(exact_pcm) = known_pcm_bytes {
        Some(acquire_budget(policy, "decode", exact_pcm)?)
    } else if probed_format.is_some() {
        // Compressed container (MP3/Ogg/MP4/MKV) without an exact upfront
        // frame count: reserve a working-set decode estimate before reading
        // and reconcile against the exact decoded PCM while `bytes` is still
        // alive below.
        Some(acquire_budget(policy, "decode", meta.len().saturating_mul(4))?)
    } else {
        None
    };

    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let format = probed_format
        .or_else(|| detect_format(&bytes))
        .ok_or_else(|| {
            format!("{path}: the file carries no audio signature this operation reads")
        })?;
    let tags = read_input_tags(format, &bytes);
    let (codec, track) = match format {
        InputFormat::Mp4 => {
            let audio = mp4_audio::read_mp4_audio(&bytes)?;
            let codec = audio.codec.clone();
            let track = mp4_audio::decode_mp4_audio(&audio)?;
            (Some(codec), track)
        }
        InputFormat::Mkv => {
            let audio = mkv_audio::read_mkv_audio(&bytes)?;
            let codec = audio.codec.clone();
            (Some(codec), audio.track)
        }
        InputFormat::Ogg => (
            stream::detect_ogg_codec(&bytes).map(str::to_owned),
            decode_input(InputFormat::Ogg, &bytes, Path::new(path))?,
        ),
        InputFormat::Mp3 => {
            let codec = match audio_codecs::mpeg_audio::detect_mpeg_layer(&bytes) {
                Some(2) => Some("mp2".to_owned()),
                Some(3) => Some("mp3".to_owned()),
                _ => None,
            };
            (codec, decode_input(InputFormat::Mp3, &bytes, Path::new(path))?)
        }
        other => (None, decode_input(other, &bytes, Path::new(path))?),
    };
    if track.frames() == 0 {
        return Err(format!("{path}: the file decoded to zero audio frames"));
    }
    let pcm_bytes = (track.samples.len() as u64).saturating_mul(4);
    // Reconcile the decode estimate to the exact decoded PCM lease while
    // `input_lease` and `bytes` are still alive so the simultaneous peak of
    // raw container + decoded PCM is strictly accounted for under the budget.
    drop(provisional_decode_lease);
    let pcm_lease = acquire_budget(policy, "pcm", pcm_bytes)?;
    drop(bytes);
    drop(input_lease);
    Ok(Loaded {
        path: path.to_owned(),
        format,
        codec,
        tags,
        track,
        pcm_bytes,
        _pcm_lease: pcm_lease,
    })
}

/// Scale one rendered stem so its loudest sample reaches the peak target, and
/// report the peak it started from.
fn normalize_peak(samples: &mut [f32], target: f64) -> f64 {
    let mut peak = 0.0f32;
    for sample in samples.iter() {
        let magnitude = sample.abs();
        if magnitude.is_finite() && magnitude > peak {
            peak = magnitude;
        }
    }
    if !(peak > 0.0) {
        return 0.0;
    }
    let gain = (target / f64::from(peak)) as f32;
    for sample in samples.iter_mut() {
        *sample *= gain;
    }
    f64::from(peak)
}

/// The stems one request names, in the order they are written.
fn requested_stems(request: &StemRequest) -> R<Vec<Stem>> {
    let names = match request.stems.as_deref() {
        None => Stem::ALL.to_vec(),
        Some(list) if list.is_empty() => Stem::ALL.to_vec(),
        Some(list) => {
            let mut resolved = Vec::with_capacity(list.len());
            let mut seen = std::collections::BTreeSet::new();
            for name in list {
                let stem = Stem::from_name(name)?;
                if !seen.insert(stem) {
                    return Err(format!(
                        "audio_stem_separation: the stem list names {} twice",
                        stem.name()
                    ));
                }
                resolved.push(stem);
            }
            resolved
        }
    };
    Ok(names)
}

/// Report one input without writing any audio.
fn analyze(request: &StemRequest) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("audio_stem_separation: the analyze action needs an input file")?;
    let budget = memory_budget::shared_system_policy();
    let loaded = load(path, &budget)?;
    let input_path = loaded.path.clone();
    let input_format = loaded.format;
    let rate = loaded.track.sample_rate.max(1);
    let channels = loaded.track.channels.max(1);
    let bit_depth = loaded.track.bit_depth;
    let is_float = loaded.track.float;
    let pcm_bytes = loaded.pcm_bytes;
    let policy = policy_from(request, rate)?;
    let frames = loaded.track.frames();
    let stft_frames = stft::ceil_div(frames, policy.hop_size).max(1);
    let bins = policy.fft_size / 2 + 1;
    let workers = worker_count(&budget, request.workers, stft_frames);
    let _analysis = acquire_budget(
        &budget,
        "analysis",
        estimate_separation_retained_bytes(channels, stft_frames, bins, policy.fft_size),
    )?;
    let analysis_scratch = acquire_budget(
        &budget,
        "analysis_scratch",
        estimate_separation_scratch_bytes(stft_frames, bins, policy.fft_size, workers),
    )?;
    let separation =
        Separation::analyse(&loaded.track.samples, channels, rate, &policy, workers)?;
    // Release transient analysis scratch and input PCM before measuring stem levels.
    drop(analysis_scratch);
    drop(loaded);
    let _levels_lease = acquire_budget(
        &budget,
        "stem",
        estimate_resynth_chunk_bytes(policy.fft_size, policy.hop_size, workers),
    )?;
    let levels = separation.stem_levels(workers);
    Ok(json!({
        "action": "analyze",
        "input": input_path,
        "format": input_format.name(),
        "sample_rate": rate,
        "channels": channels,
        "bit_depth": bit_depth,
        "float": is_float,
        "frames": frames,
        "duration_seconds": round_seconds(frames as u64, rate),
        "pcm_bytes": pcm_bytes,
        "fft_size": policy.fft_size,
        "hop_size": policy.hop_size,
        "window": policy.window.name(),
        "kaiser_beta": policy.kaiser_beta,
        "mask_strength": policy.mask_strength,
        "hpss_time_width": policy.hpss_time_width,
        "hpss_freq_width": policy.hpss_freq_width,
        "voice_band_low_hz": policy.voice_band_low_hz,
        "voice_band_high_hz": policy.voice_band_high_hz,
        "residual_share": policy.residual_share,
        "frames_analysed": separation.frames(),
        "bins": separation.bins(),
        "stems": Stem::ALL.iter().map(|stem| stem.name()).collect::<Vec<_>>(),
        "levels": levels.iter().map(|(stem, peak, rms)| json!({
            "stem": stem.name(),
            "peak": peak,
            "rms": rms,
        })).collect::<Vec<_>>(),
        "resource_budget": resource_budget_summary(&budget, workers),
    }))
}

/// Write the stems one request asks for.
///
/// Every destination is planned and checked before any audio is rendered, so a
/// name collision, a symlink and an overwrite refusal fail fast without
/// spending CPU. Each stem is rendered, encoded and staged to a sibling
/// temporary file under the active memory budget before a single commit, so a
/// failure part way through leaves no partial set behind.
fn separate(request: &StemRequest) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("audio_stem_separation: the separate action needs an input file")?;
    let budget = memory_budget::shared_system_policy();
    let loaded = load(path, &budget)?;
    let rate = loaded.track.sample_rate.max(1);
    let channels = loaded.track.channels.max(1);
    let frames = loaded.track.frames();
    let policy = policy_from(request, rate)?;
    let stems = requested_stems(request)?;

    let requested = match request.output_format.as_deref() {
        Some(value) => OutputFormat::from_option(value)?,
        None => OutputFormat::from_option(DEFAULT_OUTPUT_FORMAT)?,
    };
    let out_format = resolve_output_format(requested, loaded.format, loaded.codec.as_deref())?;

    let out_dir = match request.output_dir.as_deref() {
        Some(dir) if !dir.trim().is_empty() => PathBuf::from(dir.trim()),
        _ => Path::new(&loaded.path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    ensure_output_dir(&out_dir)?;

    let source = file_stem(&loaded.path);
    let template = request
        .stem_template
        .clone()
        .unwrap_or_else(|| DEFAULT_STEM_TEMPLATE.to_owned());
    validate_stem_template(&template)?;
    let write_tags = request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS);
    let peak_normalize = request
        .stem_peak_normalize
        .unwrap_or(DEFAULT_STEM_PEAK_NORMALIZE);
    let peak_target = request
        .stem_peak_target
        .unwrap_or(DEFAULT_STEM_PEAK_TARGET);
    let bit_depth = request.output_bit_depth.unwrap_or(DEFAULT_OUTPUT_BIT_DEPTH);
    let float = request.output_float.unwrap_or(DEFAULT_OUTPUT_FLOAT);
    let bitrate_kbps = request.bitrate_kbps.unwrap_or(DEFAULT_BITRATE_KBPS);
    let bytes_per_sample = if float {
        4
    } else {
        u64::from(bit_depth).div_ceil(8).max(1)
    };

    // Build and check every destination before any audio is rendered.
    struct StemPlan {
        stem: Stem,
        file_path: PathBuf,
        tags: TrackTags,
        receipt: Value,
    }
    let source_path = Path::new(&loaded.path);
    let mut plans: Vec<StemPlan> = Vec::with_capacity(stems.len());
    let mut seen_paths: BTreeMap<PathBuf, String> = BTreeMap::new();
    for (index, stem) in stems.iter().enumerate() {
        let name = render_stem_name(&template, *stem, index + 1, &source)?;
        let file_path = out_dir.join(format!("{name}.{}", out_format.extension()));
        if let Some(previous) = seen_paths.insert(resolved_path(&file_path)?, name.clone()) {
            return Err(format!(
                "audio_stem_separation: the stems {previous} and {} are both written to {}",
                stem.name(),
                file_path.display()
            ));
        }
        ensure_writable_output(&file_path, source_path)?;
        let mut tags = TrackTags::default();
        if write_tags {
            tags = loaded.tags.clone();
            tags.track_number = Some((index + 1) as u16);
            tags.track_total = Some(stems.len() as u16);
        }
        let receipt = json!({
            "stem": stem.name(),
            "path": file_path.display().to_string(),
            "bytes": 0u64,
            "peak": 0.0f64,
            "rms": 0.0f64,
        });
        plans.push(StemPlan {
            stem: *stem,
            file_path,
            tags,
            receipt,
        });
    }

    let out_dir_existed = out_dir.exists();
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Cannot create {}: {e}", out_dir.display()))?;

    let input_path = loaded.path.clone();
    let input_format = loaded.format;
    let track_language = loaded.track.language;
    let stft_frames = stft::ceil_div(frames, policy.hop_size).max(1);
    let bins = policy.fft_size / 2 + 1;
    let workers = worker_count(&budget, request.workers, stft_frames);
    let _analysis = acquire_budget(
        &budget,
        "analysis",
        estimate_separation_retained_bytes(channels, stft_frames, bins, policy.fft_size),
    )?;
    let analysis_scratch = acquire_budget(
        &budget,
        "analysis_scratch",
        estimate_separation_scratch_bytes(stft_frames, bins, policy.fft_size, workers),
    )?;
    let separation =
        Separation::analyse(&loaded.track.samples, channels, rate, &policy, workers)?;
    // Release transient analysis scratch and decoded source PCM before
    // rendering and encoding each output stem.
    drop(analysis_scratch);
    drop(loaded);

    let mut staged = StagedSet::new(plans.len());
    let mut receipts = Vec::with_capacity(plans.len());
    let mut total_bytes = 0u64;
    for plan in plans.iter_mut() {
        let _stem_lease = acquire_budget(
            &budget,
            "stem",
            estimate_stem_working_bytes(
                frames,
                channels,
                bytes_per_sample,
                out_format,
                policy.fft_size,
                policy.hop_size,
                workers,
            ),
        )?;
        let mut samples = separation.render_trimmed(plan.stem, frames, workers);
        let peak = if peak_normalize {
            normalize_peak(&mut samples, peak_target)
        } else {
            levels_peak(&samples)
        };
        let rms = root_mean_square(&samples);
        let mut track = PcmTrack::new(rate, channels, samples);
        track.bit_depth = bit_depth;
        track.float = float;
        track.language = track_language;
        let bytes = render_output(out_format, &track, &plan.tags, bitrate_kbps)?;
        total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        let tmp = stage_sibling_temp(&plan.file_path, &bytes)?;
        plan.receipt["bytes"] = json!(bytes.len() as u64);
        plan.receipt["peak"] = json!(peak);
        plan.receipt["rms"] = json!(rms);
        receipts.push(plan.receipt.clone());
        staged.push(tmp, plan.file_path.clone());
    }
    staged.commit()?;

    if !out_dir_existed {
        // The folder was made for this run; leave it in place, it holds the
        // stems the caller asked for.
    }

    Ok(json!({
        "action": "separate",
        "input": input_path,
        "format": input_format.name(),
        "output_format": out_format.name(),
        "sample_rate": rate,
        "channels": channels,
        "bit_depth": bit_depth,
        "float": float,
        "bitrate_kbps": bitrate_kbps,
        "frames": frames,
        "duration_seconds": round_seconds(frames as u64, rate),
        "fft_size": policy.fft_size,
        "hop_size": policy.hop_size,
        "window": policy.window.name(),
        "mask_strength": policy.mask_strength,
        "hpss_time_width": policy.hpss_time_width,
        "hpss_freq_width": policy.hpss_freq_width,
        "voice_band_low_hz": policy.voice_band_low_hz,
        "voice_band_high_hz": policy.voice_band_high_hz,
        "residual_share": policy.residual_share,
        "stems_written": receipts.len(),
        "total_bytes": total_bytes,
        "stems": receipts,
        "resource_budget": resource_budget_summary(&budget, workers),
    }))
}

/// Run the live voice isolate over one input and write the voice stem.
///
/// The input is fed to [`VoiceIsolateFilter`] in blocks and flushed, so this
/// is the same code a live stream runs, not a second implementation of it. The
/// result agrees with the voice stem a whole-file separation writes. RIFF WAVE
/// inputs stream directly from disk into the filter without holding the full
/// source PCM in memory.
fn voice_isolate(request: &StemRequest) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("audio_stem_separation: the voice_isolate action needs an input file")?;
    reject_parent_dir(Path::new(path))?;
    let budget = memory_budget::shared_system_policy();

    // Probe leading bytes so RIFF WAVE inputs can stream directly into the
    // live filter without materialising the source PCM buffer in RAM.
    let mut probe_file =
        std::fs::File::open(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let mut head = [0u8; 64];
    let head_len = probe_file
        .read(&mut head)
        .map_err(|e| format!("Cannot read {path}: {e}"))?;
    drop(probe_file);
    let is_wav = detect_format(&head[..head_len]) == Some(InputFormat::Wav);

    let (
        mut streaming_wav,
        loaded,
        input_path,
        input_format,
        input_codec,
        input_tags,
        rate,
        channels,
        frames,
        track_language,
    ) = if is_wav {
        let wav = open_streaming_wav(path)?;
        let rate = wav.sample_rate.max(1);
        let channels = wav.channels.max(1);
        let frames = wav.complete_frames;
        (
            Some(wav),
            None,
            path.to_owned(),
            InputFormat::Wav,
            None,
            TrackTags::default(),
            rate,
            channels,
            frames,
            *b"und",
        )
    } else {
        let loaded = load(path, &budget)?;
        let input_path = loaded.path.clone();
        let input_format = loaded.format;
        let input_codec = loaded.codec.clone();
        let input_tags = loaded.tags.clone();
        let rate = loaded.track.sample_rate.max(1);
        let channels = loaded.track.channels.max(1);
        let frames = loaded.track.frames();
        let track_language = loaded.track.language;
        (
            None,
            Some(loaded),
            input_path,
            input_format,
            input_codec,
            input_tags,
            rate,
            channels,
            frames,
            track_language,
        )
    };

    let policy = policy_from(request, rate)?;

    let requested = match request.output_format.as_deref() {
        Some(value) => OutputFormat::from_option(value)?,
        None => OutputFormat::from_option(DEFAULT_OUTPUT_FORMAT)?,
    };
    let out_format = resolve_output_format(requested, input_format, input_codec.as_deref())?;

    let out_dir = match request.output_dir.as_deref() {
        Some(dir) if !dir.trim().is_empty() => PathBuf::from(dir.trim()),
        _ => Path::new(&input_path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    ensure_output_dir(&out_dir)?;

    let source = file_stem(&input_path);
    let template = request
        .stem_template
        .clone()
        .unwrap_or_else(|| DEFAULT_STEM_TEMPLATE.to_owned());
    validate_stem_template(&template)?;
    let write_tags = request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS);
    let peak_normalize = request
        .stem_peak_normalize
        .unwrap_or(DEFAULT_STEM_PEAK_NORMALIZE);
    let peak_target = request
        .stem_peak_target
        .unwrap_or(DEFAULT_STEM_PEAK_TARGET);
    let bit_depth = request.output_bit_depth.unwrap_or(DEFAULT_OUTPUT_BIT_DEPTH);
    let float = request.output_float.unwrap_or(DEFAULT_OUTPUT_FLOAT);
    let bitrate_kbps = request.bitrate_kbps.unwrap_or(DEFAULT_BITRATE_KBPS);
    let bytes_per_sample = if float {
        4
    } else {
        u64::from(bit_depth).div_ceil(8).max(1)
    };
    let block_samples = match request.stream_block_samples {
        Some(count) if count > 0 => count,
        _ => policy.fft_size,
    };

    let name = render_stem_name(&template, Stem::Vocals, 1, &source)?;
    let file_path = out_dir.join(format!("{name}.{}", out_format.extension()));
    ensure_writable_output(&file_path, Path::new(&input_path))?;
    let mut tags = TrackTags::default();
    if write_tags {
        tags = input_tags;
        tags.track_number = Some(1);
        tags.track_total = Some(1);
    }

    let _live = acquire_budget(
        &budget,
        "live",
        estimate_live_working_bytes(frames, channels, &policy, bytes_per_sample, out_format),
    )?;
    let mut filter = VoiceIsolateFilter::new(&policy, channels, rate)?;
    let mut out: Vec<f32> = Vec::with_capacity(frames.saturating_mul(channels));
    if let Some(wav) = streaming_wav.as_mut() {
        let block_frames = (block_samples / channels).max(1);
        let mut raw_buf = vec![0u8; block_frames * wav.frame_bytes];
        let mut block_pcm = Vec::with_capacity(block_frames * channels);
        let mut remaining = wav.complete_frames;
        while remaining > 0 {
            let take_frames = remaining.min(block_frames);
            let byte_count = take_frames * wav.frame_bytes;
            wav.file
                .read_exact(&mut raw_buf[..byte_count])
                .map_err(|e| format!("Cannot read {path}: {e}"))?;
            block_pcm.clear();
            for frame in raw_buf[..byte_count].chunks_exact(wav.frame_bytes) {
                for ch in frame.chunks_exact(wav.sample_bytes) {
                    block_pcm.push(decode_wav_sample(wav.format_code, wav.bit_depth, ch)?);
                }
            }
            out.extend_from_slice(&filter.push(&block_pcm)?);
            remaining -= take_frames;
        }
    } else if let Some(loaded) = loaded {
        let mut cursor = 0usize;
        while cursor < loaded.track.samples.len() {
            let end = (cursor + block_samples).min(loaded.track.samples.len());
            let block = &loaded.track.samples[cursor..end];
            out.extend_from_slice(&filter.push(block)?);
            cursor = end;
        }
        // Release decoded input PCM and its lease before flushing/encoding.
        drop(loaded);
    }
    out.extend_from_slice(&filter.flush()?);
    let latency_samples = filter.latency_samples();
    let latency_seconds = filter.latency_seconds();
    drop(filter);

    let want = frames.saturating_mul(channels);
    out.resize(want, 0.0);
    let mut samples = out;
    let peak = if peak_normalize {
        normalize_peak(&mut samples, peak_target)
    } else {
        levels_peak(&samples)
    };
    let rms = root_mean_square(&samples);
    let mut track = PcmTrack::new(rate, channels, samples);
    track.bit_depth = bit_depth;
    track.float = float;
    track.language = track_language;
    let bytes = render_output(out_format, &track, &tags, bitrate_kbps)?;

    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Cannot create {}: {e}", out_dir.display()))?;
    write_atomic(&file_path, &bytes)?;

    Ok(json!({
        "action": "voice_isolate",
        "input": input_path,
        "format": input_format.name(),
        "output_format": out_format.name(),
        "sample_rate": rate,
        "channels": channels,
        "bit_depth": bit_depth,
        "float": float,
        "bitrate_kbps": bitrate_kbps,
        "frames": frames,
        "duration_seconds": round_seconds(frames as u64, rate),
        "fft_size": policy.fft_size,
        "hop_size": policy.hop_size,
        "window": policy.window.name(),
        "mask_strength": policy.mask_strength,
        "hpss_time_width": policy.hpss_time_width,
        "hpss_freq_width": policy.hpss_freq_width,
        "voice_band_low_hz": policy.voice_band_low_hz,
        "voice_band_high_hz": policy.voice_band_high_hz,
        "residual_share": policy.residual_share,
        "stream_block_samples": block_samples,
        "latency_samples": latency_samples,
        "latency_seconds": latency_seconds,
        "stem": Stem::Vocals.name(),
        "path": file_path.display().to_string(),
        "bytes": bytes.len() as u64,
        "peak": peak,
        "rms": rms,
        "resource_budget": resource_budget_summary(&budget, 1),
    }))
}

/// Report the operation's settings, choices and the active resource budget.
fn status() -> R<Value> {
    let budget = memory_budget::shared_system_policy();
    let policy = policy_from(&StemRequest {
        action: None,
        input: None,
        output_dir: None,
        stems: None,
        fft_size: None,
        hop_size: None,
        window: None,
        kaiser_beta: None,
        mask_strength: None,
        hpss_time_width: None,
        hpss_freq_width: None,
        voice_band_low_hz: None,
        voice_band_high_hz: None,
        voice_center_weight: None,
        voice_tonality_weight: None,
        residual_share: None,
        output_format: None,
        output_bit_depth: None,
        output_float: None,
        bitrate_kbps: None,
        stem_template: None,
        stem_peak_normalize: None,
        stem_peak_target: None,
        write_tags: None,
        stream_block_samples: None,
        workers: None,
    }, 0)?;
    Ok(json!({
        "action": "status",
        "stems": Stem::ALL.iter().map(|stem| stem.name()).collect::<Vec<_>>(),
        "actions": ["analyze", "separate", "voice_isolate", "status"],
        "windows": WINDOW_CHOICES.to_vec(),
        "output_formats": OUTPUT_FORMAT_CHOICES.to_vec(),
        "saved_default_fields": SAVED_DEFAULT_FIELDS.to_vec(),
        "settings": builtin_defaults(),
        "policy": {
            "fft_size": policy.fft_size,
            "hop_size": policy.hop_size,
            "window": policy.window.name(),
            "kaiser_beta": policy.kaiser_beta,
            "mask_strength": policy.mask_strength,
            "hpss_time_width": policy.hpss_time_width,
            "hpss_freq_width": policy.hpss_freq_width,
            "voice_band_low_hz": policy.voice_band_low_hz,
            "voice_band_high_hz": policy.voice_band_high_hz,
            "voice_center_weight": policy.voice_center_weight,
            "voice_tonality_weight": policy.voice_tonality_weight,
            "residual_share": policy.residual_share,
        },
        "resource_budget": resource_budget_summary(&budget, 1),
    }))
}

/// The loudest absolute sample in one buffer.
fn levels_peak(samples: &[f32]) -> f64 {
    let mut peak = 0.0f64;
    for sample in samples {
        let magnitude = f64::from(sample.abs());
        if magnitude.is_finite() && magnitude > peak {
            peak = magnitude;
        }
    }
    peak
}

/// The root mean square of one buffer.
fn root_mean_square(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for sample in samples {
        let value = f64::from(*sample);
        sum += value * value;
    }
    (sum / samples.len() as f64).sqrt()
}

/// Round a frame count to whole microseconds at one sample rate.
fn round_seconds(frames: u64, rate: u32) -> f64 {
    let rate = rate.max(1) as f64;
    ((frames as f64) / rate * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separation_budget_estimate_covers_true_peak_working_set() {
        // 87 STFT frames x 2049 bins, stereo, fft_size = 4096 (2s @ 44.1 kHz).
        let channels = 2usize;
        let stft_frames = 87usize;
        let bins = 2049usize;
        let fft_size = 4096usize;
        let workers = 2usize;

        let plane = (stft_frames * bins) as u64;
        // Two f64 spectral planes (re + im) per channel plus windows.
        let spectra_bytes = plane * (channels as u64) * 16 + (channels * fft_size * 8) as u64;
        // Peak evidence working set holds 4 f64 planes (`mid`, `harmonic`,
        // `percussive`, `flatness`) simultaneously before `mid` is dropped.
        let peak_evidence_bytes = plane * 4 * 8;
        // Retained `Separation` holds spectra + 4 f32 evidence planes.
        let retained_evidence_bytes = plane * 4 * 4;

        let retained = estimate_separation_retained_bytes(channels, stft_frames, bins, fft_size);
        let peak = estimate_separation_bytes(channels, stft_frames, bins, fft_size, workers);

        assert_eq!(retained, spectra_bytes + retained_evidence_bytes);
        assert!(
            peak >= spectra_bytes + peak_evidence_bytes,
            "peak reservation {peak} must cover spectra ({spectra_bytes}) + 4 f64 evidence planes ({peak_evidence_bytes})"
        );
        // Must materially exceed the old understated 2,831,206-byte figure.
        assert!(peak > 11_000_000, "peak reservation was {peak}");
    }

    #[test]
    fn default_write_tags_is_false() {
        assert!(!DEFAULT_WRITE_TAGS);
        assert_eq!(builtin_defaults()["write_tags"], json!(false));
    }
}