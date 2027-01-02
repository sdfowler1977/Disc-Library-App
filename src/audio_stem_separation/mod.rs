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
use stems::{
    analyze_streaming, choose_stream_window_frames, estimate_streaming_working_bytes,
    stream_separate, PcmFrameSource, ReconstructionCover, SeparationPolicy, Stem, StemMode,
    StreamingRepetitionSummary,
};
use stft::WindowKind;

pub mod filter;
pub mod stft;
pub mod stems;

pub use crate::audio_track_splitter::stream::OUTPUT_FORMAT_CHOICES;
pub use stft::WINDOW_CHOICES;
pub use stems::{
    FIVE_STEM_CHOICES, FOUR_STEM_CHOICES, RECONSTRUCTION_TOLERANCE, STEM_CHOICES,
    STEM_MODE_CHOICES,
};

/// The result type every failure in this operation reports through.
pub type R<T> = Result<T, String>;

/// The stem layout mode a separation starts from (backward-compatible four-stem default).
const DEFAULT_STEM_MODE: &str = "four_stem";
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
/// The lower frequency edge of the bass crossover in five-stem mode, in hertz.
const DEFAULT_BASS_BAND_LOW_HZ: f64 = 120.0;
/// The upper frequency edge of the bass crossover in five-stem mode, in hertz.
const DEFAULT_BASS_BAND_HIGH_HZ: f64 = 400.0;
/// Whether repetition-based background separation is enabled by default.
const DEFAULT_REPETITION_SEPARATION: bool = false;
/// Maximum autocorrelation lag in STFT frames for repetition analysis.
const DEFAULT_REPETITION_MAX_LAG: usize = 64;
/// Weight controlling how strongly detected periodicity modulates drums/background.
const DEFAULT_REPETITION_WEIGHT: f64 = 0.8;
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
    /// Four-stem or five-stem separation layout (`four_stem` or `five_stem`).
    stem_mode: Option<String>,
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
    /// Lower edge of the bass crossover band in five-stem mode, in hertz.
    bass_band_low_hz: Option<f64>,
    /// Upper edge of the bass crossover band in five-stem mode, in hertz.
    bass_band_high_hz: Option<f64>,
    /// Whether autocorrelation-based repeating-background separation is enabled.
    repetition_separation: Option<bool>,
    /// Maximum autocorrelation lag in STFT frames for repetition analysis.
    repetition_max_lag: Option<usize>,
    /// Weight controlling repeating-background modulation in `[0, 1]`.
    repetition_weight: Option<f64>,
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
    "stem_mode",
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
    "bass_band_low_hz",
    "bass_band_high_hz",
    "repetition_separation",
    "repetition_max_lag",
    "repetition_weight",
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
        "stem_mode": DEFAULT_STEM_MODE,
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
        "bass_band_low_hz": DEFAULT_BASS_BAND_LOW_HZ,
        "bass_band_high_hz": DEFAULT_BASS_BAND_HIGH_HZ,
        "repetition_separation": DEFAULT_REPETITION_SEPARATION,
        "repetition_max_lag": DEFAULT_REPETITION_MAX_LAG,
        "repetition_weight": DEFAULT_REPETITION_WEIGHT,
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
    let policy = policy_from(&request, 0)?;
    requested_stems(&request, policy.stem_mode)?;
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
    let stem_mode = StemMode::from_option(
        request
            .stem_mode
            .as_deref()
            .unwrap_or(DEFAULT_STEM_MODE),
    )?;
    let fft_size = request.fft_size.unwrap_or(DEFAULT_FFT_SIZE);
    let hop_size = request.hop_size.unwrap_or((fft_size / 4).clamp(1, fft_size));
    let window = WindowKind::from_option(
        request
            .window
            .as_deref()
            .unwrap_or(DEFAULT_WINDOW),
    )?;
    stems::validate_policy(
        stem_mode,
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
        request
            .bass_band_low_hz
            .unwrap_or(DEFAULT_BASS_BAND_LOW_HZ),
        request
            .bass_band_high_hz
            .unwrap_or(DEFAULT_BASS_BAND_HIGH_HZ),
        request
            .repetition_separation
            .unwrap_or(DEFAULT_REPETITION_SEPARATION),
        request
            .repetition_max_lag
            .unwrap_or(DEFAULT_REPETITION_MAX_LAG),
        request
            .repetition_weight
            .unwrap_or(DEFAULT_REPETITION_WEIGHT),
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
    // Four f32 evidence maps (harmonic, percussive, voice, flatness) plus the
    // per-bin repetition profile.
    let evidence_bytes = plane
        .saturating_mul(4 * 4)
        .saturating_add((bins as u64).saturating_mul(4));
    spectra_bytes.saturating_add(evidence_bytes)
}

/// Peak transient bytes held during [`Separation::analyse`] above the retained
/// [`Separation`] footprint, accounting for every live configurable allocation:
/// radix-2 or Bluestein per-worker FFT scratch (`fft_size`, `workers`),
/// `mid` + `harmonic` + `percussive` + `flatness` f64 evidence planes,
/// harmonic median strip + `sliding_median` buffers (`hpss_time_width`,
/// `workers`), percussive per-worker `sliding_median` buffers
/// (`hpss_freq_width`, `workers`), `local_flatness` prefix buffers, and
/// autocorrelation scratch when repetition separation is enabled.
pub fn estimate_separation_scratch_bytes_for_policy(
    stft_frames: usize,
    bins: usize,
    policy: &SeparationPolicy,
    workers: usize,
) -> u64 {
    let frames = stft_frames.max(1) as u64;
    let bins_u64 = bins as u64;
    let plane = frames.saturating_mul(bins_u64);
    let retained_evidence = plane.saturating_mul(16).saturating_add(bins_u64.saturating_mul(4));

    // Stage 1: STFT analysis across `workers.clamp(1, frames)` threads.
    let workers_stft = workers.clamp(1, stft_frames.max(1)) as u64;
    let fft_scratch = stft::fft_worker_scratch_bytes(policy.fft_size);
    let stage_stft = workers_stft.saturating_mul(fft_scratch);

    // Stage 2: `median_harmonic` holds `mid` + `harmonic_f64` (16 B/cell) plus
    // the active strip buffer and per-worker `column` + `sliding_median`
    // (`result` + sorted `window`) buffers.
    let workers_h = workers.clamp(1, bins.max(1)) as u64;
    let strip_bins = workers_h.saturating_mul(16).min(bins_u64).max(1);
    let time_win = (policy.hpss_time_width.min(stft_frames.max(1)) + 1) as u64;
    let harmonic_scratch = strip_bins
        .saturating_mul(frames)
        .saturating_mul(8)
        .saturating_add(
            workers_h
                .saturating_mul(frames.saturating_mul(2).saturating_add(time_win))
                .saturating_mul(8),
        );
    let stage_harmonic = plane.saturating_mul(16).saturating_add(harmonic_scratch);

    // Stage 3: `median_percussive` holds `mid` + `harmonic_f64` +
    // `percussive_f64` (24 B/cell) plus per-worker `sliding_median` buffers
    // (`result` + sorted `window` bounded by `hpss_freq_width`).
    let workers_p = workers.clamp(1, stft_frames.max(1)) as u64;
    let freq_win = (policy.hpss_freq_width.min(bins.max(1)) + 1) as u64;
    let percussive_scratch = workers_p
        .saturating_mul(bins_u64.saturating_add(freq_win))
        .saturating_mul(8);
    let stage_percussive = plane.saturating_mul(24).saturating_add(percussive_scratch);

    // Stage 4: `local_flatness` holds 4 f64 evidence planes (`mid`, `harmonic`,
    // `percussive`, `flatness` = 32 B/cell) plus 4 prefix/power arrays of
    // length `bins` / `bins + 1`.
    let flatness_scratch = bins_u64.saturating_mul(4).saturating_add(2).saturating_mul(8);
    let stage_flatness = plane.saturating_mul(32).saturating_add(flatness_scratch);

    // Stage 5: optional `repetition_analysis` holds the 4 f64 planes plus
    // autocorrelation tables before `mid` is dropped.
    let stage_repetition = if policy.repetition_separation {
        plane
            .saturating_mul(32)
            .saturating_add(stft::repetition_scratch_bytes(
                stft_frames,
                bins,
                policy.repetition_max_lag,
            ))
    } else {
        0
    };

    stage_stft
        .max(stage_harmonic)
        .max(stage_percussive)
        .max(stage_flatness)
        .max(stage_repetition)
        .saturating_sub(retained_evidence)
}

/// Peak transient bytes held during [`Separation::analyse`] above the retained
/// [`Separation`] footprint for default HPSS median widths.
pub fn estimate_separation_scratch_bytes(
    stft_frames: usize,
    bins: usize,
    fft_size: usize,
    workers: usize,
) -> u64 {
    let policy = SeparationPolicy {
        stem_mode: StemMode::FourStem,
        fft_size,
        hop_size: (fft_size / 4).max(1),
        window: WindowKind::Hann,
        kaiser_beta: DEFAULT_KAISER_BETA,
        mask_strength: DEFAULT_MASK_STRENGTH,
        hpss_time_width: DEFAULT_HPSS_TIME_WIDTH,
        hpss_freq_width: DEFAULT_HPSS_FREQ_WIDTH,
        voice_band_low_hz: DEFAULT_VOICE_BAND_LOW_HZ,
        voice_band_high_hz: DEFAULT_VOICE_BAND_HIGH_HZ,
        voice_center_weight: DEFAULT_VOICE_CENTER_WEIGHT,
        voice_tonality_weight: DEFAULT_VOICE_TONALITY_WEIGHT,
        residual_share: DEFAULT_RESIDUAL_SHARE,
        bass_band_low_hz: DEFAULT_BASS_BAND_LOW_HZ,
        bass_band_high_hz: DEFAULT_BASS_BAND_HIGH_HZ,
        repetition_separation: DEFAULT_REPETITION_SEPARATION,
        repetition_max_lag: DEFAULT_REPETITION_MAX_LAG,
        repetition_weight: DEFAULT_REPETITION_WEIGHT,
    };
    estimate_separation_scratch_bytes_for_policy(stft_frames, bins, &policy, workers)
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

/// Peak scratch bytes held by one chunked overlap-add synthesis wave for a
/// track of `stft_frames` frames, including radix-2 or Bluestein FFT scratch.
pub fn estimate_resynth_chunk_bytes_for_frames(
    fft_size: usize,
    hop_size: usize,
    stft_frames: usize,
    workers: usize,
) -> u64 {
    let chunk_frames = (workers.max(1) as u64).saturating_mul(32);
    let wave_frames = chunk_frames.min(stft_frames.max(1) as u64).max(1);
    let wave_workers = (workers as u64).clamp(1, wave_frames);
    let wave_samples = wave_frames
        .saturating_mul(hop_size.max(1) as u64)
        .saturating_add(fft_size as u64);
    let fft_scratch = stft::fft_worker_scratch_bytes(fft_size);
    // Workers hold disjoint `local` + `energy` f64 buffers covering the wave
    // plus one FFT/Bluestein scratch set per active worker.
    wave_samples
        .saturating_mul(16)
        .saturating_add(wave_workers.saturating_mul(fft_scratch))
}

/// Peak scratch bytes held by one chunked overlap-add synthesis wave.
pub fn estimate_resynth_chunk_bytes(fft_size: usize, hop_size: usize, workers: usize) -> u64 {
    let workers_u64 = workers.max(1) as u64;
    let chunk_frames = workers_u64.saturating_mul(32);
    let wave_samples = chunk_frames
        .saturating_mul(hop_size.max(1) as u64)
        .saturating_add(fft_size as u64);
    let fft_scratch = stft::fft_worker_scratch_bytes(fft_size);
    wave_samples
        .saturating_mul(16)
        .saturating_add(workers_u64.saturating_mul(fft_scratch))
}

/// Estimated encoded byte count for one compressed stream at `bitrate_kbps`.
fn estimated_bitrate_payload_bytes(frames: usize, sample_rate: u32, bitrate_kbps: u32) -> u64 {
    if bitrate_kbps == 0 {
        return 0;
    }
    // `bitrate_kbps * 1000 / 8 = bitrate_kbps * 125` bytes per second.
    (frames as u64)
        .saturating_mul(u64::from(bitrate_kbps))
        .saturating_mul(125)
        .div_ceil(u64::from(sample_rate.max(1)))
}

/// Peak working-set bytes held while rendering, encoding, and verifying one
/// output stem for an actual separation run.
///
/// WAV outputs stream wave-by-wave directly into a staged sibling file so
/// neither a full-length PCM buffer nor an in-memory RIFF container is
/// allocated. Non-WAV codecs materialize one stem `PcmTrack` and reserve the
/// larger of chunked synthesis scratch and encode + structural verification.
fn estimate_stem_working_bytes_for_run(
    frames: usize,
    channels: usize,
    sample_rate: u32,
    bytes_per_sample: u64,
    bitrate_kbps: u32,
    out_format: OutputFormat,
    policy: &SeparationPolicy,
    workers: usize,
    peak_normalize: bool,
) -> u64 {
    let stft_frames = stft::padded_stft_frames(frames.max(1), policy.fft_size, policy.hop_size);
    let synth_scratch = estimate_resynth_chunk_bytes_for_frames(
        policy.fft_size,
        policy.hop_size,
        stft_frames,
        workers,
    );
    if out_format == OutputFormat::Wav {
        let wave_frames = (workers.max(1) as u64)
            .saturating_mul(32)
            .min(stft_frames as u64)
            .max(1);
        let wave_samples = wave_frames
            .saturating_mul(policy.hop_size.max(1) as u64)
            .saturating_add(policy.fft_size as u64)
            .min(frames.max(1) as u64);
        let wave_interleaved = wave_samples
            .saturating_mul(channels.max(1) as u64)
            .saturating_mul(4);
        let pass1 = wave_interleaved
            .saturating_add(synth_scratch)
            .saturating_add(STREAM_WRITE_BUFFER_BYTES as u64);
        let pass2 = if peak_normalize {
            (STREAM_WRITE_BUFFER_BYTES as u64).saturating_mul(3)
        } else {
            0
        };
        return pass1.max(pass2);
    }
    let pcm_samples = (frames as u64).saturating_mul(channels.max(1) as u64);
    let rendered_pcm = pcm_samples.saturating_mul(4);
    let raw_payload = pcm_samples.saturating_mul(bytes_per_sample.max(1));
    let bitrate_payload = estimated_bitrate_payload_bytes(frames, sample_rate, bitrate_kbps);
    let encode_verify_peak = raw_payload
        .max(bitrate_payload)
        .saturating_add(rendered_pcm)
        .saturating_add(65_536);
    rendered_pcm.saturating_add(synth_scratch.max(encode_verify_peak))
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
    let policy = SeparationPolicy {
        stem_mode: StemMode::FourStem,
        fft_size,
        hop_size: hop_size.max(1),
        window: WindowKind::Hann,
        kaiser_beta: DEFAULT_KAISER_BETA,
        mask_strength: DEFAULT_MASK_STRENGTH,
        hpss_time_width: DEFAULT_HPSS_TIME_WIDTH,
        hpss_freq_width: DEFAULT_HPSS_FREQ_WIDTH,
        voice_band_low_hz: DEFAULT_VOICE_BAND_LOW_HZ,
        voice_band_high_hz: DEFAULT_VOICE_BAND_HIGH_HZ,
        voice_center_weight: DEFAULT_VOICE_CENTER_WEIGHT,
        voice_tonality_weight: DEFAULT_VOICE_TONALITY_WEIGHT,
        residual_share: DEFAULT_RESIDUAL_SHARE,
        bass_band_low_hz: DEFAULT_BASS_BAND_LOW_HZ,
        bass_band_high_hz: DEFAULT_BASS_BAND_HIGH_HZ,
        repetition_separation: DEFAULT_REPETITION_SEPARATION,
        repetition_max_lag: DEFAULT_REPETITION_MAX_LAG,
        repetition_weight: DEFAULT_REPETITION_WEIGHT,
    };
    estimate_stem_working_bytes_for_run(
        frames,
        channels,
        44_100,
        bytes_per_sample,
        0,
        out_format,
        &policy,
        workers,
        false,
    )
}

/// Peak working-set bytes held while running the live voice isolate filter and
/// publishing its output stem, accounting for all live configurable
/// allocations (`stream_block_samples`, `fft_size` including Bluestein,
/// `hop_size`, `hpss_time_width`, `hpss_freq_width`, WAV input I/O buffers,
/// and output encoding/streaming buffers).
fn estimate_live_working_bytes(
    frames: usize,
    channels: usize,
    sample_rate: u32,
    policy: &SeparationPolicy,
    bytes_per_sample: u64,
    bitrate_kbps: u32,
    out_format: OutputFormat,
    block_samples: usize,
    wav_input_frame_bytes: Option<usize>,
    peak_normalize: bool,
) -> u64 {
    let channels_eff = channels.max(1);
    let stft_frames = stft::padded_stft_frames(frames.max(1), policy.fft_size, policy.hop_size);
    let read_block_frames = (block_samples / channels_eff).max(1).min(frames.max(1));
    let effective_block_samples = read_block_frames.saturating_mul(channels_eff);
    let filter_peak = VoiceIsolateFilter::estimated_peak_bytes_streaming(
        policy,
        channels_eff,
        stft_frames,
        effective_block_samples,
    );
    let wav_input_io = match wav_input_frame_bytes {
        Some(frame_bytes) => (read_block_frames as u64)
            .saturating_mul(frame_bytes as u64)
            .saturating_add((effective_block_samples as u64).saturating_mul(4)),
        None => 0,
    };
    if out_format == OutputFormat::Wav {
        // WAV outputs stream directly from `filter.push_into` / `flush_into`
        // to disk through a bounded write buffer; pass 2 (when normalizing)
        // runs only after the filter and input buffers have been dropped.
        let pass1 = filter_peak
            .saturating_add(wav_input_io)
            .saturating_add(STREAM_WRITE_BUFFER_BYTES as u64);
        let pass2 = if peak_normalize {
            (STREAM_WRITE_BUFFER_BYTES as u64).saturating_mul(3)
        } else {
            0
        };
        return pass1.max(pass2);
    }
    let pcm_samples = (frames as u64).saturating_mul(channels_eff as u64);
    let output_pcm = pcm_samples.saturating_mul(4);
    let raw_payload = pcm_samples.saturating_mul(bytes_per_sample.max(1));
    let bitrate_payload = estimated_bitrate_payload_bytes(frames, sample_rate, bitrate_kbps);
    let encode_verify_peak = raw_payload
        .max(bitrate_payload)
        .saturating_add(output_pcm)
        .saturating_add(65_536);
    // The filter and input buffers are dropped before encoding starts, so the
    // peak is the output buffer plus the larger of the live filter/I/O state
    // and the encode/verify peak.
    output_pcm.saturating_add(filter_peak.saturating_add(wav_input_io).max(encode_verify_peak))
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
    data_offset: u64,
    format_code: u16,
    channels: usize,
    sample_rate: u32,
    bit_depth: u8,
    float: bool,
    sample_bytes: usize,
    frame_bytes: usize,
    complete_frames: usize,
}

/// [`PcmFrameSource`] streaming linear PCM or IEEE float frames directly from
/// an open RIFF WAVE file using a bounded 64 KiB read buffer.
struct WavFrameSource {
    wav: StreamingWav,
    path: String,
    frames_read: usize,
    raw_buf: Vec<u8>,
}

impl WavFrameSource {
    fn new(wav: StreamingWav, path: String) -> Self {
        let max_chunk_frames = (STREAM_READ_BUFFER_BYTES / wav.frame_bytes.max(1)).max(1);
        let raw_buf = vec![0u8; max_chunk_frames * wav.frame_bytes];
        Self {
            wav,
            path,
            frames_read: 0,
            raw_buf,
        }
    }
}

impl PcmFrameSource for WavFrameSource {
    fn sample_rate(&self) -> u32 {
        self.wav.sample_rate.max(1)
    }

    fn channels(&self) -> usize {
        self.wav.channels.max(1)
    }

    fn total_frames(&self) -> usize {
        self.wav.complete_frames
    }

    fn read_frames(&mut self, max_frames: usize, dst: &mut Vec<f32>) -> R<usize> {
        let mut remaining = max_frames.min(self.wav.complete_frames.saturating_sub(self.frames_read));
        let mut total_read = 0usize;
        let max_chunk = (self.raw_buf.len() / self.wav.frame_bytes.max(1)).max(1);
        while remaining > 0 {
            let take = remaining.min(max_chunk);
            let byte_count = take * self.wav.frame_bytes;
            self.wav
                .file
                .read_exact(&mut self.raw_buf[..byte_count])
                .map_err(|e| format!("Cannot read {}: {e}", self.path))?;
            for frame in self.raw_buf[..byte_count].chunks_exact(self.wav.frame_bytes) {
                for ch in frame.chunks_exact(self.wav.sample_bytes) {
                    dst.push(decode_wav_sample(self.wav.format_code, self.wav.bit_depth, ch)?);
                }
            }
            self.frames_read += take;
            total_read += take;
            remaining -= take;
        }
        Ok(total_read)
    }

    fn rewind(&mut self) -> R<()> {
        self.wav
            .file
            .seek(SeekFrom::Start(self.wav.data_offset))
            .map_err(|e| format!("Cannot seek {}: {e}", self.path))?;
        self.frames_read = 0;
        Ok(())
    }
}

/// Unified streaming audio source for `analyze` and `separate`: RIFF WAVE
/// inputs stream directly from disk with bounded O(1) I/O memory, while
/// compressed and other non-WAVE inputs are currently fully decoded into a
/// budgeted in-memory [`Loaded`] PCM track before windowed reads.
enum StreamingInput {
    Wav {
        source: WavFrameSource,
        path: String,
        bit_depth: u8,
        float: bool,
        pcm_bytes: u64,
        _io_lease: BudgetLease,
    },
    Decoded {
        loaded: Loaded,
        cursor_frames: usize,
    },
}

impl StreamingInput {
    fn path(&self) -> &str {
        match self {
            Self::Wav { path, .. } => path,
            Self::Decoded { loaded, .. } => &loaded.path,
        }
    }

    fn format(&self) -> InputFormat {
        match self {
            Self::Wav { .. } => InputFormat::Wav,
            Self::Decoded { loaded, .. } => loaded.format,
        }
    }

    fn codec(&self) -> Option<&str> {
        match self {
            Self::Wav { .. } => None,
            Self::Decoded { loaded, .. } => loaded.codec.as_deref(),
        }
    }

    fn tags(&self) -> TrackTags {
        match self {
            Self::Wav { .. } => TrackTags::default(),
            Self::Decoded { loaded, .. } => loaded.tags.clone(),
        }
    }

    fn bit_depth(&self) -> u8 {
        match self {
            Self::Wav { bit_depth, .. } => *bit_depth,
            Self::Decoded { loaded, .. } => loaded.track.bit_depth,
        }
    }

    fn is_float(&self) -> bool {
        match self {
            Self::Wav { float, .. } => *float,
            Self::Decoded { loaded, .. } => loaded.track.float,
        }
    }

    fn pcm_bytes(&self) -> u64 {
        match self {
            Self::Wav { pcm_bytes, .. } => *pcm_bytes,
            Self::Decoded { loaded, .. } => loaded.pcm_bytes,
        }
    }

    fn language(&self) -> [u8; 3] {
        match self {
            Self::Wav { .. } => *b"und",
            Self::Decoded { loaded, .. } => loaded.track.language,
        }
    }
}

impl PcmFrameSource for StreamingInput {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Wav { source, .. } => source.sample_rate(),
            Self::Decoded { loaded, .. } => loaded.track.sample_rate.max(1),
        }
    }

    fn channels(&self) -> usize {
        match self {
            Self::Wav { source, .. } => source.channels(),
            Self::Decoded { loaded, .. } => loaded.track.channels.max(1),
        }
    }

    fn total_frames(&self) -> usize {
        match self {
            Self::Wav { source, .. } => source.total_frames(),
            Self::Decoded { loaded, .. } => loaded.track.frames(),
        }
    }

    fn read_frames(&mut self, max_frames: usize, dst: &mut Vec<f32>) -> R<usize> {
        match self {
            Self::Wav { source, .. } => source.read_frames(max_frames, dst),
            Self::Decoded {
                loaded,
                cursor_frames,
            } => {
                let channels = loaded.track.channels.max(1);
                let total = loaded.track.frames();
                let take = max_frames.min(total.saturating_sub(*cursor_frames));
                if take == 0 {
                    return Ok(0);
                }
                let lo = (*cursor_frames).saturating_mul(channels);
                let hi = lo.saturating_add(take.saturating_mul(channels));
                dst.extend_from_slice(&loaded.track.samples[lo..hi]);
                *cursor_frames += take;
                Ok(take)
            }
        }
    }

    fn rewind(&mut self) -> R<()> {
        match self {
            Self::Wav { source, .. } => source.rewind(),
            Self::Decoded { cursor_frames, .. } => {
                *cursor_frames = 0;
                Ok(())
            }
        }
    }
}

/// Open an input file as a [`StreamingInput`], streaming RIFF WAVE inputs
/// directly from disk without allocating a full-file PCM buffer. Compressed
/// and other non-WAVE inputs are currently fully decoded via [`load`] into a
/// budgeted in-memory [`Loaded`] track before windowed reads.
fn open_streaming_source(path: &str, budget: &BudgetPolicy) -> R<StreamingInput> {
    reject_parent_dir(Path::new(path))?;
    let mut probe_file =
        std::fs::File::open(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let mut head = [0u8; 64];
    let head_len = probe_file
        .read(&mut head)
        .map_err(|e| format!("Cannot read {path}: {e}"))?;
    drop(probe_file);
    if detect_format(&head[..head_len]) == Some(InputFormat::Wav) {
        let wav = open_streaming_wav(path)?;
        let total_samples = wav
            .complete_frames
            .checked_mul(wav.channels)
            .ok_or("WAVE sample count overflow")?;
        let pcm_bytes = (total_samples as u64).saturating_mul(4);
        let bit_depth = wav.bit_depth;
        let float = wav.float;
        let io_lease = acquire_budget(budget, "input", STREAM_READ_BUFFER_BYTES as u64)?;
        let source = WavFrameSource::new(wav, path.to_owned());
        return Ok(StreamingInput::Wav {
            source,
            path: path.to_owned(),
            bit_depth,
            float,
            pcm_bytes,
            _io_lease: io_lease,
        });
    }
    let loaded = load(path, budget)?;
    Ok(StreamingInput::Decoded {
        loaded,
        cursor_frames: 0,
    })
}

const STREAM_READ_BUFFER_BYTES: usize = 64 * 1024;
const STREAM_WRITE_BUFFER_BYTES: usize = 64 * 1024;

/// RAII cleanup guard for one staged temporary file; disarmed once ownership
/// transfers to the caller or commit succeeds.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().unwrap_or_else(|| Path::new(""))
    }

    fn disarm(&mut self) -> PathBuf {
        self.path.take().unwrap_or_default()
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Open a unique sibling temporary file beside `target` for read/write
/// streaming, returning the open handle and its cleanup guard.
fn create_sibling_temp(target: &Path, kind: &str) -> R<(std::fs::File, TempFileGuard)> {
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
        let candidate = parent.join(format!(".{leaf}.{kind}.{pid}.{seq}"));
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, TempFileGuard::new(candidate))),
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

/// The standard RIFF speaker position mask matching `audio_track_splitter::stream`.
fn standard_wav_channel_mask(channels: usize) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        4 => 0x33,
        6 => 0x3F,
        8 => 0x63F,
        _ => 0x3,
    }
}

/// Validate WAV output parameters and construct the exact RIFF/WAVE header,
/// matching `audio_track_splitter::stream::write_wav` byte-for-byte without
/// allocating the sample payload in memory.
fn build_wav_header(
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
    bit_depth: u8,
    float: bool,
) -> R<(Vec<u8>, u8, u64)> {
    if total_frames == 0 || channels == 0 {
        return Err("WAV track has no audio frames".into());
    }
    let bits = if float {
        32
    } else {
        match bit_depth {
            8 | 16 | 24 | 32 => bit_depth,
            other => return Err(format!("Unsupported WAV bit depth {other}")),
        }
    };
    let extensible = !float && channels > 2;
    let format_code: u16 = if float {
        3
    } else if extensible {
        0xFFFE
    } else {
        1
    };
    let block_align = (channels * usize::from(bits) / 8) as u16;
    let byte_rate = sample_rate.saturating_mul(u32::from(block_align));
    let fmt_body_len: usize = if extensible { 40 } else { 16 };
    let mut fmt = Vec::with_capacity(fmt_body_len);
    fmt.extend_from_slice(&format_code.to_le_bytes());
    fmt.extend_from_slice(&(channels as u16).to_le_bytes());
    fmt.extend_from_slice(&sample_rate.to_le_bytes());
    fmt.extend_from_slice(&byte_rate.to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&u16::from(bits).to_le_bytes());
    if extensible {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&u16::from(bits).to_le_bytes());
        fmt.extend_from_slice(&standard_wav_channel_mask(channels).to_le_bytes());
        let mut sub: [u8; 16] = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ];
        sub[0] = if float { 0x03 } else { 0x01 };
        fmt.extend_from_slice(&sub);
    }
    let total_samples = total_frames
        .checked_mul(channels)
        .ok_or("WAV payload size overflow")?;
    let pcm_len = total_samples
        .checked_mul(usize::from(bits) / 8)
        .ok_or("WAV payload size overflow")?;
    let data_size = u32::try_from(pcm_len).map_err(|_| "WAV output exceeds 4 GiB RIFF limit")?;
    let riff_total = 4usize
        .checked_add(8)
        .and_then(|v| v.checked_add(fmt.len()))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(pcm_len))
        .ok_or("WAV RIFF size overflow")?;
    let riff_size =
        u32::try_from(riff_total).map_err(|_| "WAV output exceeds 4 GiB RIFF limit")?;
    let mut header = Vec::with_capacity(28 + fmt.len());
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&riff_size.to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    header.extend_from_slice(&fmt);
    header.extend_from_slice(b"data");
    header.extend_from_slice(&data_size.to_le_bytes());
    let expected_bytes = 8u64.saturating_add(riff_total as u64);
    Ok((header, bits, expected_bytes))
}

/// Encode one normalized sample into a WAV byte buffer, bit-identical to
/// `audio_track_splitter::stream::write_wav`.
fn encode_wav_sample_into(out: &mut Vec<u8>, sample: f32, float: bool, bits: u8) {
    let clamped = sample.clamp(-1.0, 1.0);
    if float {
        out.extend_from_slice(&clamped.to_le_bytes());
        return;
    }
    match bits {
        8 => {
            let v = ((clamped + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            out.push(v);
        }
        16 => {
            let v = (clamped * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        24 => {
            let v = (clamped * 8388608.0).round().clamp(-8388608.0, 8388607.0) as i32;
            out.push((v & 0xFF) as u8);
            out.push(((v >> 8) & 0xFF) as u8);
            out.push(((v >> 16) & 0xFF) as u8);
        }
        _ => {
            let v = (clamped * 2147483648.0)
                .round()
                .clamp(-2147483648.0, 2147483647.0) as i32;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Structurally verify a streamed WAV file on disk without reading its audio
/// payload into memory.
fn verify_streamed_wav(
    path: &Path,
    expected_bytes: u64,
    expected_rate: u32,
    expected_channels: usize,
    expected_frames: usize,
    expected_bits: u8,
    expected_float: bool,
) -> R<()> {
    let actual_len = std::fs::metadata(path)
        .map_err(|e| format!("Cannot verify streamed WAV {}: {e}", path.display()))?
        .len();
    if actual_len != expected_bytes {
        return Err(format!(
            "Streamed WAV {} has length {actual_len}, expected {expected_bytes}",
            path.display()
        ));
    }
    let path_str = path.to_string_lossy();
    let verified = open_streaming_wav(&path_str)?;
    if verified.sample_rate != expected_rate
        || verified.channels != expected_channels
        || verified.complete_frames != expected_frames
        || verified.bit_depth != expected_bits
        || verified.float != expected_float
    {
        return Err(format!(
            "Streamed WAV {} header verification mismatch",
            path.display()
        ));
    }
    Ok(())
}

/// Truthful level statistics describing the samples actually written to disk
/// (post-normalization and post-clamping to `[-1, 1]`), plus clipping telemetry.
#[derive(Debug, Clone, Copy, Default)]
struct WrittenLevelStats {
    peak: f64,
    rms: f64,
    unclipped_peak: f64,
    clipped: bool,
    clipped_samples: u64,
}

/// Result of publishing one streamed WAV stem to a staged sibling temp file.
struct StreamedWavResult {
    tmp_path: PathBuf,
    bytes: u64,
    stats: WrittenLevelStats,
}

/// Single-pass streaming RIFF WAVE writer into a staged sibling temp file.
struct StreamingWavWriter {
    file: std::fs::File,
    guard: TempFileGuard,
    target_display: String,
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
    total_samples: usize,
    written_samples: usize,
    bits: u8,
    float: bool,
    expected_bytes: u64,
    write_buf: Vec<u8>,
    peak: f64,
    sum_sq: f64,
    unclipped_peak: f64,
    clipped_samples: u64,
}

impl StreamingWavWriter {
    fn create(
        target: &Path,
        sample_rate: u32,
        channels: usize,
        total_frames: usize,
        bit_depth: u8,
        float: bool,
    ) -> R<Self> {
        let (header, bits, expected_bytes) =
            build_wav_header(sample_rate, channels, total_frames, bit_depth, float)?;
        let total_samples = total_frames
            .checked_mul(channels)
            .ok_or("WAV payload size overflow")?;
        let (file, guard) = create_sibling_temp(target, "tmp")?;
        let mut write_buf = Vec::with_capacity(STREAM_WRITE_BUFFER_BYTES + 64);
        write_buf.extend_from_slice(&header);
        Ok(Self {
            file,
            guard,
            target_display: target.display().to_string(),
            sample_rate,
            channels,
            total_frames,
            total_samples,
            written_samples: 0,
            bits,
            float,
            expected_bytes,
            write_buf,
            peak: 0.0,
            sum_sq: 0.0,
            unclipped_peak: 0.0,
            clipped_samples: 0,
        })
    }

    fn flush_buf(&mut self) -> R<()> {
        if !self.write_buf.is_empty() {
            self.file
                .write_all(&self.write_buf)
                .map_err(|e| format!("Cannot write {}: {e}", self.target_display))?;
            self.write_buf.clear();
        }
        Ok(())
    }

    fn write_samples_with_observer<F>(&mut self, samples: &[f32], mut observer: F) -> R<()>
    where
        F: FnMut(usize, f32),
    {
        let remaining = self.total_samples.saturating_sub(self.written_samples);
        let take = samples.len().min(remaining);
        for (offset, &sample) in samples[..take].iter().enumerate() {
            let raw = f64::from(sample);
            let raw_mag = raw.abs();
            if raw_mag.is_finite() && raw_mag > self.unclipped_peak {
                self.unclipped_peak = raw_mag;
            }
            let written = if raw.is_finite() {
                if raw_mag > 1.0 {
                    self.clipped_samples += 1;
                }
                raw.clamp(-1.0, 1.0)
            } else {
                self.clipped_samples += 1;
                0.0
            };
            let w_mag = written.abs();
            if w_mag > self.peak {
                self.peak = w_mag;
            }
            self.sum_sq += written * written;
            let written_f32 = written as f32;
            observer(self.written_samples + offset, written_f32);
            encode_wav_sample_into(&mut self.write_buf, written_f32, self.float, self.bits);
            if self.write_buf.len() >= STREAM_WRITE_BUFFER_BYTES {
                self.flush_buf()?;
            }
        }
        self.written_samples += take;
        Ok(())
    }

    fn finish_with_observer<F>(mut self, mut observer: F) -> R<StreamedWavResult>
    where
        F: FnMut(usize, f32),
    {
        let missing = self.total_samples.saturating_sub(self.written_samples);
        if missing > 0 {
            let zeros = [0.0f32; 1024];
            let mut left = missing;
            while left > 0 {
                let n = left.min(zeros.len());
                self.write_samples_with_observer(&zeros[..n], &mut observer)?;
                left -= n;
            }
        }
        self.flush_buf()?;
        self.file
            .sync_all()
            .map_err(|e| format!("Cannot sync {}: {e}", self.target_display))?;
        drop(self.file);
        verify_streamed_wav(
            self.guard.path(),
            self.expected_bytes,
            self.sample_rate,
            self.channels,
            self.total_frames,
            self.bits,
            self.float,
        )?;
        let rms = if self.total_samples == 0 {
            0.0
        } else {
            (self.sum_sq / (self.total_samples as f64)).sqrt()
        };
        let tmp_path = self.guard.disarm();
        Ok(StreamedWavResult {
            tmp_path,
            bytes: self.expected_bytes,
            stats: WrittenLevelStats {
                peak: self.peak,
                rms,
                unclipped_peak: self.unclipped_peak,
                clipped: self.clipped_samples > 0,
                clipped_samples: self.clipped_samples,
            },
        })
    }
}

/// Streaming WAV output publisher supporting both direct single-pass streaming
/// and constant-memory two-pass peak-normalized streaming.
enum StreamingWavPublisher {
    Direct(StreamingWavWriter),
    Normalized {
        target: PathBuf,
        raw_file: std::fs::File,
        raw_guard: TempFileGuard,
        write_buf: Vec<u8>,
        sample_rate: u32,
        channels: usize,
        total_frames: usize,
        total_samples: usize,
        written_samples: usize,
        bit_depth: u8,
        float: bool,
        peak_target: f64,
        peak: f64,
    },
}

impl StreamingWavPublisher {
    fn create(
        target: &Path,
        sample_rate: u32,
        channels: usize,
        total_frames: usize,
        bit_depth: u8,
        float: bool,
        peak_normalize: bool,
        peak_target: f64,
    ) -> R<Self> {
        if !peak_normalize {
            return Ok(Self::Direct(StreamingWavWriter::create(
                target,
                sample_rate,
                channels,
                total_frames,
                bit_depth,
                float,
            )?));
        }
        // Validate WAV geometry and RIFF size limits upfront before Pass 1.
        build_wav_header(sample_rate, channels, total_frames, bit_depth, float)?;
        let total_samples = total_frames
            .checked_mul(channels)
            .ok_or("WAV payload size overflow")?;
        let (raw_file, raw_guard) = create_sibling_temp(target, "pcm")?;
        Ok(Self::Normalized {
            target: target.to_path_buf(),
            raw_file,
            raw_guard,
            write_buf: Vec::with_capacity(STREAM_WRITE_BUFFER_BYTES + 16),
            sample_rate,
            channels,
            total_frames,
            total_samples,
            written_samples: 0,
            bit_depth,
            float,
            peak_target,
            peak: 0.0,
        })
    }

    fn write_samples_with_observer<F>(&mut self, samples: &[f32], observer: F) -> R<()>
    where
        F: FnMut(usize, f32),
    {
        match self {
            Self::Direct(writer) => writer.write_samples_with_observer(samples, observer),
            Self::Normalized {
                target,
                raw_file,
                write_buf,
                total_samples,
                written_samples,
                peak,
                ..
            } => {
                let remaining = total_samples.saturating_sub(*written_samples);
                let take = samples.len().min(remaining);
                for &sample in &samples[..take] {
                    let mag = f64::from(sample.abs());
                    if mag.is_finite() && mag > *peak {
                        *peak = mag;
                    }
                    write_buf.extend_from_slice(&sample.to_le_bytes());
                    if write_buf.len() >= STREAM_WRITE_BUFFER_BYTES {
                        raw_file
                            .write_all(write_buf)
                            .map_err(|e| format!("Cannot stage {}: {e}", target.display()))?;
                        write_buf.clear();
                    }
                }
                *written_samples += take;
                Ok(())
            }
        }
    }

    fn write_samples(&mut self, samples: &[f32]) -> R<()> {
        self.write_samples_with_observer(samples, |_, _| {})
    }

    fn finish_with_observer<F>(self, mut observer: F) -> R<StreamedWavResult>
    where
        F: FnMut(usize, f32),
    {
        match self {
            Self::Direct(writer) => writer.finish_with_observer(observer),
            Self::Normalized {
                target,
                mut raw_file,
                raw_guard,
                mut write_buf,
                sample_rate,
                channels,
                total_frames,
                total_samples,
                mut written_samples,
                bit_depth,
                float,
                peak_target,
                peak,
            } => {
                while written_samples < total_samples {
                    write_buf.extend_from_slice(&0.0f32.to_le_bytes());
                    written_samples += 1;
                    if write_buf.len() >= STREAM_WRITE_BUFFER_BYTES {
                        raw_file
                            .write_all(&write_buf)
                            .map_err(|e| format!("Cannot stage {}: {e}", target.display()))?;
                        write_buf.clear();
                    }
                }
                if !write_buf.is_empty() {
                    raw_file
                        .write_all(&write_buf)
                        .map_err(|e| format!("Cannot stage {}: {e}", target.display()))?;
                    write_buf.clear();
                }
                drop(write_buf);

                raw_file
                    .seek(SeekFrom::Start(0))
                    .map_err(|e| format!("Cannot rewind staged PCM for {}: {e}", target.display()))?;
                let mut writer = StreamingWavWriter::create(
                    &target,
                    sample_rate,
                    channels,
                    total_frames,
                    bit_depth,
                    float,
                )?;
                let gain = if peak > 0.0 {
                    (peak_target / peak) as f32
                } else {
                    1.0f32
                };
                let chunk_samples = STREAM_WRITE_BUFFER_BYTES / 4;
                let mut raw_buf = vec![0u8; chunk_samples * 4];
                let mut f32_buf = Vec::with_capacity(chunk_samples);
                let mut remaining = total_samples;
                while remaining > 0 {
                    let take = remaining.min(chunk_samples);
                    let byte_len = take * 4;
                    raw_file
                        .read_exact(&mut raw_buf[..byte_len])
                        .map_err(|e| format!("Cannot read staged PCM for {}: {e}", target.display()))?;
                    f32_buf.clear();
                    for chunk in raw_buf[..byte_len].chunks_exact(4) {
                        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        f32_buf.push(if peak > 0.0 { sample * gain } else { sample });
                    }
                    writer.write_samples_with_observer(&f32_buf, &mut observer)?;
                    remaining -= take;
                }
                drop(raw_file);
                drop(raw_guard);
                // Truthfully report the post-normalization, post-clamp written file stats.
                writer.finish_with_observer(observer)
            }
        }
    }

    fn finish(self) -> R<StreamedWavResult> {
        self.finish_with_observer(|_, _| {})
    }
}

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
    if file_len < 12 {
        return Err(format!("{path}: RIFF WAVE header is truncated"));
    }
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
        let declared_end = body_start.saturating_add(size);
        let body_end = declared_end.min(file_len);
        let avail = (body_end - body_start) as usize;
        if id == b"fmt " {
            if declared_end > file_len {
                return Err(format!("{path}: WAVE fmt chunk is truncated"));
            }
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
            if size != u64::from(u32::MAX) && declared_end > file_len {
                let present = file_len.saturating_sub(body_start);
                return Err(format!(
                    "{path}: WAVE data chunk is truncated (declared {size} bytes, only {present} bytes present)"
                ));
            }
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
        data_offset,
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
    let frames_per_chunk = (STREAM_READ_BUFFER_BYTES / wav.frame_bytes).max(1);
    let read_buf_bytes = (frames_per_chunk * wav.frame_bytes) as u64;
    let _read_buf_lease = acquire_budget(policy, "input", read_buf_bytes)?;
    let pcm_lease = acquire_budget(policy, "pcm", pcm_bytes)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(total_samples)
        .map_err(|_| format!("Cannot allocate {total_samples} PCM samples for WAVE decode"))?;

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
    let (codec, track, input_lease_held) = match format {
        InputFormat::Mp4 => {
            let audio = mp4_audio::read_mp4_audio(&bytes)?;
            let codec = audio.codec.clone();
            let extracted_bytes: u64 = audio
                .samples
                .iter()
                .map(|sample| (sample.len() as u64).saturating_add(24))
                .sum::<u64>()
                .saturating_add(audio.audio_specific_config.len() as u64)
                .saturating_add(audio.alac_cookie.len() as u64);
            // Account for the extracted compressed MP4 samples while raw
            // container bytes are still live, then drop the raw container
            // before decoding PCM so peak memory stays minimal and truthful.
            let extracted_lease = acquire_budget(policy, "mp4_extract", extracted_bytes)?;
            drop(bytes);
            drop(input_lease);
            let track = mp4_audio::decode_mp4_audio(&audio)?;
            (Some(codec), track, Some(extracted_lease))
        }
        InputFormat::Mkv => {
            let audio = mkv_audio::read_mkv_audio(&bytes)?;
            let codec = audio.codec.clone();
            drop(bytes);
            (Some(codec), audio.track, Some(input_lease))
        }
        InputFormat::Ogg => {
            let codec = stream::detect_ogg_codec(&bytes).map(str::to_owned);
            let track = decode_input(InputFormat::Ogg, &bytes, Path::new(path))?;
            drop(bytes);
            (codec, track, Some(input_lease))
        }
        InputFormat::Mp3 => {
            let codec = match audio_codecs::mpeg_audio::detect_mpeg_layer(&bytes) {
                Some(2) => Some("mp2".to_owned()),
                Some(3) => Some("mp3".to_owned()),
                _ => None,
            };
            let track = decode_input(InputFormat::Mp3, &bytes, Path::new(path))?;
            drop(bytes);
            (codec, track, Some(input_lease))
        }
        other => {
            let track = decode_input(other, &bytes, Path::new(path))?;
            drop(bytes);
            (None, track, Some(input_lease))
        }
    };
    if track.frames() == 0 {
        return Err(format!("{path}: the file decoded to zero audio frames"));
    }
    let pcm_bytes = (track.samples.len() as u64).saturating_mul(4);
    // Reconcile the decode estimate to the exact decoded PCM lease while the
    // container/extract lease is still held so the simultaneous peak of
    // container + decoded PCM is strictly accounted for under the budget.
    drop(provisional_decode_lease);
    let pcm_lease = acquire_budget(policy, "pcm", pcm_bytes)?;
    drop(input_lease_held);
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

/// Scale one rendered stem so its loudest sample reaches the peak target.
fn normalize_peak(samples: &mut [f32], target: f64) {
    let mut peak = 0.0f32;
    for sample in samples.iter() {
        let magnitude = sample.abs();
        if magnitude.is_finite() && magnitude > peak {
            peak = magnitude;
        }
    }
    if !(peak > 0.0) {
        return;
    }
    let gain = (target / f64::from(peak)) as f32;
    for sample in samples.iter_mut() {
        *sample *= gain;
    }
}

/// Clamp every sample to `[-1, 1]` (matching the encoder) and return truthful
/// statistics describing the written signal and any clipping.
fn clamp_and_measure_written(samples: &mut [f32]) -> WrittenLevelStats {
    let mut peak = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut unclipped_peak = 0.0f64;
    let mut clipped_samples = 0u64;
    for sample in samples.iter_mut() {
        let raw = f64::from(*sample);
        let raw_mag = raw.abs();
        if raw_mag.is_finite() && raw_mag > unclipped_peak {
            unclipped_peak = raw_mag;
        }
        let written = if raw.is_finite() {
            if raw_mag > 1.0 {
                clipped_samples += 1;
            }
            raw.clamp(-1.0, 1.0)
        } else {
            clipped_samples += 1;
            0.0
        };
        let w_mag = written.abs();
        if w_mag > peak {
            peak = w_mag;
        }
        sum_sq += written * written;
        *sample = written as f32;
    }
    let rms = if samples.is_empty() {
        0.0
    } else {
        (sum_sq / (samples.len() as f64)).sqrt()
    };
    WrittenLevelStats {
        peak,
        rms,
        unclipped_peak,
        clipped: clipped_samples > 0,
        clipped_samples,
    }
}

/// Format informational whole-signal reconstruction covers for JSON output.
fn reconstruction_json(covers: &[ReconstructionCover]) -> Value {
    json!({
        "tolerance": RECONSTRUCTION_TOLERANCE,
        "covers": covers
            .iter()
            .map(|cover| {
                json!({
                    "stems": cover.stems,
                    "max_abs_error": cover.max_abs_error,
                    "relative_rms_error": cover.relative_rms_error,
                    "within_tolerance": cover.within_tolerance,
                })
            })
            .collect::<Vec<_>>(),
    })
}

/// Format repetition-based background separation summary for JSON output.
fn streaming_repetition_json(
    policy: &SeparationPolicy,
    rep: &StreamingRepetitionSummary,
) -> Value {
    json!({
        "enabled": policy.repetition_separation,
        "max_lag_frames": policy.repetition_max_lag,
        "weight": policy.repetition_weight,
        "period_frames": rep.period_frames,
        "period_seconds": rep.period_seconds,
        "mean_similarity": rep.mean_similarity,
    })
}

/// Staged raw `f32` PCM file for one stem during streaming two-pass
/// normalization or non-WAV encoding.
struct StagedPcmStem {
    file: std::fs::File,
    _guard: TempFileGuard,
    target_display: String,
    write_buf: Vec<u8>,
    total_samples: usize,
    written_samples: usize,
    peak: f64,
}

impl StagedPcmStem {
    fn create(target: &Path, total_samples: usize) -> R<Self> {
        let (file, guard) = create_sibling_temp(target, "pcm")?;
        Ok(Self {
            file,
            _guard: guard,
            target_display: target.display().to_string(),
            write_buf: Vec::with_capacity(STREAM_WRITE_BUFFER_BYTES + 16),
            total_samples,
            written_samples: 0,
            peak: 0.0,
        })
    }

    fn write_samples(&mut self, samples: &[f32]) -> R<()> {
        let remaining = self.total_samples.saturating_sub(self.written_samples);
        let take = samples.len().min(remaining);
        for &sample in &samples[..take] {
            let mag = f64::from(sample.abs());
            if mag.is_finite() && mag > self.peak {
                self.peak = mag;
            }
            self.write_buf.extend_from_slice(&sample.to_le_bytes());
            if self.write_buf.len() >= STREAM_WRITE_BUFFER_BYTES {
                self.file
                    .write_all(&self.write_buf)
                    .map_err(|e| format!("Cannot stage {}: {e}", self.target_display))?;
                self.write_buf.clear();
            }
        }
        self.written_samples += take;
        Ok(())
    }

    fn flush_and_rewind(&mut self) -> R<()> {
        while self.written_samples < self.total_samples {
            self.write_buf.extend_from_slice(&0.0f32.to_le_bytes());
            self.written_samples += 1;
            if self.write_buf.len() >= STREAM_WRITE_BUFFER_BYTES {
                self.file
                    .write_all(&self.write_buf)
                    .map_err(|e| format!("Cannot stage {}: {e}", self.target_display))?;
                self.write_buf.clear();
            }
        }
        if !self.write_buf.is_empty() {
            self.file
                .write_all(&self.write_buf)
                .map_err(|e| format!("Cannot stage {}: {e}", self.target_display))?;
            self.write_buf.clear();
        }
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("Cannot rewind staged PCM for {}: {e}", self.target_display))?;
        Ok(())
    }

    fn read_chunk_f32(&mut self, count: usize, raw_buf: &mut Vec<u8>, out: &mut Vec<f32>) -> R<()> {
        let byte_len = count.saturating_mul(4);
        raw_buf.resize(byte_len, 0);
        self.file
            .read_exact(&mut raw_buf[..byte_len])
            .map_err(|e| format!("Cannot read staged PCM for {}: {e}", self.target_display))?;
        out.clear();
        out.reserve(count);
        for bytes in raw_buf[..byte_len].chunks_exact(4) {
            out.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        Ok(())
    }

    fn read_all_f32(&mut self) -> R<Vec<f32>> {
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("Cannot rewind staged PCM for {}: {e}", self.target_display))?;
        let mut out = Vec::new();
        out.try_reserve_exact(self.total_samples)
            .map_err(|_| format!("Cannot allocate {} PCM samples for stem encode", self.total_samples))?;
        let chunk_samples = (STREAM_WRITE_BUFFER_BYTES / 4).max(1);
        let mut raw_buf = vec![0u8; chunk_samples * 4];
        let mut remaining = self.total_samples;
        while remaining > 0 {
            let take = remaining.min(chunk_samples);
            let byte_len = take * 4;
            self.file
                .read_exact(&mut raw_buf[..byte_len])
                .map_err(|e| format!("Cannot read staged PCM for {}: {e}", self.target_display))?;
            for bytes in raw_buf[..byte_len].chunks_exact(4) {
                out.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
            }
            remaining -= take;
        }
        Ok(out)
    }
}

/// Incremental bounded-memory reconstruction error tracker for all active
/// full partition covers.
struct CoverErrorAccumulator {
    covers: Vec<(&'static [Stem], Vec<usize>)>,
    max_abs_err: Vec<f64>,
    sum_err_sq: Vec<f64>,
    sum_src_sq: f64,
    chunk_sums: Vec<Vec<f64>>,
}

impl CoverErrorAccumulator {
    fn new(mode: StemMode, stems: &[Stem]) -> Self {
        let covers: Vec<(&'static [Stem], Vec<usize>)> = mode
            .partition_covers()
            .iter()
            .filter_map(|&cover| {
                let mut indices = Vec::with_capacity(cover.len());
                for &required in cover {
                    let pos = stems.iter().position(|&s| s == required)?;
                    indices.push(pos);
                }
                Some((cover, indices))
            })
            .collect();
        let n = covers.len();
        Self {
            covers,
            max_abs_err: vec![0.0f64; n],
            sum_err_sq: vec![0.0f64; n],
            sum_src_sq: 0.0,
            chunk_sums: vec![Vec::new(); n],
        }
    }

    fn count(&self) -> usize {
        self.covers.len()
    }

    fn begin_chunk(&mut self, sample_count: usize) {
        for buf in &mut self.chunk_sums {
            buf.clear();
            buf.resize(sample_count, 0.0f64);
        }
    }

    fn add_written_sample(&mut self, stem_idx: usize, offset: usize, written: f32) {
        let v = f64::from(written);
        for (cover_idx, (_, indices)) in self.covers.iter().enumerate() {
            if indices.contains(&stem_idx) && offset < self.chunk_sums[cover_idx].len() {
                self.chunk_sums[cover_idx][offset] += v;
            }
        }
    }

    fn finish_chunk(&mut self, src_chunk: &[f32]) {
        if self.covers.is_empty() {
            return;
        }
        for (i, &src_sample) in src_chunk.iter().enumerate() {
            let s = f64::from(src_sample);
            self.sum_src_sq += s * s;
            for (cover_idx, sum_buf) in self.chunk_sums.iter().enumerate() {
                let diff = sum_buf[i] - s;
                let err = diff.abs();
                if err > self.max_abs_err[cover_idx] {
                    self.max_abs_err[cover_idx] = err;
                }
                self.sum_err_sq[cover_idx] += diff * diff;
            }
        }
    }

    fn finish(self) -> Vec<ReconstructionCover> {
        self.covers
            .iter()
            .enumerate()
            .map(|(idx, (cover, _))| {
                let max_abs_error = self.max_abs_err[idx];
                let relative_rms_error = if self.sum_src_sq > 0.0 {
                    (self.sum_err_sq[idx] / self.sum_src_sq).sqrt()
                } else {
                    0.0
                };
                ReconstructionCover {
                    stems: cover.iter().map(|s| s.name()).collect(),
                    max_abs_error,
                    relative_rms_error,
                    within_tolerance: max_abs_error <= RECONSTRUCTION_TOLERANCE,
                }
            })
            .collect()
    }
}

/// Peak working-set bytes held while encoding one non-WAV stem after streaming
/// separation has staged its raw PCM to disk.
fn estimate_non_wav_encode_bytes(
    frames: usize,
    channels: usize,
    sample_rate: u32,
    bytes_per_sample: u64,
    bitrate_kbps: u32,
) -> u64 {
    let pcm_samples = (frames as u64).saturating_mul(channels.max(1) as u64);
    let rendered_pcm = pcm_samples.saturating_mul(4);
    let raw_payload = pcm_samples.saturating_mul(bytes_per_sample.max(1));
    let bitrate_payload = estimated_bitrate_payload_bytes(frames, sample_rate, bitrate_kbps);
    rendered_pcm
        .saturating_add(raw_payload.max(bitrate_payload))
        .saturating_add(65_536)
}

/// The stems one request names, resolved in the active [`StemMode`].
fn requested_stems(request: &StemRequest, mode: StemMode) -> R<Vec<Stem>> {
    let names = match request.stems.as_deref() {
        None => mode.stems().to_vec(),
        Some(list) if list.is_empty() => mode.stems().to_vec(),
        Some(list) => {
            let mut resolved = Vec::with_capacity(list.len());
            let mut seen = std::collections::BTreeSet::new();
            for name in list {
                let stem = Stem::from_name_for_mode(name, mode)?;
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

/// Report one input without writing any audio, using bounded-memory windowed
/// STFT processing. RIFF WAVE inputs stream directly from disk so total
/// resident memory stays constant with respect to duration; compressed and
/// other non-WAVE inputs are currently fully decoded into a budgeted in-memory
/// PCM track before windowed analysis, so only the separator STFT working set
/// (`estimated_working_bytes`) stays constant with respect to duration.
fn analyze(request: &StemRequest) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("audio_stem_separation: the analyze action needs an input file")?;
    let budget = memory_budget::shared_system_policy();
    let mut source = open_streaming_source(path, &budget)?;
    let input_path = source.path().to_owned();
    let input_format = source.format();
    let rate = source.sample_rate();
    let channels = source.channels();
    let bit_depth = source.bit_depth();
    let is_float = source.is_float();
    let pcm_bytes = source.pcm_bytes();
    let frames = source.total_frames();
    let policy = policy_from(request, rate)?;
    let stems = policy.stem_mode.stems();
    let stft_frames = stft::padded_stft_frames(frames, policy.fft_size, policy.hop_size);
    let workers = worker_count(&budget, request.workers, stft_frames);
    let stream_block_samples = request.stream_block_samples.unwrap_or(DEFAULT_STREAM_BLOCK_SAMPLES);
    let window_frames = choose_stream_window_frames(
        stft_frames,
        channels,
        &policy,
        workers,
        stream_block_samples,
    );
    let covers_count = policy.stem_mode.partition_covers().len();
    let working_bytes = estimate_streaming_working_bytes(
        frames,
        channels,
        &policy,
        stems.len(),
        covers_count,
        workers,
        window_frames,
    );
    let _analysis = acquire_budget(&budget, "analysis", working_bytes)?;
    let (report, levels, reconstruction) =
        analyze_streaming(&mut source, &policy, stems, workers, window_frames)?;
    drop(source);
    Ok(json!({
        "action": "analyze",
        "processing_mode": "streaming",
        "input": input_path,
        "format": input_format.name(),
        "stem_mode": policy.stem_mode.name(),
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
        "bass_band_low_hz": policy.bass_band_low_hz,
        "bass_band_high_hz": policy.bass_band_high_hz,
        "repetition_separation": policy.repetition_separation,
        "repetition_max_lag": policy.repetition_max_lag,
        "repetition_weight": policy.repetition_weight,
        "repetition": streaming_repetition_json(&policy, &report.repetition),
        "frames_analysed": report.frames_analysed,
        "bins": report.bins,
        "window_frames": report.window_frames,
        "estimated_working_bytes": working_bytes,
        "stems": stems.iter().map(|stem| stem.name()).collect::<Vec<_>>(),
        "levels": levels.iter().map(|lvl| json!({
            "stem": lvl.stem.name(),
            "peak": lvl.peak,
            "rms": lvl.rms,
            "unclipped_peak": lvl.unclipped_peak,
            "clipped": lvl.clipped,
            "clipped_samples": lvl.clipped_samples,
        })).collect::<Vec<_>>(),
        "reconstruction": reconstruction_json(&reconstruction),
        "resource_budget": resource_budget_summary(&budget, workers),
    }))
}

/// Write the stems one request asks for using bounded-memory windowed STFT
/// streaming processing. RIFF WAVE inputs stream directly from disk into
/// staged WAVE outputs with constant total memory with respect to duration;
/// compressed and other non-WAVE inputs are currently fully decoded into a
/// budgeted in-memory PCM track before windowed separation, and non-WAVE
/// outputs materialize one stem at a time during final encoding.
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
    let mut source_stream = open_streaming_source(path, &budget)?;
    let input_path = source_stream.path().to_owned();
    let input_format = source_stream.format();
    let input_codec = source_stream.codec().map(str::to_owned);
    let input_tags = source_stream.tags();
    let track_language = source_stream.language();
    let rate = source_stream.sample_rate();
    let channels = source_stream.channels();
    let frames = source_stream.total_frames();
    let policy = policy_from(request, rate)?;
    let stems = requested_stems(request, policy.stem_mode)?;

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

    // Build and check every destination before any audio is rendered.
    struct StemPlan {
        file_path: PathBuf,
        tags: TrackTags,
        receipt: Value,
    }
    let source_path = Path::new(&input_path);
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
            tags = input_tags.clone();
            tags.track_number = Some((index + 1) as u16);
            tags.track_total = Some(stems.len() as u16);
        }
        let receipt = json!({
            "stem": stem.name(),
            "path": file_path.display().to_string(),
            "bytes": 0u64,
            "peak": 0.0f64,
            "rms": 0.0f64,
            "unclipped_peak": 0.0f64,
            "clipped": false,
            "clipped_samples": 0u64,
        });
        plans.push(StemPlan {
            file_path,
            tags,
            receipt,
        });
    }

    if out_format == OutputFormat::Wav {
        // Validate WAV bit-depth and RIFF size limits before spending CPU or
        // creating the output directory.
        build_wav_header(rate, channels, frames, bit_depth, float)?;
    }

    let out_dir_existed = out_dir.exists();
    let stft_frames = stft::padded_stft_frames(frames, policy.fft_size, policy.hop_size);
    let workers = worker_count(&budget, request.workers, stft_frames);
    let stream_block_samples = request.stream_block_samples.unwrap_or(DEFAULT_STREAM_BLOCK_SAMPLES);
    let window_frames = choose_stream_window_frames(
        stft_frames,
        channels,
        &policy,
        workers,
        stream_block_samples,
    );
    let mut cover_acc = CoverErrorAccumulator::new(policy.stem_mode, &stems);
    let streaming_io_overhead = (plans.len() as u64).saturating_mul(STREAM_WRITE_BUFFER_BYTES as u64);
    let working_bytes = estimate_streaming_working_bytes(
        frames,
        channels,
        &policy,
        plans.len(),
        cover_acc.count(),
        workers,
        window_frames,
    )
    .saturating_add(streaming_io_overhead);

    let analysis_lease = acquire_budget(&budget, "analysis", working_bytes)?;

    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Cannot create {}: {e}", out_dir.display()))?;

    let total_samples = frames.saturating_mul(channels);
    let mut staged = StagedSet::new(plans.len());
    let mut receipts = Vec::with_capacity(plans.len());
    let mut total_bytes = 0u64;

    let report = if out_format == OutputFormat::Wav && !peak_normalize {
        // Single-pass bounded-window streaming separation directly into staged
        // RIFF WAVE files with lockstep chunked reconstruction measurement
        // (constant total memory for RIFF WAVE inputs; non-WAVE/compressed
        // inputs retain their decoded source buffer until dropped).
        let mut writers: Vec<StreamingWavWriter> = Vec::with_capacity(plans.len());
        for plan in &plans {
            writers.push(StreamingWavWriter::create(
                &plan.file_path,
                rate,
                channels,
                frames,
                bit_depth,
                float,
            )?);
        }
        let report = stream_separate(
            &mut source_stream,
            &policy,
            &stems,
            workers,
            window_frames,
            |src_chunk, stem_chunks| {
                cover_acc.begin_chunk(src_chunk.len());
                for (stem_idx, chunk) in stem_chunks.iter().enumerate() {
                    let base_sample = writers[stem_idx].written_samples;
                    writers[stem_idx].write_samples_with_observer(chunk, |sample_idx, written| {
                        cover_acc.add_written_sample(stem_idx, sample_idx - base_sample, written);
                    })?;
                }
                cover_acc.finish_chunk(src_chunk);
                Ok(())
            },
        )?;
        for (plan, writer) in plans.iter_mut().zip(writers.into_iter()) {
            let streamed = writer.finish_with_observer(|_, _| {})?;
            total_bytes = total_bytes.saturating_add(streamed.bytes);
            plan.receipt["bytes"] = json!(streamed.bytes);
            plan.receipt["peak"] = json!(streamed.stats.peak);
            plan.receipt["rms"] = json!(streamed.stats.rms);
            plan.receipt["unclipped_peak"] = json!(streamed.stats.unclipped_peak);
            plan.receipt["clipped"] = json!(streamed.stats.clipped);
            plan.receipt["clipped_samples"] = json!(streamed.stats.clipped_samples);
            receipts.push(plan.receipt.clone());
            staged.push(streamed.tmp_path, plan.file_path.clone());
        }
        drop(analysis_lease);
        report
    } else if out_format == OutputFormat::Wav {
        // Two-pass bounded-window peak-normalized WAV streaming (constant total
        // memory for RIFF WAVE inputs; non-WAVE/compressed inputs retain their
        // decoded source buffer until dropped): Pass 1 stages raw f32 PCM per
        // stem and discovers peak; Pass 2 streams all stems in lockstep 64 KiB
        // chunks into final WAVs while computing exact reconstruction covers
        // against the rewound source.
        let mut pcm_stages: Vec<StagedPcmStem> = Vec::with_capacity(plans.len());
        for plan in &plans {
            pcm_stages.push(StagedPcmStem::create(&plan.file_path, total_samples)?);
        }
        let report = stream_separate(
            &mut source_stream,
            &policy,
            &stems,
            workers,
            window_frames,
            |_src_chunk, stem_chunks| {
                for (stem_idx, chunk) in stem_chunks.iter().enumerate() {
                    pcm_stages[stem_idx].write_samples(chunk)?;
                }
                Ok(())
            },
        )?;
        drop(analysis_lease);

        let pass2_bytes = (plans.len() as u64)
            .saturating_mul(STREAM_WRITE_BUFFER_BYTES as u64)
            .saturating_mul(3);
        let _pass2_lease = acquire_budget(&budget, "stem", pass2_bytes)?;

        for stage in &mut pcm_stages {
            stage.flush_and_rewind()?;
        }
        let gains: Vec<f32> = pcm_stages
            .iter()
            .map(|stage| {
                if stage.peak > 0.0 {
                    (peak_target / stage.peak) as f32
                } else {
                    1.0f32
                }
            })
            .collect();
        let mut writers: Vec<StreamingWavWriter> = Vec::with_capacity(plans.len());
        for plan in &plans {
            writers.push(StreamingWavWriter::create(
                &plan.file_path,
                rate,
                channels,
                frames,
                bit_depth,
                float,
            )?);
        }

        let need_recon = cover_acc.count() > 0;
        if need_recon {
            source_stream.rewind()?;
        }
        let chunk_frames = (STREAM_WRITE_BUFFER_BYTES / (4 * channels.max(1))).max(1);
        let mut src_buf: Vec<f32> = Vec::with_capacity(chunk_frames * channels);
        let mut raw_buf: Vec<u8> = Vec::with_capacity(chunk_frames * channels * 4);
        let mut f32_buf: Vec<f32> = Vec::with_capacity(chunk_frames * channels);
        let mut remaining_frames = frames;
        while remaining_frames > 0 {
            let take_frames = remaining_frames.min(chunk_frames);
            let take_samples = take_frames * channels;
            if need_recon {
                src_buf.clear();
                source_stream.read_frames(take_frames, &mut src_buf)?;
                cover_acc.begin_chunk(take_samples);
            }
            for stem_idx in 0..plans.len() {
                pcm_stages[stem_idx].read_chunk_f32(take_samples, &mut raw_buf, &mut f32_buf)?;
                let gain = gains[stem_idx];
                if pcm_stages[stem_idx].peak > 0.0 {
                    for sample in &mut f32_buf {
                        *sample *= gain;
                    }
                }
                let base_sample = writers[stem_idx].written_samples;
                writers[stem_idx].write_samples_with_observer(&f32_buf, |sample_idx, written| {
                    if need_recon {
                        cover_acc.add_written_sample(stem_idx, sample_idx - base_sample, written);
                    }
                })?;
            }
            if need_recon {
                cover_acc.finish_chunk(&src_buf);
            }
            remaining_frames -= take_frames;
        }
        drop(pcm_stages);
        for (plan, writer) in plans.iter_mut().zip(writers.into_iter()) {
            let streamed = writer.finish_with_observer(|_, _| {})?;
            total_bytes = total_bytes.saturating_add(streamed.bytes);
            plan.receipt["bytes"] = json!(streamed.bytes);
            plan.receipt["peak"] = json!(streamed.stats.peak);
            plan.receipt["rms"] = json!(streamed.stats.rms);
            plan.receipt["unclipped_peak"] = json!(streamed.stats.unclipped_peak);
            plan.receipt["clipped"] = json!(streamed.stats.clipped);
            plan.receipt["clipped_samples"] = json!(streamed.stats.clipped_samples);
            receipts.push(plan.receipt.clone());
            staged.push(streamed.tmp_path, plan.file_path.clone());
        }
        report
    } else {
        // Non-WAV output: Pass 1 runs bounded-window streaming separation once
        // into per-stem sibling `.pcm` files; Pass 2 computes bounded-memory
        // lockstep reconstruction covers, drops the source, and encodes one
        // materialized stem at a time.
        let mut pcm_stages: Vec<StagedPcmStem> = Vec::with_capacity(plans.len());
        for plan in &plans {
            pcm_stages.push(StagedPcmStem::create(&plan.file_path, total_samples)?);
        }
        let report = stream_separate(
            &mut source_stream,
            &policy,
            &stems,
            workers,
            window_frames,
            |_src_chunk, stem_chunks| {
                for (stem_idx, chunk) in stem_chunks.iter().enumerate() {
                    pcm_stages[stem_idx].write_samples(chunk)?;
                }
                Ok(())
            },
        )?;
        drop(analysis_lease);

        for stage in &mut pcm_stages {
            stage.flush_and_rewind()?;
        }
        if cover_acc.count() > 0 {
            source_stream.rewind()?;
            let gains: Vec<f32> = pcm_stages
                .iter()
                .map(|stage| {
                    if peak_normalize && stage.peak > 0.0 {
                        (peak_target / stage.peak) as f32
                    } else {
                        1.0f32
                    }
                })
                .collect();
            let chunk_frames = (STREAM_WRITE_BUFFER_BYTES / (4 * channels.max(1))).max(1);
            let mut src_buf: Vec<f32> = Vec::with_capacity(chunk_frames * channels);
            let mut raw_buf: Vec<u8> = Vec::with_capacity(chunk_frames * channels * 4);
            let mut f32_buf: Vec<f32> = Vec::with_capacity(chunk_frames * channels);
            let mut remaining_frames = frames;
            while remaining_frames > 0 {
                let take_frames = remaining_frames.min(chunk_frames);
                let take_samples = take_frames * channels;
                src_buf.clear();
                source_stream.read_frames(take_frames, &mut src_buf)?;
                cover_acc.begin_chunk(take_samples);
                for stem_idx in 0..plans.len() {
                    pcm_stages[stem_idx].read_chunk_f32(
                        take_samples,
                        &mut raw_buf,
                        &mut f32_buf,
                    )?;
                    let gain = gains[stem_idx];
                    for (offset, &raw_sample) in f32_buf.iter().enumerate() {
                        let scaled = if peak_normalize && pcm_stages[stem_idx].peak > 0.0 {
                            raw_sample * gain
                        } else {
                            raw_sample
                        };
                        let written = if scaled.is_finite() {
                            scaled.clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };
                        cover_acc.add_written_sample(stem_idx, offset, written);
                    }
                }
                cover_acc.finish_chunk(&src_buf);
                remaining_frames -= take_frames;
            }
        }
        // Release source PCM before materialising each encoded stem one at a time.
        drop(source_stream);

        for (plan, mut stage) in plans.iter_mut().zip(pcm_stages.into_iter()) {
            let _stem_lease = acquire_budget(
                &budget,
                "stem",
                estimate_non_wav_encode_bytes(
                    frames,
                    channels,
                    rate,
                    bytes_per_sample,
                    bitrate_kbps,
                ),
            )?;
            let mut samples = stage.read_all_f32()?;
            drop(stage);
            if peak_normalize {
                normalize_peak(&mut samples, peak_target);
            }
            let stats = clamp_and_measure_written(&mut samples);
            let mut track = PcmTrack::new(rate, channels, samples);
            track.bit_depth = bit_depth;
            track.float = float;
            track.language = track_language;
            let bytes = render_output(out_format, &track, &plan.tags, bitrate_kbps)?;
            total_bytes = total_bytes.saturating_add(bytes.len() as u64);
            let tmp = stage_sibling_temp(&plan.file_path, &bytes)?;
            plan.receipt["bytes"] = json!(bytes.len() as u64);
            plan.receipt["peak"] = json!(stats.peak);
            plan.receipt["rms"] = json!(stats.rms);
            plan.receipt["unclipped_peak"] = json!(stats.unclipped_peak);
            plan.receipt["clipped"] = json!(stats.clipped);
            plan.receipt["clipped_samples"] = json!(stats.clipped_samples);
            receipts.push(plan.receipt.clone());
            staged.push(tmp, plan.file_path.clone());
        }
        report
    };

    staged.commit()?;
    let reconstruction = cover_acc.finish();

    if !out_dir_existed {
        // The folder was made for this run; leave it in place, it holds the
        // stems the caller asked for.
    }

    Ok(json!({
        "action": "separate",
        "processing_mode": "streaming",
        "input": input_path,
        "format": input_format.name(),
        "output_format": out_format.name(),
        "stem_mode": policy.stem_mode.name(),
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
        "bass_band_low_hz": policy.bass_band_low_hz,
        "bass_band_high_hz": policy.bass_band_high_hz,
        "repetition_separation": policy.repetition_separation,
        "repetition_max_lag": policy.repetition_max_lag,
        "repetition_weight": policy.repetition_weight,
        "repetition": streaming_repetition_json(&policy, &report.repetition),
        "window_frames": report.window_frames,
        "estimated_working_bytes": working_bytes,
        "stems_written": receipts.len(),
        "total_bytes": total_bytes,
        "stems": receipts,
        "reconstruction": reconstruction_json(&reconstruction),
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

    if out_format == OutputFormat::Wav {
        // Validate WAV bit depth and RIFF limits before acquiring budget or
        // creating the output directory.
        build_wav_header(rate, channels, frames, bit_depth, float)?;
    }

    let wav_input_frame_bytes = streaming_wav.as_ref().map(|wav| wav.frame_bytes);
    let _live = acquire_budget(
        &budget,
        "live",
        estimate_live_working_bytes(
            frames,
            channels,
            rate,
            &policy,
            bytes_per_sample,
            bitrate_kbps,
            out_format,
            block_samples,
            wav_input_frame_bytes,
            peak_normalize,
        ),
    )?;
    let mut filter = VoiceIsolateFilter::new(&policy, channels, rate)?;
    let latency_samples = filter.latency_samples();
    let latency_seconds = filter.latency_seconds();

    let (written_bytes, stats) = if out_format == OutputFormat::Wav {
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| format!("Cannot create {}: {e}", out_dir.display()))?;
        let mut publisher = StreamingWavPublisher::create(
            &file_path,
            rate,
            channels,
            frames,
            bit_depth,
            float,
            peak_normalize,
            peak_target,
        )?;
        if let Some(mut wav) = streaming_wav.take() {
            let block_frames = (block_samples / channels).max(1).min(wav.complete_frames.max(1));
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
                filter.push_into(&block_pcm, &mut |chunk| publisher.write_samples(chunk))?;
                remaining -= take_frames;
            }
            drop(raw_buf);
            drop(block_pcm);
            drop(wav);
        } else if let Some(loaded) = loaded {
            let block_stride = (block_samples / channels).max(1).saturating_mul(channels);
            let mut cursor = 0usize;
            while cursor < loaded.track.samples.len() {
                let end = (cursor + block_stride).min(loaded.track.samples.len());
                let block = &loaded.track.samples[cursor..end];
                filter.push_into(block, &mut |chunk| publisher.write_samples(chunk))?;
                cursor = end;
            }
            // Release decoded input PCM and its lease before flushing/publishing.
            drop(loaded);
        }
        filter.flush_into(&mut |chunk| publisher.write_samples(chunk))?;
        drop(filter);
        let streamed = publisher.finish()?;
        if let Err(err) = std::fs::rename(&streamed.tmp_path, &file_path) {
            let _ = std::fs::remove_file(&streamed.tmp_path);
            return Err(format!("Cannot commit {}: {err}", file_path.display()));
        }
        (streamed.bytes, streamed.stats)
    } else {
        let mut out: Vec<f32> = Vec::with_capacity(frames.saturating_mul(channels));
        if let Some(mut wav) = streaming_wav.take() {
            let block_frames = (block_samples / channels).max(1).min(wav.complete_frames.max(1));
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
                filter.push_into(&block_pcm, &mut |chunk| {
                    out.extend_from_slice(chunk);
                    Ok(())
                })?;
                remaining -= take_frames;
            }
            drop(raw_buf);
            drop(block_pcm);
            drop(wav);
        } else if let Some(loaded) = loaded {
            let block_stride = (block_samples / channels).max(1).saturating_mul(channels);
            let mut cursor = 0usize;
            while cursor < loaded.track.samples.len() {
                let end = (cursor + block_stride).min(loaded.track.samples.len());
                let block = &loaded.track.samples[cursor..end];
                filter.push_into(block, &mut |chunk| {
                    out.extend_from_slice(chunk);
                    Ok(())
                })?;
                cursor = end;
            }
            // Release decoded input PCM and its lease before flushing/encoding.
            drop(loaded);
        }
        filter.flush_into(&mut |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })?;
        drop(filter);

        let want = frames.saturating_mul(channels);
        out.resize(want, 0.0);
        let mut samples = out;
        if peak_normalize {
            normalize_peak(&mut samples, peak_target);
        }
        let stats = clamp_and_measure_written(&mut samples);
        let mut track = PcmTrack::new(rate, channels, samples);
        track.bit_depth = bit_depth;
        track.float = float;
        track.language = track_language;
        let bytes = render_output(out_format, &track, &tags, bitrate_kbps)?;

        std::fs::create_dir_all(&out_dir)
            .map_err(|e| format!("Cannot create {}: {e}", out_dir.display()))?;
        write_atomic(&file_path, &bytes)?;
        (bytes.len() as u64, stats)
    };

    Ok(json!({
        "action": "voice_isolate",
        "input": input_path,
        "format": input_format.name(),
        "output_format": out_format.name(),
        "stem_mode": policy.stem_mode.name(),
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
        "bass_band_low_hz": policy.bass_band_low_hz,
        "bass_band_high_hz": policy.bass_band_high_hz,
        "repetition_separation": policy.repetition_separation,
        "repetition_max_lag": policy.repetition_max_lag,
        "repetition_weight": policy.repetition_weight,
        "stream_block_samples": block_samples,
        "latency_samples": latency_samples,
        "latency_seconds": latency_seconds,
        "stem": Stem::Vocals.name(),
        "path": file_path.display().to_string(),
        "bytes": written_bytes,
        "peak": stats.peak,
        "rms": stats.rms,
        "unclipped_peak": stats.unclipped_peak,
        "clipped": stats.clipped,
        "clipped_samples": stats.clipped_samples,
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
        stem_mode: None,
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
        bass_band_low_hz: None,
        bass_band_high_hz: None,
        repetition_separation: None,
        repetition_max_lag: None,
        repetition_weight: None,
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
        "processing_mode": "streaming",
        "stem_mode": policy.stem_mode.name(),
        "stem_modes": STEM_MODE_CHOICES.to_vec(),
        "stems": Stem::FOUR_STEM_ALL.iter().map(|stem| stem.name()).collect::<Vec<_>>(),
        "four_stem_stems": FOUR_STEM_CHOICES.to_vec(),
        "five_stem_stems": FIVE_STEM_CHOICES.to_vec(),
        "reconstruction_tolerance": RECONSTRUCTION_TOLERANCE,
        "actions": ["analyze", "separate", "voice_isolate", "status"],
        "windows": WINDOW_CHOICES.to_vec(),
        "output_formats": OUTPUT_FORMAT_CHOICES.to_vec(),
        "saved_default_fields": SAVED_DEFAULT_FIELDS.to_vec(),
        "settings": builtin_defaults(),
        "policy": {
            "stem_mode": policy.stem_mode.name(),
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
            "bass_band_low_hz": policy.bass_band_low_hz,
            "bass_band_high_hz": policy.bass_band_high_hz,
            "repetition_separation": policy.repetition_separation,
            "repetition_max_lag": policy.repetition_max_lag,
            "repetition_weight": policy.repetition_weight,
        },
        "resource_budget": resource_budget_summary(&budget, 1),
    }))
}

/// Round a frame count to whole microseconds at one sample rate.
fn round_seconds(frames: u64, rate: u32) -> f64 {
    let rate = rate.max(1) as f64;
    ((frames as f64) / rate * 1_000_000.0).round() / 1_000_000.0
}
