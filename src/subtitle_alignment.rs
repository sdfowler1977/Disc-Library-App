//! Automatic alignment of text subtitle tracks and files to the speech the
//! product's own voice-activity detector finds in a media file's audio.
//!
//! The operation decodes the media's audio, detects speech onsets, and
//! matches them against the subtitle file's cue starts in order. It then fits
//! the timing relationship between the two: a constant offset, a framerate
//! drift scale, and — when the residuals step — multiple segments that model
//! inserted or deleted material. The fitted transform is previewed, adjustable
//! by a manual offset, and written either as a new subtitle file or as a new
//! media file carrying the aligned subtitles as a timed-text track. The
//! source is never modified.
//!
//! The text subtitle formats supported are the product's own: SubRip (SRT),
//! WebVTT, ASS/SSA, TTML, and the broadcast caption formats SCC and MCC.
//!
//! ## Reference values for domain bounds and defaults
//!
//! - **Timestamp resolution (`1 ms`) and timeline origin (`0 ms`)**: SubRip
//!   (`HH:MM:SS,mmm`), W3C WebVTT §4.4 (`HH:MM:SS.mmm`), ISO/IEC 14496-12, and
//!   `Cue.start_ms` / `Cue.end_ms` store non-negative integer milliseconds, so
//!   transformed timestamps floor at `0 ms` and retain at least `1 ms` cue
//!   duration, and `segment_gap_ms` requires at least `1 ms`.
//! - **Voice-activity detection defaults and tone rejection**:
//!   - `frame_ms = 20.0`: 3GPP TS 26.094 §5.1 (AMR Voice Activity Detector) and
//!     IETF RFC 6716 §2.1.1 / §2.1.4 (Opus baseline speech frame duration = `20 ms`).
//!   - `speech_margin_db = 10.0`: ITU-R BS.1770-4 §2 / EBU R128 (`-10 LU` /
//!     `10.0 dB` relative foreground-over-background loudness gate; paired with
//!     the normative `-70.0 dBFS` absolute silence gate `Γ_a` for continuous
//!     programmes whose lower quintile sits inside the active envelope). This
//!     controls only the foreground level gate; speech-versus-tone rejection is
//!     performed separately by the narrowband speech-band and linear-prediction
//!     tone detector below.
//!   - Noise-floor quantile `q = 0.20` (lower quintile, `(frames - 1) / 5`):
//!     Stahl, Fischer & Bippus (IEEE ICASSP 2000, "Quantile based noise
//!     estimation for spectral subtraction and Wiener filtering") lower-quantile
//!     background noise floor estimator, consistent with ITU-T P.59 Table 1
//!     conversational silence statistics (`72.4%` non-active time).
//!   - Narrowband speech band (`8000 Hz` rate, `4000 Hz` Nyquist) and tone
//!     rejection: ITU-T G.711 / GSM 06.32 / 3GPP TS 26.094 `8000 Hz` narrowband
//!     speech analysis with DC removal and ETSI EN 300 965 / GSM 06.32 §3.3.5
//!     4th-order linear-prediction tone detection (`LPC order = 4`, normalized
//!     prediction error threshold `predth = 0.0158` via Burg 1975 reflection
//!     coefficients). Frames whose narrowband AC energy does not exceed the
//!     active threshold or whose 4th-order prediction error falls below `0.0158`
//!     (pure sinewaves, amplitude-modulated tones, dual/DTMF tones, DC pulses)
//!     are rejected as non-speech.
//!   - `attack_ms = 30.0`: ITU-T P.56 Table 2 (Method B active speech level
//!     measurement envelope smoothing time constant `T = 0.03 s = 30 ms`).
//!   - `min_speech_ms = 60.0`: 3GPP TS 26.094 §5.1 (AMR VAD Option 1 minimum
//!     speech burst length `BURSTCONST = 3` frames at `20 ms` = `60 ms`).
//!   - `min_gap_ms = 200.0`: ITU-T P.56 Table 2 (Method B hangover time
//!     `H = 0.2 s = 200 ms`) and ITU-T P.59 §3.1 (minimum conversational pause
//!     threshold `200 ms`).
//!   - `segment_gap_ms = 508.0`: ITU-T P.59 Table 1 (conversational speech mean
//!     mutual silence duration `0.508 s = 508 ms`).
//! - **Automatic drift defaults**:
//!   - `min_drift_scale = 0.0`, `max_drift_scale = 0.0`: uncapped by default
//!     (any strictly positive finite fitted scale `scale > 0.0` is accepted so
//!     all ITU-R BT.709 / broadcast / cinema rate conversions — including
//!     23.976, 24, 25, 29.97, 30, 50, 59.94, and 60 fps ratios such as `24/60 = 0.4`
//!     and `60/24 = 2.5` — are recovered automatically without discarding valid
//!     drift; callers may still set positive bounds explicitly).
//!   - `drift_threshold = 0.001`: exact NTSC pull-down framerate ratio
//!     `1001 / 1000 - 1 = 0.001` (0.1%, SMPTE ST 12-1 / ITU-R BT.1700).
//! - **Confidence defaults**:
//!   - `high_confidence_ratio = 0.75`: exact upper quartile `Q_3 = 3/4 = 0.75`
//!     (matched-cue coverage proportion, also Chebyshev's exact two-sigma bound
//!     `1 - 1/2^2 = 0.75`).
//!   - `medium_confidence_ratio = 0.5`: exact asymptotic breakdown point `0.5`
//!     (`50%`) of the sample median and MAD estimators (Hampel 1971; Donoho &
//!     Huber 1983) — a majority of cues must match detected speech.
//!   - `high_confidence_mad_ms = 45.0`: ITU-R BT.1359-1 §2.1 / Table 1 tightest
//!     perceptual Threshold of Detectability (`+45 ms`, leading audio-vision bound).
//!   - `medium_confidence_mad_ms = 90.0`: ITU-R BT.1359-1 §2.1 / Table 1 tightest
//!     perceptual Threshold of Acceptability (`+90 ms`, leading audio-vision bound).
//!   - Sample-size floor for `"high"` confidence: `matched >= 5` (exact
//!     one-sided binomial chance-rejection floor `2^-n < 0.05` at Fisher 1925
//!     `α = 0.05`, `ceil(log2(20)) = 5`) and `degrees_of_freedom >= 3`, so small
//!     coincidental matches (such as 2 matched cues with `df = 1`) never report
//!     `"high"` confidence.
//! - **Uncapped search & offset defaults**: `max_offset_ms`, `search_window_ms`,
//!   `max_candidates_per_cue`, `offset_pair_budget`, `offset_sample_cues`,
//!   `max_offset_peaks`, `passage_offset_peaks`, `max_piecewise_peaks`,
//!   `min_drift_scale`, and `max_drift_scale` all default to `0` (uncapped),
//!   imposing no arbitrary ceiling unless explicitly requested by the caller.
//! - **Statistical, kernel & signal invariants**: 2-parameter linear regression
//!   requires `n >= 3` (`df = n - 2 >= 1`); 1-parameter offset segmentation
//!   (`min_segment_cues = 2`) and `"medium"` confidence require `n >= 2`
//!   (`df >= 1`); outlier rejection applies the Hampel (1974) `3 * MAD` rule
//!   floored at one analysis frame (`frame_ms`); onset matching uses the unit
//!   Cauchy kernel `1 / (1 + (err / scale)^2)` (exact HWHM = `scale`, half-maximum
//!   `0.5` at `err = scale`) with lexicographic duration tie-breaking; peak
//!   scoring uses the Bartlett (1948) / Parzen (1962) triangular kernel
//!   `max(0, 1 - |dist| / tol)` with Shannon (1949) 2x oversampled histogram
//!   bins (`tol / 4` for half-bandwidth `tol / 2`) and Rayleigh bandwidth
//!   deduplication (`tight_tol`); three-group drift probing uses the exact
//!   first and last thirds `n / 3` (Bartlett 1949, *Biometrics* 5(3)); model
//!   selection applies the Cauchy half-maximum unit (`0.5`, exact
//!   `1 / (1 + 1^2)` at `err = sigma`) per additional fitted segment with
//!   lexicographic duration and median-offset tie-breaking;
//!   OLS variance checks against `f64::EPSILON` (IEEE 754-2008 binary64
//!   machine epsilon); frame RMS uses `2^-31` (`-186.6 dBFS`, exact 32-bit
//!   signed PCM quantization step) to guard `log10(0.0)`; streaming quantile
//!   selection uses `1 << u8::BITS` (`256`) byte-radix buckets over IEEE
//!   754-2008 binary64 `u64` keys; video framerate rationals floor numerator
//!   and denominator at `1` (ISO/IEC 14496-12 positive timescale/rate);
//!   explicit framerate ratios `source_fps / target_fps` must remain strictly
//!   positive and finite; budget denominators floor at `1`; and parallel worker
//!   partitions satisfy `[1, item_count]`.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::OnceLock;

use serde_json::{json, Map, Value};

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::captions_engine::{
    escape_ass_text, format_ass_time, parse_ass, parse_mcc, parse_scc, parse_srt, parse_ttml,
    parse_vtt, try_write_mcc, try_write_scc, write_srt, write_ttml, write_vtt, AssDocument,
    AssEvent, Cue,
};
use crate::media_pipeline::compute::{
    active_pool_threads, parallel_for_measured, ConversionSchedule,
};
use crate::memory_budget::{self, AccountedVec, BudgetLease, BudgetPolicy, ResourceMode};

type R<T> = Result<T, String>;

/// The action discriminator values the operation accepts.
pub const ACTIONS: &[&str] = &["analyze", "apply", "mux"];

/// Every field the operation reads.
pub const FIELDS: &[&str] = &[
    "action",
    "source",
    "sources",
    "subtitles",
    "output",
    "output_directory",
    "media_output",
    "name_template",
    "report",
    "offset_ms",
    "source_fps",
    "target_fps",
    "detect_drift",
    "min_drift_scale",
    "max_drift_scale",
    "drift_threshold",
    "detect_segments",
    "segment_gap_ms",
    "min_segment_cues",
    "max_offset_ms",
    "search_window_ms",
    "max_candidates_per_cue",
    "offset_pair_budget",
    "offset_sample_cues",
    "max_offset_peaks",
    "passage_offset_peaks",
    "max_piecewise_peaks",
    "frame_ms",
    "speech_margin_db",
    "attack_ms",
    "min_speech_ms",
    "min_gap_ms",
    "high_confidence_ratio",
    "high_confidence_mad_ms",
    "medium_confidence_ratio",
    "medium_confidence_mad_ms",
    "track",
    "format",
    "overwrite",
    "workers",
    "resource_mode",
];

/// The fields a saved operation default may carry. The request-specific
/// fields — the action, the paths and the replace switch — never persist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "offset_ms",
    "source_fps",
    "target_fps",
    "detect_drift",
    "min_drift_scale",
    "max_drift_scale",
    "drift_threshold",
    "detect_segments",
    "segment_gap_ms",
    "min_segment_cues",
    "max_offset_ms",
    "search_window_ms",
    "max_candidates_per_cue",
    "offset_pair_budget",
    "offset_sample_cues",
    "max_offset_peaks",
    "passage_offset_peaks",
    "max_piecewise_peaks",
    "frame_ms",
    "speech_margin_db",
    "attack_ms",
    "min_speech_ms",
    "min_gap_ms",
    "high_confidence_ratio",
    "high_confidence_mad_ms",
    "medium_confidence_ratio",
    "medium_confidence_mad_ms",
    "format",
    "overwrite",
    "name_template",
    "workers",
    "resource_mode",
];

// ---------------------------------------------------------------------------
// Request field helpers
// ---------------------------------------------------------------------------

/// The field a request carries as text, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The field a request carries as a path, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The field a request carries as a number, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} carries a number that is not finite")),
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a whole number, when it carries one.
fn count_of(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_u64() {
                Ok(Some(value))
            } else if let Some(value) = number.as_i64() {
                if value < 0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else {
                    Ok(Some(value as u64))
                }
            } else if let Some(value) = number.as_f64() {
                if !value.is_finite() {
                    Err(format!("{key} carries a number that is not finite"))
                } else if value < 0.0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else if value.fract() != 0.0 {
                    Err(format!(
                        "{key} carries {value}, which is not a whole number"
                    ))
                } else if value >= u64::MAX as f64 {
                    Err(format!(
                        "{key} carries {value}, which exceeds the whole number range"
                    ))
                } else {
                    Ok(Some(value as u64))
                }
            } else {
                Err(format!("{key} carries a number that is not finite"))
            }
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a flag, when it carries one.
fn flag_of(input: &Value, key: &str, fallback: bool) -> R<bool> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(value) => Err(format!("{key} carries {value}, which is not a flag")),
    }
}

/// Refuse any key the operation does not read, naming every offending key.
fn refuse_unknown_keys(input: &Value) -> R<()> {
    let Some(map) = input.as_object() else {
        return Err("the request is not a JSON object".to_string());
    };
    let mut unknown: Vec<&str> = Vec::new();
    for key in map.keys() {
        if !FIELDS.contains(&key.as_str()) {
            unknown.push(key.as_str());
        }
    }
    unknown.sort_unstable();
    unknown.dedup();
    if unknown.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Unknown subtitle_alignment field(s) {}. It reads {}.",
            unknown.join(", "),
            FIELDS.join(", ")
        ))
    }
}

// ---------------------------------------------------------------------------
// The tuning configuration
// ---------------------------------------------------------------------------

/// The tuning fields of the operation, with their defaults and ranges.
#[derive(Clone, Debug)]
struct Config {
    /// A manual constant offset in milliseconds, added to every detected
    /// offset. Positive shifts the subtitles later.
    offset_ms: f64,
    /// The frame rate the subtitle file was authored for, when named.
    source_fps: Option<f64>,
    /// The media frame rate, when named. With `source_fps` this fixes the
    /// drift scale instead of fitting it.
    target_fps: Option<f64>,
    /// Fit the framerate drift scale from the data.
    detect_drift: bool,
    /// Minimum accepted automatic drift scale factor (`0.0` = uncapped,
    /// accepting any strictly positive finite fitted drift scale).
    min_drift_scale: f64,
    /// Maximum accepted automatic drift scale factor (`0.0` = uncapped,
    /// accepting any strictly positive finite fitted drift scale).
    max_drift_scale: f64,
    /// Minimum `|scale - 1.0|` departure required to flag `drift_detected`
    /// and apply the drift penalty (default `0.001`, the exact `1001/1000 - 1`
    /// NTSC pull-down framerate ratio under SMPTE ST 12-1 / ITU-R BT.1700).
    drift_threshold: f64,
    /// Fit multiple segments for inserted or deleted material.
    detect_segments: bool,
    /// The residual step, in milliseconds, a split needs (default `508.0`,
    /// ITU-T P.59 Table 1 conversational mean mutual silence `0.508 s`).
    segment_gap_ms: f64,
    /// The matched pairs each side of a split needs (default `2`, minimum
    /// sample size with `df >= 1` for a 1-parameter offset segment).
    min_segment_cues: usize,
    /// The largest absolute offset the matcher accepts, in milliseconds;
    /// `0.0` means uncapped.
    max_offset_ms: f64,
    /// The largest cue-to-speech distance the matcher searches, in
    /// milliseconds; `0.0` means uncapped (spans the input timeline).
    search_window_ms: f64,
    /// Maximum candidate speech segments kept per cue during DP matching;
    /// `0` means uncapped (evaluate every candidate within the local radius).
    max_candidates_per_cue: usize,
    /// Target `(cue, segment)` delta-pair budget for offset peak discovery;
    /// `0` means uncapped (evaluate every cue-segment pair in the window).
    offset_pair_budget: usize,
    /// Maximum evenly sampled cues used for offset peak discovery;
    /// `0` means uncapped (use every cue).
    offset_sample_cues: usize,
    /// Maximum global offset consensus peaks evaluated; `0` means uncapped.
    max_offset_peaks: usize,
    /// Maximum early/late passage offset peaks evaluated for drift and
    /// piecewise segmentation; `0` means uncapped.
    passage_offset_peaks: usize,
    /// Maximum offset peaks passed into piecewise Viterbi segmentation;
    /// `0` means uncapped.
    max_piecewise_peaks: usize,
    /// The voice-activity frame length, in milliseconds (supports fractional
    /// values; default `20.0`, 3GPP TS 26.094 §5.1 / IETF RFC 6716 §2.1.4).
    frame_ms: f64,
    /// The decibels above the noise floor a frame needs to count as speech
    /// (default `10.0`, ITU-R BS.1770-4 §2 / EBU R128 `-10 LU` relative gate).
    speech_margin_db: f64,
    /// Continuous time above threshold required to open a speech segment, in
    /// milliseconds (default `30.0`, ITU-T P.56 Table 2 `T = 0.03 s`).
    attack_ms: f64,
    /// The shortest speech segment kept, in milliseconds (supports fractional
    /// values; default `60.0`, 3GPP TS 26.094 §5.1 `BURSTCONST = 3` × `20 ms`).
    min_speech_ms: f64,
    /// The silence, in milliseconds, that ends a speech segment (supports
    /// fractional values; default `200.0`, ITU-T P.56 Table 2 `H = 0.2 s` /
    /// ITU-T P.59 §3.1).
    min_gap_ms: f64,
    /// Minimum matched-cue coverage ratio in `[0.0, 1.0]` required for `"high"`
    /// confidence (default `0.75`, exact upper quartile `Q_3 = 3/4` /
    /// Chebyshev two-sigma bound `1 - 1/2^2`).
    high_confidence_ratio: f64,
    /// Maximum residual MAD in milliseconds allowed for `"high"` confidence
    /// (default `45.0`, ITU-R BT.1359-1 §2.1 / Table 1 perceptual Threshold of
    /// Detectability `+45 ms`).
    high_confidence_mad_ms: f64,
    /// Minimum matched-cue coverage ratio in `[0.0, 1.0]` required for `"medium"`
    /// confidence (default `0.5`, Hampel 1971 / Donoho & Huber 1983 exact
    /// asymptotic breakdown point of the sample median and MAD).
    medium_confidence_ratio: f64,
    /// Maximum residual MAD in milliseconds allowed for `"medium"` confidence
    /// (default `90.0`, ITU-R BT.1359-1 §2.1 / Table 1 perceptual Threshold of
    /// Acceptability `+90 ms`).
    medium_confidence_mad_ms: f64,
    /// The output subtitle format override: srt, vtt, ass, ttml, scc or mcc.
    format: Option<String>,
    /// The requested worker budget; zero means the policy decides.
    workers: usize,
    /// The per-request resource mode override.
    resource_mode: Option<ResourceMode>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            offset_ms: 0.0,
            source_fps: None,
            target_fps: None,
            detect_drift: true,
            // 0.0 = uncapped automatic drift scale (accept any strictly positive finite scale,
            // covering all ITU-R BT.709 / broadcast / cinema rate conversions without discarding drift).
            min_drift_scale: 0.0,
            max_drift_scale: 0.0,
            // 1001/1000 - 1 = 0.001 (SMPTE ST 12-1 / ITU-R BT.1700 NTSC pull-down).
            drift_threshold: 0.001,
            detect_segments: true,
            // 0.508 s = 508 ms mean mutual silence (ITU-T P.59 Table 1).
            segment_gap_ms: 508.0,
            // Minimum 1-parameter offset segment sample size for df = n - 1 >= 1.
            min_segment_cues: 2,
            // 0.0 = uncapped maximum offset and full-timeline search window.
            max_offset_ms: 0.0,
            search_window_ms: 0.0,
            // 0 = uncapped candidate, pair, cue-sample, and peak counts.
            max_candidates_per_cue: 0,
            offset_pair_budget: 0,
            offset_sample_cues: 0,
            max_offset_peaks: 0,
            passage_offset_peaks: 0,
            max_piecewise_peaks: 0,
            // 20 ms speech analysis frame (3GPP TS 26.094 §5.1 / IETF RFC 6716 §2.1.4).
            frame_ms: 20.0,
            // 10.0 dB relative foreground-over-background loudness gate (ITU-R BS.1770-4 §2 / EBU R128 -10 LU).
            speech_margin_db: 10.0,
            // 30.0 ms envelope smoothing constant T = 0.03 s (ITU-T P.56 Table 2).
            attack_ms: 30.0,
            // 60.0 ms minimum speech burst = BURSTCONST(3) * 20 ms (3GPP TS 26.094 §5.1).
            min_speech_ms: 60.0,
            // 200.0 ms hangover / pause boundary H = 0.2 s (ITU-T P.56 Table 2 / ITU-T P.59 §3.1).
            min_gap_ms: 200.0,
            // Exact upper quartile Q_3 = 3/4 = 0.75 (also Chebyshev 1 - 1/2^2) and
            // Hampel (1971) / Donoho & Huber (1983) 0.5 median breakdown point.
            high_confidence_ratio: 0.75,
            // ITU-R BT.1359-1 §2.1 / Table 1: +45 ms Threshold of Detectability, +90 ms Threshold of Acceptability.
            high_confidence_mad_ms: 45.0,
            medium_confidence_ratio: 0.5,
            medium_confidence_mad_ms: 90.0,
            format: None,
            workers: 0,
            resource_mode: None,
        }
    }
}

/// Compute and validate the explicit framerate ratio `source_fps / target_fps`
/// when both rates are provided, refusing overflow to infinity or underflow to
/// zero.
fn explicit_fps_scale(source_fps: Option<f64>, target_fps: Option<f64>) -> R<Option<f64>> {
    match (source_fps, target_fps) {
        (Some(source), Some(target)) => {
            let scale = source / target;
            if !scale.is_finite() || scale <= 0.0 {
                return Err(format!(
                    "source_fps ({source}) / target_fps ({target}) does not produce a positive finite scale"
                ));
            }
            Ok(Some(scale))
        }
        _ => Ok(None),
    }
}

/// Whether `scale` is a strictly positive finite timeline drift factor and
/// satisfies any caller-configured `min_drift_scale` / `max_drift_scale` bounds
/// (`0.0` leaves that bound uncapped).
#[inline]
fn drift_scale_allowed(scale: f64, config: &Config) -> bool {
    if !scale.is_finite() || scale <= 0.0 {
        return false;
    }
    if config.min_drift_scale > 0.0 && scale < config.min_drift_scale {
        return false;
    }
    if config.max_drift_scale > 0.0 && scale > config.max_drift_scale {
        return false;
    }
    true
}

/// Read and validate the tuning fields of a request or a saved default.
///
/// `segment_gap_ms` enforces the `1 ms` integer millisecond timestamp quantum
/// of SubRip (SRT), W3C WebVTT §4.4, and `Cue.start_ms: u64`. `max_offset_ms`
/// and `search_window_ms` accept `0.0` (uncapped) or any positive millisecond
/// duration. Voice-activity durations (`frame_ms`, `attack_ms`,
/// `min_speech_ms`, `min_gap_ms`) accept any strictly positive finite float,
/// supporting fractional millisecond values from the UI and API. Ratios are
/// checked against the mathematical unit interval `[0.0, 1.0]`, and scales and
/// rates require strict positivity (`> 0.0`) so ratios remain well-defined.
fn config_of(input: &Value) -> R<Config> {
    let mut config = Config::default();
    config.offset_ms = number_of(input, "offset_ms")?.unwrap_or(0.0);
    if !config.offset_ms.is_finite() {
        return Err("offset_ms carries a number that is not finite".to_string());
    }
    config.source_fps = number_of(input, "source_fps")?;
    config.target_fps = number_of(input, "target_fps")?;
    for (key, value) in [
        ("source_fps", config.source_fps),
        ("target_fps", config.target_fps),
    ] {
        if let Some(value) = value {
            // Strictly positive framerate required for the ratio `source_fps / target_fps`.
            if value <= 0.0 {
                return Err(format!("{key} carries {value}, which must be positive"));
            }
        }
    }
    explicit_fps_scale(config.source_fps, config.target_fps)?;
    config.detect_drift = flag_of(input, "detect_drift", config.detect_drift)?;
    config.min_drift_scale = number_of(input, "min_drift_scale")?.unwrap_or(config.min_drift_scale);
    // Non-negative bound (`0.0` = uncapped lower drift scale).
    if config.min_drift_scale < 0.0 {
        return Err(format!(
            "min_drift_scale carries {}, which must be non-negative (0 for uncapped)",
            config.min_drift_scale
        ));
    }
    config.max_drift_scale = number_of(input, "max_drift_scale")?.unwrap_or(config.max_drift_scale);
    // Non-negative bound (`0.0` = uncapped upper drift scale).
    if config.max_drift_scale < 0.0 {
        return Err(format!(
            "max_drift_scale carries {}, which must be non-negative (0 for uncapped)",
            config.max_drift_scale
        ));
    }
    if config.min_drift_scale > 0.0
        && config.max_drift_scale > 0.0
        && config.min_drift_scale > config.max_drift_scale
    {
        return Err(format!(
            "min_drift_scale ({}) must not exceed max_drift_scale ({})",
            config.min_drift_scale, config.max_drift_scale
        ));
    }
    config.drift_threshold = number_of(input, "drift_threshold")?.unwrap_or(config.drift_threshold);
    if config.drift_threshold < 0.0 {
        return Err(format!(
            "drift_threshold carries {}, which must be non-negative",
            config.drift_threshold
        ));
    }
    config.detect_segments = flag_of(input, "detect_segments", config.detect_segments)?;
    config.segment_gap_ms = number_of(input, "segment_gap_ms")?.unwrap_or(config.segment_gap_ms);
    // 1 ms = integer millisecond timestamp resolution of SRT / W3C WebVTT §4.4 / Cue.
    if config.segment_gap_ms < 1.0 {
        return Err("segment_gap_ms must be at least 1 ms".into());
    }
    config.min_segment_cues = match count_of(input, "min_segment_cues")? {
        Some(value) => usize::try_from(value).map_err(|_| {
            format!("min_segment_cues carries {value}, which exceeds host addressable range")
        })?,
        None => config.min_segment_cues,
    };
    if config.min_segment_cues == 0 {
        return Err("min_segment_cues must be positive".into());
    }
    config.max_offset_ms = number_of(input, "max_offset_ms")?.unwrap_or(config.max_offset_ms);
    // Non-negative bound (`0.0` = uncapped).
    if config.max_offset_ms < 0.0 {
        return Err("max_offset_ms must be non-negative (0 for uncapped)".into());
    }
    config.search_window_ms =
        number_of(input, "search_window_ms")?.unwrap_or(config.search_window_ms);
    // Non-negative window (`0.0` = uncapped / full timeline span).
    if config.search_window_ms < 0.0 {
        return Err("search_window_ms must be non-negative (0 for uncapped)".into());
    }
    for (key, slot) in [
        ("max_candidates_per_cue", &mut config.max_candidates_per_cue),
        ("offset_pair_budget", &mut config.offset_pair_budget),
        ("offset_sample_cues", &mut config.offset_sample_cues),
        ("max_offset_peaks", &mut config.max_offset_peaks),
        ("passage_offset_peaks", &mut config.passage_offset_peaks),
        ("max_piecewise_peaks", &mut config.max_piecewise_peaks),
    ] {
        if let Some(value) = count_of(input, key)? {
            *slot = usize::try_from(value).map_err(|_| {
                format!("{key} carries {value}, which exceeds host addressable range")
            })?;
        }
    }
    config.frame_ms = number_of(input, "frame_ms")?.unwrap_or(config.frame_ms);
    if config.frame_ms <= 0.0 {
        return Err("frame_ms must be positive".into());
    }
    config.speech_margin_db =
        number_of(input, "speech_margin_db")?.unwrap_or(config.speech_margin_db);
    config.attack_ms = number_of(input, "attack_ms")?.unwrap_or(config.attack_ms);
    if config.attack_ms <= 0.0 {
        return Err("attack_ms must be positive".into());
    }
    config.min_speech_ms = number_of(input, "min_speech_ms")?.unwrap_or(config.min_speech_ms);
    if config.min_speech_ms <= 0.0 {
        return Err("min_speech_ms must be positive".into());
    }
    config.min_gap_ms = number_of(input, "min_gap_ms")?.unwrap_or(config.min_gap_ms);
    if config.min_gap_ms <= 0.0 {
        return Err("min_gap_ms must be positive".into());
    }
    config.high_confidence_ratio =
        number_of(input, "high_confidence_ratio")?.unwrap_or(config.high_confidence_ratio);
    config.medium_confidence_ratio =
        number_of(input, "medium_confidence_ratio")?.unwrap_or(config.medium_confidence_ratio);
    // Matched-cue ratio `matched / cue_count` lies on the mathematical unit interval `[0.0, 1.0]`.
    for (key, value) in [
        ("high_confidence_ratio", config.high_confidence_ratio),
        ("medium_confidence_ratio", config.medium_confidence_ratio),
    ] {
        if !(0.0..=1.0).contains(&value) {
            return Err(format!("{key} carries {value}, which is outside 0..=1"));
        }
    }
    if config.high_confidence_ratio < config.medium_confidence_ratio {
        return Err(format!(
            "high_confidence_ratio ({}) must be at least medium_confidence_ratio ({})",
            config.high_confidence_ratio, config.medium_confidence_ratio
        ));
    }
    config.high_confidence_mad_ms =
        number_of(input, "high_confidence_mad_ms")?.unwrap_or(config.high_confidence_mad_ms);
    config.medium_confidence_mad_ms =
        number_of(input, "medium_confidence_mad_ms")?.unwrap_or(config.medium_confidence_mad_ms);
    // Median absolute deviation `median(|r - median(r)|)` is mathematically non-negative (`>= 0.0`).
    for (key, value) in [
        ("high_confidence_mad_ms", config.high_confidence_mad_ms),
        ("medium_confidence_mad_ms", config.medium_confidence_mad_ms),
    ] {
        if value < 0.0 {
            return Err(format!("{key} carries {value}, which must be non-negative"));
        }
    }
    if config.high_confidence_mad_ms > config.medium_confidence_mad_ms {
        return Err(format!(
            "high_confidence_mad_ms ({}) must not exceed medium_confidence_mad_ms ({})",
            config.high_confidence_mad_ms, config.medium_confidence_mad_ms
        ));
    }
    if let Some(format) = text_of(input, "format")? {
        let trimmed = format.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "" | "auto" => config.format = None,
            "srt" | "vtt" | "ass" | "ttml" | "scc" | "mcc" => config.format = Some(trimmed),
            other => {
                return Err(format!(
                    "Unknown format {other:?}. It reads auto, srt, vtt, ass, ttml, scc, mcc."
                ))
            }
        }
    }
    config.workers = match count_of(input, "workers")? {
        Some(value) => usize::try_from(value).map_err(|_| {
            format!("workers carries {value}, which exceeds host addressable range")
        })?,
        None => 0,
    };
    if let Some(raw) = text_of(input, "resource_mode")? {
        config.resource_mode = match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => None,
            "standard" => Some(ResourceMode::Standard),
            "performance" => Some(ResourceMode::Performance),
            "yolo" => Some(ResourceMode::Yolo),
            other => {
                return Err(format!(
                    "Unknown resource_mode {other:?}. It reads auto, standard, performance, yolo."
                ))
            }
        };
    }
    Ok(config)
}

// ---------------------------------------------------------------------------
// The subtitle document
// ---------------------------------------------------------------------------

/// A text subtitle document read from disk, kept in the format it arrived in
/// so an alignment never loses the source's own structure.
enum Document {
    Srt(Vec<Cue>),
    Vtt(Vec<Cue>),
    Ass(AssDocument),
    Ttml(Vec<Cue>),
    Scc(Vec<Cue>),
    Mcc(Vec<Cue>),
}

impl Document {
    /// The cues of the document, in display order.
    fn cues(&self) -> Vec<Cue> {
        match self {
            Document::Srt(cues)
            | Document::Vtt(cues)
            | Document::Ttml(cues)
            | Document::Scc(cues)
            | Document::Mcc(cues) => cues.clone(),
            Document::Ass(document) => document.to_cues(),
        }
    }

    /// The format the document was read as.
    fn format(&self) -> &'static str {
        match self {
            Document::Srt(_) => "srt",
            Document::Vtt(_) => "vtt",
            Document::Ass(_) => "ass",
            Document::Ttml(_) => "ttml",
            Document::Scc(_) => "scc",
            Document::Mcc(_) => "mcc",
        }
    }

    /// The document with its cues replaced.
    ///
    /// An ASS document keeps its header sections, style records, format lines
    /// and every non-dialogue record; only the timed dialogue records are
    /// rewritten.
    fn with_cues(&self, cues: &[Cue]) -> Document {
        match self {
            Document::Srt(_) => Document::Srt(cues.to_vec()),
            Document::Vtt(_) => Document::Vtt(cues.to_vec()),
            Document::Ass(document) => Document::Ass(ass_with_cues(document, cues)),
            Document::Ttml(_) => Document::Ttml(cues.to_vec()),
            Document::Scc(_) => Document::Scc(cues.to_vec()),
            Document::Mcc(_) => Document::Mcc(cues.to_vec()),
        }
    }

    /// The document rendered in the named format, converting when the named
    /// format is another one. The broadcast formats refuse a cue their
    /// character grid or timing cannot carry, so the render is fallible.
    fn render(&self, format: &str) -> R<String> {
        match format {
            "srt" => Ok(write_srt(&self.cues())),
            "vtt" => Ok(write_vtt(&self.cues())),
            "ttml" => Ok(write_ttml(&self.cues())),
            "ass" => match self {
                Document::Ass(document) => Ok(ass_with_cues(document, &self.cues()).write()),
                _ => Ok(AssDocument::from_cues(&self.cues(), "Default").write()),
            },
            "scc" => try_write_scc(&self.cues()),
            "mcc" => try_write_mcc(&self.cues()),
            _ => match self {
                Document::Srt(cues) => Ok(write_srt(cues)),
                Document::Vtt(cues) => Ok(write_vtt(cues)),
                Document::Ass(document) => Ok(document.write()),
                Document::Ttml(cues) => Ok(write_ttml(cues)),
                Document::Scc(cues) => try_write_scc(cues),
                Document::Mcc(cues) => try_write_mcc(cues),
            },
        }
    }
}

/// Replace an ASS document's timed dialogue records with `cues`, keeping
/// every other record of the document exactly as it was parsed.
fn ass_with_cues(document: &AssDocument, cues: &[Cue]) -> AssDocument {
    let format = document.event_format.clone();
    let mut out = AssDocument {
        header_sections: document.header_sections.clone(),
        style_format: document.style_format.clone(),
        styles: document.styles.clone(),
        event_format: format.clone(),
        events: Vec::with_capacity(document.events.len()),
    };
    let start = format
        .iter()
        .position(|name| name.eq_ignore_ascii_case("Start"));
    let end = format
        .iter()
        .position(|name| name.eq_ignore_ascii_case("End"));
    let text = format
        .iter()
        .position(|name| name.eq_ignore_ascii_case("Text"));
    let (Some(start), Some(end), Some(text)) = (start, end, text) else {
        out.events = document.events.clone();
        return out;
    };
    let mut next = 0usize;
    for event in &document.events {
        if !event.is_dialogue() || event.to_cue().is_none() {
            out.events.push(event.clone());
            continue;
        }
        let Some(cue) = cues.get(next) else { continue };
        next += 1;
        let mut fields = event.fields.clone();
        if let Some(slot) = fields.get_mut(start) {
            *slot = format_ass_time(cue.start_ms);
        }
        if let Some(slot) = fields.get_mut(end) {
            *slot = format_ass_time(cue.end_ms);
        }
        if let Some(slot) = fields.get_mut(text) {
            *slot = escape_ass_text(&cue.text);
        }
        out.events.push(AssEvent {
            kind: event.kind.clone(),
            format: format.clone(),
            fields,
        });
    }
    while next < cues.len() {
        let cue = &cues[next];
        next += 1;
        let mut fields = vec![String::new(); format.len()];
        fields[start] = format_ass_time(cue.start_ms);
        fields[end] = format_ass_time(cue.end_ms);
        fields[text] = escape_ass_text(&cue.text);
        out.events.push(AssEvent {
            kind: "Dialogue".to_owned(),
            format: format.clone(),
            fields,
        });
    }
    out
}

/// Read a subtitle file, choosing the parser from its extension and falling
/// back to the content when the extension names no format.
fn read_document(path: &Path) -> R<Document> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let named = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase());
    let format = match named.as_deref() {
        Some("srt") => "srt",
        Some("vtt") => "vtt",
        Some("ass") | Some("ssa") => "ass",
        Some("ttml") | Some("xml") | Some("dfxp") => "ttml",
        Some("scc") => "scc",
        Some("mcc") => "mcc",
        _ => sniff_format(&text),
    };
    Ok(match format {
        "vtt" => Document::Vtt(parse_vtt(&text)?),
        "ass" => Document::Ass(parse_ass(&text)?),
        "ttml" => Document::Ttml(parse_ttml(&text)?),
        "scc" => Document::Scc(parse_scc(&text)?),
        "mcc" => Document::Mcc(parse_mcc(&text)?),
        _ => Document::Srt(parse_srt(&text)?),
    })
}

/// Name the format of subtitle text whose extension says nothing.
fn sniff_format(text: &str) -> &'static str {
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if trimmed.starts_with("<?xml") || trimmed.starts_with("<tt") {
        "ttml"
    } else if trimmed.starts_with("Scenarist_SCC") {
        "scc"
    } else if trimmed.starts_with("File Format=MacCaption_MCC") {
        "mcc"
    } else if text.contains("[Script Info]") || text.contains("[Events]") {
        "ass"
    } else if trimmed.starts_with("WEBVTT") {
        "vtt"
    } else {
        "srt"
    }
}

// ---------------------------------------------------------------------------
// The voice-activity detector
// ---------------------------------------------------------------------------

/// One detected span of speech.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechSegment {
    /// The onset of the speech, in milliseconds from the start of the media.
    pub start_ms: u64,
    /// The offset of the speech, in milliseconds from the start of the media.
    pub end_ms: u64,
    /// The loudest frame energy of the segment, in decibels relative to full
    /// scale.
    pub peak_db: f64,
}

// ---------------------------------------------------------------------------
// Runtime-dispatched vector kernels for frame energy (R20)
// ---------------------------------------------------------------------------

/// 2^-31: exact 32-bit signed PCM least-significant-bit quantum (`-186.6 dBFS`),
/// used as the log-domain zero guard so digital silence never produces `-inf`.
const PCM_32_LSB: f64 = 1.0 / ((1u64 << 31) as f64);

/// Normative absolute silence-gating threshold `-70.0 dBFS` (`Γ_a = -70 LKFS`,
/// ITU-R BS.1770-4 §2 / EBU R128).
const ITU_BS1770_ABSOLUTE_GATE_DB: f64 = -70.0;

/// Normative relative gating offset `10.0 dB` (`-10 LU` below active programme
/// level, ITU-R BS.1770-4 §2 / EBU R128).
const ITU_BS1770_RELATIVE_GATE_DB: f64 = 10.0;

/// Exact 1-byte (`1 << u8::BITS = 256`) radix bucket count used for streaming
/// O(1)-memory order-statistic selection over IEEE 754-2008 binary64 keys.
const VAD_RADIX_BUCKETS: usize = 1 << u8::BITS;

/// Narrowband telephony speech sampling rate (`8000 Hz`, `4000 Hz` Nyquist;
/// ITU-T G.711 / GSM 06.32 / 3GPP TS 26.094).
const NARROWBAND_SPEECH_RATE_HZ: u32 = 8_000;

/// Linear-prediction analysis order for information-tone detection
/// (`p = 4`, ETSI EN 300 965 / GSM 06.32 §3.3.5).
const GSM_0632_LPC_ORDER: usize = 4;

/// Tuned 4th-order normalized prediction error threshold (`0.0158`) for the
/// geometric-mean tone check, distinct from ETSI EN 300 965 / GSM 06.32
/// §3.10.6's `1464 / 32767` product threshold: pure sinewaves,
/// amplitude-modulated tones, and dual tones yield `prederr < 0.0158` and are
/// rejected as non-speech.
const GSM_0632_TONE_PREDTH: f64 = 0.0158;

/// Standard `20 ms` speech analysis frame duration used as the minimum window
/// for narrowband tone/speech classification when `frame_ms < 20 ms`
/// (3GPP TS 26.094 §5.1 / GSM 06.32 §3.3.5).
const VAD_TONE_WINDOW_MS: f64 = 20.0;

/// Minimum matched-cue count required for `"high"` confidence under the exact
/// one-sided binomial chance test (`2^-n < 0.05` at Fisher 1925 `α = 0.05`
/// gives `ceil(log2(20)) = 5`).
const HIGH_CONFIDENCE_MIN_MATCHED: usize = 5;

/// Minimum remaining degrees of freedom (`df = matched - fitted_params`)
/// required for `"high"` confidence (`5 - 2 = 3`, guaranteeing at least 3
/// independent residual degrees of freedom even under a 2-parameter drift fit).
const HIGH_CONFIDENCE_MIN_DF: usize = 3;

/// Reusable scratch buffers for zero-allocation per-frame speech-versus-tone
/// classification on each worker thread.
#[derive(Default)]
struct ToneClassifierScratch {
    fwd: Vec<f64>,
    bwd: Vec<f64>,
    ch_energy: Vec<f64>,
}

/// Select the channel index with maximum mean-square energy in `frame`
/// (matching [`frame_max_channel_mean_square`] so mono, dual-mono, anti-phase
/// stereo, and 5.1 center-channel dialogue classify identically).
fn dominant_channel_index(frame: &[f32], channels: usize, ch_energy: &mut Vec<f64>) -> usize {
    if channels <= 1 {
        return 0;
    }
    ch_energy.clear();
    ch_energy.resize(channels, 0.0);
    for sample_frame in frame.chunks_exact(channels) {
        for ch in 0..channels {
            let v = f64::from(sample_frame[ch]);
            ch_energy[ch] += v * v;
        }
    }
    let mut best_ch = 0usize;
    let mut best_val = ch_energy[0];
    for (ch, &val) in ch_energy.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_ch = ch;
        }
    }
    best_ch
}

/// Classify whether frame `frame_idx` contains genuine speech rather than a
/// pure sinewave, amplitude-modulated tone, dual tone (DTMF), DC step, or
/// out-of-band signal.
///
/// Decimates the dominant channel over an analysis window of at least `20 ms`
/// (3GPP TS 26.094 §5.1) to the `8000 Hz` narrowband speech rate (ITU-T G.711
/// / GSM 06.32), removes DC, verifies that narrowband AC speech-band energy
/// exceeds `threshold`, and computes the 4th-order Burg (1975) normalized
/// linear-prediction error `prod_{i=1..4}(1 - RC_i^2)` against the normative
/// ETSI EN 300 965 / GSM 06.32 §3.3.5 tone threshold `predth = 0.0158`.
fn is_speech_frame(
    track: &Soundtrack,
    frame_idx: usize,
    hop: usize,
    channels: usize,
    threshold: f64,
    scratch: &mut ToneClassifierScratch,
) -> bool {
    let total_samples = track.frames();
    let frame_start = frame_idx * hop;
    let frame_end = (frame_start + hop).min(total_samples);
    if frame_end <= frame_start {
        return false;
    }

    // Use at least one 20 ms 3GPP TS 26.094 §5.1 window centered on the frame
    // so fractional/sub-20ms analysis steps still resolve tones accurately.
    let min_win_samples = ((f64::from(track.sample_rate) * VAD_TONE_WINDOW_MS / 1000.0)
        .round()
        .max(1.0)) as usize;
    let win_len = hop.max(min_win_samples).min(total_samples);
    let frame_mid = frame_start + (frame_end - frame_start) / 2;
    let half = win_len / 2;
    let win_start = frame_mid
        .saturating_sub(half)
        .min(total_samples.saturating_sub(win_len));
    let win_end = win_start + win_len;

    let frame_slice = &track.samples[frame_start * channels..frame_end * channels];
    let ch = dominant_channel_index(frame_slice, channels, &mut scratch.ch_energy);

    // Decimate to 8 kHz narrowband speech rate (ITU-T G.711 / GSM 06.32).
    let decim = (track.sample_rate / NARROWBAND_SPEECH_RATE_HZ).max(1) as usize;
    let n8 = (win_end - win_start) / decim;
    if n8 <= GSM_0632_LPC_ORDER {
        return false;
    }

    scratch.fwd.clear();
    scratch.fwd.reserve(n8);
    let inv_decim = 1.0 / (decim as f64);
    let mut sum = 0.0f64;
    for k in 0..n8 {
        let base = (win_start + k * decim) * channels + ch;
        let mut acc = 0.0f64;
        for d in 0..decim {
            acc += f64::from(track.samples[base + d * channels]);
        }
        let val = acc * inv_decim;
        sum += val;
        scratch.fwd.push(val);
    }

    // Remove DC component and verify narrowband AC speech-band energy exceeds threshold.
    let mean = sum / (n8 as f64);
    let mut ac_power = 0.0f64;
    for v in &mut scratch.fwd {
        *v -= mean;
        ac_power += *v * *v;
    }
    let speech_band_rms = (ac_power / (n8 as f64)).sqrt();
    let speech_band_db = 20.0 * speech_band_rms.max(PCM_32_LSB).log10();
    if speech_band_db <= threshold {
        return false;
    }

    // 4th-order Burg (1975) reflection coefficients and normalized prediction error
    // (ETSI EN 300 965 / GSM 06.32 §3.3.5: prederr = prod_{i=1..4}(1 - RC_i^2)).
    scratch.bwd.clear();
    scratch.bwd.extend_from_slice(&scratch.fwd);
    let mut prederr = 1.0f64;
    for order in 1..=GSM_0632_LPC_ORDER {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for n in order..n8 {
            let fn_val = scratch.fwd[n];
            let bn_prev = scratch.bwd[n - 1];
            num += fn_val * bn_prev;
            den += fn_val * fn_val + bn_prev * bn_prev;
        }
        if den <= f64::EPSILON {
            return false;
        }
        // Cauchy-Schwarz guarantees |2 * num| <= den; clamp to [-1, 1] for IEEE-754 rounding.
        let rc = (-2.0 * num / den).clamp(-1.0, 1.0);
        prederr *= 1.0 - rc * rc;
        if prederr < GSM_0632_TONE_PREDTH {
            return false;
        }
        for n in (order..n8).rev() {
            let fn_val = scratch.fwd[n];
            let bn_prev = scratch.bwd[n - 1];
            scratch.fwd[n] = fn_val + rc * bn_prev;
            scratch.bwd[n] = bn_prev + rc * fn_val;
        }
    }

    prederr >= GSM_0632_TONE_PREDTH
}

/// Runtime-dispatched CPU vector facility for per-channel frame energy kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdKernel {
    #[cfg(target_arch = "x86_64")]
    Avx512F,
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Sse2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

impl SimdKernel {
    /// Detect the widest vector facility enabled by both the host CPU and OS.
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return SimdKernel::Avx512F;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return SimdKernel::Avx2Fma;
            }
            if std::arch::is_x86_feature_detected!("sse2") {
                return SimdKernel::Sse2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return SimdKernel::Neon;
            }
        }
        SimdKernel::Scalar
    }

    fn label(self) -> &'static str {
        match self {
            #[cfg(target_arch = "x86_64")]
            SimdKernel::Avx512F => "avx512f",
            #[cfg(target_arch = "x86_64")]
            SimdKernel::Avx2Fma => "avx2+fma",
            #[cfg(target_arch = "x86_64")]
            SimdKernel::Sse2 => "sse2",
            #[cfg(target_arch = "aarch64")]
            SimdKernel::Neon => "neon",
            SimdKernel::Scalar => "scalar",
        }
    }
}

fn active_simd_kernel() -> SimdKernel {
    static KERNEL: OnceLock<SimdKernel> = OnceLock::new();
    *KERNEL.get_or_init(SimdKernel::detect)
}

/// Compute the maximum per-channel mean-square energy across `channels` over
/// one interleaved analysis frame (`frame.len() == hop * channels`).
///
/// Squaring each channel independently before taking the maximum preserves
/// anti-phase stereo speech (`L = +s, R = -s`), single-channel dialogue, and
/// surround center-channel speech without phase cancellation or channel-count
/// attenuation, while yielding bit-for-bit identical energy for mono, dual-mono,
/// and anti-phase stereo under every dispatched vector ISA.
#[inline]
fn frame_max_channel_mean_square(
    frame: &[f32],
    hop: usize,
    channels: usize,
    kernel: SimdKernel,
) -> f64 {
    if hop == 0 || frame.is_empty() {
        return 0.0;
    }
    let max_sum = match kernel {
        #[cfg(target_arch = "x86_64")]
        SimdKernel::Avx512F => {
            // SAFETY: SimdKernel::Avx512F is only selected when is_x86_feature_detected!("avx512f") is true.
            unsafe { frame_max_channel_sum_sq_avx512f(frame, channels) }
        }
        #[cfg(target_arch = "x86_64")]
        SimdKernel::Avx2Fma => {
            // SAFETY: SimdKernel::Avx2Fma is only selected when AVX2 + FMA are detected.
            unsafe { frame_max_channel_sum_sq_avx2(frame, channels) }
        }
        #[cfg(target_arch = "x86_64")]
        SimdKernel::Sse2 => {
            // SAFETY: SimdKernel::Sse2 is only selected when SSE2 is detected.
            unsafe { frame_max_channel_sum_sq_sse2(frame, channels) }
        }
        #[cfg(target_arch = "aarch64")]
        SimdKernel::Neon => {
            // SAFETY: SimdKernel::Neon is only selected when NEON is detected.
            unsafe { frame_max_channel_sum_sq_neon(frame, channels) }
        }
        SimdKernel::Scalar => frame_max_channel_sum_sq_scalar(frame, channels),
    };
    max_sum / hop as f64
}

fn frame_max_channel_sum_sq_scalar(frame: &[f32], channels: usize) -> f64 {
    match channels {
        1 => {
            let mut sum = 0.0f64;
            for &s in frame {
                let v = f64::from(s);
                sum += v * v;
            }
            sum
        }
        2 => {
            let mut sum_l = 0.0f64;
            let mut sum_r = 0.0f64;
            for pair in frame.chunks_exact(2) {
                let l = f64::from(pair[0]);
                let r = f64::from(pair[1]);
                sum_l += l * l;
                sum_r += r * r;
            }
            sum_l.max(sum_r)
        }
        c if c <= 8 => {
            let mut sums = [0.0f64; 8];
            for sample_frame in frame.chunks_exact(c) {
                for ch in 0..c {
                    let v = f64::from(sample_frame[ch]);
                    sums[ch] += v * v;
                }
            }
            sums[..c].iter().copied().fold(0.0f64, f64::max)
        }
        c => {
            let mut sums = vec![0.0f64; c];
            for sample_frame in frame.chunks_exact(c) {
                for ch in 0..c {
                    let v = f64::from(sample_frame[ch]);
                    sums[ch] += v * v;
                }
            }
            sums.into_iter().fold(0.0f64, f64::max)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn frame_max_channel_sum_sq_avx512f(frame: &[f32], channels: usize) -> f64 {
    use std::arch::x86_64::*;
    let len = frame.len();
    let ptr = frame.as_ptr();
    match channels {
        1 => {
            let mut acc = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= len {
                let v32 = _mm256_loadu_ps(ptr.add(i));
                let v64 = _mm512_cvtps_pd(v32);
                acc = _mm512_fmadd_pd(v64, v64, acc);
                i += 8;
            }
            let mut lanes = [0.0f64; 8];
            _mm512_storeu_pd(lanes.as_mut_ptr(), acc);
            let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
            while i < len {
                let v = f64::from(*ptr.add(i));
                sum += v * v;
                i += 1;
            }
            sum
        }
        2 => {
            let mut acc0 = _mm512_setzero_pd();
            let mut acc1 = _mm512_setzero_pd();
            let mut i = 0usize;
            while i + 16 <= len {
                let v0 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i)));
                let v1 = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(i + 8)));
                acc0 = _mm512_fmadd_pd(v0, v0, acc0);
                acc1 = _mm512_fmadd_pd(v1, v1, acc1);
                i += 16;
            }
            let mut a0 = [0.0f64; 8];
            let mut a1 = [0.0f64; 8];
            _mm512_storeu_pd(a0.as_mut_ptr(), acc0);
            _mm512_storeu_pd(a1.as_mut_ptr(), acc1);
            // Same 8-lane tree reduction order as mono so dual-mono and anti-phase stereo match bit-for-bit.
            let mut sum_l =
                ((a0[0] + a0[2]) + (a0[4] + a0[6])) + ((a1[0] + a1[2]) + (a1[4] + a1[6]));
            let mut sum_r =
                ((a0[1] + a0[3]) + (a0[5] + a0[7])) + ((a1[1] + a1[3]) + (a1[5] + a1[7]));
            while i + 2 <= len {
                let l = f64::from(*ptr.add(i));
                let r = f64::from(*ptr.add(i + 1));
                sum_l += l * l;
                sum_r += r * r;
                i += 2;
            }
            sum_l.max(sum_r)
        }
        c => {
            let mut sums = vec![0.0f64; c];
            let sums_ptr = sums.as_mut_ptr();
            let mut pos = 0usize;
            while pos + c <= len {
                let mut ch = 0usize;
                while ch + 8 <= c {
                    let v = _mm512_cvtps_pd(_mm256_loadu_ps(ptr.add(pos + ch)));
                    let cur = _mm512_loadu_pd(sums_ptr.add(ch));
                    _mm512_storeu_pd(sums_ptr.add(ch), _mm512_fmadd_pd(v, v, cur));
                    ch += 8;
                }
                while ch + 4 <= c {
                    let v = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(pos + ch)));
                    let cur = _mm256_loadu_pd(sums_ptr.add(ch));
                    _mm256_storeu_pd(sums_ptr.add(ch), _mm256_fmadd_pd(v, v, cur));
                    ch += 4;
                }
                while ch < c {
                    let v = f64::from(*ptr.add(pos + ch));
                    *sums_ptr.add(ch) += v * v;
                    ch += 1;
                }
                pos += c;
            }
            sums.into_iter().fold(0.0f64, f64::max)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn frame_max_channel_sum_sq_avx2(frame: &[f32], channels: usize) -> f64 {
    use std::arch::x86_64::*;
    let len = frame.len();
    let ptr = frame.as_ptr();
    match channels {
        1 => {
            let mut acc = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= len {
                let v32 = _mm_loadu_ps(ptr.add(i));
                let v64 = _mm256_cvtps_pd(v32);
                acc = _mm256_fmadd_pd(v64, v64, acc);
                i += 4;
            }
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
            let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            while i < len {
                let v = f64::from(*ptr.add(i));
                sum += v * v;
                i += 1;
            }
            sum
        }
        2 => {
            let mut acc0 = _mm256_setzero_pd();
            let mut acc1 = _mm256_setzero_pd();
            let mut i = 0usize;
            while i + 8 <= len {
                let v0 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i)));
                let v1 = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 4)));
                acc0 = _mm256_fmadd_pd(v0, v0, acc0);
                acc1 = _mm256_fmadd_pd(v1, v1, acc1);
                i += 8;
            }
            let mut a0 = [0.0f64; 4];
            let mut a1 = [0.0f64; 4];
            _mm256_storeu_pd(a0.as_mut_ptr(), acc0);
            _mm256_storeu_pd(a1.as_mut_ptr(), acc1);
            // Same 4-lane tree reduction order as mono so dual-mono and anti-phase stereo match bit-for-bit.
            let mut sum_l = (a0[0] + a0[2]) + (a1[0] + a1[2]);
            let mut sum_r = (a0[1] + a0[3]) + (a1[1] + a1[3]);
            while i + 2 <= len {
                let l = f64::from(*ptr.add(i));
                let r = f64::from(*ptr.add(i + 1));
                sum_l += l * l;
                sum_r += r * r;
                i += 2;
            }
            sum_l.max(sum_r)
        }
        c => {
            let mut stack_sums = [0.0f64; 8];
            let mut heap_sums = Vec::new();
            let sums: &mut [f64] = if c <= 8 {
                &mut stack_sums[..c]
            } else {
                heap_sums.resize(c, 0.0);
                &mut heap_sums[..]
            };
            let sums_ptr = sums.as_mut_ptr();
            let mut pos = 0usize;
            while pos + c <= len {
                let mut ch = 0usize;
                while ch + 4 <= c {
                    let v = _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(pos + ch)));
                    let cur = _mm256_loadu_pd(sums_ptr.add(ch));
                    _mm256_storeu_pd(sums_ptr.add(ch), _mm256_fmadd_pd(v, v, cur));
                    ch += 4;
                }
                while ch + 2 <= c {
                    let bits = std::ptr::read_unaligned(ptr.add(pos + ch) as *const u64);
                    let v = _mm_cvtps_pd(_mm_castsi128_ps(_mm_cvtsi64_si128(bits as i64)));
                    let cur = _mm_loadu_pd(sums_ptr.add(ch));
                    _mm_storeu_pd(sums_ptr.add(ch), _mm_fmadd_pd(v, v, cur));
                    ch += 2;
                }
                while ch < c {
                    let v = f64::from(*ptr.add(pos + ch));
                    *sums_ptr.add(ch) += v * v;
                    ch += 1;
                }
                pos += c;
            }
            sums.iter().copied().fold(0.0f64, f64::max)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn frame_max_channel_sum_sq_sse2(frame: &[f32], channels: usize) -> f64 {
    use std::arch::x86_64::*;
    let len = frame.len();
    let ptr = frame.as_ptr();
    let load2 = |p: *const f32| -> __m128d {
        let bits = std::ptr::read_unaligned(p as *const u64);
        _mm_cvtps_pd(_mm_castsi128_ps(_mm_cvtsi64_si128(bits as i64)))
    };
    match channels {
        1 => {
            let mut acc = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 2 <= len {
                let v = load2(ptr.add(i));
                acc = _mm_add_pd(acc, _mm_mul_pd(v, v));
                i += 2;
            }
            let mut lanes = [0.0f64; 2];
            _mm_storeu_pd(lanes.as_mut_ptr(), acc);
            let mut sum = lanes[0] + lanes[1];
            while i < len {
                let v = f64::from(*ptr.add(i));
                sum += v * v;
                i += 1;
            }
            sum
        }
        2 => {
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 4 <= len {
                let v0 = load2(ptr.add(i));
                let v1 = load2(ptr.add(i + 2));
                acc0 = _mm_add_pd(acc0, _mm_mul_pd(v0, v0));
                acc1 = _mm_add_pd(acc1, _mm_mul_pd(v1, v1));
                i += 4;
            }
            let mut a0 = [0.0f64; 2];
            let mut a1 = [0.0f64; 2];
            _mm_storeu_pd(a0.as_mut_ptr(), acc0);
            _mm_storeu_pd(a1.as_mut_ptr(), acc1);
            let mut sum_l = a0[0] + a1[0];
            let mut sum_r = a0[1] + a1[1];
            while i + 2 <= len {
                let l = f64::from(*ptr.add(i));
                let r = f64::from(*ptr.add(i + 1));
                sum_l += l * l;
                sum_r += r * r;
                i += 2;
            }
            sum_l.max(sum_r)
        }
        c => {
            let mut stack_sums = [0.0f64; 8];
            let mut heap_sums = Vec::new();
            let sums: &mut [f64] = if c <= 8 {
                &mut stack_sums[..c]
            } else {
                heap_sums.resize(c, 0.0);
                &mut heap_sums[..]
            };
            let sums_ptr = sums.as_mut_ptr();
            let mut pos = 0usize;
            while pos + c <= len {
                let mut ch = 0usize;
                while ch + 2 <= c {
                    let v = load2(ptr.add(pos + ch));
                    let cur = _mm_loadu_pd(sums_ptr.add(ch));
                    _mm_storeu_pd(sums_ptr.add(ch), _mm_add_pd(cur, _mm_mul_pd(v, v)));
                    ch += 2;
                }
                while ch < c {
                    let v = f64::from(*ptr.add(pos + ch));
                    *sums_ptr.add(ch) += v * v;
                    ch += 1;
                }
                pos += c;
            }
            sums.iter().copied().fold(0.0f64, f64::max)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn frame_max_channel_sum_sq_neon(frame: &[f32], channels: usize) -> f64 {
    use std::arch::aarch64::*;
    let len = frame.len();
    let ptr = frame.as_ptr();
    match channels {
        1 => {
            let mut acc = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 2 <= len {
                let v = vcvt_f64_f32(vld1_f32(ptr.add(i)));
                acc = vfmaq_f64(acc, v, v);
                i += 2;
            }
            let mut sum = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
            while i < len {
                let v = f64::from(*ptr.add(i));
                sum += v * v;
                i += 1;
            }
            sum
        }
        2 => {
            let mut acc0 = vdupq_n_f64(0.0);
            let mut acc1 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 4 <= len {
                let v0 = vcvt_f64_f32(vld1_f32(ptr.add(i)));
                let v1 = vcvt_f64_f32(vld1_f32(ptr.add(i + 2)));
                acc0 = vfmaq_f64(acc0, v0, v0);
                acc1 = vfmaq_f64(acc1, v1, v1);
                i += 4;
            }
            let mut sum_l = vgetq_lane_f64(acc0, 0) + vgetq_lane_f64(acc1, 0);
            let mut sum_r = vgetq_lane_f64(acc0, 1) + vgetq_lane_f64(acc1, 1);
            while i + 2 <= len {
                let l = f64::from(*ptr.add(i));
                let r = f64::from(*ptr.add(i + 1));
                sum_l += l * l;
                sum_r += r * r;
                i += 2;
            }
            sum_l.max(sum_r)
        }
        c => {
            let mut stack_sums = [0.0f64; 8];
            let mut heap_sums = Vec::new();
            let sums: &mut [f64] = if c <= 8 {
                &mut stack_sums[..c]
            } else {
                heap_sums.resize(c, 0.0);
                &mut heap_sums[..]
            };
            let sums_ptr = sums.as_mut_ptr();
            let mut pos = 0usize;
            while pos + c <= len {
                let mut ch = 0usize;
                while ch + 2 <= c {
                    let v = vcvt_f64_f32(vld1_f32(ptr.add(pos + ch)));
                    let cur = vld1q_f64(sums_ptr.add(ch));
                    vst1q_f64(sums_ptr.add(ch), vfmaq_f64(cur, v, v));
                    ch += 2;
                }
                while ch < c {
                    let v = f64::from(*ptr.add(pos + ch));
                    *sums_ptr.add(ch) += v * v;
                    ch += 1;
                }
                pos += c;
            }
            sums.iter().copied().fold(0.0f64, f64::max)
        }
    }
}

/// Divide complete analysis frames into nonempty ranges. Each frame keeps
/// the same channel and sample summation order at every worker count and
/// computes per-channel maximum RMS via the runtime-dispatched vector kernel.
///
/// Returns `(frame_levels_db, workers_used, actual_frame_ms)` where
/// `actual_frame_ms = hop * 1000.0 / sample_rate` eliminates cumulative
/// rounding drift for fractional `frame_ms` values.
#[cfg(test)]
fn frame_levels_with_kernel(
    track: &Soundtrack,
    frame_ms: f64,
    workers: usize,
    kernel: SimdKernel,
) -> (Vec<f64>, usize, f64) {
    if track.sample_rate == 0 || !frame_ms.is_finite() || frame_ms <= 0.0 {
        return (Vec::new(), 0, 0.0);
    }
    let hop_f = (f64::from(track.sample_rate) * frame_ms / 1000.0).round();
    if !hop_f.is_finite() || hop_f > track.frames() as f64 {
        return (Vec::new(), 0, 0.0);
    }
    // At least 1 PCM sample per analysis frame (`chunks_exact(0)` is undefined).
    let hop = hop_f.max(1.0) as usize;
    let frames = track.frames() / hop;
    if frames == 0 {
        return (Vec::new(), 0, 0.0);
    }
    let actual_frame_ms = (hop as f64) * 1000.0 / f64::from(track.sample_rate);
    // A full frame fits, so even large requested durations cannot overflow
    // the interleaved sample stride. Minimum channel count is 1 (mono).
    let channels = track.channels.max(1);
    let stride = hop * channels;
    // Partition invariant: at least 1 group and at most `frames` groups so
    // every group processes at least 1 complete frame.
    let groups = workers.max(1).min(frames);
    let size = frames / groups;
    let extra = frames % groups;
    let (parts, used) = ordered_work(groups, groups, |index| {
        let start = size * index + index.min(extra);
        let end = start + size + usize::from(index < extra);
        track.samples[start * stride..end * stride]
            .chunks_exact(stride)
            .map(|frame| {
                let mean_sq = frame_max_channel_mean_square(frame, hop, channels, kernel);
                let rms = mean_sq.sqrt();
                // 2^-31 (-186.6 dBFS, exact 32-bit signed PCM quantum) log-domain zero guard.
                20.0 * rms.max(PCM_32_LSB).log10()
            })
            .collect::<Vec<_>>()
    });
    let mut parts = parts.into_iter();
    let mut levels = parts.next().unwrap_or_default();
    levels.reserve_exact(frames - levels.len());
    for part in parts {
        levels.extend(part);
    }
    (levels, used, actual_frame_ms)
}

#[cfg(test)]
fn frame_levels(track: &Soundtrack, frame_ms: f64, workers: usize) -> (Vec<f64>, usize) {
    let (levels, used, _) =
        frame_levels_with_kernel(track, frame_ms, workers, active_simd_kernel());
    (levels, used)
}

#[derive(Clone, Copy)]
struct VadRadixBucket {
    count: usize,
    min_ord: u64,
    max_ord: u64,
}

impl Default for VadRadixBucket {
    fn default() -> Self {
        Self {
            count: 0,
            min_ord: u64::MAX,
            max_ord: 0,
        }
    }
}

/// Summary of one parallel worker's streaming scan over `[start, end)` for a
/// fixed speech threshold, carrying both clean-entry (Track A) and
/// incoming-open-segment (Track B) state so merging across workers is
/// bit-for-bit identical to a sequential frame scan without materializing a
/// per-frame energy vector.
struct WorkerSpeechScan {
    start: usize,
    end: usize,
    lead_below: usize,
    lead_above: usize,
    lead_above_peak: f64,
    a_segments: AccountedVec<(usize, usize, f64)>,
    a_seg_start: Option<usize>,
    a_seg_end: Option<usize>,
    a_seg_peak: f64,
    a_below_run: usize,
    a_run_start: Option<usize>,
    a_run_peak: f64,
    b_sync_index: Option<usize>,
    b_end: usize,
    b_peak: f64,
    b_below_run: usize,
}

/// Stream frame energies in parallel across `groups` workers to compute the
/// exact `target_rank`-th order statistic (`floor_db`) and the ITU-R BS.1770-4
/// §2 Stage-1 active mean-square energy (`db > -70.0 dBFS`) using only
/// O(groups) bounded radix-bucket storage accounted against R16 `memory_budget`.
#[allow(clippy::too_many_arguments)]
fn stream_floor_and_active_level(
    track: &Soundtrack,
    hop: usize,
    frames: usize,
    channels: usize,
    stride: usize,
    groups: usize,
    kernel: SimdKernel,
    target_rank: usize,
    yolo: bool,
) -> R<(f64, Option<f64>, usize)> {
    let radix_bytes = ((groups + 1) as u64)
        .checked_mul((VAD_RADIX_BUCKETS * std::mem::size_of::<VadRadixBucket>()) as u64)
        .ok_or_else(|| "Voice-activity radix table overflows memory accounting".to_string())?;
    let _radix_lease = BudgetLease::reserve("subtitle-alignment-vad-radix", radix_bytes, yolo)?;

    let size = frames / groups;
    let extra = frames % groups;
    let mut lo_ord: u64 = 0;
    let mut hi_ord: u64 = u64::MAX;
    let mut rank_in_range: usize = target_rank;
    let mut shift: u32 = 56;
    let mut active_power_sum: f64 = 0.0;
    let mut active_count: u64 = 0;
    let mut used: usize = 0;
    let mut pass: usize = 0;

    let floor = loop {
        let collect_active = pass == 0;
        let (parts, pass_used) = ordered_work(groups, groups, |index| {
            let start = size * index + index.min(extra);
            let end = start + size + usize::from(index < extra);
            let mut buckets = [VadRadixBucket::default(); VAD_RADIX_BUCKETS];
            let mut local_active_power = 0.0f64;
            let mut local_active_count = 0u64;
            for frame in track.samples[start * stride..end * stride].chunks_exact(stride) {
                let mean_sq = frame_max_channel_mean_square(frame, hop, channels, kernel);
                let rms = mean_sq.sqrt();
                // 2^-31 (-186.6 dBFS, exact 32-bit signed PCM quantum) log-domain zero guard.
                let db = 20.0 * rms.max(PCM_32_LSB).log10();
                if collect_active && db > ITU_BS1770_ABSOLUTE_GATE_DB {
                    local_active_power += mean_sq;
                    local_active_count += 1;
                }
                let ord = f64_to_ord_u64(db);
                if ord >= lo_ord && ord <= hi_ord {
                    let b = ((ord >> shift) & 0xFF) as usize;
                    let entry = &mut buckets[b];
                    entry.count += 1;
                    if ord < entry.min_ord {
                        entry.min_ord = ord;
                    }
                    if ord > entry.max_ord {
                        entry.max_ord = ord;
                    }
                }
            }
            (buckets, local_active_power, local_active_count)
        });
        used = used.max(pass_used);

        let mut merged = [VadRadixBucket::default(); VAD_RADIX_BUCKETS];
        for (worker_buckets, worker_power, worker_active) in parts {
            if collect_active {
                active_power_sum += worker_power;
                active_count += worker_active;
            }
            for b in 0..VAD_RADIX_BUCKETS {
                let src = worker_buckets[b];
                if src.count > 0 {
                    let dst = &mut merged[b];
                    dst.count += src.count;
                    if src.min_ord < dst.min_ord {
                        dst.min_ord = src.min_ord;
                    }
                    if src.max_ord > dst.max_ord {
                        dst.max_ord = src.max_ord;
                    }
                }
            }
        }

        let mut seen = 0usize;
        let mut chosen = 0usize;
        for (b, bucket) in merged.iter().enumerate() {
            if rank_in_range < seen + bucket.count {
                chosen = b;
                break;
            }
            seen += bucket.count;
        }
        rank_in_range -= seen;
        lo_ord = merged[chosen].min_ord;
        hi_ord = merged[chosen].max_ord;
        let diff = lo_ord ^ hi_ord;
        if diff == 0 {
            break ord_u64_to_f64(lo_ord);
        }
        let diff_bits = 64 - diff.leading_zeros();
        shift = diff_bits.saturating_sub(8);
        pass += 1;
    };

    let active_level_db = if active_count > 0 {
        let mean_sq = (active_power_sum / active_count as f64).max(PCM_32_LSB * PCM_32_LSB);
        Some(10.0 * mean_sq.log10())
    } else {
        None
    };

    Ok((floor, active_level_db, used))
}

/// Stream frame energies in parallel across `groups` workers and run the
/// attack/release state machine without storing per-frame dB values. Emitted
/// segment buffers are accounted against the active R16 memory budget.
#[allow(clippy::too_many_arguments)]
fn scan_speech_segments(
    track: &Soundtrack,
    hop: usize,
    frames: usize,
    channels: usize,
    stride: usize,
    actual_frame_ms: f64,
    groups: usize,
    kernel: SimdKernel,
    threshold: f64,
    attack_frames: usize,
    gap_frames: usize,
    config: &Config,
    yolo: bool,
) -> R<(Vec<SpeechSegment>, usize)> {
    let size = frames / groups;
    let extra = frames % groups;
    let (worker_results, used) = ordered_work(groups, groups, |index| -> R<WorkerSpeechScan> {
        let start = size * index + index.min(extra);
        let end = start + size + usize::from(index < extra);

        let mut lead_below = 0usize;
        let mut in_lead_below = true;
        let mut lead_above = 0usize;
        let mut in_lead_above = true;
        let mut lead_above_peak = f64::NEG_INFINITY;

        let mut a_segments: AccountedVec<(usize, usize, f64)> =
            AccountedVec::new("subtitle-alignment-vad-segments", yolo);
        let mut a_seg_start: Option<usize> = None;
        let mut a_seg_end: Option<usize> = None;
        let mut a_seg_peak = f64::NEG_INFINITY;
        let mut a_below_run = 0usize;
        let mut a_run_start: Option<usize> = None;
        let mut a_run_peak = f64::NEG_INFINITY;

        let mut b_started = false;
        let mut b_open = false;
        let mut b_sync_index: Option<usize> = None;
        let mut b_end = start;
        let mut b_peak = f64::NEG_INFINITY;
        let mut b_below_run = 0usize;

        let mut tone_scratch = ToneClassifierScratch::default();

        for (offset, frame) in track.samples[start * stride..end * stride]
            .chunks_exact(stride)
            .enumerate()
        {
            let frame_idx = start + offset;
            let mean_sq = frame_max_channel_mean_square(frame, hop, channels, kernel);
            let rms = mean_sq.sqrt();
            // 2^-31 (-186.6 dBFS, exact 32-bit signed PCM quantum) log-domain zero guard.
            let db = 20.0 * rms.max(PCM_32_LSB).log10();

            let is_speech = db > threshold
                && is_speech_frame(
                    track,
                    frame_idx,
                    hop,
                    channels,
                    threshold,
                    &mut tone_scratch,
                );

            if is_speech {
                in_lead_below = false;
                if in_lead_above {
                    lead_above += 1;
                    if db > lead_above_peak {
                        lead_above_peak = db;
                    }
                }

                // Track A (clean entry at `start`).
                a_below_run = 0;
                if a_run_start.is_none() {
                    a_run_start = Some(frame_idx);
                    a_run_peak = db;
                } else if db > a_run_peak {
                    a_run_peak = db;
                }
                if a_seg_start.is_none() {
                    if frame_idx + 1 - a_run_start.unwrap() >= attack_frames {
                        a_seg_start = a_run_start;
                        a_seg_end = Some(frame_idx);
                        a_seg_peak = a_run_peak;
                    }
                } else {
                    a_seg_end = Some(frame_idx);
                    if db > a_seg_peak {
                        a_seg_peak = db;
                    }
                }

                // Track B (incoming open segment continuing from `start + lead_below`).
                if !b_started {
                    b_started = true;
                    b_open = true;
                    b_end = frame_idx;
                    b_peak = db;
                    b_below_run = 0;
                } else if b_open {
                    b_end = frame_idx;
                    if db > b_peak {
                        b_peak = db;
                    }
                    b_below_run = 0;
                }
            } else {
                in_lead_above = false;
                if in_lead_below {
                    lead_below += 1;
                }

                // Track A.
                a_run_start = None;
                a_run_peak = f64::NEG_INFINITY;
                if a_seg_start.is_some() {
                    a_below_run += 1;
                    if a_below_run >= gap_frames {
                        a_segments.push((a_seg_start.unwrap(), a_seg_end.unwrap(), a_seg_peak))?;
                        a_seg_start = None;
                        a_seg_end = None;
                        a_seg_peak = f64::NEG_INFINITY;
                        a_below_run = 0;
                    }
                }

                // Track B.
                if b_open {
                    b_below_run += 1;
                    if b_below_run >= gap_frames {
                        b_open = false;
                        b_sync_index = Some(frame_idx);
                        b_below_run = 0;
                    }
                }
            }
        }

        Ok(WorkerSpeechScan {
            start,
            end,
            lead_below,
            lead_above,
            lead_above_peak,
            a_segments,
            a_seg_start,
            a_seg_end,
            a_seg_peak,
            a_below_run,
            a_run_start,
            a_run_peak,
            b_sync_index,
            b_end,
            b_peak,
            b_below_run,
        })
    });

    let scans: Vec<WorkerSpeechScan> = worker_results.into_iter().collect::<R<_>>()?;
    let mut segments: AccountedVec<SpeechSegment> =
        AccountedVec::new("subtitle-alignment-vad-output", yolo);
    let mut seg_start: Option<usize> = None;
    let mut seg_end: Option<usize> = None;
    let mut seg_peak = f64::NEG_INFINITY;
    let mut below_run = 0usize;
    let mut run_start: Option<usize> = None;
    let mut run_peak = f64::NEG_INFINITY;

    let mut push_closed = |first: usize, last: usize, peak_db: f64| -> R<()> {
        if let Some(segment) = close_segment_bounds(first, last, peak_db, actual_frame_ms, config) {
            segments.push(segment)?;
        }
        Ok(())
    };

    for w in scans {
        let w_len = w.end - w.start;
        if let Some(open_start) = seg_start {
            if below_run + w.lead_below >= gap_frames {
                push_closed(open_start, seg_end.unwrap(), seg_peak)?;
                for &(first, last, peak) in w.a_segments.as_slice() {
                    push_closed(first, last, peak)?;
                }
                seg_start = w.a_seg_start;
                seg_end = w.a_seg_end;
                seg_peak = w.a_seg_peak;
                below_run = w.a_below_run;
                run_start = w.a_run_start;
                run_peak = w.a_run_peak;
            } else if w.lead_below == w_len {
                below_run += w_len;
                run_start = None;
                run_peak = f64::NEG_INFINITY;
            } else if let Some(sync_idx) = w.b_sync_index {
                push_closed(open_start, w.b_end, seg_peak.max(w.b_peak))?;
                for &(first, last, peak) in w.a_segments.as_slice() {
                    if first > sync_idx {
                        push_closed(first, last, peak)?;
                    }
                }
                seg_start = w.a_seg_start;
                seg_end = w.a_seg_end;
                seg_peak = w.a_seg_peak;
                below_run = w.a_below_run;
                run_start = w.a_run_start;
                run_peak = w.a_run_peak;
            } else {
                seg_end = Some(w.b_end);
                seg_peak = seg_peak.max(w.b_peak);
                below_run = w.b_below_run;
                run_start = w.a_run_start;
                run_peak = w.a_run_peak;
            }
        } else {
            let in_run = run_start.map_or(0, |rs| w.start - rs);
            if in_run > 0 && w.lead_above > 0 && in_run + w.lead_above >= attack_frames {
                let new_seg_start = run_start.unwrap();
                if let Some(sync_idx) = w.b_sync_index {
                    push_closed(new_seg_start, w.b_end, run_peak.max(w.b_peak))?;
                    for &(first, last, peak) in w.a_segments.as_slice() {
                        if first > sync_idx {
                            push_closed(first, last, peak)?;
                        }
                    }
                    seg_start = w.a_seg_start;
                    seg_end = w.a_seg_end;
                    seg_peak = w.a_seg_peak;
                    below_run = w.a_below_run;
                    run_start = w.a_run_start;
                    run_peak = w.a_run_peak;
                } else {
                    seg_start = Some(new_seg_start);
                    seg_end = Some(w.b_end);
                    seg_peak = run_peak.max(w.b_peak);
                    below_run = w.b_below_run;
                    run_start = w.a_run_start;
                    run_peak = w.a_run_peak;
                }
            } else if in_run > 0 && w.lead_above == w_len {
                run_peak = run_peak.max(w.lead_above_peak);
            } else {
                for &(first, last, peak) in w.a_segments.as_slice() {
                    push_closed(first, last, peak)?;
                }
                seg_start = w.a_seg_start;
                seg_end = w.a_seg_end;
                seg_peak = w.a_seg_peak;
                below_run = w.a_below_run;
                run_start = w.a_run_start;
                run_peak = w.a_run_peak;
            }
        }
    }

    if let (Some(first), Some(last)) = (seg_start, seg_end) {
        push_closed(first, last, seg_peak)?;
    }

    Ok((segments.as_slice().to_vec(), used))
}

/// Detect speech segments by streaming per-frame energy in O(workers) memory.
///
/// The primary noise floor is the global 20th-percentile (lower-quintile) frame
/// energy, computed via exact streaming byte-radix selection so arbitrarily
/// small `frame_ms` values never allocate a per-frame `Vec<f64>` or sort clone.
/// When a continuous, near-uniform programme has no quiet quintile separated
/// from its active level (the 20th percentile lies above the ITU-R BS.1770-4 §2
/// `-70.0 dBFS` absolute silence gate and within the `10.0 dB` relative active
/// window of the Stage-1 active level) and the primary threshold finds no
/// speech, the detector falls back to the ITU-R BS.1770-4 §2 relative gate
/// below the programme's active level, floored at `-70.0 dBFS`.
fn detect_speech(
    track: &Soundtrack,
    config: &Config,
    workers: usize,
) -> R<(Vec<SpeechSegment>, usize)> {
    if track.sample_rate == 0 || !config.frame_ms.is_finite() || config.frame_ms <= 0.0 {
        return Ok((Vec::new(), 0));
    }
    let hop_f = (f64::from(track.sample_rate) * config.frame_ms / 1000.0).round();
    if !hop_f.is_finite() || hop_f > track.frames() as f64 {
        return Ok((Vec::new(), 0));
    }
    // At least 1 PCM sample per analysis frame (`chunks_exact(0)` is undefined).
    let hop = hop_f.max(1.0) as usize;
    let frames = track.frames() / hop;
    if frames == 0 {
        return Ok((Vec::new(), 0));
    }
    let actual_frame_ms = (hop as f64) * 1000.0 / f64::from(track.sample_rate);
    if actual_frame_ms <= 0.0 {
        return Ok((Vec::new(), 0));
    }
    // Minimum channel count is 1 (mono).
    let channels = track.channels.max(1);
    let stride = hop * channels;
    // Partition invariant: at least 1 group and at most `frames` groups so
    // every group processes at least 1 complete frame.
    let groups = workers.max(1).min(frames);
    let kernel = active_simd_kernel();
    let yolo = memory_budget::effective_config().mode.is_yolo();
    // Lower-quintile (20th-percentile) background noise floor estimator
    // (Stahl, Fischer & Bippus, IEEE ICASSP 2000; ITU-T P.59 Table 1).
    let percentile = (frames - 1) / 5;

    let (floor, active_level_db, radix_used) = stream_floor_and_active_level(
        track, hop, frames, channels, stride, groups, kernel, percentile, yolo,
    )?;
    // Discrete onset and gap thresholds require at least 1 analysis frame.
    let attack_frames = (config.attack_ms / actual_frame_ms).ceil().max(1.0) as usize;
    let gap_frames = (config.min_gap_ms / actual_frame_ms).ceil().max(1.0) as usize;

    let primary_threshold = floor + config.speech_margin_db;
    let (segments, scan_used) = scan_speech_segments(
        track,
        hop,
        frames,
        channels,
        stride,
        actual_frame_ms,
        groups,
        kernel,
        primary_threshold,
        attack_frames,
        gap_frames,
        config,
        yolo,
    )?;
    let mut used = radix_used.max(scan_used);

    if segments.is_empty() {
        if let Some(mean_active_db) = active_level_db {
            // ITU-R BS.1770-4 §2 / EBU R128 two-stage gating fallback: when the
            // 20th-percentile floor lies inside the active programme envelope
            // (above -70.0 dBFS and within 10.0 dB of the Stage-1 active level),
            // there is no quiet section separated from speech; gate relative to
            // the active level instead, floored at -70.0 dBFS.
            if floor > ITU_BS1770_ABSOLUTE_GATE_DB
                && floor >= mean_active_db - ITU_BS1770_RELATIVE_GATE_DB
            {
                let fallback_margin = if config.speech_margin_db > 0.0 {
                    config.speech_margin_db
                } else {
                    ITU_BS1770_RELATIVE_GATE_DB
                };
                let fallback_threshold =
                    (mean_active_db - fallback_margin).max(ITU_BS1770_ABSOLUTE_GATE_DB);
                let (fallback_segments, fb_used) = scan_speech_segments(
                    track,
                    hop,
                    frames,
                    channels,
                    stride,
                    actual_frame_ms,
                    groups,
                    kernel,
                    fallback_threshold,
                    attack_frames,
                    gap_frames,
                    config,
                    yolo,
                )?;
                used = used.max(fb_used);
                return Ok((fallback_segments, used));
            }
        }
    }

    Ok((segments, used))
}

/// Close one open speech span into a segment, dropping it when it is shorter
/// than the minimum.
fn close_segment_bounds(
    first: usize,
    last: usize,
    peak_db: f64,
    actual_frame_ms: f64,
    config: &Config,
) -> Option<SpeechSegment> {
    let exact_duration_ms = ((last + 1 - first) as f64) * actual_frame_ms;
    // IEEE 754-2008 binary64 rounding tolerance (2 arithmetic ops: multiply + divide)
    // so exact multiples (e.g., 3 * 20.0 == 60.0) are never lost to last-bit rounding.
    let ulp_guard = config.min_speech_ms * f64::EPSILON * 2.0;
    if exact_duration_ms + ulp_guard < config.min_speech_ms {
        return None;
    }
    let start_ms = ((first as f64) * actual_frame_ms).round() as u64;
    let end_ms = (((last + 1) as f64) * actual_frame_ms).round() as u64;
    Some(SpeechSegment {
        start_ms,
        end_ms,
        peak_db,
    })
}

// ---------------------------------------------------------------------------
// The alignment fit
// ---------------------------------------------------------------------------

/// One matched cue-to-speech pair.
#[derive(Clone, Copy, Debug)]
struct Pair {
    cue_index: usize,
    cue_ms: f64,
    seg_ms: f64,
}

/// One fitted piece of the timeline: a range of cues sharing one transform.
#[derive(Clone, Debug)]
struct SegmentFit {
    first_cue: usize,
    last_cue: usize,
    offset_ms: f64,
    scale: f64,
    pairs: usize,
}

/// The fitted timing relationship between the subtitle file and the detected
/// speech.
#[derive(Clone, Debug)]
struct AlignmentFit {
    /// The piecewise fits, in cue order.
    segments: Vec<SegmentFit>,
    /// The detected constant offset of the whole file, in milliseconds.
    offset_ms: f64,
    /// The detected framerate drift scale of the whole file.
    scale: f64,
    /// Whether the fitted scale departs from one by more than half a percent.
    drift_detected: bool,
    /// The manual offset the request added, in milliseconds.
    manual_offset_ms: f64,
    /// The number of matched pairs.
    matched: usize,
    /// Statistical degrees of freedom remaining after fitting every segment's
    /// parameters (`matched - fitted_parameters`).
    degrees_of_freedom: usize,
    /// The median residual of the final piecewise model, in milliseconds.
    residual_median_ms: f64,
    /// The median absolute deviation of the final model, in milliseconds.
    residual_mad_ms: f64,
}

/// The median of a series.
fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// The median absolute deviation of a series around its median.
fn median_absolute_deviation(values: &[f64]) -> f64 {
    let center = median(values);
    let deviations: Vec<f64> = values.iter().map(|value| (value - center).abs()).collect();
    median(&deviations)
}

/// A robust least-squares fit of speech onset on cue start: one ordinary
/// least-squares pass, then one refit over the pairs whose residual stays
/// inside three median absolute deviations (Hampel 1974 / Leys et al. 2013
/// `3 * MAD` rule, floored at one voice-activity frame quantization step
/// `frame_ms`).
///
/// Ordinary least squares on `y = scale * x + offset` estimates 2 parameters,
/// so at least 3 pairs (`df = n - 2 >= 1`) are required to assess residuals.
fn robust_linear_fit(pairs: &[Pair], frame_ms: f64) -> Option<(f64, f64)> {
    // 2-parameter linear regression requires n >= 3 for df = n - 2 >= 1.
    if pairs.len() < 3 {
        return None;
    }
    let fit = |selected: &[Pair]| -> Option<(f64, f64)> {
        let n = selected.len() as f64;
        let mean_x = selected.iter().map(|pair| pair.cue_ms).sum::<f64>() / n;
        let mean_y = selected.iter().map(|pair| pair.seg_ms).sum::<f64>() / n;
        let mut covariance = 0.0;
        let mut variance = 0.0;
        for pair in selected {
            let dx = pair.cue_ms - mean_x;
            covariance += dx * (pair.seg_ms - mean_y);
            variance += dx * dx;
        }
        // IEEE 754-2008 binary64 machine epsilon degeneracy guard on `covariance / variance`.
        if variance <= f64::EPSILON {
            return None;
        }
        let scale = covariance / variance;
        Some((scale, mean_y - scale * mean_x))
    };
    let (scale, offset) = fit(pairs)?;
    let residuals: Vec<f64> = pairs
        .iter()
        .map(|pair| pair.seg_ms - (scale * pair.cue_ms + offset))
        .collect();
    let center = median(&residuals);
    let mad = median_absolute_deviation(&residuals);
    // Hampel 3-MAD rule floored at 1 analysis frame (`frame_ms`), the onset quantization step.
    let cutoff = (3.0 * mad).max(frame_ms);
    let inliers: Vec<Pair> = pairs
        .iter()
        .zip(residuals.iter())
        .filter(|(_, residual)| (*residual - center).abs() <= cutoff)
        .map(|(pair, _)| *pair)
        .collect();
    if inliers.len() >= 3 {
        if let Some((scale, offset)) = fit(&inliers) {
            return Some((scale, offset));
        }
    }
    Some((scale, offset))
}

/// Similarity between a cue's duration and a detected speech segment's
/// duration, in `[0.0, 1.0]`. Used as a secondary tie-breaker alongside onset
/// alignment.
fn duration_similarity(cue: &Cue, segment: &SpeechSegment) -> f64 {
    let cue_dur = cue.end_ms.saturating_sub(cue.start_ms) as f64;
    let seg_dur = segment.end_ms.saturating_sub(segment.start_ms) as f64;
    let longest = cue_dur.max(seg_dur);
    if longest <= 0.0 {
        return 0.0;
    }
    cue_dur.min(seg_dur) / longest
}

/// Prefix-maximum Fenwick tree over `0..size` for strictly increasing segment
/// assignment dynamic programming, ordering by primary Cauchy onset score and
/// breaking exact ties lexicographically by cumulative duration similarity.
struct PrefixMax {
    tree: Vec<(f64, f64, Option<usize>)>,
}

impl PrefixMax {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![(0.0, 0.0, None); size + 1],
        }
    }

    #[inline]
    fn is_better(a_score: f64, a_dur: f64, b_score: f64, b_dur: f64) -> bool {
        a_score > b_score || (a_score == b_score && a_dur > b_dur)
    }

    /// Maximum `(score, dur_sum, node)` over indices `0..exclusive_end`.
    fn query(&self, mut exclusive_end: usize) -> (f64, f64, Option<usize>) {
        let mut best = (0.0, 0.0, None);
        while exclusive_end > 0 {
            let entry = self.tree[exclusive_end];
            if Self::is_better(entry.0, entry.1, best.0, best.1) {
                best = entry;
            }
            exclusive_end &= exclusive_end - 1;
        }
        best
    }

    /// Record `(score, dur_sum, node)` at `index`.
    fn update(&mut self, index: usize, score: f64, dur_sum: f64, node: usize) {
        let mut pos = index + 1;
        while pos < self.tree.len() {
            if Self::is_better(score, dur_sum, self.tree[pos].0, self.tree[pos].1) {
                self.tree[pos] = (score, dur_sum, Some(node));
            }
            pos += pos & pos.wrapping_neg();
        }
    }
}

/// Greedy nearest-onset matching in order. Kept as one candidate in the
/// matcher pool so sequential multi-insertion tracks remain covered alongside
/// global-prior candidates.
fn match_cues_greedy(
    cues: &[Cue],
    segments: &[SpeechSegment],
    window_ms: f64,
) -> Vec<Option<usize>> {
    let mut matches = vec![None; cues.len()];
    let mut earliest = 0usize;
    for (index, cue) in cues.iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        let mut cursor = earliest;
        while cursor < segments.len() {
            let delta = (segments[cursor].start_ms as f64) - (cue.start_ms as f64);
            if delta > window_ms {
                break;
            }
            if delta.abs() <= window_ms {
                match best {
                    None => best = Some((cursor, delta.abs())),
                    Some((_, best_delta)) if delta.abs() < best_delta => {
                        best = Some((cursor, delta.abs()))
                    }
                    _ => {}
                }
            }
            cursor += 1;
        }
        if let Some((cursor, _)) = best {
            matches[index] = Some(cursor);
            earliest = cursor + 1;
        }
    }
    matches
}

/// Globally optimal strictly-increasing cue-to-segment assignment around
/// per-cue predicted speech onset targets, bounded by both `window_ms`
/// (relative to the raw cue start) and `local_radius` (relative to the
/// predicted target). When `max_candidates_per_cue` is `0`, every candidate
/// speech segment inside the window is evaluated without truncation.
fn match_around_targets(
    cues: &[Cue],
    segments: &[SpeechSegment],
    window_ms: f64,
    local_radius: f64,
    max_candidates_per_cue: usize,
    target_for: impl Fn(usize) -> f64,
) -> R<Vec<Option<usize>>> {
    if cues.is_empty() || segments.is_empty() {
        return Ok(vec![None; cues.len()]);
    }
    let yolo = memory_budget::effective_config().mode.is_yolo();
    // 1 ms minimum radius matches integer millisecond cue resolution and prevents division by zero.
    let radius = local_radius.max(1.0);
    let _bit_lease = BudgetLease::reserve(
        "subtitle-alignment-dp-bit",
        ((segments.len() + 1) as u64)
            .saturating_mul(std::mem::size_of::<(f64, f64, Option<usize>)>() as u64),
        yolo,
    )?;
    let mut bit = PrefixMax::new(segments.len());
    let mut nodes: AccountedVec<(usize, usize, Option<usize>)> =
        AccountedVec::try_with_exact_capacity(
            cues.len().saturating_mul(2),
            "subtitle-alignment-dp-nodes",
            "alignment DP backpointer nodes",
            yolo,
        )?;
    let mut best_end: (f64, f64, Option<usize>) = (0.0, 0.0, None);
    let mut cue_cands: Vec<(usize, f64)> = Vec::new();
    let mut pending_updates: Vec<(usize, f64, f64, usize)> = Vec::new();

    for (cue_idx, cue) in cues.iter().enumerate() {
        let cue_start = cue.start_ms as f64;
        let target = target_for(cue_idx);
        let lo_time = (cue_start - window_ms).max(target - radius);
        let hi_time = (cue_start + window_ms).min(target + radius);
        if lo_time > hi_time {
            continue;
        }
        let lo = segments.partition_point(|seg| (seg.start_ms as f64) < lo_time);
        let hi = segments.partition_point(|seg| (seg.start_ms as f64) <= hi_time);
        if lo >= hi {
            continue;
        }
        cue_cands.clear();
        for seg_idx in lo..hi {
            let err = (segments[seg_idx].start_ms as f64 - target).abs();
            cue_cands.push((seg_idx, err));
        }
        if max_candidates_per_cue > 0 && cue_cands.len() > max_candidates_per_cue {
            cue_cands.sort_by(|a, b| a.1.total_cmp(&b.1));
            cue_cands.truncate(max_candidates_per_cue);
            cue_cands.sort_unstable_by_key(|entry| entry.0);
        }
        pending_updates.clear();
        for &(seg_idx, err) in &cue_cands {
            // Unit Cauchy kernel with HWHM = radius (`1.0` at `err == 0`, `0.5` at `err == radius`).
            let weight = 1.0 / (1.0 + (err / radius).powi(2));
            let dur = duration_similarity(cue, &segments[seg_idx]);
            let (prev_score, prev_dur, prev_node) = bit.query(seg_idx);
            let total_score = prev_score + weight;
            let total_dur = prev_dur + dur;
            let node_id = nodes.len();
            nodes.push((cue_idx, seg_idx, prev_node))?;
            pending_updates.push((seg_idx, total_score, total_dur, node_id));
            if PrefixMax::is_better(total_score, total_dur, best_end.0, best_end.1) {
                best_end = (total_score, total_dur, Some(node_id));
            }
        }
        for &(seg_idx, total_score, total_dur, node_id) in &pending_updates {
            bit.update(seg_idx, total_score, total_dur, node_id);
        }
    }

    let mut matches = vec![None; cues.len()];
    let mut cursor = best_end.2;
    while let Some(node_id) = cursor {
        let (cue_idx, seg_idx, prev) = nodes.as_slice()[node_id];
        matches[cue_idx] = Some(seg_idx);
        cursor = prev;
    }
    Ok(matches)
}

/// Order-preserving IEEE-754 binary64 to `u64` key encoding for finite floats.
#[inline]
fn f64_to_ord_u64(v: f64) -> u64 {
    let canonical = if v == 0.0 { 0.0 } else { v };
    let bits = canonical.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits | (1u64 << 63)
    }
}

/// Inverse of [`f64_to_ord_u64`].
#[inline]
fn ord_u64_to_f64(ord: u64) -> f64 {
    let bits = if (ord >> 63) != 0 {
        ord & !(1u64 << 63)
    } else {
        !ord
    };
    f64::from_bits(bits)
}

#[derive(Clone, Copy, Debug)]
struct CueDeltaStream {
    raw: f64,
    scaled: f64,
    lo: usize,
    hi: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct WindowCandidate {
    distinct: usize,
    span: f64,
    left_delta: f64,
    right_delta: f64,
}

impl WindowCandidate {
    #[inline]
    fn cmp_rank(&self, other: &Self) -> Ordering {
        other
            .distinct
            .cmp(&self.distinct)
            .then_with(|| self.span.total_cmp(&other.span))
            .then_with(|| {
                let ca = (self.left_delta + self.right_delta).abs();
                let cb = (other.left_delta + other.right_delta).abs();
                ca.total_cmp(&cb)
            })
    }
}

/// Discover the strongest global offset consensus peaks across `(cues, segments)`
/// under a fixed `prior_scale`, streaming sorted `(cue, segment)` deltas via a
/// k-way merge min-heap without materializing an `O(cues * segments)` candidate
/// table or windows vector.
///
/// Working storage scales linearly with the sampled cue count (`O(M)`) plus
/// bin-coalesced peak candidates reused across bandwidth passes, admitted
/// against the active R16 [`memory_budget`] policy without dropping results or
/// introducing artificial pair caps. Setting `offset_pair_budget`,
/// `offset_sample_cues`, or `max_peaks` to `0` leaves that dimension uncapped.
fn find_offset_peaks(
    cues: &[Cue],
    cue_indices: &[usize],
    segments: &[SpeechSegment],
    prior_scale: f64,
    window_ms: f64,
    frame_ms: f64,
    min_gap_ms: f64,
    offset_pair_budget: usize,
    offset_sample_cues: usize,
    max_peaks: usize,
) -> R<Vec<f64>> {
    if cue_indices.is_empty() || segments.is_empty() {
        return Ok(Vec::new());
    }
    let yolo = memory_budget::effective_config().mode.is_yolo();
    let mut target_cues = cue_indices.len();
    if offset_pair_budget > 0 && cue_indices.len() > 1 {
        let mut total_pairs = 0usize;
        for &idx in cue_indices {
            let raw = cues[idx].start_ms as f64;
            let lo = segments.partition_point(|seg| (seg.start_ms as f64) < raw - window_ms);
            let hi = segments.partition_point(|seg| (seg.start_ms as f64) <= raw + window_ms);
            total_pairs = total_pairs.saturating_add(hi.saturating_sub(lo));
        }
        // Floor divisors and target sample count at 1 to prevent division by zero and keep >= 1 sample.
        let avg_per_cue = (total_pairs / cue_indices.len().max(1)).max(1);
        let budget_cues = (offset_pair_budget / avg_per_cue).max(1);
        target_cues = target_cues.min(budget_cues);
    }
    if offset_sample_cues > 0 {
        target_cues = target_cues.min(offset_sample_cues);
    }
    let sampled: Vec<usize> = if cue_indices.len() <= target_cues {
        cue_indices.to_vec()
    } else if target_cues <= 1 {
        vec![cue_indices[cue_indices.len() / 2]]
    } else {
        (0..target_cues)
            .map(|k| cue_indices[k * (cue_indices.len() - 1) / (target_cues - 1)])
            .collect()
    };

    // Reserve linear O(M) streaming state against the active R16 budget policy:
    // per-cue stream descriptors, k-way merge heap, active sliding-window set,
    // last-seen delta table, and reusable peak refinement scratch buffer.
    let m = sampled.len();
    let streaming_bytes = (m as u64)
        .checked_mul(
            (std::mem::size_of::<CueDeltaStream>()
                + std::mem::size_of::<Reverse<(u64, u32, usize)>>()
                + std::mem::size_of::<f64>() * 2
                + std::mem::size_of::<(u64, u32)>() * 2) as u64,
        )
        .ok_or_else(|| "Offset peak streaming state overflows memory accounting".to_string())?;
    let _stream_lease =
        BudgetLease::reserve("subtitle-alignment-offset-stream", streaming_bytes, yolo)?;

    let mut streams: Vec<CueDeltaStream> = Vec::with_capacity(m);
    let mut has_any_delta = false;
    for &cue_idx in &sampled {
        let raw = cues[cue_idx].start_ms as f64;
        let scaled = prior_scale * raw;
        let lo = segments.partition_point(|seg| (seg.start_ms as f64) < raw - window_ms);
        let hi = segments.partition_point(|seg| (seg.start_ms as f64) <= raw + window_ms);
        if lo < hi {
            has_any_delta = true;
        }
        streams.push(CueDeltaStream {
            raw,
            scaled,
            lo,
            hi,
        });
    }
    if !has_any_delta {
        return Ok(Vec::new());
    }

    // Tight bandwidth = 3 analysis frames (3GPP TS 26.094 §5.1 BURSTCONST / 3-step quantization band);
    // wide bandwidth = min_gap_ms (ITU-T P.56 Table 2 / P.59 pause-bridge horizon); both bounded by window_ms.
    let tight_tol = (frame_ms * 3.0).min(window_ms);
    let wide_tol = min_gap_ms.max(tight_tol).min(window_ms);
    // Deduplicate when both tolerances collapse within 1 ms (SRT/WebVTT timestamp quantum).
    let tolerances: &[f64] = if (wide_tol - tight_tol).abs() < 1.0 {
        &[wide_tol]
    } else {
        &[tight_tol, wide_tol]
    };

    let mut scored_peaks: Vec<(f64, f64, f64)> = Vec::new();
    let mut heap: BinaryHeap<Reverse<(u64, u32, usize)>> = BinaryHeap::with_capacity(m);
    let mut last_delta: Vec<f64> = vec![f64::NEG_INFINITY; m];
    let mut active: BTreeSet<(u64, u32)> = BTreeSet::new();
    let mut windows: AccountedVec<WindowCandidate> =
        AccountedVec::new("subtitle-alignment-offset-windows", yolo);
    let mut refined_vals: Vec<f64> = Vec::with_capacity(m);
    let mut accepted_centers: Vec<f64> = Vec::new();

    for &tol in tolerances {
        heap.clear();
        last_delta.fill(f64::NEG_INFINITY);
        active.clear();
        windows.resize_filled(0, WindowCandidate::default(), "offset peak windows")?;
        accepted_centers.clear();

        for (slot, stream) in streams.iter().enumerate() {
            if stream.lo < stream.hi {
                let first_delta = (segments[stream.lo].start_ms as f64) - stream.scaled;
                heap.push(Reverse((
                    f64_to_ord_u64(first_delta),
                    slot as u32,
                    stream.lo,
                )));
            }
        }

        // Because both left_delta and right_delta are monotonically non-decreasing
        // across the sorted stream, mid = 0.5 * (left_delta + right_delta) is
        // monotonically non-decreasing. Coalesce consecutive windows within a bin
        // of width tol / 4 (Shannon 1949 2x Nyquist sampling of half-bandwidth
        // tol / 2) so storage never scales with O(cues * segments) while
        // preserving every distinct peak. IEEE 754-2008 binary64 machine
        // epsilon guards division when tol approaches zero.
        let bin_w = (tol / 4.0).max(f64::EPSILON);
        let mut cur_bin: Option<(i64, WindowCandidate)> = None;
        let mut max_distinct = 0usize;

        while let Some(Reverse((ord_delta, slot_u32, seg_idx))) = heap.pop() {
            let slot = slot_u32 as usize;
            let next_seg = seg_idx + 1;
            if next_seg < streams[slot].hi {
                let next_delta = (segments[next_seg].start_ms as f64) - streams[slot].scaled;
                heap.push(Reverse((f64_to_ord_u64(next_delta), slot_u32, next_seg)));
            }

            let delta = ord_u64_to_f64(ord_delta);
            let prev = last_delta[slot];
            if prev.is_finite() {
                active.remove(&(f64_to_ord_u64(prev), slot_u32));
            }
            last_delta[slot] = delta;
            active.insert((ord_delta, slot_u32));

            let expiry = delta - 2.0 * tol;
            while let Some(&(first_ord, first_slot)) = active.first() {
                if ord_u64_to_f64(first_ord) < expiry {
                    active.pop_first();
                    last_delta[first_slot as usize] = f64::NEG_INFINITY;
                } else {
                    break;
                }
            }

            let left_delta = active
                .first()
                .map(|&(ord, _)| ord_u64_to_f64(ord))
                .unwrap_or(delta);
            let distinct = active.len();
            if distinct > max_distinct {
                max_distinct = distinct;
            }
            let cand = WindowCandidate {
                distinct,
                span: delta - left_delta,
                left_delta,
                right_delta: delta,
            };
            let mid = 0.5 * (left_delta + delta);
            let bin = (mid / bin_w).floor() as i64;
            match &mut cur_bin {
                Some((cur_id, best)) if *cur_id == bin => {
                    if cand.cmp_rank(best) == Ordering::Less {
                        *best = cand;
                    }
                }
                Some((cur_id, best)) => {
                    windows.push(*best)?;
                    *cur_id = bin;
                    *best = cand;
                }
                None => {
                    cur_bin = Some((bin, cand));
                }
            }
        }
        if let Some((_, best)) = cur_bin {
            windows.push(best)?;
        }

        // Multi-cue consensus requires at least 2 agreeing cues whenever any exists.
        let min_distinct = if m >= 2 && max_distinct >= 2 { 2 } else { 1 };
        windows.as_mut_slice().sort_by(WindowCandidate::cmp_rank);
        // 1 ms floor matches SRT/WebVTT integer millisecond quantum and guards against division by zero.
        let tol_denom = tol.max(1.0);

        for &win in windows.as_slice() {
            if win.distinct < min_distinct {
                break;
            }
            let mid = 0.5 * (win.left_delta + win.right_delta);
            if accepted_centers
                .iter()
                .any(|&c| (c - mid).abs() < tol * 0.5)
            {
                continue;
            }
            let mut score = 0.0;
            let mut dur_score = 0.0;
            refined_vals.clear();
            for (slot, &cue_idx) in sampled.iter().enumerate() {
                let stream = &streams[slot];
                if stream.lo >= stream.hi {
                    continue;
                }
                let eval_lo_t = (stream.raw - window_ms).max(stream.scaled + mid - tol);
                let eval_hi_t = (stream.raw + window_ms).min(stream.scaled + mid + tol);
                if eval_lo_t > eval_hi_t {
                    continue;
                }
                let sub = &segments[stream.lo..stream.hi];
                let lo = sub.partition_point(|seg| (seg.start_ms as f64) < eval_lo_t);
                let hi = sub.partition_point(|seg| (seg.start_ms as f64) <= eval_hi_t);
                if lo >= hi {
                    continue;
                }
                let cue = &cues[cue_idx];
                let mut best_w = 0.0f64;
                let mut best_dur = -1.0f64;
                let mut best_delta = 0.0f64;
                for seg in &sub[lo..hi] {
                    let delta = (seg.start_ms as f64) - stream.scaled;
                    let dist = (delta - mid).abs();
                    // Bartlett (1948) / Parzen (1962) triangular kernel on [-tol, +tol].
                    let w = (1.0 - dist / tol_denom).max(0.0);
                    let dur_sim = duration_similarity(cue, seg);
                    if w > best_w || (w == best_w && w > 0.0 && dur_sim > best_dur) {
                        best_w = w;
                        best_dur = dur_sim;
                        best_delta = delta;
                    }
                }
                if best_w > 0.0 {
                    score += best_w;
                    dur_score += best_dur.max(0.0);
                    refined_vals.push(best_delta);
                }
            }
            if refined_vals.is_empty() {
                continue;
            }
            let refined = median(&refined_vals);
            accepted_centers.push(refined);
            scored_peaks.push((score, dur_score, refined));
        }
    }

    scored_peaks.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.abs().total_cmp(&b.2.abs()))
    });
    let mut peaks: Vec<f64> = Vec::new();
    // Rayleigh bandwidth resolution: merge peaks separated by less than one tight kernel bandwidth.
    let dedup_gap = tight_tol;
    for &(_score, _dur_score, center) in &scored_peaks {
        if peaks
            .iter()
            .all(|&existing| (existing - center).abs() >= dedup_gap)
        {
            peaks.push(center);
            if max_peaks > 0 && peaks.len() >= max_peaks {
                break;
            }
        }
    }
    Ok(peaks)
}

fn best_local_emission(
    _cue: &Cue,
    segments: &[SpeechSegment],
    raw: f64,
    target: f64,
    window_ms: f64,
    radius: f64,
    sigma: f64,
) -> f64 {
    let lo_time = (raw - window_ms).max(target - radius);
    let hi_time = (raw + window_ms).min(target + radius);
    if lo_time > hi_time {
        return 0.0;
    }
    let lo = segments.partition_point(|seg| (seg.start_ms as f64) < lo_time);
    let hi = segments.partition_point(|seg| (seg.start_ms as f64) <= hi_time);
    let mut best = 0.0f64;
    for seg in &segments[lo..hi] {
        let err = (seg.start_ms as f64 - target).abs();
        // Unit Cauchy emission with HWHM = sigma (`1.0` at `err == 0`, `0.5` at `err == sigma`).
        let score = 1.0 / (1.0 + (err / sigma).powi(2));
        if score > best {
            best = score;
        }
    }
    best
}

/// Choose a piecewise-constant sequence of offset peaks across cues using
/// linear-time `O(cues * peaks)` Viterbi dynamic programming (exploiting the
/// uniform inter-state switch penalty), then solve the exact monotonic
/// assignment around the chosen per-cue targets.
fn match_piecewise_peaks(
    cues: &[Cue],
    segments: &[SpeechSegment],
    peaks: &[f64],
    prior_scale: f64,
    window_ms: f64,
    local_radius: f64,
    sigma_ms: f64,
    min_segment_cues: usize,
    max_candidates_per_cue: usize,
) -> R<Vec<Option<usize>>> {
    let k = peaks.len();
    if cues.is_empty() || segments.is_empty() || k < 2 {
        return Ok(vec![None; cues.len()]);
    }
    let yolo = memory_budget::effective_config().mode.is_yolo();
    // 1 ms minimum radius/sigma matches SRT / W3C WebVTT §4.4 integer millisecond quantum and guards division.
    let radius = local_radius.max(1.0);
    let sigma = sigma_ms.max(1.0);
    // Exact Cauchy half-maximum emission mass (`0.5` per cue at `err == sigma`) for `min_segment_cues`.
    let switch_penalty = min_segment_cues as f64 * 0.5;
    let total_cells = cues
        .len()
        .checked_mul(k)
        .ok_or_else(|| "Piecewise Viterbi table overflows address space".to_string())?;
    let mut back: AccountedVec<u32> = AccountedVec::try_with_exact_capacity(
        total_cells,
        "subtitle-alignment-viterbi-back",
        "piecewise alignment Viterbi table",
        yolo,
    )?;
    back.resize_filled(total_cells, 0, "piecewise alignment Viterbi table")?;
    let mut prev_dp = vec![0.0f64; k];
    let mut next_dp = vec![f64::NEG_INFINITY; k];

    for (cue_idx, cue) in cues.iter().enumerate() {
        let raw = cue.start_ms as f64;
        let scaled = prior_scale * raw;
        let row = &mut back.as_mut_slice()[cue_idx * k..(cue_idx + 1) * k];
        if cue_idx == 0 {
            for p in 0..k {
                let target = scaled + peaks[p];
                next_dp[p] =
                    best_local_emission(cue, segments, raw, target, window_ms, radius, sigma);
                row[p] = p as u32;
            }
        } else {
            let mut global_best_val = f64::NEG_INFINITY;
            let mut global_best_idx = 0usize;
            for (p, &val) in prev_dp.iter().enumerate() {
                if val > global_best_val {
                    global_best_val = val;
                    global_best_idx = p;
                }
            }
            let switch_score = global_best_val - switch_penalty;
            for p in 0..k {
                let target = scaled + peaks[p];
                let emission =
                    best_local_emission(cue, segments, raw, target, window_ms, radius, sigma);
                if switch_score > prev_dp[p] {
                    next_dp[p] = switch_score + emission;
                    row[p] = global_best_idx as u32;
                } else {
                    next_dp[p] = prev_dp[p] + emission;
                    row[p] = p as u32;
                }
            }
        }
        std::mem::swap(&mut prev_dp, &mut next_dp);
    }

    let mut state = prev_dp
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let mut chosen = vec![0usize; cues.len()];
    let back_slice = back.as_slice();
    for cue_idx in (0..cues.len()).rev() {
        chosen[cue_idx] = state;
        state = back_slice[cue_idx * k + state] as usize;
    }
    drop(back);
    match_around_targets(
        cues,
        segments,
        window_ms,
        radius,
        max_candidates_per_cue,
        |cue_idx| prior_scale * cues[cue_idx].start_ms as f64 + peaks[chosen[cue_idx]],
    )
}

/// Build `Pair` values from a candidate matching.
fn pairs_from_matches(
    cues: &[Cue],
    segments: &[SpeechSegment],
    matches: &[Option<usize>],
) -> Vec<Pair> {
    matches
        .iter()
        .enumerate()
        .filter_map(|(index, segment)| {
            segment.map(|segment| Pair {
                cue_index: index,
                cue_ms: cues[index].start_ms as f64,
                seg_ms: segments[segment].start_ms as f64,
            })
        })
        .collect()
}

/// Score a candidate cue-to-segment matching by its fitted Cauchy inlier
/// accuracy minus the Cauchy half-maximum parsimony unit (`0.5` = exact
/// `1 / (1 + 1^2)` at `err = sigma`) per additional fitted segment, breaking
/// exact ties by cumulative duration similarity and smallest median offset.
fn score_candidate_matching(
    matches: &[Option<usize>],
    cues: &[Cue],
    segments: &[SpeechSegment],
    _effective_window_ms: f64,
    config: &Config,
) -> Option<(bool, f64, f64, f64)> {
    let pairs = pairs_from_matches(cues, segments, matches);
    if pairs.is_empty() {
        return None;
    }
    let widest = pairs
        .iter()
        .map(|pair| (pair.seg_ms - pair.cue_ms).abs())
        .fold(0.0f64, f64::max);
    let within_max_offset = config.max_offset_ms == 0.0 || widest <= config.max_offset_ms;

    let mut eval_config = config.clone();
    eval_config.offset_ms = 0.0;
    let fit = fit_alignment(&pairs, &eval_config).ok()?;

    // Accuracy decay scale matches configured medium alignment tolerance, floored at 1 frame and
    // 1 ms (SRT / W3C WebVTT §4.4 integer millisecond timestamp quantum) for divisor safety.
    let sigma = config
        .medium_confidence_mad_ms
        .max(config.frame_ms)
        .max(1.0);
    let mut accuracy = 0.0;
    let mut dur_sum = 0.0;
    for (pair, seg_idx) in pairs.iter().zip(pair_segments(&fit.segments)) {
        let fit_seg = &fit.segments[seg_idx];
        let residual = (pair.seg_ms - (fit_seg.scale * pair.cue_ms + fit_seg.offset_ms)).abs();
        // Unit Cauchy kernel with HWHM = sigma.
        let weight = 1.0 / (1.0 + (residual / sigma).powi(2));
        let seg = &segments[matches[pair.cue_index].expect("matched cue carries segment")];
        accuracy += weight;
        dur_sum += duration_similarity(&cues[pair.cue_index], seg);
    }

    // Exact Cauchy half-maximum unit (`0.5` = `1 / (1 + 1^2)` at `err == sigma`) per
    // additional fitted segment: a split must gain more than one boundary-tolerance inlier.
    let seg_penalty = 0.5 * fit.segments.len().saturating_sub(1) as f64;
    let abs_deltas: Vec<f64> = pairs
        .iter()
        .map(|pair| (pair.seg_ms - pair.cue_ms).abs())
        .collect();
    let total = accuracy - seg_penalty;
    Some((within_max_offset, total, dur_sum, median(&abs_deltas)))
}

/// Match cue starts to detected speech onsets using global offset consensus,
/// drift/piecewise priors, and strictly-increasing assignment DP so shifted
/// subtitles in dense speech lock onto the true global offset rather than
/// neighboring speech bursts.
fn match_cues_with_config(
    cues: &[Cue],
    segments: &[SpeechSegment],
    config: &Config,
) -> R<Vec<Option<usize>>> {
    if cues.is_empty() || segments.is_empty() {
        return Ok(vec![None; cues.len()]);
    }
    let window_ms = if config.search_window_ms > 0.0 {
        config.search_window_ms
    } else {
        let min_cue = cues
            .iter()
            .map(|c| c.start_ms as f64)
            .fold(f64::INFINITY, f64::min);
        let max_cue = cues
            .iter()
            .map(|c| c.start_ms as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_seg = segments
            .iter()
            .map(|s| s.start_ms as f64)
            .fold(f64::INFINITY, f64::min);
        let max_seg = segments
            .iter()
            .map(|s| s.start_ms as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        // 1 ms floor matches SRT/WebVTT integer millisecond quantum.
        (max_seg - min_cue)
            .abs()
            .max((max_cue - min_seg).abs())
            .max(1.0)
    };
    let prior_scale = explicit_fps_scale(config.source_fps, config.target_fps)?.unwrap_or(1.0);
    if cues
        .iter()
        .any(|cue| !(prior_scale * cue.start_ms as f64).is_finite())
    {
        return Err(format!(
            "source_fps / target_fps scale ({prior_scale}) overflows subtitle cue timings"
        ));
    }

    if cues.len() == 1 {
        let cue = &cues[0];
        let raw = cue.start_ms as f64;
        let target = prior_scale * raw;
        let lo = segments.partition_point(|seg| (seg.start_ms as f64) < raw - window_ms);
        let hi = segments.partition_point(|seg| (seg.start_ms as f64) <= raw + window_ms);
        let best = (lo..hi).min_by(|&a, &b| {
            let da = (segments[a].start_ms as f64 - target).abs();
            let db = (segments[b].start_ms as f64 - target).abs();
            da.total_cmp(&db).then_with(|| {
                duration_similarity(cue, &segments[b])
                    .total_cmp(&duration_similarity(cue, &segments[a]))
            })
        });
        return Ok(vec![best]);
    }

    let all_indices: Vec<usize> = (0..cues.len()).collect();
    let mut peaks = find_offset_peaks(
        cues,
        &all_indices,
        segments,
        prior_scale,
        window_ms,
        config.frame_ms,
        config.min_gap_ms,
        config.offset_pair_budget,
        config.offset_sample_cues,
        config.max_offset_peaks,
    )?;
    // Search radii derive from the configured pause horizon (`min_gap_ms`) and
    // segment split threshold (`segment_gap_ms`), bounded only by `window_ms`.
    let tight_radius = config.min_gap_ms.min(window_ms);
    let med_radius = config.segment_gap_ms.min(window_ms);
    // 1 ms floor matches SRT / W3C WebVTT §4.4 integer millisecond timestamp quantum.
    let sigma_ms = config
        .medium_confidence_mad_ms
        .max(config.frame_ms)
        .max(1.0);

    let mut priors: Vec<(f64, f64)> = peaks.iter().map(|&offset| (prior_scale, offset)).collect();
    if peaks.iter().all(|&offset| offset.abs() > tight_radius) {
        priors.push((prior_scale, 0.0));
    }

    // Also probe early/late cue subsets to surface linear drift priors and
    // per-passage offsets when drift or insertions spread the global histogram.
    // Bartlett (1949, Biometrics 5(3)) three-group line: divide ordered cues
    // into equal thirds (`n / 3`), floored at 2 cues per end subset (`n >= 4`).
    let mut multi_peaks = peaks.clone();
    if cues.len() >= 4 {
        let third = (cues.len() / 3).max(2);
        let early_idx: Vec<usize> = (0..third).collect();
        let late_idx: Vec<usize> = (cues.len() - third..cues.len()).collect();
        let early_peaks = find_offset_peaks(
            cues,
            &early_idx,
            segments,
            prior_scale,
            window_ms,
            config.frame_ms,
            config.min_gap_ms,
            config.offset_pair_budget,
            config.offset_sample_cues,
            config.passage_offset_peaks,
        )?;
        let late_peaks = find_offset_peaks(
            cues,
            &late_idx,
            segments,
            prior_scale,
            window_ms,
            config.frame_ms,
            config.min_gap_ms,
            config.offset_pair_budget,
            config.offset_sample_cues,
            config.passage_offset_peaks,
        )?;
        let peak_merge_gap = sigma_ms;
        for &p in early_peaks.iter().chain(late_peaks.iter()) {
            if multi_peaks
                .iter()
                .all(|&existing| (existing - p).abs() >= peak_merge_gap)
            {
                multi_peaks.push(p);
            }
        }
        if config.detect_drift && (config.source_fps.is_none() || config.target_fps.is_none()) {
            let early_times: Vec<f64> =
                early_idx.iter().map(|&i| cues[i].start_ms as f64).collect();
            let late_times: Vec<f64> = late_idx.iter().map(|&i| cues[i].start_ms as f64).collect();
            let t_early = median(&early_times);
            let t_late = median(&late_times);
            // Strictly positive time span required as denominator for slope `(dl - de) / (t_late - t_early)`.
            if t_late > t_early {
                for &de in &early_peaks {
                    for &dl in &late_peaks {
                        let scale = 1.0 + (dl - de) / (t_late - t_early);
                        if drift_scale_allowed(scale, config)
                            && (scale - 1.0).abs() >= config.drift_threshold
                        {
                            let offset = de - (scale - 1.0) * t_early;
                            let duplicate = priors.iter().any(|&(ps, po)| {
                                (ps - scale).abs() <= config.drift_threshold
                                    && (po - offset).abs() <= config.frame_ms
                            });
                            if !duplicate {
                                priors.push((scale, offset));
                            }
                        }
                    }
                }
            }
        }
    }

    let mut candidates: Vec<Vec<Option<usize>>> = Vec::new();
    let mut push_unique = |cand: Vec<Option<usize>>| {
        if cand.iter().any(Option::is_some) && !candidates.iter().any(|existing| existing == &cand)
        {
            candidates.push(cand);
        }
    };

    let cue_span_ms = cues
        .last()
        .zip(cues.first())
        .map(|(last, first)| last.start_ms.saturating_sub(first.start_ms) as f64)
        .unwrap_or(0.0);

    for &(scale, offset) in &priors {
        let med_match = match_around_targets(
            cues,
            segments,
            window_ms,
            med_radius,
            config.max_candidates_per_cue,
            |i| scale * cues[i].start_ms as f64 + offset,
        )?;
        // One-step ICP refit around the candidate prior, bounded by any
        // caller-configured drift scale range unless explicit FPS fixes the scale.
        let pairs = pairs_from_matches(cues, segments, &med_match);
        if pairs.len() >= 2 {
            let (ref_offset, ref_scale) = fit_piece(&pairs, config)?;
            let ref_scale_ok = (config.source_fps.is_some() && config.target_fps.is_some())
                || drift_scale_allowed(ref_scale, config);
            // Re-run around the refit when it shifts timings by at least 1 ms
            // (SRT / W3C WebVTT §4.4 integer millisecond timestamp quantum).
            if ref_scale_ok
                && ((ref_offset - offset).abs() >= 1.0
                    || (ref_scale - scale).abs() * cue_span_ms >= 1.0)
            {
                let refined = match_around_targets(
                    cues,
                    segments,
                    window_ms,
                    med_radius,
                    config.max_candidates_per_cue,
                    |i| ref_scale * cues[i].start_ms as f64 + ref_offset,
                )?;
                push_unique(refined);
            }
        }
        push_unique(med_match);
        if tight_radius < med_radius {
            let tight_match = match_around_targets(
                cues,
                segments,
                window_ms,
                tight_radius,
                config.max_candidates_per_cue,
                |i| scale * cues[i].start_ms as f64 + offset,
            )?;
            push_unique(tight_match);
        }
    }

    if config.detect_segments
        && cues.len() >= config.min_segment_cues.saturating_mul(2)
        && multi_peaks.len() >= 2
    {
        if config.max_piecewise_peaks > 0 {
            multi_peaks.truncate(config.max_piecewise_peaks);
        }
        let piecewise = match_piecewise_peaks(
            cues,
            segments,
            &multi_peaks,
            prior_scale,
            window_ms,
            med_radius,
            sigma_ms,
            config.min_segment_cues,
            config.max_candidates_per_cue,
        )?;
        push_unique(piecewise);
    }

    // Keep greedy nearest-onset in the candidate pool for tightly packed
    // multi-insertion tracks where each short passage steps independently.
    push_unique(match_cues_greedy(cues, segments, window_ms));
    drop(push_unique);

    // Also evaluate the raw global peak set if no candidate matched yet.
    if candidates.is_empty() && !peaks.is_empty() {
        let p = peaks.remove(0);
        let fallback = match_around_targets(
            cues,
            segments,
            window_ms,
            window_ms,
            config.max_candidates_per_cue,
            |i| prior_scale * cues[i].start_ms as f64 + p,
        )?;
        if fallback.iter().any(Option::is_some) {
            candidates.push(fallback);
        }
    }

    let mut best_match: Option<Vec<Option<usize>>> = None;
    let mut best_key: Option<(bool, f64, f64, f64)> = None;
    for candidate in candidates {
        if let Some(key) = score_candidate_matching(&candidate, cues, segments, window_ms, config) {
            let better = match best_key {
                None => true,
                Some((prev_ok, prev_score, prev_dur, prev_med_delta)) => {
                    if key.0 != prev_ok {
                        key.0
                    } else if (key.1 - prev_score).abs() > f64::EPSILON {
                        key.1 > prev_score
                    } else if (key.2 - prev_dur).abs() > f64::EPSILON {
                        key.2 > prev_dur
                    } else {
                        key.3 < prev_med_delta
                    }
                }
            };
            if better {
                best_key = Some(key);
                best_match = Some(candidate);
            }
        }
    }
    Ok(best_match.unwrap_or_else(|| vec![None; cues.len()]))
}

/// Match cue starts to detected speech onsets in order.
#[cfg(test)]
fn match_cues(cues: &[Cue], segments: &[SpeechSegment], window_ms: f64) -> Vec<Option<usize>> {
    let config = Config {
        search_window_ms: window_ms,
        max_offset_ms: window_ms,
        ..Config::default()
    };
    match_cues_with_config(cues, segments, &config).expect("unit cue matching stays within budget")
}

/// Fit the alignment of the matched pairs: a constant offset, an optional
/// framerate drift scale, and optional piecewise segments for inserted or
/// deleted material.
fn fit_alignment(pairs: &[Pair], config: &Config) -> R<AlignmentFit> {
    if pairs.is_empty() {
        return Err("no subtitle cue matched a detected speech segment".to_string());
    }
    let (offset, scale) = fit_piece(pairs, config)?;
    let drift_detected = (scale - 1.0).abs() > config.drift_threshold;

    // Each split leaves at least min_segment_cues pairs on both sides.
    // Refit before finding further steps so drift across a cut cannot create
    // false boundaries within a passage. Visit the left child first.
    let mut pending = vec![(pairs, offset, scale)];
    let mut segments = Vec::new();
    while let Some((piece, piece_offset, piece_scale)) = pending.pop() {
        if config.detect_segments && config.min_segment_cues <= piece.len() / 2 {
            if let Some(split) = residual_boundary(piece, piece_offset, piece_scale, config) {
                let (left, right) = piece.split_at(split);
                for child in [right, left] {
                    let (child_offset, child_scale) = fit_piece(child, config)?;
                    pending.push((child, child_offset, child_scale));
                }
                continue;
            }
        }
        let final_offset = piece_offset + config.offset_ms;
        if !final_offset.is_finite() || !piece_scale.is_finite() || piece_scale <= 0.0 {
            return Err("Alignment fit produced non-finite transform parameters".to_string());
        }
        segments.push(SegmentFit {
            first_cue: piece[0].cue_index,
            last_cue: piece[piece.len() - 1].cue_index,
            offset_ms: final_offset,
            scale: piece_scale,
            pairs: piece.len(),
        });
    }

    // The residuals of the final piecewise model measure the fit.
    let residuals: Vec<f64> = pairs
        .iter()
        .zip(pair_segments(&segments))
        .map(|(pair, index)| {
            let segment = &segments[index];
            pair.seg_ms - (segment.scale * pair.cue_ms + segment.offset_ms)
        })
        .collect();

    let explicit_fps = config.source_fps.is_some() && config.target_fps.is_some();
    let fitted_params: usize = segments
        .iter()
        .map(|segment| {
            if !explicit_fps && config.detect_drift && segment.pairs >= 3 {
                2
            } else {
                1
            }
        })
        .sum();
    let degrees_of_freedom = pairs.len().saturating_sub(fitted_params);

    Ok(AlignmentFit {
        offset_ms: offset,
        scale,
        drift_detected,
        manual_offset_ms: config.offset_ms,
        matched: pairs.len(),
        degrees_of_freedom,
        residual_median_ms: median(&residuals),
        residual_mad_ms: median_absolute_deviation(&residuals),
        segments,
    })
}

/// Fit one piece of the timeline: a constant offset, or a drift scale when
/// the request asks for one and the piece carries enough varied pairs.
fn fit_piece(pairs: &[Pair], config: &Config) -> R<(f64, f64)> {
    if let Some(scale) = explicit_fps_scale(config.source_fps, config.target_fps)? {
        let mut residuals = Vec::with_capacity(pairs.len());
        for pair in pairs {
            let scaled = scale * pair.cue_ms;
            let residual = pair.seg_ms - scaled;
            if !scaled.is_finite() || !residual.is_finite() {
                return Err(format!(
                    "source_fps / target_fps scale ({scale}) overflows cue timing at {} ms",
                    pair.cue_ms
                ));
            }
            residuals.push(residual);
        }
        let offset = median(&residuals);
        if !offset.is_finite() {
            return Err(format!(
                "source_fps / target_fps scale ({scale}) produces a non-finite offset"
            ));
        }
        return Ok((offset, scale));
    }
    if config.detect_drift {
        if let Some((scale, offset)) = robust_linear_fit(pairs, config.frame_ms) {
            if offset.is_finite() && drift_scale_allowed(scale, config) {
                return Ok((offset, scale));
            }
        }
    }
    let deltas: Vec<f64> = pairs.iter().map(|pair| pair.seg_ms - pair.cue_ms).collect();
    Ok((median(&deltas), 1.0))
}

/// Largest change in mean residual, including splits exactly at either
/// minimum. Running sums make each search linear in the size of the piece.
fn residual_boundary(pairs: &[Pair], offset: f64, scale: f64, config: &Config) -> Option<usize> {
    let residual = |pair: &Pair| pair.seg_ms - (scale * pair.cue_ms + offset);
    let total = pairs.iter().map(residual).sum::<f64>();
    let mut left = 0.0;
    let mut best = None;
    let mut largest = 0.0;
    let middle = pairs.len() / 2;
    let candidates = &pairs[..pairs.len() - config.min_segment_cues];
    for (index, pair) in candidates.iter().enumerate() {
        left += residual(pair);
        let split = index + 1;
        if split < config.min_segment_cues {
            continue;
        }
        let right_mean = (total - left) / (pairs.len() - split) as f64;
        let step = (right_mean - left / split as f64).abs();
        // Equally strong steps are common with repeated insertions. Prefer
        // a balanced split so the next search need not rescan nearly all cues.
        if step >= config.segment_gap_ms
            && (step > largest
                || (step == largest
                    && best.is_some_and(|old| middle.abs_diff(split) < middle.abs_diff(old))))
        {
            best = Some(split);
            largest = step;
        }
    }
    best
}

/// Segments are emitted in pair order and tile the matched cues.
fn pair_segments(segments: &[SegmentFit]) -> impl Iterator<Item = usize> + '_ {
    segments
        .iter()
        .enumerate()
        .flat_map(|(index, segment)| std::iter::repeat_n(index, segment.pairs))
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// The whole request.
#[derive(Debug)]
struct Request {
    action: String,
    sources: Vec<PathBuf>,
    subtitles: PathBuf,
    output: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    media_output: Option<PathBuf>,
    name_template: String,
    report: Option<PathBuf>,
    overwrite: bool,
    track: Option<usize>,
    config: Config,
}

/// Read the whole request.
fn request_of(input: &Value) -> R<Request> {
    refuse_unknown_keys(input)?;
    let config = config_of(input)?;

    let action = text_of(input, "action")?.unwrap_or_else(|| "analyze".to_owned());
    let action = action.trim().to_ascii_lowercase();
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "Unknown subtitle_alignment action {action:?}. It reads analyze, apply, mux."
        ));
    }

    let subtitles = path_of(input, "subtitles")?
        .ok_or_else(|| "the request carries no subtitle file".to_string())?;

    let mut sources = Vec::new();
    if let Some(text) = text_of(input, "source")? {
        sources.push(PathBuf::from(text));
    }
    match input.get("sources") {
        None | Some(Value::Null) => {}
        Some(Value::Array(entries)) => {
            for entry in entries {
                let text = entry.as_str().ok_or_else(|| {
                    "the sources list carries an entry that is not a path".to_string()
                })?;
                sources.push(PathBuf::from(text));
            }
        }
        Some(value) => {
            return Err(format!(
                "sources carries {value}, which is not a list of paths"
            ));
        }
    }
    if sources.is_empty() {
        return Err("the request carries no source".to_string());
    }

    let output = path_of(input, "output")?;
    let output_directory = path_of(input, "output_directory")?;
    let media_output = path_of(input, "media_output")?;
    if output.is_some() && output_directory.is_some() {
        return Err("the request carries both output and output_directory".to_string());
    }
    if media_output.is_some() && output_directory.is_some() {
        return Err("the request carries both media_output and output_directory".to_string());
    }
    if sources.len() > 1 && output.is_some() {
        return Err(
            "a batch of several sources cannot share one output file; use output_directory"
                .to_string(),
        );
    }
    if sources.len() > 1 && media_output.is_some() {
        return Err(
            "a batch of several sources cannot share one media_output file; use output_directory"
                .to_string(),
        );
    }
    if output.is_none() && output_directory.is_none() && sources.len() > 1 && action == "apply" {
        return Err(
            "a batch of several sources needs output_directory, or one output for one source"
                .to_string(),
        );
    }
    match action.as_str() {
        "apply" if output.is_none() && output_directory.is_none() => {
            return Err("the apply action needs an output file or an output_directory".to_string())
        }
        "mux" if media_output.is_none() && output_directory.is_none() => {
            return Err(
                "the mux action needs a media_output file or an output_directory".to_string(),
            )
        }
        _ => {}
    }

    let track =
        match count_of(input, "track")? {
            Some(value) => Some(usize::try_from(value).map_err(|_| {
                format!("track carries {value}, which exceeds host addressable range")
            })?),
            None => None,
        };

    Ok(Request {
        action,
        sources,
        subtitles,
        output,
        output_directory,
        media_output,
        name_template: text_of(input, "name_template")?.unwrap_or_else(|| "{name}".to_owned()),
        report: path_of(input, "report")?,
        overwrite: flag_of(input, "overwrite", false)?,
        track,
        config,
    })
}

// ---------------------------------------------------------------------------
// The analysis
// ---------------------------------------------------------------------------

/// The full alignment of one source: the detected speech, the matched cues,
/// the fitted transform and the aligned cues.
struct Analysis {
    source: PathBuf,
    workers: usize,
    subtitles: PathBuf,
    format: &'static str,
    document: Document,
    cues: Vec<Cue>,
    segments: Vec<SpeechSegment>,
    matches: Vec<Option<usize>>,
    fit: AlignmentFit,
    assignment: Vec<usize>,
    aligned: Vec<Cue>,
    media_fps: Option<f64>,
}

/// The transform one cue takes: `start' = scale * start + offset`, clamped to
/// the non-negative media timeline (`0 ms`, SubRip / W3C WebVTT §4.4 /
/// ISO/IEC 14496-12 origin) with the end kept at least 1 ms (integer
/// millisecond timestamp quantum) past the new start.
fn transform_cue(cue: &Cue, segment: &SegmentFit) -> R<Cue> {
    if !segment.scale.is_finite() || segment.scale <= 0.0 || !segment.offset_ms.is_finite() {
        return Err(format!(
            "Alignment transform carries invalid parameters (scale {}, offset {} ms)",
            segment.scale, segment.offset_ms
        ));
    }
    let raw_start = segment.scale * cue.start_ms as f64 + segment.offset_ms;
    let raw_end = segment.scale * cue.end_ms as f64 + segment.offset_ms;
    if !raw_start.is_finite() || !raw_end.is_finite() {
        return Err(format!(
            "Alignment transform overflows cue timing at {} ms",
            cue.start_ms
        ));
    }
    // 0 ms = media timeline origin (`Cue.start_ms: u64` is non-negative).
    let start = raw_start.round().max(0.0);
    // 1 ms = minimum positive cue duration (integer millisecond quantum of SRT / WebVTT).
    let end = raw_end.round().max(start + 1.0);
    if !start.is_finite() || !end.is_finite() || end >= u64::MAX as f64 {
        return Err(format!(
            "Alignment transform exceeds integer millisecond timestamp range at {} ms",
            cue.start_ms
        ));
    }
    Ok(Cue {
        start_ms: start as u64,
        end_ms: end as u64,
        ..cue.clone()
    })
}

/// Analyse one source: decode its audio, detect the speech, match the cues,
/// fit the transform and build the aligned cues.
fn analyse_source(request: &Request, source: &Path, workers: usize) -> R<Analysis> {
    let document = read_document(&request.subtitles)?;
    let format = document.format();
    let cues = document.cues();
    if cues.is_empty() {
        return Err(format!(
            "The subtitle file {} carries no cues",
            request.subtitles.display()
        ));
    }

    let program = audio_io::read_media(source)?;
    if program.audio.is_empty() {
        return Err(format!(
            "The media {} carries no audio track",
            source.display()
        ));
    }
    let track_index = request.track.unwrap_or(0);
    let track = program.audio.get(track_index).ok_or_else(|| {
        format!(
            "The media {} carries no audio track {track_index}; it has {}",
            source.display(),
            program.audio.len()
        )
    })?;
    // Guard rational `fps.0 / fps.1` against zero numerator or zero denominator.
    let media_fps = program
        .video_compressed
        .as_ref()
        .map(|video| f64::from(video.fps.0.max(1)) / f64::from(video.fps.1.max(1)));

    let (speech, used) = detect_speech(track, &request.config, workers)?;
    if speech.is_empty() {
        return Err(format!(
            "The media {} carries no detectable speech at the requested sensitivity",
            source.display()
        ));
    }

    let matches = match_cues_with_config(&cues, &speech, &request.config)?;
    let pairs: Vec<Pair> = matches
        .iter()
        .enumerate()
        .filter_map(|(index, segment)| {
            segment.map(|segment| Pair {
                cue_index: index,
                cue_ms: cues[index].start_ms as f64,
                seg_ms: speech[segment].start_ms as f64,
            })
        })
        .collect();
    if pairs.is_empty() {
        return Err(if request.config.search_window_ms > 0.0 {
            format!(
                "No subtitle cue matched a detected speech segment within {} ms",
                request.config.search_window_ms
            )
        } else {
            "No subtitle cue matched a detected speech segment".to_string()
        });
    }
    // Enforce the maximum offset bound when configured (> 0.0).
    let widest = pairs
        .iter()
        .map(|pair| (pair.seg_ms - pair.cue_ms).abs())
        .fold(0.0f64, f64::max);
    if request.config.max_offset_ms > 0.0 && widest > request.config.max_offset_ms {
        return Err(format!(
            "The subtitle timing departs from the speech by {:.0} ms, beyond the {} ms bound",
            widest, request.config.max_offset_ms
        ));
    }

    let fit = fit_alignment(&pairs, &request.config)?;
    let assignment = cue_segment_assignment(cues.len(), &fit, &pairs);
    let aligned: Vec<Cue> = cues
        .iter()
        .enumerate()
        .map(|(index, cue)| transform_cue(cue, &fit.segments[assignment[index]]))
        .collect::<R<_>>()?;

    Ok(Analysis {
        source: source.to_path_buf(),
        workers: used,
        subtitles: request.subtitles.clone(),
        format,
        document,
        cues,
        segments: speech,
        matches,
        fit,
        assignment,
        aligned,
        media_fps,
    })
}

/// The segment index of every cue: a matched cue takes the segment of its
/// pair, and an unmatched cue takes the segment of its nearest matched
/// neighbour, so no cue is ever left behind. Computed in O(n) via two linear
/// sweeps (nearest matched cue to the left, then nearest matched cue to the
/// right).
fn cue_segment_assignment(cue_count: usize, fit: &AlignmentFit, pairs: &[Pair]) -> Vec<usize> {
    let mut matched: Vec<Option<usize>> = vec![None; cue_count];
    for (pair, segment_index) in pairs.iter().zip(pair_segments(&fit.segments)) {
        if pair.cue_index < cue_count {
            matched[pair.cue_index] = Some(segment_index);
        }
    }
    let mut nearest_left: Vec<Option<(usize, usize)>> = vec![None; cue_count];
    let mut last_left: Option<(usize, usize)> = None;
    for index in 0..cue_count {
        if let Some(seg) = matched[index] {
            last_left = Some((index, seg));
        }
        nearest_left[index] = last_left;
    }

    let mut assignment = vec![0usize; cue_count];
    let mut last_right: Option<(usize, usize)> = None;
    for index in (0..cue_count).rev() {
        if let Some(seg) = matched[index] {
            last_right = Some((index, seg));
            assignment[index] = seg;
        } else {
            assignment[index] = match (nearest_left[index], last_right) {
                (Some((left, left_seg)), Some((right, right_seg))) => {
                    if index - left <= right - index {
                        left_seg
                    } else {
                        right_seg
                    }
                }
                (Some((_, left_seg)), None) => left_seg,
                (None, Some((_, right_seg))) => right_seg,
                (None, None) => 0,
            };
        }
    }
    assignment
}

/// The confidence the match, degrees of freedom, and residual carry under
/// the request's runtime-configurable matched-cue coverage ratio and ITU-R
/// BT.1359-1 residual MAD thresholds.
///
/// - Fewer than two matched cues or zero remaining degrees of freedom
///   (`df = matched - fitted_parameters == 0`, where residual MAD is trivially
///   zero by construction) always reports `"low"`.
/// - `"high"` requires both the configured ratio and MAD thresholds AND
///   statistically sufficient matched cues (`matched >= 5`, exact one-sided
///   binomial chance rejection `2^-5 = 0.03125 < α = 0.05` per Fisher 1925,
///   with `degrees_of_freedom >= 3`). Small samples (`2..=4` matched cues)
///   cap at `"medium"` even when residuals are zero.
fn confidence(
    matched: usize,
    cue_count: usize,
    residual_mad_ms: f64,
    degrees_of_freedom: usize,
    config: &Config,
) -> &'static str {
    // Statistical minimum: >= 2 pairs and df >= 1; cue_count > 0 avoids 0/0.
    if matched < 2 || cue_count == 0 || degrees_of_freedom == 0 {
        return "low";
    }
    let ratio = matched as f64 / cue_count as f64;
    if matched >= HIGH_CONFIDENCE_MIN_MATCHED
        && degrees_of_freedom >= HIGH_CONFIDENCE_MIN_DF
        && ratio >= config.high_confidence_ratio
        && residual_mad_ms <= config.high_confidence_mad_ms
    {
        "high"
    } else if ratio >= config.medium_confidence_ratio
        && residual_mad_ms <= config.medium_confidence_mad_ms
    {
        "medium"
    } else {
        "low"
    }
}

/// The preview rows of one analysis: every cue with its original and proposed
/// timing, with no fixed truncation.
fn preview_rows(analysis: &Analysis, assignment: &[usize]) -> Vec<Value> {
    analysis
        .cues
        .iter()
        .zip(analysis.aligned.iter())
        .enumerate()
        .map(|(index, (cue, aligned))| {
            json!({
                "index": index + 1,
                "start_ms": cue.start_ms,
                "end_ms": cue.end_ms,
                "new_start_ms": aligned.start_ms,
                "new_end_ms": aligned.end_ms,
                "matched": analysis.matches[index].is_some(),
                "segment": assignment.get(index).copied(),
            })
        })
        .collect()
}

/// The analysis document of one source, before any write.
///
/// Returns every detected speech segment in `speech_segment_list` and every
/// cue in `preview` without fixed truncation.
fn analysis_document(analysis: &Analysis, config: &Config) -> Value {
    let unmatched = analysis.cues.len() - analysis.fit.matched;
    json!({
        "action": null,
        "source": analysis.source.display().to_string(),
        "subtitles": analysis.subtitles.display().to_string(),
        "format": analysis.format,
        "speech_segments": analysis.segments.len(),
        "speech_segment_list": analysis.segments.iter().map(|segment| json!({
            "start_ms": segment.start_ms,
            "end_ms": segment.end_ms,
            "peak_db": segment.peak_db,
        })).collect::<Vec<_>>(),
        "cues": analysis.cues.len(),
        "matched": analysis.fit.matched,
        "unmatched": unmatched,
        "offset_ms": analysis.fit.offset_ms,
        "scale": analysis.fit.scale,
        "drift_detected": analysis.fit.drift_detected,
        "manual_offset_ms": analysis.fit.manual_offset_ms,
        "media_fps": analysis.media_fps,
        "segments": analysis.fit.segments.iter().map(|segment| json!({
            "first_cue": segment.first_cue + 1,
            "last_cue": segment.last_cue + 1,
            "offset_ms": segment.offset_ms,
            "scale": segment.scale,
            "pairs": segment.pairs,
        })).collect::<Vec<_>>(),
        "residual_ms": {
            "median": analysis.fit.residual_median_ms,
            "mad": analysis.fit.residual_mad_ms,
        },
        "confidence": confidence(
            analysis.fit.matched,
            analysis.cues.len(),
            analysis.fit.residual_mad_ms,
            analysis.fit.degrees_of_freedom,
            config,
        ),
        "preview": preview_rows(analysis, &analysis.assignment),
    })
}

// ---------------------------------------------------------------------------
// Path safety, collision detection, and writes
// ---------------------------------------------------------------------------

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Allocate a unique staging suffix so concurrent or same-stem writes never
/// share a staging path.
fn next_staging_tag() -> String {
    let seq = STAGING_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    format!("alignment-staging-{}-{seq}", std::process::id())
}

/// Normalize a path key for collision comparison (stripping Windows verbatim
/// prefixes and case-folding on Windows).
fn normalize_key_for_platform(path: PathBuf) -> String {
    let text = path.to_string_lossy().into_owned();
    #[cfg(windows)]
    {
        let stripped = text.strip_prefix(r"\\?\").unwrap_or(&text);
        stripped.replace('/', "\\").to_lowercase()
    }
    #[cfg(not(windows))]
    {
        text
    }
}

/// Resolve a path to a canonical form even when its leaf or parent directories
/// do not exist yet, handling `.`, `..`, relative paths, and symlinks along
/// every existing prefix.
fn resolve_path_for_identity(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let mut resolved = PathBuf::new();
    for component in abs.components() {
        match component {
            std::path::Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            std::path::Component::RootDir => resolved.push(component.as_os_str()),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if resolved.exists() {
                    if let Ok(canon) = std::fs::canonicalize(resolved.join("..")) {
                        resolved = canon;
                        continue;
                    }
                }
                resolved.pop();
            }
            std::path::Component::Normal(part) => {
                resolved.push(part);
                if let Ok(canon) = std::fs::canonicalize(&resolved) {
                    resolved = canon;
                }
            }
        }
    }
    resolved
}

/// Return every alias key identifying `path` on disk: its canonical-parent
/// directory entry path, its symlink-resolved target path, and on Unix its
/// `(dev, ino)` filesystem identity when the target exists (covering hard
/// links and bind mounts).
fn path_alias_keys(path: &Path) -> Vec<String> {
    let mut keys = Vec::with_capacity(3);
    let mut push_unique = |key: String| {
        if !keys.contains(&key) {
            keys.push(key);
        }
    };

    let entry_path = if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        let base = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        resolve_path_for_identity(base).join(name)
    } else {
        resolve_path_for_identity(path)
    };
    push_unique(normalize_key_for_platform(entry_path));

    let resolved_path = resolve_path_for_identity(path);
    push_unique(normalize_key_for_platform(resolved_path));

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let Ok(meta) = std::fs::metadata(path) {
            push_unique(format!("inode:{}:{}", meta.dev(), meta.ino()));
        }
    }
    keys
}

/// Build the lookup table of every input path alias (all sources and the
/// source subtitle file) mapped to a human-readable description.
fn input_path_aliases(request: &Request) -> BTreeMap<String, String> {
    let mut aliases = BTreeMap::new();
    let sub_label = format!("source subtitle {}", request.subtitles.display());
    for key in path_alias_keys(&request.subtitles) {
        aliases.entry(key).or_insert_with(|| sub_label.clone());
    }
    for source in &request.sources {
        let src_label = format!("source media {}", source.display());
        for key in path_alias_keys(source) {
            aliases.entry(key).or_insert_with(|| src_label.clone());
        }
    }
    aliases
}

/// Refuse any write whose destination aliases a source media or subtitle file.
fn refuse_input_overwrite(request: &Request, destination: &Path, role: &str) -> R<()> {
    let inputs = input_path_aliases(request);
    for key in path_alias_keys(destination) {
        if let Some(input_label) = inputs.get(&key) {
            return Err(format!(
                "The {role} {} would overwrite {input_label}; sources are never modified",
                destination.display()
            ));
        }
    }
    Ok(())
}

/// Render `request.name_template` for `source` and verify that it names one
/// single file rather than an empty string or path traversal.
fn rendered_template_name(request: &Request, source: &Path) -> R<String> {
    let stem = source
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("subtitles");
    let name = request.name_template.replace("{name}", stem);
    if name.is_empty() || name.contains('/') || name.contains('\\') || name == "." || name == ".." {
        return Err(format!(
            "The name_template renders {name:?} for {}, which is not one file name",
            source.display()
        ));
    }
    Ok(name)
}

/// The destination of one aligned subtitle file.
fn subtitle_destination_for(source: &Path, request: &Request) -> R<PathBuf> {
    let format = request
        .config
        .format
        .clone()
        .unwrap_or_else(|| destination_format(request, &request.subtitles));
    if let Some(output) = &request.output {
        return Ok(output.clone());
    }
    let directory = request
        .output_directory
        .as_ref()
        .ok_or_else(|| "the request carries no output_directory".to_string())?;
    let name = rendered_template_name(request, source)?;
    Ok(directory.join(format!("{name}.{format}")))
}

/// The format a destination's extension names, when it names a supported one.
fn destination_format(request: &Request, subtitles: &Path) -> String {
    if let Some(format) = &request.config.format {
        return format.clone();
    }
    let named = subtitles
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    match named.as_str() {
        "vtt" => "vtt".to_owned(),
        "ass" | "ssa" => "ass".to_owned(),
        "ttml" | "xml" | "dfxp" => "ttml".to_owned(),
        "scc" => "scc".to_owned(),
        "mcc" => "mcc".to_owned(),
        _ => "srt".to_owned(),
    }
}

/// Plan every destination in the batch and verify before writing anything
/// that:
/// 1. No output or report path aliases any input media or subtitle file.
/// 2. No two sources in a batch resolve to the same output path.
/// 3. The report path does not collide with any planned output path and does
///    not overwrite an existing file when `overwrite` is false.
fn plan_and_validate_paths(request: &Request) -> R<Vec<Option<PathBuf>>> {
    let inputs = input_path_aliases(request);
    let mut planned: Vec<Option<PathBuf>> = Vec::with_capacity(request.sources.len());
    let mut seen_outputs: BTreeMap<String, (usize, PathBuf)> = BTreeMap::new();
    let mut all_output_keys: BTreeSet<String> = BTreeSet::new();

    for (index, source) in request.sources.iter().enumerate() {
        let dest = match request.action.as_str() {
            "apply" => Some(subtitle_destination_for(source, request)?),
            "mux" => Some(media_destination_for(source, request)?),
            _ => None,
        };
        if let Some(path) = &dest {
            let role = if request.action == "mux" {
                "media_output"
            } else {
                "output"
            };
            let keys = path_alias_keys(path);
            for key in &keys {
                if let Some(input_label) = inputs.get(key) {
                    return Err(format!(
                        "The {role} {} would overwrite {input_label}; sources are never modified",
                        path.display()
                    ));
                }
                if let Some((prev_index, prev_path)) = seen_outputs.get(key) {
                    return Err(format!(
                        "Batch output collision: {} and {} both resolve to {} (previously {})",
                        request.sources[*prev_index].display(),
                        source.display(),
                        path.display(),
                        prev_path.display()
                    ));
                }
            }
            for key in keys {
                seen_outputs.insert(key.clone(), (index, path.clone()));
                all_output_keys.insert(key);
            }
        }
        planned.push(dest);
    }

    if let Some(report) = &request.report {
        let report_keys = path_alias_keys(report);
        for key in &report_keys {
            if let Some(input_label) = inputs.get(key) {
                return Err(format!(
                    "The report {} would overwrite {input_label}; sources are never modified",
                    report.display()
                ));
            }
            if all_output_keys.contains(key) {
                return Err(format!(
                    "The report {} collides with a planned output path",
                    report.display()
                ));
            }
        }
        if (report.exists() || report.symlink_metadata().is_ok()) && !request.overwrite {
            return Err(format!(
                "The report {} already exists; set overwrite to replace it",
                report.display()
            ));
        }
    }

    Ok(planned)
}

/// Write one aligned subtitle file, staging it and publishing it atomically.
/// The source subtitle file is never touched.
fn write_aligned_subtitle(analysis: &Analysis, request: &Request, destination: &Path) -> R<u64> {
    refuse_input_overwrite(request, destination, "output")?;
    if (destination.exists() || destination.symlink_metadata().is_ok()) && !request.overwrite {
        return Err(format!(
            "The output {} already exists; set overwrite to replace it",
            destination.display()
        ));
    }
    let format = request.config.format.clone().unwrap_or_else(|| {
        let named = destination
            .extension()
            .and_then(|value| value.to_str())
            .map(|value| value.to_ascii_lowercase())
            .unwrap_or_default();
        match named.as_str() {
            "srt" => "srt".to_owned(),
            "vtt" => "vtt".to_owned(),
            "ass" | "ssa" => "ass".to_owned(),
            "ttml" | "xml" | "dfxp" => "ttml".to_owned(),
            "scc" => "scc".to_owned(),
            "mcc" => "mcc".to_owned(),
            _ => analysis.format.to_owned(),
        }
    });
    let text = analysis
        .document
        .with_cues(&analysis.aligned)
        .render(&format)?;
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", destination.display()))?;
        }
    }
    let file_name = destination
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("subtitles");
    let staging = destination.with_file_name(format!(".{file_name}.{}", next_staging_tag()));
    std::fs::write(&staging, text.as_bytes())
        .map_err(|error| format!("Cannot stage {}: {error}", staging.display()))?;
    if let Err(error) = std::fs::rename(&staging, destination) {
        let _ = std::fs::remove_file(&staging);
        return Err(format!("Cannot publish {}: {error}", destination.display()));
    }
    let bytes = std::fs::metadata(destination)
        .map_err(|error| format!("Cannot stat {}: {error}", destination.display()))?
        .len();
    Ok(bytes)
}

/// The destination of one muxed media file.
fn media_destination_for(source: &Path, request: &Request) -> R<PathBuf> {
    if let Some(media_output) = &request.media_output {
        return Ok(media_output.clone());
    }
    let directory = request
        .output_directory
        .as_ref()
        .ok_or_else(|| "the request carries no output_directory".to_string())?;
    let name = rendered_template_name(request, source)?;
    let source_ext = source
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    let ext = match source_ext.as_str() {
        "mkv" => "mkv",
        "mov" => "mov",
        _ => "mp4",
    };
    Ok(directory.join(format!("{name}.{ext}")))
}

/// Write one new media file carrying the aligned subtitles as a timed-text
/// track, with the source's pictures and sound carried through. The source
/// media file is never touched.
fn write_muxed_media(
    analysis: &Analysis,
    request: &Request,
    destination: &Path,
    program: &MediaProgram,
) -> R<u64> {
    refuse_input_overwrite(request, destination, "media_output")?;
    let extension = destination
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(extension.as_str(), "mp4" | "mov" | "mkv") {
        return Err(format!(
            "The aligned subtitle mux writes MP4, MOV, or MKV; the media_output {} carries the {extension} extension",
            destination.display()
        ));
    }
    if (destination.exists() || destination.symlink_metadata().is_ok()) && !request.overwrite {
        return Err(format!(
            "The media output {} already exists; set overwrite to replace it",
            destination.display()
        ));
    }
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", destination.display()))?;
        }
    }
    let cues: Vec<(u64, u64, String)> = analysis
        .aligned
        .iter()
        .map(|cue| (cue.start_ms, cue.end_ms, cue.text.clone()))
        .collect();
    let name = match request.track {
        Some(track) => format!("Aligned {}", track + 1),
        None => "Aligned".to_owned(),
    };
    let stem = destination
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("subtitles");
    let staging = destination.with_file_name(format!(".{stem}.{}.{extension}", next_staging_tag()));
    if let Err(error) = audio_io::write_media_with_subtitles(&staging, program, &name, &cues, None)
    {
        let _ = std::fs::remove_file(&staging);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&staging, destination) {
        let _ = std::fs::remove_file(&staging);
        return Err(format!(
            "Cannot move the finished mux into {}: {error}",
            destination.display()
        ));
    }
    let bytes = std::fs::metadata(destination)
        .map_err(|error| format!("Cannot stat {}: {error}", destination.display()))?
        .len();
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Resolve an optional per-request `resource_mode` into a `BudgetPolicy`
/// without mutating global `memory_budget` state.
pub fn resolve_resource_policy(resource_mode: Option<ResourceMode>) -> BudgetPolicy {
    match resource_mode {
        Some(mode) => crate::memory_budget::system_policy_for(mode),
        None => crate::memory_budget::shared_system_policy(),
    }
}

thread_local! {
    static IN_ORDERED_WORK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct OrderedWorkGuard(bool);

impl OrderedWorkGuard {
    fn enter() -> Self {
        let prev = IN_ORDERED_WORK.with(|flag| flag.replace(true));
        Self(prev)
    }
}

impl Drop for OrderedWorkGuard {
    fn drop(&mut self) {
        IN_ORDERED_WORK.with(|flag| flag.set(self.0));
    }
}

/// Reserve one job per participating worker before sharing the rest of the
/// queue. Honors explicit worker counts above the shared pool width via a
/// dedicated `ConversionSchedule`, while keeping nested calls serial and
/// measuring actual participating OS threads.
fn ordered_work<T: Send + Sync>(
    count: usize,
    workers: usize,
    work: impl Fn(usize) -> T + Sync,
) -> (Vec<T>, usize) {
    if count == 0 {
        return (Vec::new(), 0);
    }
    // Exact partition invariant: at least 1 worker to execute work, and at most
    // `count` workers so no thread is spawned with zero work items.
    let desired = workers.max(1).min(count);
    if desired <= 1 || IN_ORDERED_WORK.with(std::cell::Cell::get) {
        let _guard = OrderedWorkGuard::enter();
        return ((0..count).map(work).collect(), 1);
    }
    let results: Vec<_> = (0..count).map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(desired);
    let dispatch = || {
        parallel_for_measured(desired, |mut index| {
            let _guard = OrderedWorkGuard::enter();
            while index < count {
                results[index].get_or_init(|| work(index));
                index = next.fetch_add(1, AtomicOrdering::Relaxed);
            }
        })
    };
    let used = if desired <= active_pool_threads(desired) {
        dispatch()
    } else {
        let io_bytes = memory_budget::shared_system_policy()
            .runtime_limits()
            .io_chunk_bytes;
        ConversionSchedule::new(desired, io_bytes).run(dispatch)
    };
    let ordered = results
        .into_iter()
        .map(|slot| slot.into_inner().expect("completed alignment work"))
        .collect();
    (ordered, used)
}

/// Parallelize across sources or, for a single source, across audio frames.
/// Never multiply the request's worker budget by the number of sources.
/// Explicit user-requested worker counts are honored without clamping per R16;
/// automatic YOLO uses all available CPU cores.
fn run_batch(
    request: &Request,
    destinations: &[Option<PathBuf>],
    policy: &BudgetPolicy,
) -> R<(Vec<Value>, usize)> {
    let limits = policy.runtime_limits();
    // At least 1 worker thread is required to execute the batch.
    let workers = match request.config.workers {
        0 if policy.mode.is_yolo() => limits.cpu_cores,
        0 => limits.parallel_encodes,
        requested => requested,
    }
    .max(1);
    if let [source] = request.sources.as_slice() {
        let (document, used) =
            process_source(request, source, destinations[0].as_deref(), workers)?;
        return Ok((vec![document], used));
    }
    if workers == 1 {
        let documents = request
            .sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                process_source(request, source, destinations[index].as_deref(), 1)
                    .map(|(document, _)| document)
            })
            .collect::<R<_>>()?;
        return Ok((documents, 1));
    }

    let (results, used) = ordered_work(request.sources.len(), workers, |index| {
        process_source(
            request,
            &request.sources[index],
            destinations[index].as_deref(),
            1,
        )
        .map(|(document, _)| document)
    });
    Ok((results.into_iter().collect::<R<_>>()?, used))
}

/// Align one source and, for the write actions, publish its output.
fn process_source(
    request: &Request,
    source: &Path,
    planned_destination: Option<&Path>,
    workers: usize,
) -> R<(Value, usize)> {
    let analysis = analyse_source(request, source, workers)?;
    let mut document = analysis_document(&analysis, &request.config);
    document["action"] = json!(request.action);

    match request.action.as_str() {
        "analyze" => {}
        "apply" => {
            let destination = match planned_destination {
                Some(path) => path.to_path_buf(),
                None => subtitle_destination_for(source, request)?,
            };
            let bytes = write_aligned_subtitle(&analysis, request, &destination)?;
            document["output"] = json!(destination.display().to_string());
            document["bytes"] = json!(bytes);
        }
        "mux" => {
            let destination = match planned_destination {
                Some(path) => path.to_path_buf(),
                None => media_destination_for(source, request)?,
            };
            let program = audio_io::read_media(source)?;
            let bytes = write_muxed_media(&analysis, request, &destination, &program)?;
            document["media_output"] = json!(destination.display().to_string());
            document["media_bytes"] = json!(bytes);
            document["subtitle_samples"] = json!(analysis.aligned.len());
        }
        other => {
            return Err(format!("Unknown subtitle_alignment action {other:?}"));
        }
    }
    Ok((document, analysis.workers))
}

/// The operation the command line, the RPC surface and the settings panel
/// all call.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let destinations = plan_and_validate_paths(&request)?;
    let policy = resolve_resource_policy(request.config.resource_mode);
    let _budget = memory_budget::enter_local_config(memory_budget::BudgetConfig {
        mode: policy.mode,
        ..memory_budget::effective_config()
    });
    let (documents, workers) = run_batch(&request, &destinations, &policy)?;

    let summary = json!({
        "action": request.action,
        "processed": documents.len(),
        "resource_mode": policy.mode.key(),
        "workers": workers,
        "vector_kernel": active_simd_kernel().label(),
        "files": documents,
    });
    if let Some(path) = &request.report {
        if let Err(report_err) = write_report(&request, path, &summary) {
            let written: Vec<&str> = documents
                .iter()
                .filter_map(|doc| {
                    doc.get("output")
                        .and_then(Value::as_str)
                        .or_else(|| doc.get("media_output").and_then(Value::as_str))
                })
                .collect();
            if written.is_empty() {
                return Err(report_err);
            }
            return Err(format!(
                "Aligned output preserved ({}), but writing requested report {} failed: {report_err}",
                written.join(", "),
                path.display()
            ));
        }
    }
    Ok(summary)
}

/// Write the operation report as pretty JSON via atomic staging, never
/// overwriting a source input or an existing file unless `overwrite` is set.
fn write_report(request: &Request, path: &Path, summary: &Value) -> R<()> {
    refuse_input_overwrite(request, path, "report")?;
    if (path.exists() || path.symlink_metadata().is_ok()) && !request.overwrite {
        return Err(format!(
            "The report {} already exists; set overwrite to replace it",
            path.display()
        ));
    }
    let text = serde_json::to_string_pretty(summary)
        .map_err(|error| format!("Cannot render the report: {error}"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
        }
    }
    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("report.json");
    let staging = path.with_file_name(format!(".{file_name}.{}", next_staging_tag()));
    std::fs::write(&staging, format!("{text}\n"))
        .map_err(|error| format!("Cannot stage the report: {error}"))?;
    if let Err(error) = std::fs::rename(&staging, path) {
        let _ = std::fs::remove_file(&staging);
        return Err(format!("Cannot publish the report: {error}"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The saved defaults
// ---------------------------------------------------------------------------

/// Check the saved defaults of the operation against the engine.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown subtitle_alignment saved default field {key:?}. It reads {}.",
                SAVED_DEFAULT_FIELDS.join(", ")
            ));
        }
    }
    config_of(&Value::Object(values.clone()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cue(start_ms: u64, end_ms: u64, text: &str) -> Cue {
        Cue::new(start_ms, end_ms, text)
    }

    fn pair(cue_index: usize, cue_ms: f64, seg_ms: f64) -> Pair {
        Pair {
            cue_index,
            cue_ms,
            seg_ms,
        }
    }

    fn speech(start_ms: u64, end_ms: u64) -> SpeechSegment {
        SpeechSegment {
            start_ms,
            end_ms,
            peak_db: -9.0,
        }
    }

    fn segment_fit(first_cue: usize, last_cue: usize, offset_ms: f64, scale: f64) -> SegmentFit {
        SegmentFit {
            first_cue,
            last_cue,
            offset_ms,
            scale,
            pairs: last_cue - first_cue + 1,
        }
    }

    /// A private scratch directory inside the lane's own temp tree.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-subtitle-alignment-unit-{}-{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch directory is created");
        dir
    }

    /// Synthesize realistic deterministic formant-structured voiced speech
    /// (Fant 1960 / Klatt 1980 source-filter vocal tract model: glottal pulse
    /// train at F0 ≈ 130 Hz plus mild aspiration noise passed through three
    /// Peterson & Barney 1952 vowel formants at 680, 1480, and 2580 Hz).
    fn fill_speech_span(samples: &mut [f32], rate: u32, start_sample: usize, rms_target: f64) {
        let fs = f64::from(rate);
        let biquad_coeffs = |freq_hz: f64, bw_hz: f64| -> (f64, f64, f64) {
            let r = (-std::f64::consts::PI * bw_hz / fs).exp();
            let a1 = -2.0 * r * (2.0 * std::f64::consts::PI * freq_hz / fs).cos();
            let a2 = r * r;
            let gain = 1.0 - r;
            (gain, a1, a2)
        };
        let formants = [
            biquad_coeffs(680.0, 90.0),
            biquad_coeffs(1_480.0, 130.0),
            biquad_coeffs(2_580.0, 180.0),
        ];
        let mut st = [(0.0f64, 0.0f64); 3];
        let mut phase = 0.0f64;
        let mut rng: u64 =
            0x9E37_79B9_7F4A_7C15u64 ^ (start_sample as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut sum_sq = 0.0f64;
        let mut raw = Vec::with_capacity(samples.len());
        for i in 0..samples.len() {
            let t = (start_sample + i) as f64 / fs;
            let f0 = 130.0 + 12.0 * (2.0 * std::f64::consts::PI * 3.5 * t).sin();
            phase += f0 / fs;
            let glottal = if phase >= 1.0 {
                phase -= 1.0;
                1.0
            } else if phase < 0.08 {
                -0.25
            } else {
                0.0
            };
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = (((rng >> 33) as f64) / ((1u64 << 31) as f64) - 0.5) * 0.25;
            let exc = glottal + noise;
            let mut y = 0.0f64;
            for (k, &(g, a1, a2)) in formants.iter().enumerate() {
                let (y1, y2) = st[k];
                let out = g * exc - a1 * y1 - a2 * y2;
                st[k] = (out, y1);
                y += out;
            }
            sum_sq += y * y;
            raw.push(y);
        }
        let rms = (sum_sq / (samples.len().max(1) as f64)).sqrt().max(1.0e-12);
        let scale = rms_target / rms;
        for (dst, val) in samples.iter_mut().zip(raw) {
            *dst = (val * scale).clamp(-0.99, 0.99) as f32;
        }
    }

    /// Two formant-synthesized voiced speech bursts separated by digital
    /// silence. Each burst lasts 200 ms and starts on a 20 ms frame boundary.
    fn burst_audio() -> Vec<f32> {
        let rate = 48_000u32;
        let mut samples = vec![0.0f32; rate as usize * 4];
        for (start_ms, end_ms) in [(1_000u64, 1_200u64), (2_200u64, 2_400u64)] {
            let first = (start_ms * u64::from(rate) / 1_000) as usize;
            let last = (end_ms * u64::from(rate) / 1_000) as usize;
            fill_speech_span(&mut samples[first..last], rate, first, 0.35);
        }
        samples
    }

    fn burst_program() -> MediaProgram {
        MediaProgram::audio_only(vec![Soundtrack::new(48_000, 1, burst_audio())])
    }

    fn srt_text() -> String {
        "1\n00:00:01,000 --> 00:00:01,200\nHello there\n\n2\n00:00:02,200 --> 00:00:02,400\nGeneral Kenobi\n\n"
            .to_string()
    }

    /// One media/subtitle fixture pair: the bursts sit exactly on the cue starts.
    fn fixture(name: &str) -> (PathBuf, PathBuf) {
        let dir = scratch(name);
        let media = dir.join("movie.wav");
        audio_io::write_media(&media, &burst_program(), None, 0)
            .expect("the fixture media is written");
        let subtitles = dir.join("movie.srt");
        std::fs::write(&subtitles, srt_text()).expect("the fixture subtitle is written");
        (media, subtitles)
    }

    #[test]
    fn the_default_configuration_passes_validation() {
        let config = config_of(&json!({})).expect("the empty request validates");
        assert_eq!(config.offset_ms, 0.0);
        assert!(config.detect_drift);
        assert_eq!(config.min_drift_scale, 0.0);
        assert_eq!(config.max_drift_scale, 0.0);
        assert_eq!(config.drift_threshold, 0.001);
        assert!(config.detect_segments);
        assert_eq!(config.segment_gap_ms, 508.0);
        assert_eq!(config.min_segment_cues, 2);
        assert_eq!(config.max_offset_ms, 0.0);
        assert_eq!(config.search_window_ms, 0.0);
        assert_eq!(config.max_candidates_per_cue, 0);
        assert_eq!(config.offset_pair_budget, 0);
        assert_eq!(config.offset_sample_cues, 0);
        assert_eq!(config.max_offset_peaks, 0);
        assert_eq!(config.passage_offset_peaks, 0);
        assert_eq!(config.max_piecewise_peaks, 0);
        assert_eq!(config.frame_ms, 20.0);
        assert_eq!(config.speech_margin_db, 10.0);
        assert_eq!(config.attack_ms, 30.0);
        assert_eq!(config.min_speech_ms, 60.0);
        assert_eq!(config.min_gap_ms, 200.0);
        assert_eq!(config.high_confidence_ratio, 0.75);
        assert_eq!(config.high_confidence_mad_ms, 45.0);
        assert_eq!(config.medium_confidence_ratio, 0.5);
        assert_eq!(config.medium_confidence_mad_ms, 90.0);
        assert!(config.format.is_none());
    }

    #[test]
    fn the_config_reader_tolerates_unknown_keys_because_the_request_gate_refuses_them() {
        // The engine refuses unknown fields at the request gate; the tuning
        // reader itself reads only the fields it knows and keeps its defaults
        // for everything else.
        let config = config_of(&json!({ "subtitle": 1 })).expect("the unknown key is ignored");
        assert_eq!(config.offset_ms, 0.0);
        assert!(config.detect_drift);
        let error = request_of(&json!({
            "source": "movie.wav",
            "subtitles": "movie.srt",
            "subtitle": 1,
        }))
        .expect_err("the request gate refuses the unknown field");
        assert!(
            error.contains("Unknown subtitle_alignment field"),
            "{error}"
        );
    }

    #[test]
    fn out_of_range_and_malformed_tuning_is_refused() {
        assert!(config_of(&json!({ "min_gap_ms": 0 })).is_err());
        assert!(config_of(&json!({ "min_gap_ms": -1 })).is_err());
        assert!(config_of(&json!({ "min_speech_ms": 0 })).is_err());
        assert!(config_of(&json!({ "min_speech_ms": -0.5 })).is_err());
        assert!(config_of(&json!({ "min_segment_cues": 0 })).is_err());
        assert!(config_of(&json!({ "min_segment_cues": 1e30 })).is_err());
        assert!(config_of(&json!({ "max_offset_ms": -1 })).is_err());
        assert!(config_of(&json!({ "search_window_ms": -1 })).is_err());
        assert!(config_of(&json!({ "attack_ms": 0 })).is_err());
        assert!(config_of(&json!({ "attack_ms": -0.1 })).is_err());
        assert!(config_of(&json!({ "attack_ms": "short" })).is_err());
        assert!(config_of(&json!({ "frame_ms": 0 })).is_err());
        assert!(config_of(&json!({ "frame_ms": -0.5 })).is_err());
        assert!(config_of(&json!({ "segment_gap_ms": 0.5 })).is_err());
        assert!(config_of(&json!({ "speech_margin_db": "loud" })).is_err());
        assert!(config_of(&json!({ "source_fps": 0.0 })).is_err());
        assert!(config_of(&json!({ "target_fps": -24.0 })).is_err());
        assert!(config_of(&json!({ "min_drift_scale": -0.1 })).is_err());
        assert!(config_of(&json!({ "max_drift_scale": -1.0 })).is_err());
        assert!(config_of(&json!({ "min_drift_scale": 1.3, "max_drift_scale": 1.1 })).is_err());
        // Zero explicitly requests an uncapped lower or upper drift bound.
        assert!(config_of(&json!({ "min_drift_scale": 0.0, "max_drift_scale": 0.0 })).is_ok());
        assert!(config_of(&json!({ "min_drift_scale": 0.0, "max_drift_scale": 2.5 })).is_ok());
        assert!(config_of(&json!({ "min_drift_scale": 0.4, "max_drift_scale": 0.0 })).is_ok());
        assert!(config_of(&json!({ "drift_threshold": -0.001 })).is_err());
        assert!(config_of(&json!({ "high_confidence_ratio": -0.1 })).is_err());
        assert!(config_of(&json!({ "high_confidence_ratio": 1.1 })).is_err());
        assert!(config_of(&json!({ "medium_confidence_ratio": -0.1 })).is_err());
        assert!(config_of(&json!({ "medium_confidence_ratio": 1.1 })).is_err());
        assert!(config_of(
            &json!({ "high_confidence_ratio": 0.5, "medium_confidence_ratio": 0.6 })
        )
        .is_err());
        assert!(config_of(&json!({ "high_confidence_mad_ms": -1.0 })).is_err());
        assert!(config_of(&json!({ "medium_confidence_mad_ms": -1.0 })).is_err());
        assert!(config_of(
            &json!({ "high_confidence_mad_ms": 300.0, "medium_confidence_mad_ms": 250.0 })
        )
        .is_err());
        assert!(config_of(&json!({ "format": "bogus" })).is_err());
        assert!(config_of(&json!({ "offset_ms": "later" })).is_err());
        assert!(config_of(&json!({ "detect_drift": "yes" })).is_err());

        // Non-arbitrary bounds: sub-1 fps, high-speed fps, fractional frames/durations, and uncapped zero bounds validate.
        let wide = config_of(&json!({
            "source_fps": 0.5,
            "target_fps": 2_000.0,
            "frame_ms": 0.5,
            "min_speech_ms": 62.5,
            "min_gap_ms": 200.5,
            "max_offset_ms": 0,
            "search_window_ms": 0,
            "speech_margin_db": 80.0,
            "min_drift_scale": 0.25,
            "max_drift_scale": 4.0,
            "drift_threshold": 0.0,
            "high_confidence_mad_ms": 500.0,
            "medium_confidence_mad_ms": 2_000.0,
        }))
        .expect("wide physical and fractional parameters validate without arbitrary clamps");
        assert_eq!(wide.source_fps, Some(0.5));
        assert_eq!(wide.target_fps, Some(2_000.0));
        assert_eq!(wide.frame_ms, 0.5);
        assert_eq!(wide.min_speech_ms, 62.5);
        assert_eq!(wide.min_gap_ms, 200.5);
        assert_eq!(wide.max_offset_ms, 0.0);
        assert_eq!(wide.search_window_ms, 0.0);
        assert_eq!(wide.speech_margin_db, 80.0);
        assert_eq!(wide.min_drift_scale, 0.25);
        assert_eq!(wide.max_drift_scale, 4.0);
        assert_eq!(wide.drift_threshold, 0.0);
    }

    #[test]
    fn the_format_sniffer_names_every_supported_format() {
        assert_eq!(
            sniff_format("1\n00:00:01,000 --> 00:00:01,200\nHi\n"),
            "srt"
        );
        assert_eq!(
            sniff_format("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHi\n"),
            "vtt"
        );
        assert_eq!(sniff_format("[Script Info]\nTitle: t\n"), "ass");
        assert_eq!(
            sniff_format("<?xml version=\"1.0\"?>\n<tt xmlns=\"x\"/>\n"),
            "ttml"
        );
        assert_eq!(
            sniff_format("Scenarist_SCC V1.0\n\n99:99:99:99\tHello\n"),
            "scc"
        );
        assert_eq!(sniff_format("File Format=MacCaption_MCC\n{}"), "mcc");
        assert_eq!(sniff_format("   [Events]\nFormat: Marked, Start\n"), "ass");
        let long_ass = format!("; {}\n[Script Info]\nTitle: long\n", "x".repeat(700));
        assert_eq!(sniff_format(&long_ass), "ass");
    }

    #[test]
    fn the_series_statistics_hold() {
        assert_eq!(median(&[]), 0.0);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(median_absolute_deviation(&[1.0, 1.0, 1.0]), 0.0);
        assert_eq!(median_absolute_deviation(&[0.0, 10.0, 20.0]), 10.0);
    }

    #[test]
    fn the_robust_fit_recovers_scale_and_offset() {
        let pairs: Vec<Pair> = (0..6)
            .map(|index| {
                pair(
                    index,
                    index as f64 * 1_000.0,
                    index as f64 * 1_000.0 * 1.001 + 100.0,
                )
            })
            .collect();
        let (scale, offset) = robust_linear_fit(&pairs, 20.0).expect("the fit converges");
        assert!((scale - 1.001).abs() < 1.0e-6, "scale {scale}");
        assert!((offset - 100.0).abs() < 1.0e-6, "offset {offset}");
    }

    #[test]
    fn the_robust_fit_refuses_thin_and_flat_data() {
        let pairs: Vec<Pair> = (0..6)
            .map(|index| pair(index, index as f64 * 1_000.0, index as f64 * 1_000.0))
            .collect();
        assert!(robust_linear_fit(&pairs[..2], 20.0).is_none());
        let flat: Vec<Pair> = (0..4)
            .map(|index| pair(index, 5_000.0, 5_000.0 + index as f64))
            .collect();
        assert!(robust_linear_fit(&flat, 20.0).is_none());
    }

    #[test]
    fn the_robust_fit_survives_an_outlier() {
        let mut pairs: Vec<Pair> = (0..6)
            .map(|index| {
                pair(
                    index,
                    index as f64 * 1_000.0,
                    index as f64 * 1_000.0 * 1.001 + 100.0,
                )
            })
            .collect();
        pairs[3].seg_ms += 5_000.0;
        let (scale, offset) = robust_linear_fit(&pairs, 20.0).expect("the fit survives");
        assert!((scale - 1.001).abs() < 1.0e-6, "scale {scale}");
        assert!((offset - 100.0).abs() < 1.0e-6, "offset {offset}");
    }

    #[test]
    fn cues_match_the_closest_onset_in_order() {
        let cues = vec![
            cue(1_000, 1_200, "a"),
            cue(2_200, 2_400, "b"),
            cue(9_000, 9_200, "c"),
        ];
        let segments = vec![speech(1_000, 1_200), speech(2_200, 2_400)];
        let matches = match_cues(&cues, &segments, 500.0);
        assert_eq!(matches, vec![Some(0), Some(1), None]);
    }

    #[test]
    fn no_two_cues_take_the_same_onset() {
        let cues = vec![cue(1_000, 1_200, "a"), cue(1_050, 1_250, "b")];
        let segments = vec![speech(1_000, 1_200)];
        let matches = match_cues(&cues, &segments, 500.0);
        assert_eq!(matches, vec![Some(0), None]);
    }

    #[test]
    fn a_constant_offset_is_recovered() {
        let pairs: Vec<Pair> = (0..5)
            .map(|index| {
                pair(
                    index,
                    index as f64 * 1_000.0,
                    index as f64 * 1_000.0 + 1_234.0,
                )
            })
            .collect();
        let config = config_of(&json!({})).expect("the configuration validates");
        let fit = fit_alignment(&pairs, &config).expect("the fit runs");
        assert!((fit.offset_ms - 1_234.0).abs() < 1.0e-6);
        assert_eq!(fit.scale, 1.0);
        assert!(!fit.drift_detected);
        assert_eq!(fit.matched, 5);
        assert_eq!(fit.segments.len(), 1);
        assert!((fit.segments[0].offset_ms - 1_234.0).abs() < 1.0e-6);
        assert!(fit.residual_median_ms.abs() < 1.0e-6);
        assert!(fit.residual_mad_ms.abs() < 1.0e-6);
    }

    #[test]
    fn framerate_drift_is_detected_and_fitted() {
        // The detector calls a scale above half a percent drift, so the
        // fixture drifts one percent: a 24 fps authoring rate played at 25.
        let pairs: Vec<Pair> = (0..10)
            .map(|index| {
                pair(
                    index,
                    index as f64 * 1_000.0,
                    index as f64 * 1_000.0 * 1.01 + 100.0,
                )
            })
            .collect();
        let config = config_of(&json!({})).expect("the configuration validates");
        let fit = fit_alignment(&pairs, &config).expect("the fit runs");
        assert!((fit.scale - 1.01).abs() < 1.0e-6, "scale {}", fit.scale);
        assert!(fit.drift_detected);
        assert!((fit.offset_ms - 100.0).abs() < 1.0e-6);
    }

    #[test]
    fn explicit_frame_rates_fix_the_scale() {
        let pairs: Vec<Pair> = (0..6)
            .map(|index| {
                pair(
                    index,
                    index as f64 * 1_000.0,
                    index as f64 * 1_000.0 * 0.96 + 77.0,
                )
            })
            .collect();
        let config = config_of(&json!({ "source_fps": 24.0, "target_fps": 25.0 }))
            .expect("the configuration validates");
        let fit = fit_alignment(&pairs, &config).expect("the fit runs");
        assert_eq!(fit.scale, 24.0 / 25.0);
        assert!(fit.drift_detected);
        assert!((fit.offset_ms - 77.0).abs() < 1.0e-6);
    }

    #[test]
    fn a_manual_offset_shifts_every_segment() {
        let pairs: Vec<Pair> = (0..5)
            .map(|index| {
                pair(
                    index,
                    index as f64 * 1_000.0,
                    index as f64 * 1_000.0 + 1_234.0,
                )
            })
            .collect();
        let config =
            config_of(&json!({ "offset_ms": 250.0 })).expect("the configuration validates");
        let fit = fit_alignment(&pairs, &config).expect("the fit runs");
        assert_eq!(fit.manual_offset_ms, 250.0);
        assert!((fit.segments[0].offset_ms - 1_484.0).abs() < 1.0e-6);
    }

    #[test]
    fn a_residual_step_splits_the_timeline() {
        let mut pairs: Vec<Pair> = Vec::new();
        for index in 0..8usize {
            let cue_ms = index as f64 * 1_000.0;
            let seg_ms = if index < 4 { cue_ms } else { cue_ms + 5_000.0 };
            pairs.push(pair(index, cue_ms, seg_ms));
        }
        let config = config_of(&json!({})).expect("the configuration validates");
        let fit = fit_alignment(&pairs, &config).expect("the fit runs");
        assert_eq!(fit.segments.len(), 2, "the step splits the timeline");
        assert!((fit.segments[0].offset_ms).abs() < 1.0e-6);
        assert!((fit.segments[1].offset_ms - 5_000.0).abs() < 1.0e-6);
        assert_eq!(fit.segments[0].pairs, 4);
        assert_eq!(fit.segments[1].pairs, 4);
    }

    #[test]
    fn segmentation_stops_at_the_requested_minimum_on_both_sides() {
        let pairs: Vec<_> = (0..64)
            .map(|index| {
                let cue_ms = index as f64 * 2_000.0;
                pair(index, cue_ms, cue_ms + (index / 2) as f64 * 1_000.0)
            })
            .collect();
        let mut config = config_of(&json!({"detect_drift": false, "offset_ms": 20})).unwrap();
        let fit = fit_alignment(&pairs, &config).unwrap();
        assert_eq!(fit.segments.len(), 32);
        for (index, segment) in fit.segments.iter().enumerate() {
            assert_eq!(segment.pairs, 2);
            assert_eq!(
                (segment.first_cue, segment.last_cue),
                (index * 2, index * 2 + 1)
            );
            assert_eq!(segment.offset_ms, index as f64 * 1_000.0 + 20.0);
        }
        assert_eq!(fit.residual_median_ms, -20.0);
        assert_eq!(fit.residual_mad_ms, 0.0);
        config.detect_segments = false;
        assert_eq!(fit_alignment(&pairs, &config).unwrap().segments.len(), 1);
        config.detect_segments = true;
        config.min_segment_cues = usize::MAX;
        assert_eq!(fit_alignment(&pairs, &config).unwrap().segments.len(), 1);
    }

    #[test]
    fn an_empty_match_is_an_error() {
        let config = config_of(&json!({})).expect("the configuration validates");
        let error = fit_alignment(&[], &config).expect_err("an empty match fails");
        assert!(
            error.contains("no subtitle cue matched a detected speech segment"),
            "{error}"
        );
    }

    #[test]
    fn the_transform_applies_scale_and_offset() {
        let segment = segment_fit(0, 0, 500.0, 1.001);
        let moved = transform_cue(&cue(1_000, 1_200, "line"), &segment).expect("valid transform");
        assert_eq!(moved.start_ms, 1_501);
        assert_eq!(moved.end_ms, 1_701);
        assert_eq!(moved.text, "line");
        let clamped = transform_cue(
            &cue(1_000, 1_200, "line"),
            &segment_fit(0, 0, -2_000.0, 1.0),
        )
        .expect("clamped transform");
        assert_eq!(clamped.start_ms, 0);
        assert_eq!(clamped.end_ms, 1);
    }

    #[test]
    fn confidence_reads_the_match_ratio_sample_size_and_itu_bt1359_residual() {
        let defaults = Config::default();
        // High confidence requires >= 5 matched cues (2^-5 < 0.05, Fisher 1925), df >= 3,
        // coverage >= 0.75 (Q3), and MAD <= 45 ms (ITU-R BT.1359-1 detectability).
        assert_eq!(confidence(10, 10, 10.0, 8, &defaults), "high");
        assert_eq!(confidence(5, 5, 45.0, 3, &defaults), "high");
        assert_eq!(confidence(3, 4, 0.0, 2, &defaults), "medium");
        // Two or four exact matches NEVER report "high" confidence (insufficient sample size).
        assert_eq!(confidence(2, 2, 0.0, 1, &defaults), "medium");
        assert_eq!(confidence(4, 4, 0.0, 3, &defaults), "medium");
        // ITU-R BT.1359-1 detectability (45 ms) vs acceptability (90 ms) boundary.
        assert_eq!(confidence(10, 10, 45.1, 8, &defaults), "medium");
        assert_eq!(confidence(10, 10, 90.0, 8, &defaults), "medium");
        assert_eq!(confidence(10, 10, 90.1, 8, &defaults), "low");
        // Hampel (1971) / Donoho & Huber (1983) 0.50 breakdown-point ratio boundary.
        assert_eq!(confidence(50, 100, 90.0, 48, &defaults), "medium");
        assert_eq!(confidence(49, 100, 90.0, 47, &defaults), "low");
        // Upper quartile 0.75 ratio boundary for "high".
        assert_eq!(confidence(75, 100, 45.0, 73, &defaults), "high");
        assert_eq!(confidence(74, 100, 45.0, 72, &defaults), "medium");
        assert_eq!(confidence(3, 10, 1_000.0, 1, &defaults), "low");
        assert_eq!(confidence(1, 1, 0.0, 0, &defaults), "low");
        assert_eq!(confidence(1, 1, 0.0, 1, &defaults), "low");
        assert_eq!(confidence(2, 2, 0.0, 0, &defaults), "low");
        assert_eq!(confidence(0, 0, 0.0, 0, &defaults), "low");

        // Runtime-configurable thresholds reclassify the exact same alignment metrics.
        let strict = config_of(&json!({
            "high_confidence_ratio": 0.95,
            "high_confidence_mad_ms": 5.0,
            "medium_confidence_ratio": 0.8,
            "medium_confidence_mad_ms": 20.0,
        }))
        .expect("strict confidence thresholds validate");
        assert_eq!(confidence(9, 10, 10.0, 7, &defaults), "high");
        assert_eq!(confidence(9, 10, 10.0, 7, &strict), "medium");
        assert_eq!(confidence(7, 10, 25.0, 5, &defaults), "medium");
        assert_eq!(confidence(7, 10, 25.0, 5, &strict), "low");

        let relaxed = config_of(&json!({
            "high_confidence_ratio": 0.5,
            "high_confidence_mad_ms": 300.0,
            "medium_confidence_ratio": 0.25,
            "medium_confidence_mad_ms": 600.0,
        }))
        .expect("relaxed confidence thresholds validate");
        assert_eq!(confidence(5, 10, 200.0, 3, &defaults), "low");
        assert_eq!(confidence(5, 10, 200.0, 3, &relaxed), "high");
    }

    #[test]
    fn speech_segment_list_and_preview_return_every_entry_without_truncation() {
        let dir = scratch("no-truncation-75");
        let rate = 8_000u32;
        let segment_count = 75usize;
        // 75 bursts spaced every 600 ms (200 ms burst + 400 ms silence = 46 s total).
        let total_ms = (segment_count as u64 + 1) * 600;
        let mut samples = vec![0.0f32; (total_ms * u64::from(rate) / 1_000) as usize];
        let mut srt = String::new();
        for i in 0..segment_count {
            let start_ms = (i as u64 + 1) * 600;
            let end_ms = start_ms + 200;
            let first = (start_ms * u64::from(rate) / 1_000) as usize;
            let last = (end_ms * u64::from(rate) / 1_000) as usize;
            fill_speech_span(&mut samples[first..last], rate, first, 0.35);
            let cue_start = start_ms + 40;
            let cue_end = end_ms + 40;
            let fmt_ms = |ms: u64| {
                format!(
                    "{:02}:{:02}:{:02},{:03}",
                    ms / 3_600_000,
                    ms / 60_000 % 60,
                    ms / 1_000 % 60,
                    ms % 1_000
                )
            };
            srt.push_str(&format!(
                "{}\n{} --> {}\nCue {}\n\n",
                i + 1,
                fmt_ms(cue_start),
                fmt_ms(cue_end),
                i + 1
            ));
        }
        let media = dir.join("many_bursts.wav");
        let program = MediaProgram::audio_only(vec![Soundtrack::new(rate, 1, samples)]);
        audio_io::write_media(&media, &program, None, 0).expect("many_bursts.wav writes");
        let subtitles = dir.join("many_bursts.srt");
        std::fs::write(&subtitles, srt).expect("many_bursts.srt writes");

        let summary = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("75-segment analysis succeeds");
        let file = &summary["files"][0];
        assert_eq!(file["speech_segments"], json!(segment_count));
        let seg_list = file["speech_segment_list"]
            .as_array()
            .expect("speech_segment_list is an array");
        assert_eq!(
            seg_list.len(),
            segment_count,
            "every speech segment must be returned without truncating at 64"
        );
        let preview = file["preview"].as_array().expect("preview is an array");
        assert_eq!(
            preview.len(),
            segment_count,
            "every cue preview must be returned without truncating at 12"
        );
        assert_eq!(preview[segment_count - 1]["index"], json!(segment_count));
    }

    #[test]
    fn default_uncapped_drift_recovers_wide_and_bt709_rates_while_explicit_bounds_restrict() {
        let cue_starts = [
            1_000u64, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000, 8_000, 9_000, 10_000,
        ];
        let cues: Vec<Cue> = cue_starts
            .iter()
            .enumerate()
            .map(|(i, &t)| cue(t, t + 220, &format!("Wide {i}")))
            .collect();

        // With default uncapped drift bounds (0.0..0.0), automatic matching and fitting recover
        // 1.35x, 60/24 = 2.5x, and 24/60 = 0.4x (ITU-R BT.709 rates) without manual widening.
        for target_scale in [0.4f64, 1.35, 2.5] {
            let segments: Vec<SpeechSegment> = cue_starts
                .iter()
                .map(|&t| {
                    let onset = (t as f64 * target_scale + 200.0).round() as u64;
                    speech(onset, onset + 220)
                })
                .collect();
            let default_cfg = config_of(&json!({ "detect_segments": false }))
                .expect("default uncapped drift config validates");
            let matches = match_cues_with_config(&cues, &segments, &default_cfg)
                .expect("default uncapped drift matches");
            let pairs = pairs_from_matches(&cues, &segments, &matches);
            assert_eq!(
                pairs.len(),
                cues.len(),
                "all cues match at default uncapped scale {target_scale}"
            );
            let fit = fit_alignment(&pairs, &default_cfg).expect("default uncapped drift fit");
            assert!(fit.drift_detected);
            assert!(
                (fit.scale - target_scale).abs() <= 0.002,
                "expected scale {target_scale}, got {}",
                fit.scale
            );
            assert!(
                (fit.offset_ms - 200.0).abs() <= 5.0,
                "expected offset 200, got {}",
                fit.offset_ms
            );
        }

        // Explicit narrow drift bounds excluding 1.35x still restrict fit_piece when requested.
        let wide_segments: Vec<SpeechSegment> = cue_starts
            .iter()
            .map(|&t| {
                let onset = (t as f64 * 1.35 + 200.0).round() as u64;
                speech(onset, onset + 220)
            })
            .collect();
        let wide_pairs: Vec<Pair> = cue_starts
            .iter()
            .zip(wide_segments.iter())
            .enumerate()
            .map(|(i, (&t, seg))| pair(i, t as f64, seg.start_ms as f64))
            .collect();
        let narrow_cfg = config_of(&json!({
            "min_drift_scale": 0.95,
            "max_drift_scale": 1.05,
            "detect_segments": false,
        }))
        .expect("narrow drift config validates");
        let narrow_fit = fit_alignment(&wide_pairs, &narrow_cfg).expect("narrow fit falls back");
        assert_eq!(narrow_fit.scale, 1.0);
        assert!(!narrow_fit.drift_detected);

        // drift_threshold defaults to 0.001 (NTSC 1001/1000 - 1), so 0.05% is below default
        // while raising or lowering drift_threshold reclassifies 0.05% and 0.1% cleanly.
        let small_pairs: Vec<Pair> = (0..8)
            .map(|i| {
                let x = (i as f64 + 1.0) * 10_000.0;
                pair(i, x, x * 1.0005 + 50.0)
            })
            .collect();
        let default_fit = fit_alignment(&small_pairs, &Config::default()).expect("default fit");
        assert!((default_fit.scale - 1.0005).abs() < 1e-6);
        assert!(
            !default_fit.drift_detected,
            "0.05% drift is below default 0.1% NTSC drift_threshold"
        );
        let sensitive_cfg = config_of(&json!({ "drift_threshold": 0.0002 })).unwrap();
        let sensitive_fit = fit_alignment(&small_pairs, &sensitive_cfg).expect("sensitive fit");
        assert!(
            sensitive_fit.drift_detected,
            "0.05% drift exceeds configured 0.02% drift_threshold"
        );
    }

    #[test]
    fn single_matched_cue_reports_low_confidence() {
        let dir = scratch("single-cue-confidence");
        let media = dir.join("single.wav");
        audio_io::write_media(&media, &burst_program(), None, 0)
            .expect("the fixture media is written");
        let subtitles = dir.join("single.srt");
        std::fs::write(
            &subtitles,
            "1\n00:00:01,000 --> 00:00:01,200\nSingle cue only\n\n",
        )
        .expect("the single-cue subtitle is written");
        let summary = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("single-cue analysis succeeds");
        let file = &summary["files"][0];
        assert_eq!(file["cues"], json!(1));
        assert_eq!(file["matched"], json!(1));
        assert_eq!(file["residual_ms"]["mad"], json!(0.0));
        assert_eq!(file["confidence"], json!("low"));
    }

    #[test]
    fn speech_segments_are_found_between_silences() {
        let config = config_of(&json!({})).expect("the configuration validates");
        let audio = Soundtrack::new(48_000, 1, burst_audio());
        let (segments, _) = detect_speech(&audio, &config, 2).expect("speech detection succeeds");
        assert_eq!(segments.len(), 2, "both bursts are detected");
        assert!((segments[0].start_ms as i64 - 1_000).abs() <= 20);
        assert!((segments[1].start_ms as i64 - 2_200).abs() <= 20);
        assert!(segments[0].peak_db < -6.0 && segments[0].peak_db > -12.0);
        for samples in [vec![], vec![0.0f32; 48_000]] {
            let silent = Soundtrack::new(48_000, 1, samples);
            assert!(detect_speech(&silent, &config, 2)
                .expect("silent detection succeeds")
                .0
                .is_empty());
        }
    }

    #[test]
    fn worker_count_matches_threads_running_ordered_jobs_and_nested_fallback() {
        let (jobs, used) = ordered_work(11, 3, |index| {
            let (_, nested) = ordered_work(5, 3, |i| i);
            (index, std::thread::current().id(), nested)
        });
        let threads: std::collections::HashSet<_> = jobs.iter().map(|job| job.1).collect();
        assert_eq!(threads.len(), used);
        assert_eq!(used, 3);
        for (index, job) in jobs.iter().enumerate() {
            assert_eq!(job.0, index);
            assert_eq!(job.2, 1);
        }
    }

    #[test]
    fn yolo_explicit_worker_request_above_cpu_cores_is_honored_without_clamping() {
        let (media, subtitles) = fixture("yolo-workers");
        let cores = memory_budget::host_cpu_cores();
        let requested = cores + 2;

        let serial = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "workers": 1,
        }))
        .expect("serial analysis succeeds");

        let yolo_auto = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "resource_mode": "yolo",
        }))
        .expect("YOLO auto analysis succeeds");
        assert_eq!(yolo_auto["resource_mode"], json!("yolo"));
        assert_eq!(yolo_auto["workers"], json!(cores));
        assert_eq!(yolo_auto["files"], serial["files"]);

        let yolo_explicit = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "resource_mode": "yolo",
            "workers": requested,
        }))
        .expect("YOLO explicit worker count above cpu_cores succeeds");
        assert_eq!(yolo_explicit["resource_mode"], json!("yolo"));
        assert_eq!(yolo_explicit["workers"], json!(requested));
        assert_eq!(yolo_explicit["files"], serial["files"]);
    }

    #[test]
    fn frame_energy_and_speech_are_identical_across_worker_boundaries() {
        let mut samples = burst_audio();
        samples.extend_from_slice(&[0.9; 100]);
        let mono = Soundtrack::new(48_000, 1, samples.clone());
        let stereo = Soundtrack::from_channels(48_000, vec![samples.clone(), samples]);
        let config = Config::default();
        let (levels, serial) = frame_levels(&mono, config.frame_ms, 1);
        assert_eq!(serial, 1);
        assert_eq!(levels.len(), 200);
        let (parallel, used) = frame_levels(&stereo, config.frame_ms, 7);
        assert_eq!(levels, parallel);
        assert!((memory_budget::host_cpu_cores().min(2)..=7).contains(&used));
        let (speech, participants) =
            detect_speech(&stereo, &config, 7).expect("parallel stereo detection succeeds");
        assert_eq!(participants, used);
        assert_eq!(
            speech,
            detect_speech(&mono, &config, 1)
                .expect("serial mono detection succeeds")
                .0
        );
        assert_eq!(frame_levels(&mono, f64::MAX, 7), (Vec::new(), 0));
    }

    #[test]
    fn pure_tones_dual_tones_am_tones_and_dc_are_rejected_as_non_speech() {
        let rate = 48_000u32;
        let config = Config::default();

        // 1. 440 Hz sine bursts separated by silence (must NOT be detected as speech).
        let mut sine_bursts = vec![0.0f32; rate as usize * 4];
        for (start_ms, end_ms) in [(1_000u64, 1_300u64), (2_200u64, 2_500u64)] {
            let first = (start_ms * u64::from(rate) / 1_000) as usize;
            let last = (end_ms * u64::from(rate) / 1_000) as usize;
            for (i, s) in sine_bursts[first..last].iter_mut().enumerate() {
                let t = (first + i) as f64 / f64::from(rate);
                *s = (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * 0.5;
            }
        }
        assert!(
            detect_speech(&Soundtrack::new(rate, 1, sine_bursts), &config, 2)
                .unwrap()
                .0
                .is_empty(),
            "440 Hz sine bursts must be rejected as non-speech"
        );

        // 2. Continuous 1000 Hz pure sine wave.
        let cont_sine: Vec<f32> = (0..rate as usize * 2)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                (2.0 * std::f64::consts::PI * 1_000.0 * t).sin() as f32 * 0.4
            })
            .collect();
        assert!(
            detect_speech(&Soundtrack::new(rate, 1, cont_sine), &config, 2)
                .unwrap()
                .0
                .is_empty(),
            "continuous pure sine wave must be rejected as non-speech"
        );

        // 3. Amplitude-modulated 300 Hz single tone.
        let am_tone: Vec<f32> = (0..rate as usize * 3)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                let env = 0.25 + 0.19 * (0.5 + 0.5 * (2.0 * std::f64::consts::PI * 2.0 * t).sin());
                ((2.0 * std::f64::consts::PI * 300.0 * t).sin() * env) as f32
            })
            .collect();
        assert!(
            detect_speech(&Soundtrack::new(rate, 1, am_tone), &config, 2)
                .unwrap()
                .0
                .is_empty(),
            "AM-modulated single tone must be rejected as non-speech"
        );

        // 4. DTMF dual-tone bursts (697 Hz + 1209 Hz).
        let mut dtmf = vec![0.0f32; rate as usize * 3];
        for (start_ms, end_ms) in [(500u64, 900u64), (1_500u64, 1_900u64)] {
            let first = (start_ms * u64::from(rate) / 1_000) as usize;
            let last = (end_ms * u64::from(rate) / 1_000) as usize;
            for (i, s) in dtmf[first..last].iter_mut().enumerate() {
                let t = (first + i) as f64 / f64::from(rate);
                *s = (((2.0 * std::f64::consts::PI * 697.0 * t).sin()
                    + (2.0 * std::f64::consts::PI * 1_209.0 * t).sin())
                    * 0.25) as f32;
            }
        }
        assert!(
            detect_speech(&Soundtrack::new(rate, 1, dtmf), &config, 2)
                .unwrap()
                .0
                .is_empty(),
            "DTMF dual-tone bursts must be rejected as non-speech"
        );

        // 5. DC step pulses.
        let mut dc_pulses = vec![0.0f32; rate as usize * 3];
        dc_pulses[24_000..48_000].fill(0.4);
        dc_pulses[72_000..96_000].fill(0.4);
        assert!(
            detect_speech(&Soundtrack::new(rate, 1, dc_pulses), &config, 2)
                .unwrap()
                .0
                .is_empty(),
            "DC step pulses must be rejected as non-speech"
        );

        // 6. Speech preceded by a 440 Hz calibration tone detects ONLY the speech.
        let mut beep_and_speech = vec![0.0f32; rate as usize * 4];
        for i in (rate as usize / 2)..(rate as usize) {
            let t = i as f64 / f64::from(rate);
            beep_and_speech[i] = (2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32 * 0.5;
        }
        let sp_first = rate as usize * 2;
        let sp_last = rate as usize * 2 + (rate as usize / 2);
        fill_speech_span(
            &mut beep_and_speech[sp_first..sp_last],
            rate,
            sp_first,
            0.35,
        );
        let (detected, _) =
            detect_speech(&Soundtrack::new(rate, 1, beep_and_speech), &config, 2).unwrap();
        assert_eq!(
            detected.len(),
            1,
            "440 Hz beep ignored, speech kept: {detected:?}"
        );
        assert!((detected[0].start_ms as i64 - 2_000).abs() <= 20);
    }

    #[test]
    fn attack_uses_consecutive_frames_and_rounds_fractional_durations_up() {
        let rate = 8_000u32;
        let mut samples = vec![0.0f32; (rate as usize * 300) / 1_000];
        let b1_start = (20 * rate as usize) / 1_000;
        let b1_end = (40 * rate as usize) / 1_000;
        let b2_start = (80 * rate as usize) / 1_000;
        let b2_end = (120 * rate as usize) / 1_000;
        fill_speech_span(&mut samples[b1_start..b1_end], rate, b1_start, 0.35);
        fill_speech_span(&mut samples[b2_start..b2_end], rate, b2_start, 0.35);
        let track = Soundtrack::new(rate, 1, samples);
        let mut config = config_of(&json!({
            "attack_ms": 20, "min_speech_ms": 20, "min_gap_ms": 20,
        }))
        .unwrap();
        let (both, _) = detect_speech(&track, &config, 3).expect("attack detection succeeds");
        assert_eq!(both.len(), 2);
        assert_eq!(both[0].start_ms, 20);
        config.attack_ms = 20.5;
        assert_eq!(
            detect_speech(&track, &config, 3)
                .expect("fractional attack detection succeeds")
                .0,
            both[1..]
        );
        config.attack_ms = 40.5;
        assert!(detect_speech(&track, &config, 3)
            .expect("long attack detection succeeds")
            .0
            .is_empty());
    }

    #[test]
    fn the_request_reader_defaults_and_validates() {
        let request = request_of(&json!({
            "source": "movie.wav",
            "subtitles": "movie.srt",
        }))
        .expect("the minimal request validates");
        assert_eq!(request.action, "analyze");
        assert_eq!(request.name_template, "{name}");
        assert!(!request.overwrite);
        assert_eq!(request.sources.len(), 1);

        let error = request_of(&json!({
            "action": "guess",
            "source": "movie.wav",
            "subtitles": "movie.srt",
        }))
        .expect_err("an unknown action is refused");
        assert!(
            error.contains("Unknown subtitle_alignment action"),
            "{error}"
        );

        let error = request_of(&json!({ "source": "movie.wav" }))
            .expect_err("a request without subtitles is refused");
        assert!(error.contains("no subtitle file"), "{error}");

        let error = request_of(&json!({ "subtitles": "movie.srt" }))
            .expect_err("a request without a source is refused");
        assert!(error.contains("no source"), "{error}");

        let error = request_of(&json!({
            "action": "apply",
            "source": "movie.wav",
            "subtitles": "movie.srt",
        }))
        .expect_err("apply without a destination is refused");
        assert!(error.contains("output"), "{error}");

        let error = request_of(&json!({
            "action": "mux",
            "source": "movie.wav",
            "subtitles": "movie.srt",
        }))
        .expect_err("mux without a media output is refused");
        assert!(error.contains("media_output"), "{error}");

        let error = request_of(&json!({
            "action": "apply",
            "source": "movie.wav",
            "subtitles": "movie.srt",
            "output": "one.srt",
            "output_directory": "out",
        }))
        .expect_err("output and output_directory conflict");
        assert!(
            error.contains("both output and output_directory"),
            "{error}"
        );

        let error = request_of(&json!({
            "source": "movie.wav",
            "subtitles": "movie.srt",
            "nonsense": 1,
        }))
        .expect_err("an unknown field is refused");
        assert!(
            error.contains("Unknown subtitle_alignment field"),
            "{error}"
        );

        let error = request_of(&json!({
            "sources": [1, 2],
            "subtitles": "movie.srt",
        }))
        .expect_err("a sources entry that is not a path is refused");
        assert!(error.contains("not a path"), "{error}");
    }

    #[test]
    fn the_saved_defaults_pass_the_engine() {
        let saved = serde_json::from_str::<Map<String, Value>>(
            r#"{"offset_ms":0,"detect_drift":true,"min_drift_scale":0,"max_drift_scale":0,"drift_threshold":0.001,"detect_segments":true,"segment_gap_ms":508,"min_segment_cues":2,"max_offset_ms":0,"search_window_ms":0,"max_candidates_per_cue":0,"offset_pair_budget":0,"offset_sample_cues":0,"max_offset_peaks":0,"passage_offset_peaks":0,"max_piecewise_peaks":0,"frame_ms":20,"speech_margin_db":10,"attack_ms":30,"min_speech_ms":60,"min_gap_ms":200,"high_confidence_ratio":0.75,"high_confidence_mad_ms":45,"medium_confidence_ratio":0.5,"medium_confidence_mad_ms":90,"format":"auto","name_template":"{name}"}"#,
        )
        .expect("the registry default parses");
        validate_defaults(&saved).expect("the registry default validates");

        let mut unknown = saved.clone();
        unknown.insert("nonsense".into(), json!(1));
        let error = validate_defaults(&unknown).expect_err("an unknown saved field is refused");
        assert!(
            error.contains("Unknown subtitle_alignment saved default field"),
            "{error}"
        );

        let mut invalid = saved;
        invalid.insert("min_gap_ms".into(), json!(0));
        assert!(validate_defaults(&invalid).is_err());
    }

    #[test]
    fn the_ass_document_keeps_its_header_when_cues_are_replaced() {
        let mut document = AssDocument::default();
        document.event_format = vec![
            "Layer".into(),
            "Start".into(),
            "End".into(),
            "Style".into(),
            "Name".into(),
            "Text".into(),
        ];
        document.events.push(AssEvent {
            kind: "Dialogue".into(),
            format: document.event_format.clone(),
            fields: vec![
                "0".into(),
                "0:00:01.00".into(),
                "0:00:02.00".into(),
                "Default".into(),
                String::new(),
                "Old line".into(),
            ],
        });
        document.events.push(AssEvent {
            kind: "Comment".into(),
            format: document.event_format.clone(),
            fields: vec!["Kept comment".into()],
        });
        let out = ass_with_cues(&document, &[cue(1_500, 2_500, "New line")]);
        assert_eq!(out.events.len(), 2);
        assert_eq!(out.events[0].fields[1], format_ass_time(1_500));
        assert_eq!(out.events[0].fields[2], format_ass_time(2_500));
        assert_eq!(out.events[0].fields[5], "New line");
        assert_eq!(out.events[1].kind, "Comment");
        assert_eq!(out.events[1].fields[0], "Kept comment");
    }

    #[test]
    fn the_text_formats_round_trip_through_their_parsers() {
        let cues = vec![
            cue(1_000, 2_000, "Hello"),
            cue(5_000, 6_000, "World, again"),
        ];
        let srt = write_srt(&cues);
        assert_eq!(parse_srt(&srt).expect("the SRT parses"), cues);
        let vtt = write_vtt(&cues);
        assert_eq!(parse_vtt(&vtt).expect("the WebVTT parses"), cues);
        // TTML, SCC, and MCC parsers hand back cues with identifiers the
        // source cues did not carry, so those formats compare timing and
        // text, which is what the round trip must keep. SCC and MCC
        // quantize timing to 29.97 fps frames, so they allow one frame of
        // rounding; TTML keeps millisecond precision.
        let same_timings = |reparsed: &[Cue], expected: &[Cue], tolerance_ms: u64| {
            assert_eq!(reparsed.len(), expected.len());
            for (reparsed, original) in reparsed.iter().zip(expected) {
                assert!(
                    (reparsed.start_ms as i64 - original.start_ms as i64).abs()
                        <= tolerance_ms as i64
                );
                assert!(
                    (reparsed.end_ms as i64 - original.end_ms as i64).abs() <= tolerance_ms as i64
                );
                assert_eq!(reparsed.text, original.text);
            }
        };
        let ttml = write_ttml(&cues);
        same_timings(&parse_ttml(&ttml).expect("the TTML parses"), &cues, 0);
        let scc = try_write_scc(&cues).expect("the SCC renders");
        same_timings(&parse_scc(&scc).expect("the SCC parses"), &cues, 34);
        let mcc = try_write_mcc(&cues).expect("the MCC renders");
        same_timings(&parse_mcc(&mcc).expect("the MCC parses"), &cues, 34);
    }

    #[test]
    fn a_document_converts_between_its_formats() {
        let cues = vec![cue(1_000, 2_000, "Hello")];
        let ass = Document::Srt(cues.clone())
            .render("ass")
            .expect("ASS renders");
        assert!(ass.contains("[Events]"));
        assert!(ass.contains("Dialogue:"));
        let converted = Document::Ass(AssDocument::from_cues(&cues, "Default"))
            .render("srt")
            .expect("the SRT renders");
        assert_eq!(parse_srt(&converted).expect("the SRT parses"), cues);
        let replaced = Document::Srt(cues)
            .with_cues(&[cue(3_000, 4_000, "Moved")])
            .render("srt")
            .expect("the SRT renders");
        let moved = parse_srt(&replaced).expect("the SRT parses");
        assert_eq!(moved[0].start_ms, 3_000);
        assert_eq!(moved[0].text, "Moved");
    }

    #[test]
    fn a_full_run_aligns_writes_and_leaves_the_sources_alone() {
        let (media, subtitles) = fixture("full-run");
        let media_before = std::fs::read(&media).expect("the media reads");
        let subtitles_before = std::fs::read(&subtitles).expect("the subtitles read");

        let summary = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("the analysis runs");
        assert_eq!(summary["action"], json!("analyze"));
        assert_eq!(summary["processed"], json!(1));
        let file = &summary["files"][0];
        assert_eq!(file["cues"], json!(2));
        assert_eq!(file["matched"], json!(2));
        assert_eq!(file["unmatched"], json!(0));
        assert_eq!(file["confidence"], json!("medium"));
        assert!(file["offset_ms"].as_f64().expect("the offset reads").abs() < 1.0);
        assert_eq!(file["speech_segments"], json!(2));
        assert!(file["preview"].as_array().expect("the preview reads").len() <= 12);

        let aligned = media.with_file_name("aligned.srt");
        let applied = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": aligned.display().to_string(),
        }))
        .expect("the apply runs");
        assert!(aligned.exists(), "the aligned file is written");
        assert!(applied["files"][0]["output"]
            .as_str()
            .expect("the output path reads")
            .ends_with("aligned.srt"));
        let written = parse_srt(&std::fs::read_to_string(&aligned).expect("the output reads"))
            .expect("the aligned SRT parses");
        assert_eq!(written.len(), 2);
        assert_eq!(written[0].text, "Hello there");
        assert!((written[0].start_ms as i64 - 1_000).abs() <= 25);
        assert!((written[1].start_ms as i64 - 2_200).abs() <= 25);

        let muxed = media.with_file_name("aligned.mp4");
        let muxed_result = operation(&json!({
            "action": "mux",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "media_output": muxed.display().to_string(),
        }))
        .expect("the mux runs");
        assert!(muxed.exists(), "the muxed media is written");
        assert_eq!(muxed_result["files"][0]["subtitle_samples"], json!(2));
        let program = audio_io::read_media(&muxed).expect("the muxed media reads back");
        assert!(!program.audio.is_empty(), "the muxed media keeps its audio");

        assert_eq!(
            std::fs::read(&media).expect("the media reads"),
            media_before,
            "the source media is untouched"
        );
        assert_eq!(
            std::fs::read(&subtitles).expect("the subtitles read"),
            subtitles_before,
            "the source subtitles are untouched"
        );
    }

    #[test]
    fn an_existing_output_is_refused_without_overwrite() {
        let (media, subtitles) = fixture("overwrite");
        let output = media.with_file_name("aligned.srt");
        std::fs::write(&output, "stale\n").expect("the stale output is written");
        let error = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": output.display().to_string(),
        }))
        .expect_err("the stale output is refused");
        assert!(error.contains("already exists"), "{error}");
        operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": output.display().to_string(),
            "overwrite": true,
        }))
        .expect("overwrite replaces it");
        let text = std::fs::read_to_string(&output).expect("the output reads");
        assert!(text.contains("Hello there"), "{text}");
    }

    #[test]
    fn the_format_override_and_name_template_choose_the_destination() {
        let (media, subtitles) = fixture("destination");
        let directory = media
            .parent()
            .expect("the fixture has a parent")
            .to_path_buf();
        let summary = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output_directory": directory.display().to_string(),
            "name_template": "{name}_aligned",
            "format": "vtt",
        }))
        .expect("the apply runs");
        let written = directory.join("movie_aligned.vtt");
        assert!(written.exists(), "the templated destination is written");
        let text = std::fs::read_to_string(&written).expect("the output reads");
        assert!(text.starts_with("WEBVTT"), "{text}");
        assert!(summary["files"][0]["output"]
            .as_str()
            .expect("the output path reads")
            .contains("movie_aligned.vtt"));

        let muxed = operation(&json!({
            "action": "mux",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output_directory": directory.display().to_string(),
            "name_template": "{name}_aligned",
        }))
        .expect("the mux runs");
        assert!(directory.join("movie_aligned.mp4").exists());
        assert!(muxed["files"][0]["media_output"]
            .as_str()
            .expect("the media output reads")
            .contains("movie_aligned.mp4"));
    }

    #[test]
    fn the_mux_writes_matroska_with_aligned_utf8_subtitles_and_refuses_unsupported_containers() {
        let (media, subtitles) = fixture("mux-container");
        let mkv_output = media.with_file_name("aligned.mkv");
        let result = operation(&json!({
            "action": "mux",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "media_output": mkv_output.display().to_string(),
        }))
        .expect("MKV mux writes timed-text subtitles");
        assert!(mkv_output.exists(), "the MKV output is written");
        assert_eq!(result["files"][0]["subtitle_samples"], json!(2));
        let bytes = std::fs::read(&mkv_output).expect("MKV bytes read");
        assert_eq!(&bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);

        let detail = crate::media_pipeline::containers::probe_matroska_detail(&mkv_output)
            .expect("MKV detail probes");
        assert_eq!(detail.audio_tracks, 1);
        assert_eq!(detail.subtitles, 1);

        let demuxed =
            crate::media_pipeline::mkv::read_mkv_media(&mkv_output).expect("MKV demuxes cleanly");
        let sub_track = demuxed
            .tracks
            .iter()
            .find(|track| track.track_type == 17)
            .expect("MKV carries a subtitle track");
        assert_eq!(sub_track.codec_id, "S_TEXT/UTF8");
        let sub_blocks: Vec<_> = demuxed
            .blocks
            .iter()
            .filter(|blk| blk.track_number == sub_track.track_number)
            .collect();
        assert_eq!(sub_blocks.len(), 2);
        assert_eq!(
            std::str::from_utf8(&sub_blocks[0].data).unwrap(),
            "Hello there"
        );
        assert!((sub_blocks[0].pts_ms as i64 - 1_000).abs() <= 25);
        assert!(sub_blocks[0].duration_ms.unwrap_or(0) >= 180);
        assert_eq!(
            std::str::from_utf8(&sub_blocks[1].data).unwrap(),
            "General Kenobi"
        );
        assert!((sub_blocks[1].pts_ms as i64 - 2_200).abs() <= 25);

        let reloaded = audio_io::read_media(&mkv_output).expect("MKV audio reads back");
        assert_eq!(reloaded.audio.len(), 1);

        // Unsupported non-container extension is refused cleanly.
        let wav_output = media.with_file_name("aligned.wav");
        let error = operation(&json!({
            "action": "mux",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "media_output": wav_output.display().to_string(),
        }))
        .expect_err("WAV refuses the timed text track");
        assert!(error.contains("MP4, MOV, or MKV"), "{error}");
        assert!(!wav_output.exists());
    }

    #[test]
    fn configurable_search_parameters_lift_legacy_caps_and_validate() {
        let cfg = config_of(&json!({
            "max_candidates_per_cue": 0,
            "offset_pair_budget": 0,
            "offset_sample_cues": 0,
            "max_offset_peaks": 0,
            "passage_offset_peaks": 0,
            "max_piecewise_peaks": 0,
        }))
        .expect("uncapped search settings validate");
        assert_eq!(cfg.max_candidates_per_cue, 0);
        assert_eq!(cfg.offset_pair_budget, 0);
        assert_eq!(cfg.offset_sample_cues, 0);
        assert_eq!(cfg.max_offset_peaks, 0);
        assert_eq!(cfg.passage_offset_peaks, 0);
        assert_eq!(cfg.max_piecewise_peaks, 0);

        let high = config_of(&json!({
            "max_candidates_per_cue": 1_000_000,
            "offset_pair_budget": 10_000_000,
            "offset_sample_cues": 100_000,
            "max_offset_peaks": 500,
            "passage_offset_peaks": 100,
            "max_piecewise_peaks": 250,
        }))
        .expect("large search settings are never artificially capped");
        assert_eq!(high.max_candidates_per_cue, 1_000_000);
        assert_eq!(high.offset_pair_budget, 10_000_000);
        assert_eq!(high.offset_sample_cues, 100_000);
        assert_eq!(high.max_offset_peaks, 500);
        assert_eq!(high.passage_offset_peaks, 100);
        assert_eq!(high.max_piecewise_peaks, 250);

        for key in [
            "max_candidates_per_cue",
            "offset_pair_budget",
            "offset_sample_cues",
            "max_offset_peaks",
            "passage_offset_peaks",
            "max_piecewise_peaks",
        ] {
            assert!(
                config_of(&json!({ key: -1 })).is_err(),
                "{key} rejects negative"
            );
            assert!(
                config_of(&json!({ key: 1.5 })).is_err(),
                "{key} rejects fraction"
            );
            let mut saved = Map::new();
            saved.insert(key.into(), json!(0));
            validate_defaults(&saved).expect("saved default validates");
        }

        // 1. max_candidates_per_cue = 0 evaluates beyond the old hardcoded 16-candidate cap.
        // 22 closely-spaced segments sit inside a 1000 ms radius around cue[20] at 1_000 ms.
        let segments: Vec<SpeechSegment> = (0..22u64)
            .map(|i| speech(1_000 + i * 25, 1_000 + i * 25 + 20))
            .collect();
        let cues: Vec<Cue> = (0..22u64)
            .map(|i| cue(1_000 + i * 25, 1_000 + i * 25 + 20, &format!("C{i}")))
            .collect();
        // Force a constant target at 1_000 ms so segments 0..16 are closest to target while
        // segments 16..22 are farther from target and were previously discarded when capped at 16.
        let uncapped = match_around_targets(&cues, &segments, 5_000.0, 2_000.0, 0, |_| 1_000.0)
            .expect("uncapped DP succeeds");
        let uncapped_matched = uncapped.iter().filter(|m| m.is_some()).count();
        let capped = match_around_targets(&cues, &segments, 5_000.0, 2_000.0, 16, |_| 1_000.0)
            .expect("capped DP succeeds");
        let capped_matched = capped.iter().filter(|m| m.is_some()).count();
        assert_eq!(uncapped_matched, 22, "uncapped DP matches all 22 segments");
        assert_eq!(
            capped_matched, 16,
            "explicit cap of 16 limits DP to 16 segments"
        );

        // 2. max_offset_peaks = 0 discovers more than the old hardcoded 10 global peaks.
        let mut peak_cues = Vec::new();
        let mut peak_segs = Vec::new();
        for cluster in 0..14u64 {
            let offset = cluster * 800;
            let base = 20_000 + cluster * 20_000;
            for j in 0..3u64 {
                let t = base + j * 1_500;
                peak_cues.push(cue(t, t + 200, "p"));
                peak_segs.push(speech(t + offset, t + offset + 200));
            }
        }
        let all_idx: Vec<usize> = (0..peak_cues.len()).collect();
        let uncapped_peaks = find_offset_peaks(
            &peak_cues, &all_idx, &peak_segs, 1.0, 30_000.0, 20.0, 200.0, 0, 0, 0,
        )
        .expect("uncapped peak search succeeds");
        let capped_peaks = find_offset_peaks(
            &peak_cues, &all_idx, &peak_segs, 1.0, 30_000.0, 20.0, 200.0, 0, 0, 10,
        )
        .expect("capped peak search succeeds");
        assert!(
            uncapped_peaks.len() >= 14,
            "uncapped peak search discovers all 14 clusters, got {}",
            uncapped_peaks.len()
        );
        assert_eq!(capped_peaks.len(), 10);

        // 3. max_piecewise_peaks = 0 allows > 8 piecewise offset passages without truncation.
        let mut pw_cues = Vec::new();
        let mut pw_segs = Vec::new();
        for p in 0..10u64 {
            let offset = p * 2_000;
            let base = 2_000 + p * 6_000;
            for j in 0..3u64 {
                let t = base + j * 1_000;
                pw_cues.push(cue(t, t + 200, "seg"));
                pw_segs.push(speech(t + offset, t + offset + 200));
            }
        }
        let pw_cfg = Config {
            detect_drift: false,
            detect_segments: true,
            max_offset_peaks: 0,
            passage_offset_peaks: 0,
            max_piecewise_peaks: 0,
            max_candidates_per_cue: 0,
            ..Config::default()
        };
        let pw_matches = match_cues_with_config(&pw_cues, &pw_segs, &pw_cfg)
            .expect("10-passage matching succeeds");
        let pw_pairs = pairs_from_matches(&pw_cues, &pw_segs, &pw_matches);
        assert_eq!(pw_pairs.len(), 30);
        let pw_fit = fit_alignment(&pw_pairs, &pw_cfg).expect("10-passage fit succeeds");
        assert_eq!(pw_fit.segments.len(), 10);
    }

    #[test]
    fn a_batch_of_sources_is_processed_in_source_order() {
        let dir = scratch("batch");
        let first = dir.join("first.wav");
        let second = dir.join("second.wav");
        audio_io::write_media(&first, &burst_program(), None, 0)
            .expect("the first media is written");
        audio_io::write_media(&second, &burst_program(), None, 0)
            .expect("the second media is written");
        let subtitles = dir.join("movie.srt");
        std::fs::write(&subtitles, srt_text()).expect("the subtitles are written");
        let summary = operation(&json!({
            "action": "analyze",
            "sources": [first.display().to_string(), second.display().to_string()],
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("the batch runs");
        assert_eq!(summary["processed"], json!(2));
        assert_eq!(summary["workers"], memory_budget::host_cpu_cores().min(2));
        let files = summary["files"].as_array().expect("the files read");
        assert_eq!(files.len(), 2);
        assert!(files[0]["source"]
            .as_str()
            .expect("the first source reads")
            .ends_with("first.wav"));
        assert!(files[1]["source"]
            .as_str()
            .expect("the second source reads")
            .ends_with("second.wav"));
        assert_eq!(files[0]["matched"], json!(2));
        assert_eq!(files[1]["matched"], json!(2));
    }

    #[test]
    fn the_report_file_carries_the_summary() {
        let (media, subtitles) = fixture("report");
        let report = media
            .parent()
            .expect("the fixture has a parent")
            .join("reports")
            .join("alignment.json");
        operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "report": report.display().to_string(),
        }))
        .expect("the analysis runs");
        let text = std::fs::read_to_string(&report).expect("the report is written");
        let summary: Value = serde_json::from_str(&text).expect("the report parses");
        assert_eq!(summary["action"], json!("analyze"));
        assert_eq!(summary["processed"], json!(1));
    }

    #[test]
    fn a_source_without_speech_fails_the_alignment() {
        let dir = scratch("no-speech");
        let quiet = dir.join("quiet.wav");
        let silent =
            MediaProgram::audio_only(vec![Soundtrack::new(48_000, 1, vec![0.0f32; 48_000 * 3])]);
        audio_io::write_media(&quiet, &silent, None, 0).expect("the quiet media is written");
        let subtitles = dir.join("movie.srt");
        std::fs::write(&subtitles, srt_text()).expect("the subtitles are written");
        let error = operation(&json!({
            "action": "analyze",
            "source": quiet.display().to_string(),
            "subtitles": subtitles.display().to_string(),
        }))
        .expect_err("a silent source matches nothing");
        assert!(error.contains("carries no detectable speech"), "{error}");
    }

    #[test]
    fn resource_mode_auto_maps_to_active_policy() {
        for raw in ["", "auto", " AUTO "] {
            let config =
                config_of(&json!({ "resource_mode": raw })).expect("auto resource_mode validates");
            assert!(config.resource_mode.is_none(), "expected None for {raw:?}");
        }
        assert_eq!(
            config_of(&json!({ "resource_mode": "standard" }))
                .unwrap()
                .resource_mode,
            Some(ResourceMode::Standard)
        );
        assert_eq!(
            config_of(&json!({ "resource_mode": "performance" }))
                .unwrap()
                .resource_mode,
            Some(ResourceMode::Performance)
        );
        assert_eq!(
            config_of(&json!({ "resource_mode": "yolo" }))
                .unwrap()
                .resource_mode,
            Some(ResourceMode::Yolo)
        );
        assert!(config_of(&json!({ "resource_mode": "bogus" })).is_err());

        for mode in ["auto", "standard", "performance", "yolo"] {
            let mut saved = Map::new();
            saved.insert("resource_mode".into(), json!(mode));
            validate_defaults(&saved)
                .unwrap_or_else(|e| panic!("saved resource_mode {mode:?} should validate: {e}"));
        }

        let (media, subtitles) = fixture("resource-mode-auto");
        let summary = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "resource_mode": "auto",
        }))
        .expect("operation with resource_mode auto succeeds");
        assert_eq!(
            summary["resource_mode"],
            json!(memory_budget::shared_system_policy().mode.key())
        );
        assert_eq!(summary["files"][0]["matched"], json!(2));
    }

    #[test]
    fn dense_speech_with_large_offset_locks_onto_true_global_offset() {
        // Irregular dense speech bursts spaced 450..950 ms apart.
        let onsets = [
            600u64, 1_150, 1_800, 2_350, 3_100, 3_620, 4_450, 5_020, 5_900, 6_450, 7_350, 8_100,
            8_720, 9_650, 10_200, 11_150, 11_800, 12_520,
        ];
        let segments: Vec<SpeechSegment> = onsets
            .iter()
            .enumerate()
            .map(|(i, &start)| speech(start, start + 220 + (i as u64 % 3) * 80))
            .collect();
        // Subtitles correspond to bursts 5..14, shifted earlier by 2,500 ms
        // (more than 3x the inter-speech spacing, so greedy locks onto earlier bursts).
        let true_offset = 2_500i64;
        let cues: Vec<Cue> = (5..14)
            .map(|i| {
                let start = (onsets[i] as i64 - true_offset) as u64;
                let dur = 220 + (i as u64 % 3) * 80;
                cue(start, start + dur, &format!("Cue {i}"))
            })
            .collect();

        // Confirm naive greedy indeed locks onto wrong neighboring bursts here.
        let greedy = match_cues_greedy(&cues, &segments, 30_000.0);
        assert_ne!(
            greedy,
            (5..14).map(Some).collect::<Vec<_>>(),
            "fixture must exercise greedy neighbor-locking"
        );

        let config = Config::default();
        let matches =
            match_cues_with_config(&cues, &segments, &config).expect("dense matching succeeds");
        assert_eq!(matches, (5..14).map(Some).collect::<Vec<_>>());
        let pairs = pairs_from_matches(&cues, &segments, &matches);
        let fit = fit_alignment(&pairs, &config).expect("fit succeeds");
        assert_eq!(fit.segments.len(), 1);
        assert!(
            (fit.offset_ms - 2_500.0).abs() <= 1.0,
            "offset {}",
            fit.offset_ms
        );
        assert!(fit.residual_mad_ms <= 1.0, "mad {}", fit.residual_mad_ms);
    }

    #[test]
    fn dense_speech_with_large_offset_and_drift_recovers_both() {
        // Dense irregular bursts where true cues match a 4% framerate drift + 2,200 ms offset.
        let cue_starts = [
            1_000u64, 2_100, 3_600, 4_900, 6_800, 8_200, 10_300, 11_900, 13_800, 15_700, 17_400,
            19_600,
        ];
        let mut onset_list: Vec<u64> = Vec::new();
        // Distractor bursts near unshifted cue positions and in between.
        for t in (800u64..24_000).step_by(900) {
            onset_list.push(t);
        }
        let true_onsets: Vec<u64> = cue_starts
            .iter()
            .map(|&t| ((t as f64) * 1.04 + 2_200.0).round() as u64)
            .collect();
        // Keep distractors at least 260 ms away from true onsets so segments stay distinct.
        onset_list.retain(|&t| true_onsets.iter().all(|&tr| t.abs_diff(tr) >= 260));
        onset_list.extend_from_slice(&true_onsets);
        onset_list.sort_unstable();

        let segments: Vec<SpeechSegment> = onset_list
            .iter()
            .map(|&start| speech(start, start + 220))
            .collect();
        let cues: Vec<Cue> = cue_starts
            .iter()
            .enumerate()
            .map(|(i, &start)| cue(start, start + 220, &format!("Drift {i}")))
            .collect();

        let config = Config::default();
        let matches = match_cues_with_config(&cues, &segments, &config)
            .expect("dense drift matching succeeds");
        let pairs = pairs_from_matches(&cues, &segments, &matches);
        assert_eq!(
            pairs.len(),
            cues.len(),
            "all drifted cues matched: {matches:?}"
        );
        let fit = fit_alignment(&pairs, &config).expect("drift fit succeeds");
        assert!(fit.drift_detected);
        assert!((fit.scale - 1.04).abs() <= 0.002, "scale {}", fit.scale);
        assert!(
            (fit.offset_ms - 2_200.0).abs() <= 15.0,
            "offset {}",
            fit.offset_ms
        );
        assert!(fit.residual_mad_ms <= 5.0, "mad {}", fit.residual_mad_ms);
    }

    #[test]
    fn dense_speech_with_inserted_speech_break_splits_cleanly() {
        // Passage 1: 6 cues at +1,500 ms.
        // Inserted 5 s commercial containing 6 unrelated speech bursts.
        // Passage 2: 6 cues at +6,500 ms.
        let p1_cues = [1_000u64, 1_850, 2_900, 3_650, 4_700, 5_550];
        let p2_cues = [6_600u64, 7_450, 8_600, 9_400, 10_550, 11_350];
        let mut onsets: Vec<u64> = Vec::new();
        // Leading distractors near unshifted passage 1.
        onsets.extend_from_slice(&[950, 1_700, 2_200]);
        // True passage 1 (+1,500 ms).
        for &c in &p1_cues {
            onsets.push(c + 1_500);
        }
        // Inserted speech break between 7,500 and 12,500 ms.
        onsets.extend_from_slice(&[7_600, 8_400, 9_250, 10_150, 11_050, 12_100]);
        // True passage 2 (+6,500 ms).
        for &c in &p2_cues {
            onsets.push(c + 6_500);
        }
        onsets.sort_unstable();

        let segments: Vec<SpeechSegment> = onsets
            .iter()
            .map(|&start| speech(start, start + 240))
            .collect();
        let cues: Vec<Cue> = p1_cues
            .iter()
            .chain(p2_cues.iter())
            .enumerate()
            .map(|(i, &start)| cue(start, start + 240, &format!("Line {i}")))
            .collect();

        let config = Config::default();
        let matches = match_cues_with_config(&cues, &segments, &config)
            .expect("piecewise break matching succeeds");
        let pairs = pairs_from_matches(&cues, &segments, &matches);
        assert_eq!(
            pairs.len(),
            12,
            "all 12 cues matched across break: {matches:?}"
        );
        let fit = fit_alignment(&pairs, &config).expect("piecewise fit succeeds");
        assert_eq!(fit.segments.len(), 2, "two segments: {:?}", fit.segments);
        assert!((fit.segments[0].offset_ms - 1_500.0).abs() <= 5.0);
        assert!((fit.segments[1].offset_ms - 6_500.0).abs() <= 5.0);
        assert!(fit.residual_mad_ms <= 5.0);
    }

    #[test]
    fn writes_refuse_overwriting_input_media_or_subtitles_even_with_overwrite() {
        let (media, subtitles) = fixture("no-input-overwrite");
        let dir = media.parent().expect("fixture has parent").to_path_buf();
        let media_before = std::fs::read(&media).expect("media reads");
        let subs_before = std::fs::read(&subtitles).expect("subtitles read");

        // 1. apply targeting source subtitles or source media with overwrite=true is refused.
        for target in [&subtitles, &media] {
            let err = operation(&json!({
                "action": "apply",
                "source": media.display().to_string(),
                "subtitles": subtitles.display().to_string(),
                "output": target.display().to_string(),
                "overwrite": true,
            }))
            .expect_err("apply must refuse overwriting an input file");
            assert!(
                err.contains("would overwrite") && err.contains("sources are never modified"),
                "{err}"
            );
        }

        // 2. apply via output_directory landing on source subtitles with overwrite=true is refused.
        let err = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output_directory": dir.display().to_string(),
            "name_template": "{name}",
            "overwrite": true,
        }))
        .expect_err("apply output_directory must refuse colliding with source subtitles");
        assert!(err.contains("would overwrite"), "{err}");

        // 3. mux targeting source media or source subtitles with overwrite=true is refused.
        let mp4_source = dir.join("clip.mp4");
        audio_io::write_media(&mp4_source, &burst_program(), None, 0).expect("mp4 fixture writes");
        let mp4_before = std::fs::read(&mp4_source).expect("mp4 reads");
        let err = operation(&json!({
            "action": "mux",
            "source": mp4_source.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "media_output": mp4_source.display().to_string(),
            "overwrite": true,
        }))
        .expect_err("mux must refuse overwriting source media");
        assert!(err.contains("would overwrite"), "{err}");

        let err = operation(&json!({
            "action": "mux",
            "source": mp4_source.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output_directory": dir.display().to_string(),
            "name_template": "{name}",
            "overwrite": true,
        }))
        .expect_err("mux output_directory must refuse overwriting source media");
        assert!(err.contains("would overwrite"), "{err}");

        // 4. report targeting source media or source subtitles is refused with and without overwrite.
        for overwrite in [false, true] {
            for target in [&subtitles, &media] {
                let err = operation(&json!({
                    "action": "analyze",
                    "source": media.display().to_string(),
                    "subtitles": subtitles.display().to_string(),
                    "report": target.display().to_string(),
                    "overwrite": overwrite,
                }))
                .expect_err("report must never overwrite an input file");
                assert!(err.contains("would overwrite"), "{err}");
            }
        }

        // 5. Relative parent-dir alias (e.g. sub/../movie.srt) is refused.
        let alias = dir.join("nonexistent-sub").join("..").join("movie.srt");
        let err = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": alias.display().to_string(),
            "overwrite": true,
        }))
        .expect_err("relative alias to source subtitle must be refused");
        assert!(err.contains("would overwrite"), "{err}");

        // 6. Symlink alias to source subtitle is refused on Unix.
        #[cfg(unix)]
        {
            let link = dir.join("sub_link.srt");
            std::os::unix::fs::symlink(&subtitles, &link).expect("symlink created");
            let err = operation(&json!({
                "action": "analyze",
                "source": media.display().to_string(),
                "subtitles": subtitles.display().to_string(),
                "report": link.display().to_string(),
                "overwrite": true,
            }))
            .expect_err("report through symlink to source subtitle must be refused");
            assert!(err.contains("would overwrite"), "{err}");
        }

        // 7. report colliding with planned output is refused.
        let output = dir.join("aligned.srt");
        let err = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": output.display().to_string(),
            "report": output.display().to_string(),
            "overwrite": true,
        }))
        .expect_err("report colliding with output must be refused");
        assert!(err.contains("collides with a planned output"), "{err}");
        assert!(!output.exists(), "refused request writes nothing");

        // 8. Existing non-input report requires overwrite=true.
        let existing_report = dir.join("existing_report.json");
        std::fs::write(&existing_report, "{\"stale\":true}\n").expect("stale report writes");
        let err = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "report": existing_report.display().to_string(),
        }))
        .expect_err("existing report without overwrite must be refused");
        assert!(err.contains("already exists"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&existing_report).unwrap(),
            "{\"stale\":true}\n"
        );
        operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "report": existing_report.display().to_string(),
            "overwrite": true,
        }))
        .expect("report replaces existing non-input file when overwrite=true");
        let parsed: Value =
            serde_json::from_str(&std::fs::read_to_string(&existing_report).unwrap()).unwrap();
        assert_eq!(parsed["action"], json!("analyze"));

        // All source inputs remain byte-for-byte identical.
        assert_eq!(std::fs::read(&media).unwrap(), media_before);
        assert_eq!(std::fs::read(&subtitles).unwrap(), subs_before);
        assert_eq!(std::fs::read(&mp4_source).unwrap(), mp4_before);
    }

    #[test]
    fn batch_requests_refuse_shared_explicit_output_and_colliding_stems() {
        let dir = scratch("batch-collisions");
        let dir_a = dir.join("season1");
        let dir_b = dir.join("season2");
        let out_dir = dir.join("out");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        let src_a = dir_a.join("episode.wav");
        let src_b = dir_b.join("episode.wav");
        let src_distinct = dir_b.join("episode_two.wav");
        audio_io::write_media(&src_a, &burst_program(), None, 0).unwrap();
        audio_io::write_media(&src_b, &burst_program(), None, 0).unwrap();
        audio_io::write_media(&src_distinct, &burst_program(), None, 0).unwrap();
        let subtitles = dir.join("subtitles.srt");
        std::fs::write(&subtitles, srt_text()).unwrap();

        // 1. Multiple sources with one explicit `output` is refused.
        let single_out = out_dir.join("shared.srt");
        let err = operation(&json!({
            "action": "apply",
            "sources": [src_a.display().to_string(), src_distinct.display().to_string()],
            "subtitles": subtitles.display().to_string(),
            "output": single_out.display().to_string(),
            "overwrite": true,
        }))
        .expect_err("multiple sources cannot share one output file");
        assert!(err.contains("cannot share one output file"), "{err}");
        assert!(!single_out.exists());

        // 2. Multiple sources with one explicit `media_output` is refused.
        let single_media = out_dir.join("shared.mp4");
        let err = operation(&json!({
            "action": "mux",
            "sources": [src_a.display().to_string(), src_distinct.display().to_string()],
            "subtitles": subtitles.display().to_string(),
            "media_output": single_media.display().to_string(),
            "overwrite": true,
        }))
        .expect_err("multiple sources cannot share one media_output file");
        assert!(err.contains("cannot share one media_output file"), "{err}");
        assert!(!single_media.exists());

        // 3. Multiple sources sharing a stem collide in output_directory for both apply and mux.
        for action in ["apply", "mux"] {
            let err = operation(&json!({
                "action": action,
                "sources": [src_a.display().to_string(), src_b.display().to_string()],
                "subtitles": subtitles.display().to_string(),
                "output_directory": out_dir.display().to_string(),
                "overwrite": true,
            }))
            .expect_err("colliding stems in output_directory must be refused");
            assert!(err.contains("Batch output collision"), "{err}");
        }
        assert_eq!(
            std::fs::read_dir(&out_dir).unwrap().count(),
            0,
            "collision must fail before writing any output or staging file"
        );

        // 4. Constant name_template without {name} collides across distinct stems.
        let err = operation(&json!({
            "action": "apply",
            "sources": [src_a.display().to_string(), src_distinct.display().to_string()],
            "subtitles": subtitles.display().to_string(),
            "output_directory": out_dir.display().to_string(),
            "name_template": "fixed_name",
            "overwrite": true,
        }))
        .expect_err("constant name_template across multiple sources must be refused");
        assert!(err.contains("Batch output collision"), "{err}");
        assert_eq!(std::fs::read_dir(&out_dir).unwrap().count(), 0);

        // 5. Distinct stems in output_directory succeed cleanly in parallel with zero stray staging files.
        let summary = operation(&json!({
            "action": "apply",
            "sources": [src_a.display().to_string(), src_distinct.display().to_string()],
            "subtitles": subtitles.display().to_string(),
            "output_directory": out_dir.display().to_string(),
            "name_template": "{name}_aligned",
        }))
        .expect("distinct batch outputs succeed");
        assert_eq!(summary["processed"], json!(2));
        assert!(out_dir.join("episode_aligned.srt").exists());
        assert!(out_dir.join("episode_two_aligned.srt").exists());
        assert_eq!(
            std::fs::read_dir(&out_dir).unwrap().count(),
            2,
            "no leftover staging files"
        );
    }

    #[test]
    fn document_and_apply_render_scc_mcc_and_srt_conversions_accurately() {
        let cues = vec![
            cue(1_000, 1_500, "Hello there"),
            cue(2_500, 3_000, "General Kenobi"),
        ];
        // Direct Document::render conversions from SRT to SCC and MCC.
        let scc_text = Document::Srt(cues.clone())
            .render("scc")
            .expect("SRT converts to SCC");
        assert!(
            scc_text.starts_with("Scenarist_SCC"),
            "expected SCC header, got: {scc_text}"
        );
        let reparsed_scc = parse_scc(&scc_text).expect("rendered SCC parses cleanly");
        assert_eq!(reparsed_scc.len(), 2);
        assert_eq!(reparsed_scc[0].text, "Hello there");
        assert_eq!(reparsed_scc[1].text, "General Kenobi");

        let mcc_text = Document::Srt(cues.clone())
            .render("mcc")
            .expect("SRT converts to MCC");
        assert!(
            mcc_text.starts_with("File Format=MacCaption_MCC"),
            "expected MCC header, got: {mcc_text}"
        );
        let reparsed_mcc = parse_mcc(&mcc_text).expect("rendered MCC parses cleanly");
        assert_eq!(reparsed_mcc.len(), 2);
        assert_eq!(reparsed_mcc[0].text, "Hello there");
        assert_eq!(reparsed_mcc[1].text, "General Kenobi");

        // End-to-end operation apply from SRT -> .scc and .mcc via destination extension.
        let (media, subtitles) = fixture("scc-mcc-convert");
        let dir = media.parent().unwrap().to_path_buf();

        let scc_out = dir.join("aligned.scc");
        operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": scc_out.display().to_string(),
        }))
        .expect("apply to .scc succeeds");
        let written_scc = std::fs::read_to_string(&scc_out).unwrap();
        assert!(
            written_scc.starts_with("Scenarist_SCC"),
            "aligned.scc must contain SCC, not SRT: {written_scc}"
        );
        let parsed_scc = parse_scc(&written_scc).expect("aligned.scc parses as SCC");
        assert_eq!(parsed_scc.len(), 2);
        assert!((parsed_scc[0].start_ms as i64 - 1_000).abs() <= 40);
        assert!((parsed_scc[1].start_ms as i64 - 2_200).abs() <= 40);

        let mcc_out = dir.join("aligned.mcc");
        operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": mcc_out.display().to_string(),
        }))
        .expect("apply to .mcc succeeds");
        let written_mcc = std::fs::read_to_string(&mcc_out).unwrap();
        assert!(
            written_mcc.starts_with("File Format=MacCaption_MCC"),
            "aligned.mcc must contain MCC, not SRT: {written_mcc}"
        );
        let parsed_mcc = parse_mcc(&written_mcc).expect("aligned.mcc parses as MCC");
        assert_eq!(parsed_mcc.len(), 2);
        assert!((parsed_mcc[0].start_ms as i64 - 1_000).abs() <= 40);
        assert!((parsed_mcc[1].start_ms as i64 - 2_200).abs() <= 40);

        // Explicit format: "scc" and "mcc" with output_directory.
        let out_dir = dir.join("broadcast_out");
        operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output_directory": out_dir.display().to_string(),
            "format": "scc",
        }))
        .expect("explicit format scc succeeds");
        assert!(std::fs::read_to_string(out_dir.join("movie.scc"))
            .unwrap()
            .starts_with("Scenarist_SCC"));

        // VTT input -> .srt destination extension converts to SRT instead of writing WEBVTT.
        let vtt_sub = dir.join("movie.vtt");
        std::fs::write(
            &vtt_sub,
            "WEBVTT\n\n00:00:01.000 --> 00:00:01.200\nHello there\n\n00:00:02.200 --> 00:00:02.400\nGeneral Kenobi\n\n",
        )
        .unwrap();
        let srt_from_vtt = dir.join("converted.srt");
        operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": vtt_sub.display().to_string(),
            "output": srt_from_vtt.display().to_string(),
        }))
        .expect("VTT apply to .srt succeeds");
        let written_srt = std::fs::read_to_string(&srt_from_vtt).unwrap();
        assert!(
            !written_srt.starts_with("WEBVTT"),
            "converted.srt must contain SRT, not WEBVTT: {written_srt}"
        );
        let parsed_srt = parse_srt(&written_srt).expect("converted.srt parses as SRT");
        assert_eq!(parsed_srt.len(), 2);
        assert_eq!(parsed_srt[0].text, "Hello there");
    }

    #[test]
    fn cue_segment_assignment_assigns_nearest_matched_neighbor_in_linear_time() {
        // Exact nearest-matched-neighbor assignment across an unmatched gap between two segments.
        let fit = AlignmentFit {
            segments: vec![
                SegmentFit {
                    first_cue: 2,
                    last_cue: 2,
                    offset_ms: 0.0,
                    scale: 1.0,
                    pairs: 1,
                },
                SegmentFit {
                    first_cue: 9,
                    last_cue: 9,
                    offset_ms: 5_000.0,
                    scale: 1.0,
                    pairs: 1,
                },
            ],
            offset_ms: 0.0,
            scale: 1.0,
            drift_detected: false,
            manual_offset_ms: 0.0,
            matched: 2,
            degrees_of_freedom: 0,
            residual_median_ms: 0.0,
            residual_mad_ms: 0.0,
        };
        let pairs = vec![pair(2, 2_000.0, 2_000.0), pair(9, 9_000.0, 14_000.0)];
        let assigned = cue_segment_assignment(12, &fit, &pairs);
        // Cues 0..=5 are closer to matched cue 2 (seg 0); cues 6..=11 are closer to matched cue 9 (seg 1).
        assert_eq!(assigned, vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);

        // Equidistant tie favors the left matched neighbor (`index - left <= right - index`).
        let tie_pairs = vec![pair(0, 0.0, 0.0), pair(4, 4_000.0, 9_000.0)];
        let tie_fit = AlignmentFit {
            segments: vec![
                SegmentFit {
                    first_cue: 0,
                    last_cue: 0,
                    offset_ms: 0.0,
                    scale: 1.0,
                    pairs: 1,
                },
                SegmentFit {
                    first_cue: 4,
                    last_cue: 4,
                    offset_ms: 5_000.0,
                    scale: 1.0,
                    pairs: 1,
                },
            ],
            ..fit.clone()
        };
        assert_eq!(
            cue_segment_assignment(5, &tie_fit, &tie_pairs),
            vec![0, 0, 0, 1, 1]
        );

        // Large unmatched run: 50,000 cues with only two matched endpoints must complete
        // in linear time rather than quadratic O(n^2) scans.
        let n = 50_000usize;
        let large_pairs = vec![
            pair(10, 10_000.0, 10_000.0),
            pair(
                n - 11,
                (n - 11) as f64 * 1_000.0,
                (n - 11) as f64 * 1_000.0 + 5_000.0,
            ),
        ];
        let large_fit = AlignmentFit {
            segments: vec![
                SegmentFit {
                    first_cue: 10,
                    last_cue: 10,
                    offset_ms: 0.0,
                    scale: 1.0,
                    pairs: 1,
                },
                SegmentFit {
                    first_cue: n - 11,
                    last_cue: n - 11,
                    offset_ms: 5_000.0,
                    scale: 1.0,
                    pairs: 1,
                },
            ],
            ..fit
        };
        let started = std::time::Instant::now();
        let large_assigned = cue_segment_assignment(n, &large_fit, &large_pairs);
        let elapsed = started.elapsed();
        assert_eq!(large_assigned.len(), n);
        assert_eq!(large_assigned[0], 0);
        assert_eq!(large_assigned[24_999], 0);
        assert_eq!(large_assigned[25_000], 1);
        assert_eq!(large_assigned[n - 1], 1);
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "50,000-cue assignment took {elapsed:?} (expected linear time)"
        );
    }

    #[test]
    fn anti_phase_stereo_single_channel_and_surround_dialogue_preserve_speech_energy() {
        let samples = burst_audio();
        let inverted: Vec<f32> = samples.iter().map(|&s| -s).collect();
        let silent = vec![0.0f32; samples.len()];

        let mono = Soundtrack::new(48_000, 1, samples.clone());
        let anti_phase_stereo = Soundtrack::from_channels(48_000, vec![samples.clone(), inverted]);
        let left_only_stereo =
            Soundtrack::from_channels(48_000, vec![samples.clone(), silent.clone()]);
        let surround_51_center = Soundtrack::from_channels(
            48_000,
            vec![
                silent.clone(),
                silent.clone(),
                samples.clone(),
                silent.clone(),
                silent.clone(),
                silent,
            ],
        );

        let config = Config::default();
        let (mono_levels, _) = frame_levels(&mono, config.frame_ms, 1);
        let (anti_levels, _) = frame_levels(&anti_phase_stereo, config.frame_ms, 2);
        let (left_levels, _) = frame_levels(&left_only_stereo, config.frame_ms, 2);
        let (center_levels, _) = frame_levels(&surround_51_center, config.frame_ms, 2);

        assert_eq!(
            mono_levels, anti_levels,
            "anti-phase stereo must produce bit-for-bit identical frame levels to mono"
        );
        assert_eq!(
            mono_levels, left_levels,
            "single-channel stereo must preserve full speech energy without -3 dB loss"
        );
        for (a, b) in mono_levels.iter().zip(center_levels.iter()) {
            assert!(
                (a - b).abs() < 1.0e-12,
                "5.1 center-only dialogue must match mono without channel dilution: {a} vs {b}"
            );
        }

        let (mono_speech, _) = detect_speech(&mono, &config, 2).expect("mono speech");
        let (anti_speech, _) =
            detect_speech(&anti_phase_stereo, &config, 2).expect("anti-phase speech");
        let (center_speech, _) =
            detect_speech(&surround_51_center, &config, 2).expect("center speech");
        assert_eq!(mono_speech.len(), 2);
        assert_eq!(anti_speech, mono_speech);
        assert_eq!(center_speech.len(), 2);

        // Full operation path on anti-phase stereo WAV aligns identically to mono.
        let dir = scratch("anti-phase-stereo");
        let wav = dir.join("anti_phase.wav");
        let program = MediaProgram::audio_only(vec![anti_phase_stereo]);
        audio_io::write_media(&wav, &program, None, 0).expect("anti-phase WAV writes");
        let subtitles = dir.join("subtitles.srt");
        std::fs::write(&subtitles, srt_text()).expect("subtitles write");
        let summary = operation(&json!({
            "action": "analyze",
            "source": wav.display().to_string(),
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("anti-phase stereo aligns cleanly");
        assert_eq!(summary["files"][0]["matched"], json!(2));
        assert_eq!(summary["files"][0]["confidence"], json!("medium"));
    }

    #[test]
    fn runtime_dispatched_vector_kernels_match_scalar_across_channel_layouts_and_tails() {
        let mut kernels = vec![SimdKernel::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse2") {
                kernels.push(SimdKernel::Sse2);
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                kernels.push(SimdKernel::Avx2Fma);
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                kernels.push(SimdKernel::Avx512F);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                kernels.push(SimdKernel::Neon);
            }
        }
        assert!(
            kernels.contains(&active_simd_kernel()),
            "active kernel {:?} must be detected on host",
            active_simd_kernel()
        );
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert_ne!(
            active_simd_kernel(),
            SimdKernel::Scalar,
            "x86_64/aarch64 hosts must dispatch a SIMD vector kernel"
        );

        // Exercise non-power-of-two tail lengths and mono, stereo, 3ch, 5.1 (6ch), 7.1 (8ch), 9ch.
        for channels in [1usize, 2, 3, 4, 6, 8, 9] {
            for hop in [1usize, 3, 7, 15, 19, 64, 131] {
                let mut frame = Vec::with_capacity(hop * channels);
                for n in 0..hop {
                    for ch in 0..channels {
                        let phase = (n * 17 + ch * 31) as f64 * 0.13;
                        let sign = if ch % 2 == 1 { -1.0 } else { 1.0 };
                        frame.push((phase.sin() * 0.7 * sign) as f32);
                    }
                }
                let reference =
                    frame_max_channel_mean_square(&frame, hop, channels, SimdKernel::Scalar);
                for &kernel in &kernels {
                    let got = frame_max_channel_mean_square(&frame, hop, channels, kernel);
                    assert!(
                        (got - reference).abs() <= 1.0e-12,
                        "kernel {kernel:?} diverged from scalar for {channels}ch hop={hop}: {got} vs {reference}"
                    );
                }
            }
        }

        // End-to-end frame_levels equivalence on burst audio.
        let mono = Soundtrack::new(48_000, 1, burst_audio());
        let (scalar_levels, _, _) = frame_levels_with_kernel(&mono, 20.0, 2, SimdKernel::Scalar);
        let (active_levels, _, _) = frame_levels_with_kernel(&mono, 20.0, 2, active_simd_kernel());
        assert_eq!(scalar_levels.len(), active_levels.len());
        for (a, b) in scalar_levels.iter().zip(active_levels.iter()) {
            assert!((a - b).abs() <= 1.0e-12, "level mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn fractional_frame_min_speech_and_min_gap_durations_execute_accurately() {
        // 48 kHz audio with a 12.5 ms frame (exact 600 samples/frame).
        // Burst 1: 50 ms..150 ms (100 ms); gap: 150 ms..200 ms (50 ms); Burst 2: 200 ms..300 ms (100 ms).
        let rate = 48_000u32;
        let mut samples = vec![0.0f32; rate as usize];
        for (start_ms, end_ms) in [(50usize, 150usize), (200usize, 300usize)] {
            let first = start_ms * rate as usize / 1_000;
            let last = end_ms * rate as usize / 1_000;
            fill_speech_span(&mut samples[first..last], rate, first, 0.35);
        }
        let track = Soundtrack::new(rate, 1, samples);

        // With fractional min_gap_ms = 50.5 (requires ceil(50.5 / 12.5) = 5 frames = 62.5 ms),
        // the 50 ms gap is bridged into one merged 250 ms segment.
        let merged_cfg = config_of(&json!({
            "frame_ms": 12.5,
            "attack_ms": 12.5,
            "min_speech_ms": 62.5,
            "min_gap_ms": 50.5,
        }))
        .expect("fractional config validates");
        let (merged, _) = detect_speech(&track, &merged_cfg, 2).expect("merged fractional speech");
        assert_eq!(merged.len(), 1, "50 ms gap bridged by 50.5 ms min_gap_ms");
        assert_eq!(merged[0].start_ms, 50);
        assert_eq!(merged[0].end_ms, 300);

        // With fractional min_gap_ms = 37.5 (ceil(37.5 / 12.5) = 3 frames = 37.5 ms),
        // the 50 ms gap splits the two 100 ms bursts cleanly.
        let split_cfg = config_of(&json!({
            "frame_ms": 12.5,
            "attack_ms": 12.5,
            "min_speech_ms": 87.5,
            "min_gap_ms": 37.5,
        }))
        .expect("fractional split config validates");
        let (split, _) = detect_speech(&track, &split_cfg, 2).expect("split fractional speech");
        assert_eq!(split.len(), 2, "50 ms gap splits with 37.5 ms min_gap_ms");
        assert_eq!((split[0].start_ms, split[0].end_ms), (50, 150));
        assert_eq!((split[1].start_ms, split[1].end_ms), (200, 300));

        // Raising fractional min_speech_ms to 100.5 rejects both 100 ms bursts.
        let tight_speech_cfg = config_of(&json!({
            "frame_ms": 12.5,
            "attack_ms": 12.5,
            "min_speech_ms": 100.5,
            "min_gap_ms": 37.5,
        }))
        .expect("fractional min_speech_ms validates");
        assert!(detect_speech(&track, &tight_speech_cfg, 2)
            .expect("tight fractional speech")
            .0
            .is_empty());

        // Saved defaults accept fractional values as well.
        let saved = serde_json::from_str::<Map<String, Value>>(
            r#"{"frame_ms":12.5,"min_speech_ms":62.5,"min_gap_ms":200.5}"#,
        )
        .unwrap();
        validate_defaults(&saved).expect("fractional saved defaults validate");
    }

    #[test]
    fn streaming_offset_peaks_handles_dense_large_inputs_and_honors_memory_budget() {
        // 600 cues and 1,200 speech segments inside a 30 s window: previously allocated
        // ~180,000 deltas + ~180,000 windows (~8+ MB); streaming holds only O(cues) + bins.
        let mut cues = Vec::with_capacity(600);
        let mut segments = Vec::with_capacity(1_200);
        let true_offset = 1_250u64;
        for i in 0..600u64 {
            let t = 1_000 + i * 500 + (i % 5) * 37;
            cues.push(cue(t, t + 180, "line"));
            segments.push(speech(t + true_offset, t + true_offset + 180));
            segments.push(speech(t + 260, t + 390));
        }
        segments.sort_by_key(|s| s.start_ms);

        let all_idx: Vec<usize> = (0..cues.len()).collect();
        let peaks = find_offset_peaks(
            &cues, &all_idx, &segments, 1.0, 30_000.0, 20.0, 200.0, 0, 0, 0,
        )
        .expect("streaming peak search succeeds");
        assert!(!peaks.is_empty());
        assert!(
            (peaks[0] - true_offset as f64).abs() <= 20.0,
            "top streaming peak must lock onto true offset 1250 ms, got {}",
            peaks[0]
        );

        // Under a tiny Standard-mode ceiling, BudgetLease truthfully refuses excessive working sets;
        // under YOLO mode, software budget caps are lifted and the exact same call succeeds.
        let _guard = memory_budget::shared_budget_test_lock();
        let tiny_std = memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(1_024),
            ..memory_budget::effective_config()
        };
        {
            let _local = memory_budget::enter_local_config(tiny_std);
            let err = find_offset_peaks(
                &cues, &all_idx, &segments, 1.0, 30_000.0, 20.0, 200.0, 0, 0, 0,
            )
            .expect_err("tiny Standard ceiling must truthfully refuse working set");
            assert!(
                err.to_lowercase().contains("budget")
                    || err.to_lowercase().contains("memory")
                    || err.to_lowercase().contains("ceiling"),
                "{err}"
            );
        }
        let yolo_cfg = memory_budget::BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: memory_budget::Ceiling::Bytes(1_024),
            ..memory_budget::effective_config()
        };
        {
            let _local = memory_budget::enter_local_config(yolo_cfg);
            let yolo_peaks = find_offset_peaks(
                &cues, &all_idx, &segments, 1.0, 30_000.0, 20.0, 200.0, 0, 0, 0,
            )
            .expect("YOLO lifts software memory cap");
            assert_eq!(yolo_peaks, peaks);
        }
    }

    #[test]
    fn uncapped_defaults_align_offsets_beyond_ten_minutes_without_configuration() {
        let dir = scratch("uncapped-large-offset");
        let media = dir.join("movie.wav");
        audio_io::write_media(&media, &burst_program(), None, 0).expect("WAV writes");
        // Cues shifted by +750,000 ms (12.5 minutes, exceeding the legacy 600,000 ms cap).
        let subtitles = dir.join("shifted.srt");
        std::fs::write(
            &subtitles,
            "1\n00:12:31,000 --> 00:12:31,200\nHello there\n\n2\n00:12:32,200 --> 00:12:32,400\nGeneral Kenobi\n\n",
        )
        .expect("shifted SRT writes");

        let summary = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("uncapped default configuration aligns >10 minute offset");
        let file = &summary["files"][0];
        assert_eq!(file["matched"], json!(2));
        assert_eq!(file["confidence"], json!("medium"));
        assert!(
            (file["offset_ms"].as_f64().unwrap() + 750_000.0).abs() <= 20.0,
            "offset {}",
            file["offset_ms"]
        );
        assert!(summary["vector_kernel"].as_str().is_some());
    }

    #[test]
    fn continuous_near_uniform_speech_is_detected_while_silence_and_strict_margins_still_reject() {
        let rate = 48_000u32;
        let len = rate as usize * 3;

        // 1. Continuous near-uniform voiced speech with levels staying within a 5 dB range
        //    (no quiet quintile).
        let mut uniform_samples = vec![0.0f32; len];
        fill_speech_span(&mut uniform_samples, rate, 0, 0.25);
        let uniform_track = Soundtrack::new(rate, 1, uniform_samples);
        let default_cfg = Config::default();
        let (u_serial, _) = detect_speech(&uniform_track, &default_cfg, 1)
            .expect("serial continuous uniform speech detection");
        let (u_parallel, _) = detect_speech(&uniform_track, &default_cfg, 7)
            .expect("parallel continuous uniform speech detection");
        assert_eq!(u_serial, u_parallel);
        assert_eq!(u_serial.len(), 1);
        assert_eq!(u_serial[0].start_ms, 0);
        assert_eq!(u_serial[0].end_ms, 3_000);

        // Full analyze, apply, and mux actions succeed on continuous near-uniform speech.
        let dir = scratch("continuous-uniform-speech");
        let wav = dir.join("continuous.wav");
        let program = MediaProgram::audio_only(vec![uniform_track]);
        audio_io::write_media(&wav, &program, None, 0).expect("continuous WAV writes");
        let subtitles = dir.join("subtitles.srt");
        std::fs::write(
            &subtitles,
            "1\n00:00:00,500 --> 00:00:02,000\nContinuous narration\n\n",
        )
        .expect("subtitles write");
        let analyzed = operation(&json!({
            "action": "analyze",
            "source": wav.display().to_string(),
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("continuous speech analyzes without failing as silence");
        assert_eq!(analyzed["files"][0]["matched"], json!(1));
        assert_eq!(analyzed["files"][0]["speech_segments"], json!(1));

        let out_srt = dir.join("aligned.srt");
        let applied = operation(&json!({
            "action": "apply",
            "source": wav.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": out_srt.display().to_string(),
        }))
        .expect("continuous speech applies cleanly");
        assert!(out_srt.exists());
        assert_eq!(applied["files"][0]["matched"], json!(1));

        let out_mkv = dir.join("aligned.mkv");
        let muxed = operation(&json!({
            "action": "mux",
            "source": wav.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "media_output": out_mkv.display().to_string(),
        }))
        .expect("continuous speech muxes cleanly");
        assert!(out_mkv.exists());
        assert_eq!(muxed["files"][0]["subtitle_samples"], json!(1));

        // 2. Dense continuous speech (> 80% speech, < 20% brief silence pauses) preserves pauses.
        let mut dense_samples = vec![0.0f32; rate as usize * 4];
        for (start_ms, end_ms) in [
            (0usize, 1_100usize),
            (1_350usize, 2_550usize),
            (2_800usize, 4_000usize),
        ] {
            let first = start_ms * rate as usize / 1_000;
            let last = end_ms * rate as usize / 1_000;
            fill_speech_span(&mut dense_samples[first..last], rate, first, 0.35);
        }
        let dense_track = Soundtrack::new(rate, 1, dense_samples);
        let (dense_segs, _) =
            detect_speech(&dense_track, &default_cfg, 4).expect("dense speech detection");
        assert_eq!(
            dense_segs.len(),
            3,
            "all 3 dense speech spans must be detected across brief pauses: {dense_segs:?}"
        );

        // 3. Sub-gate noise (-80 dBFS, below ITU-R BS.1770-4 §2 -70 dBFS) stays silent.
        let sub_gate_amp = 10.0f64.powf(-80.0 / 20.0) as f32;
        let sub_gate = Soundtrack::new(rate, 1, vec![sub_gate_amp; rate as usize * 2]);
        assert!(detect_speech(&sub_gate, &default_cfg, 2)
            .expect("sub-gate noise detection")
            .0
            .is_empty());

        // 4. Separated -40 dBFS floor (40%) + -10 dBFS speech (60%) with strict 50 dB margin
        //    still rejects because the 20th-percentile floor is genuinely separated from speech.
        let noise_amp = 10.0f64.powf(-40.0 / 20.0);
        let speech_amp = 10.0f64.powf(-10.0 / 20.0);
        let mut separated = vec![0.0f32; rate as usize * 2];
        fill_speech_span(
            &mut separated[..(rate as usize * 4 / 5)],
            rate,
            0,
            noise_amp,
        );
        fill_speech_span(
            &mut separated[(rate as usize * 4 / 5)..],
            rate,
            rate as usize * 4 / 5,
            speech_amp,
        );
        let separated_track = Soundtrack::new(rate, 1, separated);
        let strict_cfg = config_of(&json!({ "speech_margin_db": 50.0 })).unwrap();
        assert!(detect_speech(&separated_track, &strict_cfg, 2)
            .expect("separated strict margin detection")
            .0
            .is_empty());
    }

    #[test]
    fn small_frame_ms_streams_in_bounded_memory_and_matches_buffered_reference_across_workers() {
        // 10 seconds at 48 kHz = 480,000 samples. With frame_ms = 0.5 (hop = 24 samples,
        // 20,000 frames), streaming radix + parallel Track-A/Track-B scan uses ~12 KiB
        // for 1 worker without materializing a per-frame energy buffer.
        let rate = 48_000u32;
        let mut samples = vec![0.0f32; rate as usize * 10];
        for (start_ms, end_ms) in [
            (400usize, 700usize),
            (1_300usize, 1_650usize),
            (2_500usize, 2_900usize),
        ] {
            let first = start_ms * rate as usize / 1_000;
            let last = end_ms * rate as usize / 1_000;
            fill_speech_span(&mut samples[first..last], rate, first, 0.35);
        }
        let track = Soundtrack::new(rate, 1, samples);
        let tiny_frame_cfg = config_of(&json!({
            "frame_ms": 0.5,
            "attack_ms": 20.0,
            "min_speech_ms": 60.0,
            "min_gap_ms": 150.0,
        }))
        .expect("small frame_ms validates without rejection");

        let _guard = memory_budget::shared_budget_test_lock();
        let baseline = memory_budget::shared_status().resident_system;
        let tight_std = memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(baseline.saturating_add(2 * 1024 * 1024)),
            ..memory_budget::effective_config()
        };
        let (serial_segs, _) = {
            let _local = memory_budget::enter_local_config(tight_std);
            detect_speech(&track, &tiny_frame_cfg, 1)
                .expect("streaming VAD succeeds on small frame_ms within tight memory budget")
        };
        assert_eq!(serial_segs.len(), 3);
        assert!((serial_segs[0].start_ms as i64 - 400).abs() <= 5);
        assert!((serial_segs[0].end_ms as i64 - 700).abs() <= 5);
        assert!((serial_segs[1].start_ms as i64 - 1_300).abs() <= 5);
        assert!((serial_segs[1].end_ms as i64 - 1_650).abs() <= 5);
        assert!((serial_segs[2].start_ms as i64 - 2_500).abs() <= 5);
        assert!((serial_segs[2].end_ms as i64 - 2_900).abs() <= 5);

        // Verify exact equivalence across odd/prime worker partitions that split inside
        // attack runs, open segments, and silence gaps.
        for workers in [2usize, 3, 7, 13] {
            let (par_segs, _) =
                detect_speech(&track, &tiny_frame_cfg, workers).expect("parallel streaming VAD");
            assert_eq!(
                par_segs, serial_segs,
                "worker count {workers} must match serial streaming VAD bit-for-bit"
            );
        }

        // Verify BudgetLease enforcement: an impossibly tiny 1 KiB ceiling truthfully
        // refuses the radix table in Standard mode, while YOLO mode lifts the software cap.
        let tiny_ceiling = memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(1_024),
            ..memory_budget::effective_config()
        };
        {
            let _local = memory_budget::enter_local_config(tiny_ceiling);
            let err = detect_speech(&track, &tiny_frame_cfg, 2)
                .expect_err("1 KiB Standard ceiling must refuse radix working set");
            assert!(
                err.to_lowercase().contains("memory") || err.to_lowercase().contains("budget"),
                "{err}"
            );
        }
        let yolo_cfg = memory_budget::BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: memory_budget::Ceiling::Bytes(1_024),
            ..memory_budget::effective_config()
        };
        {
            let _local = memory_budget::enter_local_config(yolo_cfg);
            let (yolo_segs, _) = detect_speech(&track, &tiny_frame_cfg, 2)
                .expect("YOLO lifts software budget ceiling for streaming VAD");
            assert_eq!(yolo_segs, serial_segs);
        }
    }

    #[test]
    fn non_finite_or_underflowed_fps_ratios_and_overflowing_transforms_are_refused() {
        // Overflow to +inf: 1e308 / 1e-308 = inf.
        let overflow_err = config_of(&json!({
            "source_fps": 1e308,
            "target_fps": 1e-308,
        }))
        .expect_err("overflowing FPS ratio must be rejected");
        assert!(
            overflow_err.contains("positive finite scale"),
            "{overflow_err}"
        );

        // Underflow to 0.0: 1e-308 / 1e308 = 0.0.
        let underflow_err = config_of(&json!({
            "source_fps": 1e-308,
            "target_fps": 1e308,
        }))
        .expect_err("underflowing FPS ratio must be rejected");
        assert!(
            underflow_err.contains("positive finite scale"),
            "{underflow_err}"
        );

        // Saved defaults also reject invalid FPS ratios.
        let saved = serde_json::from_str::<Map<String, Value>>(
            r#"{"source_fps":1e308,"target_fps":1e-308}"#,
        )
        .unwrap();
        assert!(validate_defaults(&saved).is_err());

        // Operation refuses before writing output.
        let (media, subtitles) = fixture("non-finite-fps-scale");
        let out = media.with_file_name("should-not-exist.srt");
        let err = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": out.display().to_string(),
            "source_fps": 1e308,
            "target_fps": 1e-308,
        }))
        .expect_err("operation must refuse infinite FPS ratio before writing");
        assert!(err.contains("positive finite scale"), "{err}");
        assert!(!out.exists());

        // Finite but huge ratio whose product with cue timing overflows f64 or u64 is also refused.
        let huge_err = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": out.display().to_string(),
            "source_fps": 1e305,
            "target_fps": 1.0,
        }))
        .expect_err("operation must refuse cue timing overflow");
        assert!(huge_err.contains("overflow"), "{huge_err}");
        assert!(!out.exists());

        // Direct transform_cue guards non-finite or non-positive scale and u64 overflow.
        assert!(transform_cue(
            &cue(1_000, 1_200, "x"),
            &segment_fit(0, 0, 0.0, f64::INFINITY)
        )
        .is_err());
        assert!(transform_cue(&cue(1_000, 1_200, "x"), &segment_fit(0, 0, 0.0, 0.0)).is_err());
        assert!(transform_cue(&cue(1_000, 1_200, "x"), &segment_fit(0, 0, 0.0, 1e20)).is_err());
    }

    #[test]
    fn non_array_sources_returns_a_type_error_even_when_source_is_present() {
        let (media, subtitles) = fixture("non-array-sources");
        for malformed in [
            json!("movie.wav"),
            json!(42),
            json!(true),
            json!({"path": "movie.wav"}),
        ] {
            let err_alone = request_of(&json!({
                "sources": malformed,
                "subtitles": subtitles.display().to_string(),
            }))
            .expect_err("malformed sources alone must fail");
            assert!(
                err_alone.contains("not a list of paths"),
                "expected type error for {malformed}: {err_alone}"
            );

            let err_with_source = operation(&json!({
                "action": "analyze",
                "source": media.display().to_string(),
                "sources": malformed,
                "subtitles": subtitles.display().to_string(),
            }))
            .expect_err("malformed sources alongside valid source must not be ignored");
            assert!(
                err_with_source.contains("not a list of paths"),
                "expected type error for {malformed}: {err_with_source}"
            );
        }

        // Explicit null sources alongside a valid source remains allowed.
        let ok = operation(&json!({
            "action": "analyze",
            "source": media.display().to_string(),
            "sources": Value::Null,
            "subtitles": subtitles.display().to_string(),
        }))
        .expect("null sources alongside valid source succeeds");
        assert_eq!(ok["processed"], json!(1));
    }

    #[test]
    fn report_write_failure_reports_error_while_preserving_aligned_output() {
        let (media, subtitles) = fixture("report-failure-preserves");
        let dir = media.parent().unwrap().to_path_buf();
        let aligned = dir.join("aligned.srt");
        let blocker_file = dir.join("not-a-directory");
        std::fs::write(&blocker_file, b"file").unwrap();
        let bad_report = blocker_file.join("report.json");

        let err = operation(&json!({
            "action": "apply",
            "source": media.display().to_string(),
            "subtitles": subtitles.display().to_string(),
            "output": aligned.display().to_string(),
            "report": bad_report.display().to_string(),
        }))
        .expect_err("failed requested report write must surface an error");
        assert!(err.contains("Aligned output preserved"), "{err}");
        assert!(err.contains("aligned.srt"), "{err}");
        assert!(err.contains("report"), "{err}");
        assert!(
            aligned.is_file(),
            "aligned output must remain preserved on disk"
        );
        let cues = parse_srt(&std::fs::read_to_string(&aligned).unwrap()).unwrap();
        assert_eq!(cues.len(), 2);
    }
}
