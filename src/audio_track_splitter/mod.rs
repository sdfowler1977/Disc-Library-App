//! The audio track / song splitter.
//!
//! A continuous recording - a live set, a lecture, a whole side of an album -
//! arrives as one audio file, and the listener wants it as songs. This module
//! decodes the input in process through the codecs it owns, listens for the
//! places where one track ends and the next begins, and writes one real file
//! per track in the container the caller asked for.
//!
//! Two cues find the boundaries. The first is silence: a windowed level in
//! decibels relative to full scale, a hysteresis band that keeps one loud
//! window from cutting a silent stretch in two, and a minimum gap that keeps
//! a breath from becoming a track break. The second is the fade: an envelope
//! minimum that sits far below both of its shoulders over a short span is a
//! fade floor, and a cut is drawn at it even when the floor never reaches the
//! silence threshold. The caller may add manual points; a manual point inside
//! a detected gap replaces that gap's cut.
//!
//! Nothing leaves the process: every container this module reads is read by
//! its own code, and every container it writes is written by its own code. No
//! external program runs at any point.

pub mod aac;
pub mod aac_lc;
pub mod audio_codecs;
pub mod mkv_audio;
pub mod mp4_audio;
pub mod stream;
pub mod tags;

pub use stream::OUTPUT_FORMAT_CHOICES;

use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::memory_budget::{BudgetPolicy, ResourceMode, UNBOUNDED_CEILING};
use audio_codecs::PcmTrack;
use stream::{
    decode_input, decode_input_with_workers, detect_format, render_output, resolve_output_format,
    InputFormat, OutputFormat, R, READABLE_FORMATS, WRITABLE_FORMATS,
};
use tags::{read_input_tags, tag_form, TrackTags};

/// The silence threshold the detector applies when no setting replaces it,
/// in decibels relative to full scale.
const DEFAULT_SILENCE_THRESHOLD_DB: f64 = -54.0;

/// The silence that has to last for a cut, in seconds, when no setting
/// replaces it.
const DEFAULT_MIN_SILENCE_SECONDS: f64 = 0.3;

/// Whether fade floors count as cuts when no setting replaces it.
const DEFAULT_DETECT_FADES: bool = true;

/// The silence kept at the tail of the outgoing track, in milliseconds, when
/// no setting replaces it.
const DEFAULT_PADDING_MS: u64 = 0;

/// The output container the split applies when no setting replaces it.
const DEFAULT_OUTPUT_FORMAT: &str = "source";

/// The output file name template the split applies when no setting replaces
/// it.
const DEFAULT_NAME_TEMPLATE: &str = "{index:02} - {title}";

/// Whether the split files carry playback tags when no setting replaces it.
const DEFAULT_WRITE_TAGS: bool = true;

/// The number of samples per channel one analysis window covers.
const WINDOW_FRAMES: usize = 1024;

/// The hysteresis band: a silent window has to rise this far above the
/// silence threshold before the detector leaves the silent state.
const HYSTERESIS_DB: f64 = 6.0;

/// The number of consecutive windows that confirm entering or leaving
/// silence, so one loud window cannot cut a silent stretch in two.
const HYSTERESIS_WINDOWS: usize = 2;

/// A loud dip this long, in seconds, that sits inside a longer silent
/// stretch is bridged across instead of cutting the stretch in two.
const MAX_DIP_SECONDS: f64 = 0.08;

/// The envelope drop a fade floor has to sit at on both of its shoulders,
/// in decibels.
const FADE_DEPTH_DB: f64 = 18.0;

/// The span of envelope a fade floor is compared against, in seconds.
const FADE_SPAN_SECONDS: f64 = 0.4;

/// The detector settings one split runs with, already validated.
pub struct SplitPolicy {
    /// The level a stretch of audio has to fall below to count as silence,
    /// in decibels below full scale.
    pub silence_threshold_db: f64,
    /// The shortest stretch of silence that counts as a cut, in seconds.
    pub min_silence_seconds: f64,
    /// Whether a fade floor counts as a cut on its own.
    pub detect_fades: bool,
    /// The silence kept on each side of a cut, in milliseconds.
    pub padding_ms: u64,
    /// The cuts the caller named, in seconds from the start.
    pub manual_seconds: Vec<f64>,
}

impl SplitPolicy {
    /// The detector settings for one split: the silence floor, the shortest
    /// silence that counts as a cut, whether a fade counts, the silence kept
    /// on each side of a cut and the cuts the caller named.
    pub fn new(
        silence_threshold_db: f64,
        min_silence_seconds: f64,
        detect_fades: bool,
        padding_ms: u64,
        manual_seconds: Vec<f64>,
    ) -> Self {
        Self {
            silence_threshold_db,
            min_silence_seconds,
            detect_fades,
            padding_ms,
            manual_seconds,
        }
    }
}

/// What produced one cut between two tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryKind {
    /// A stretch of silence at or below the threshold.
    Silence,
    /// A fade floor: an envelope minimum below both of its shoulders.
    Fade,
    /// A point the caller named.
    Manual,
    /// A point the capture's own metadata named.
    Metadata,
}

impl BoundaryKind {
    /// The label the track list reports this boundary by.
    pub fn label(self) -> &'static str {
        match self {
            Self::Silence => "silence",
            Self::Fade => "fade",
            Self::Manual => "manual",
            Self::Metadata => "metadata",
        }
    }
}

/// One cut: the frame it lands on, what produced it, and the gap it sits in.
#[derive(Clone, Copy, Debug)]
pub struct Boundary {
    /// The frame the cut lands on, counted from the start of the track.
    pub frame: u64,
    /// What produced the cut.
    pub kind: BoundaryKind,
    /// The stretch of silence the cut sits in, when it sits in one.
    pub gap: Option<(u64, u64)>,
}

/// Named manual split object with strict closed-schema field checking.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedManualPoint {
    /// The position of the cut, in seconds from the start.
    seconds: f64,
}

/// One manual split point: a number of seconds, or an object naming them.
#[derive(Deserialize)]
#[serde(untagged)]
enum ManualPoint {
    /// The point as a bare number of seconds.
    Seconds(f64),
    /// The point as an object whose `seconds` field names it.
    Named(NamedManualPoint),
}

/// The operation input, with every field this operation understands.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitRequest {
    /// Which of the four actions to run: `analyze`, `split`, `tag` or
    /// `status`. It defaults to `analyze`.
    #[serde(default)]
    action: Option<String>,
    /// The file to analyze, split or tag.
    #[serde(default)]
    input: Option<String>,
    /// The directory the split files are written to; the input's own
    /// directory when it is absent.
    #[serde(default)]
    output_dir: Option<String>,
    /// The path a tagged file is written to; the input itself when it is
    /// absent.
    #[serde(default)]
    output: Option<String>,
    /// The container the split files carry: `source` keeps the input's own.
    #[serde(default)]
    output_format: Option<String>,
    /// The silence threshold in decibels relative to full scale.
    #[serde(default)]
    silence_threshold_db: Option<f64>,
    /// The silence that has to last for a cut, in seconds.
    #[serde(default)]
    min_silence_seconds: Option<f64>,
    /// Whether fade floors count as cuts.
    #[serde(default)]
    detect_fades: Option<bool>,
    /// The silence kept at the tail of the outgoing track, in milliseconds.
    #[serde(default)]
    padding_ms: Option<u64>,
    /// The output file name template; `{index}`, `{title}`, `{artist}` and
    /// `{album}` are the placeholders it carries.
    #[serde(default)]
    name_template: Option<String>,
    /// Whether the split files carry playback tags.
    #[serde(default)]
    write_tags: Option<bool>,
    /// Whether a JSON track sheet is written beside the split files.
    #[serde(default)]
    track_sheet: Option<bool>,
    /// Points the caller names as cuts, in seconds from the start.
    #[serde(default)]
    manual_splits: Option<Vec<ManualPoint>>,
    /// Tags the tag action writes over the file's own.
    #[serde(default)]
    tags: Option<TrackTags>,
}

/// Run one audio track splitter operation.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: SplitRequest = serde_json::from_value(input.clone())
        .map_err(|e| format!("audio_track_splitter: {e}"))?;
    let policy = policy_from(&request)?;
    match request.action.as_deref().unwrap_or("analyze") {
        "analyze" => analyze(&request, &policy),
        "split" => split(&request, &policy),
        "tag" => tag(&request),
        "status" => status(&request),
        other => Err(format!(
            "audio_track_splitter: unknown action {other:?}; expected analyze, split, tag or status"
        )),
    }
}

/// Validate the detector policy without loading media or running an action.
pub fn validate_policy(input: &Value) -> R<()> {
    let request: SplitRequest = serde_json::from_value(input.clone())
        .map_err(|e| format!("audio_track_splitter: {e}"))?;
    policy_from(&request).map(|_| ())
}

/// The fields that may be persisted as saved defaults for
/// `audio_track_splitter`. Request-specific fields (`action`, `input`,
/// `output_dir`, `output`, `track_sheet`, `manual_splits`, `tags`) belong
/// to individual invocations and are rejected by both persistence validation
/// and runtime default loading through this shared allowlist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "silence_threshold_db",
    "min_silence_seconds",
    "detect_fades",
    "padding_ms",
    "output_format",
    "name_template",
    "write_tags",
];

/// Validate one saved operation document against this operation's saved
/// defaults allowlist and value bounds.
///
/// Any key outside [`SAVED_DEFAULT_FIELDS`], any null value, or any value
/// that fails type/range/template checks is refused here before it can be
/// written to `studio.json` or redirect a later run.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "audio_track_splitter: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!(
                "audio_track_splitter: saved default `{key}` cannot be null"
            ));
        }
    }
    let request: SplitRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|e| format!("audio_track_splitter: {e}"))?;
    policy_from(&request)?;
    if let Some(format) = request.output_format.as_deref() {
        OutputFormat::from_option(format).map_err(|e| format!("audio_track_splitter: {e}"))?;
    }
    if let Some(template) = request.name_template.as_deref() {
        render_name("audio_track_splitter", template, 1, "title", "artist", "album")?;
    }
    Ok(())
}

/// Validate one dotted `audio_track_splitter.<field>` setting value using the
/// exact same [`validate_defaults`] rules enforced on whole-JSON saved
/// defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// Build the detector policy from the request, validating every value.
fn policy_from(request: &SplitRequest) -> R<SplitPolicy> {
    let threshold = request
        .silence_threshold_db
        .unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB);
    if !threshold.is_finite() || threshold < -120.0 || threshold > 0.0 {
        return Err(format!(
            "audio_track_splitter: silence_threshold_db must be a level between -120 and 0, got {threshold}"
        ));
    }
    let min_silence = request
        .min_silence_seconds
        .unwrap_or(DEFAULT_MIN_SILENCE_SECONDS);
    if !min_silence.is_finite() || min_silence <= 0.0 || min_silence > 30.0 {
        return Err(format!(
            "audio_track_splitter: min_silence_seconds must be above zero and at most 30, got {min_silence}"
        ));
    }
    let padding_ms = request.padding_ms.unwrap_or(DEFAULT_PADDING_MS);
    if padding_ms > 10_000 {
        return Err(format!(
            "audio_track_splitter: padding_ms must be at most 10000, got {padding_ms}"
        ));
    }
    let mut manual_seconds = Vec::new();
    if let Some(points) = &request.manual_splits {
        for point in points {
            let seconds = match point {
                ManualPoint::Seconds(value) => *value,
                ManualPoint::Named(NamedManualPoint { seconds }) => *seconds,
            };
            if !seconds.is_finite() || seconds < 0.0 || seconds > 86_400.0 {
                return Err(format!(
                    "audio_track_splitter: manual split points must be seconds between 0 and 86400, got {seconds}"
                ));
            }
            manual_seconds.push(seconds);
        }
    }
    Ok(SplitPolicy {
        silence_threshold_db: threshold,
        min_silence_seconds: min_silence,
        detect_fades: request.detect_fades.unwrap_or(DEFAULT_DETECT_FADES),
        padding_ms,
        manual_seconds,
    })
}

/// Monotonic sequence for on-demand R16 memory-budget leases and atomic temp files.
static RESOURCE_SEQ: AtomicU64 = AtomicU64::new(1);

/// RAII lease tying an active audio track splitter memory allocation to the
/// process-wide R16 [`crate::memory_budget`] residency ledger so buffers load
/// and unload on demand in Standard, Performance, and YOLO modes.
struct BudgetLease {
    name: String,
}

impl Drop for BudgetLease {
    fn drop(&mut self) {
        crate::memory_budget::unload_shared(&self.name);
    }
}

/// Reserve `bytes` against the active R16 memory budget before allocating or
/// staging large audio buffers. In YOLO mode software caps are lifted so no
/// artificial ceiling refusal occurs; in Standard and Performance modes an
/// over-budget request returns a truthful allocation-failure recovery error
/// without disturbing resident modules or writing partial output.
fn acquire_budget(policy: &BudgetPolicy, phase: &str, bytes: u64) -> R<BudgetLease> {
    let seq = RESOURCE_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = format!("audio_track_splitter.{phase}.{seq}");
    match crate::memory_budget::load_shared(&name, bytes, 0) {
        Ok(_) => Ok(BudgetLease { name }),
        Err(failure) => Err(format!(
            "audio_track_splitter: {phase} requires {bytes} bytes which exceeds the active {} memory budget ceiling ({} bytes; {} bytes resident); switch to Performance or YOLO mode or raise memory_budget.ceiling_bytes",
            policy.mode.label(),
            failure.ceiling,
            failure.resident,
        )),
    }
}

/// Worker concurrency for track splitting under the active R16 resource mode:
/// - Standard: obeys `RuntimeLimits::parallel_encodes` (conservative cap)
/// - Performance: scales toward half of usable host cores
/// - YOLO: lifts software thread caps and uses all available CPU cores
fn split_worker_count(policy: &BudgetPolicy, plan_count: usize) -> usize {
    if plan_count <= 1 {
        return 1;
    }
    let limits = policy.runtime_limits();
    let max_workers = match policy.mode {
        ResourceMode::Standard => limits.parallel_encodes,
        ResourceMode::Performance => (limits.cpu_cores / 2).max(limits.parallel_encodes),
        ResourceMode::Yolo => limits.cpu_cores,
    };
    max_workers.min(plan_count).max(1)
}

/// Format the active R16 resource budget summary reported by splitter actions.
fn resource_budget_summary(
    policy: &BudgetPolicy,
    workers: usize,
    batches: Option<usize>,
) -> Value {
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
    if let Some(batch_count) = batches {
        obj.insert("batches".into(), json!(batch_count));
    }
    Value::Object(obj)
}

/// Estimate peak working-set bytes to encode one sliced track in memory
/// (sliced `f32` PCM buffer plus encoded output container bytes).
fn estimate_track_working_bytes(
    format: OutputFormat,
    frames: u64,
    channels: usize,
    bit_depth: u8,
    is_float: bool,
) -> u64 {
    let samples = frames.saturating_mul(channels.max(1) as u64);
    let pcm_slice = samples.saturating_mul(std::mem::size_of::<f32>() as u64);
    let bytes_per_sample: u64 = match format {
        OutputFormat::Wav => {
            if is_float {
                4
            } else {
                u64::from((bit_depth / 8).clamp(1, 4))
            }
        }
        OutputFormat::Aiff => {
            if is_float {
                4
            } else {
                3
            }
        }
        OutputFormat::Flac | OutputFormat::Alac => u64::from((bit_depth / 8).clamp(2, 4)),
        OutputFormat::Mp3
        | OutputFormat::Mp2
        | OutputFormat::Ogg
        | OutputFormat::Opus
        | OutputFormat::M4a
        | OutputFormat::M4b
        | OutputFormat::Source => 1,
    };
    let encoded_est = samples.saturating_mul(bytes_per_sample).saturating_add(65_536);
    pcm_slice.saturating_add(encoded_est)
}

/// Partition track indices into R16-budgeted encoding batches. In YOLO mode
/// (or when no finite system ceiling applies), all tracks dispatch together;
/// in Standard and Performance modes each batch fits inside remaining headroom
/// so encoded track buffers flush to disk rather than accumulating in RAM.
fn plan_encode_batches(
    policy: &BudgetPolicy,
    track_estimates: &[u64],
    pcm_resident_bytes: u64,
) -> Vec<Vec<usize>> {
    if track_estimates.is_empty() {
        return Vec::new();
    }
    let limits = policy.runtime_limits();
    if limits.software_caps_lifted || !policy.bounded() {
        return vec![(0..track_estimates.len()).collect()];
    }
    let ceiling = policy.system_ceiling();
    let batch_budget = ceiling.saturating_sub(pcm_resident_bytes).max(1);
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_bytes = 0u64;
    for (idx, &est) in track_estimates.iter().enumerate() {
        if !current.is_empty() && current_bytes.saturating_add(est) > batch_budget {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push(idx);
        current_bytes = current_bytes.saturating_add(est);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// One decoded input: where it came from, what it is, its parsed tags, its
/// decoded audio, and the active R16 residency lease covering its PCM buffer.
struct Loaded {
    path: String,
    format: InputFormat,
    codec: Option<String>,
    tags: TrackTags,
    track: PcmTrack,
    pcm_bytes: u64,
    _pcm_lease: BudgetLease,
}

/// Read and decode one input file under the active R16 memory budget.
///
/// A file that carries no signature this operation reads, a file that is
/// truncated or corrupt part way through, a file that exceeds the active
/// memory ceiling, and a file whose audio decodes to nothing are all refused
/// here, before any output exists. Raw container bytes are released as soon
/// as tags are extracted and PCM is decoded so raw and decoded buffers are
/// not held simultaneously during analysis or splitting.
fn load(path: &str, read_tags: bool, policy: &BudgetPolicy) -> R<Loaded> {
    reject_parent_dir(Path::new(path))?;
    let meta = std::fs::metadata(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let file_bytes = meta.len();
    let input_lease = acquire_budget(policy, "input", file_bytes)?;
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let format = detect_format(&bytes).ok_or_else(|| {
        format!("{path}: the file carries no audio signature this operation reads")
    })?;
    let tags = if read_tags {
        read_input_tags(format, &bytes)
    } else {
        TrackTags::default()
    };
    // The video containers are read here rather than through `decode_input`
    // because the split also needs the codec the file carries, so that a
    // source-format output keeps the container the file's own audio lives in.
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
        other => (
            None,
            decode_input_with_workers(
                other,
                &bytes,
                Path::new(path),
                split_worker_count(policy, usize::MAX),
            )?,
        ),
    };
    // Release raw container bytes and their budget lease before accounting for
    // the decoded PCM buffer so we avoid double-counting both buffers.
    drop(bytes);
    drop(input_lease);
    if track.frames() == 0 {
        return Err(format!("{path}: the file decoded to zero audio frames"));
    }
    let pcm_bytes = (track.samples.len() as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64);
    let pcm_lease = acquire_budget(policy, "pcm", pcm_bytes)?;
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

/// The windowed level of one track in decibels relative to full scale, one
/// entry per analysis window.
fn window_levels(track: &PcmTrack) -> Vec<f64> {
    let channels = track.channels.max(1);
    let stride = WINDOW_FRAMES * channels;
    let mut levels = Vec::with_capacity(track.samples.len() / stride + 1);
    for window in track.samples.chunks(stride) {
        let mut sum = 0.0f64;
        for sample in window {
            sum += f64::from(*sample) * f64::from(*sample);
        }
        let rms = (sum / window.len() as f64).max(0.0).sqrt();
        levels.push(if rms > 1e-10 {
            (20.0 * rms.log10()).max(-120.0)
        } else {
            -120.0
        });
    }
    levels
}

/// Find every cut between two tracks of one decoded input.
///
/// The silence state machine runs over the windowed levels with a
/// hysteresis band, short loud dips inside a longer silent stretch are
/// bridged across, and gaps shorter than the minimum are dropped. When fade
/// detection is on, an envelope minimum that sits below both of its shoulders
/// by the fade depth over the fade span is a fade floor and carries a cut of
/// its own. Manual points replace the cut of the gap that contains them and
/// add their own cut anywhere else. Every cut is clamped inside the input.
pub fn detect_boundaries(track: &PcmTrack, policy: &SplitPolicy) -> R<Vec<Boundary>> {
    let levels = window_levels(track);
    if levels.is_empty() {
        return Err("The input carries no audio to split".into());
    }
    let rate = u64::from(track.sample_rate.max(1));
    let total_frames = track.frames() as u64;
    let window_frames = WINDOW_FRAMES as u64;
    let exit_db = policy.silence_threshold_db + HYSTERESIS_DB;
    let min_silence_frames = (policy.min_silence_seconds * rate as f64) as u64;
    let max_dip_frames = (MAX_DIP_SECONDS * rate as f64) as u64;
    let padding_frames = (policy.padding_ms as f64 * rate as f64 / 1000.0) as u64;

    // The level-triggered silence state machine: a window enters silence
    // after two consecutive windows at or below the threshold and leaves it
    // after two consecutive windows above the threshold plus the hysteresis
    // band, so one loud window cannot cut a silent stretch in two.
    let mut gaps: Vec<(u64, u64)> = Vec::new();
    let mut in_silence = false;
    let mut quiet_run = 0usize;
    let mut loud_run = 0usize;
    let mut gap_start = 0u64;
    for (index, &level) in levels.iter().enumerate() {
        let frame = index as u64 * window_frames;
        if in_silence {
            if level > exit_db {
                loud_run += 1;
                if loud_run >= HYSTERESIS_WINDOWS {
                    in_silence = false;
                    loud_run = 0;
                    gaps.push((
                        gap_start,
                        frame.saturating_sub((HYSTERESIS_WINDOWS as u64 - 1) * window_frames),
                    ));
                }
            } else {
                loud_run = 0;
            }
            quiet_run = 0;
        } else if level <= policy.silence_threshold_db {
            quiet_run += 1;
            if quiet_run >= HYSTERESIS_WINDOWS {
                in_silence = true;
                quiet_run = 0;
                gap_start = frame.saturating_sub((HYSTERESIS_WINDOWS as u64 - 1) * window_frames);
            }
        } else {
            quiet_run = 0;
        }
    }
    if in_silence {
        gaps.push((gap_start, total_frames));
    }

    // A short loud dip that sits inside a longer silent stretch is bridged
    // across: the two silent stretches and the dip between them are one
    // gap, not two cuts.
    let mut bridged: Vec<(u64, u64)> = Vec::with_capacity(gaps.len());
    for gap in gaps {
        match bridged.last_mut() {
            Some(previous) if gap.0.saturating_sub(previous.1) < max_dip_frames => {
                previous.1 = previous.1.max(gap.1);
            }
            _ => bridged.push(gap),
        }
    }
    let gaps: Vec<(u64, u64)> = bridged
        .into_iter()
        .filter(|(start, end)| end.saturating_sub(*start) >= min_silence_frames)
        .collect();

    // One cut per gap, drawn at the middle of the gap shifted by the
    // padding and clamped inside the gap, so the cut never leaves its own
    // silence.
    let mut boundaries: Vec<Boundary> = gaps
        .iter()
        .map(|&(start, end)| {
            let middle = start + (end - start) / 2;
            let high = end.saturating_sub(1).max(start + 1);
            Boundary {
                frame: (middle + padding_frames).clamp(start + 1, high),
                kind: BoundaryKind::Silence,
                gap: Some((start, end)),
            }
        })
        .collect();

    // The fade cue: an envelope minimum that sits at least the fade depth
    // below both of its shoulders over the fade span is a fade floor, and a
    // cut is drawn at it even when the floor never reaches the silence
    // threshold.
    if policy.detect_fades {
        // The fade span in seconds, carried in analysis windows: the envelope
        // levels are one entry per window, so the shoulder slices and the
        // length gate below count windows, not frames.
        let span = (((FADE_SPAN_SECONDS * rate as f64) / WINDOW_FRAMES as f64) as usize).max(1);
        if levels.len() > 2 * span {
            for index in span..levels.len() - span {
                let floor = levels[index];
                let before = levels[index - span..index]
                    .iter()
                    .fold(f64::MIN, |acc, &level| acc.max(level));
                let after = levels[index + 1..index + span + 1]
                    .iter()
                    .fold(f64::MIN, |acc, &level| acc.max(level));
                if floor > before - FADE_DEPTH_DB || floor > after - FADE_DEPTH_DB {
                    continue;
                }
                if levels[index - span..index + span + 1]
                    .iter()
                    .any(|&level| level < floor)
                {
                    continue;
                }
                // A single quiet window is a moment, not a fade floor: its
                // neighbours have to sit at the floor's depth as well.
                if levels[index - 1] > before - FADE_DEPTH_DB
                    || levels[index + 1] > after - FADE_DEPTH_DB
                {
                    continue;
                }
                let frame = index as u64 * window_frames + window_frames / 2;
                // A floor inside an already found gap carries no extra cut.
                if boundaries
                    .iter()
                    .any(|b| b.gap.is_some_and(|(start, end)| frame >= start && frame < end))
                {
                    continue;
                }
                boundaries.push(Boundary {
                    frame: (frame + padding_frames)
                        .min(total_frames.saturating_sub(1))
                        .max(1),
                    kind: BoundaryKind::Fade,
                    gap: None,
                });
            }
        }
    }

    // A manual point inside a detected gap replaces that gap's cut; a manual
    // point anywhere else adds its own cut. A single-frame track has no
    // interior cut point, so clamping only runs when `total_frames > 1`.
    let mut pending: Vec<u64> = if total_frames > 1 {
        policy
            .manual_seconds
            .iter()
            .map(|seconds| ((seconds * rate as f64) as u64).clamp(1, total_frames - 1))
            .collect()
    } else {
        Vec::new()
    };
    for boundary in boundaries.iter_mut() {
        if let Some((start, end)) = boundary.gap {
            if let Some(position) = pending.iter().position(|&frame| frame > start && frame < end)
            {
                boundary.frame = pending.remove(position);
                boundary.kind = BoundaryKind::Manual;
            }
        }
    }
    for frame in pending {
        boundaries.push(Boundary {
            frame,
            kind: BoundaryKind::Manual,
            gap: None,
        });
    }

    // Drops cuts that land on either end of the input, sorts what remains,
    // and collapses cuts within one window of each other - when a detected
    // cut and a manual cut collide, the manual one stays.
    boundaries.retain(|boundary| boundary.frame > 0 && boundary.frame < total_frames);
    boundaries.sort_by_key(|boundary| boundary.frame);
    let mut kept: Vec<Boundary> = Vec::with_capacity(boundaries.len());
    for boundary in boundaries {
        match kept.last() {
            Some(previous) if boundary.frame - previous.frame < window_frames => {
                if boundary.kind == BoundaryKind::Manual {
                    let _ = std::mem::replace(kept.last_mut().unwrap(), boundary);
                }
            }
            _ => kept.push(boundary),
        }
    }
    Ok(kept)
}

/// The frame spans of the tracks one set of boundaries produces.
pub fn track_spans(total_frames: u64, boundaries: &[Boundary]) -> Vec<(u64, u64)> {
    let mut spans = Vec::with_capacity(boundaries.len() + 1);
    let mut start = 0u64;
    for boundary in boundaries {
        spans.push((start, boundary.frame));
        start = boundary.frame;
    }
    spans.push((start, total_frames));
    spans
}

/// One frame count as seconds, rounded to microseconds.
fn round_seconds(frames: u64, rate: u32) -> f64 {
    ((frames as f64 / f64::from(rate)) * 1e6).round() / 1e6
}

/// The file name of a path without its directory or extension.
fn file_stem(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "track".to_owned())
}

/// Render one output file name from the template.
///
/// The context names the operation in the refusal, so the caller that owns
/// the template is named in the message.
pub fn render_name(
    context: &str,
    template: &str,
    index: usize,
    title: &str,
    artist: &str,
    album: &str,
) -> R<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!("{context}: the name template has an unclosed placeholder at byte {open}")
        })?;
        out.push_str(&render_placeholder(
            context,
            &after[..close],
            index,
            title,
            artist,
            album,
        )?);
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Render one `{placeholder}` of the name template.
fn render_placeholder(
    context: &str,
    spec: &str,
    index: usize,
    title: &str,
    artist: &str,
    album: &str,
) -> R<String> {
    let (name, width) = match spec.split_once(':') {
        Some((name, width)) => (name, Some(width)),
        None => (spec, None),
    };
    match name {
        "index" => match width {
            None => Ok(index.to_string()),
            Some(width) => {
                let (zero_padded, digits) = match width.strip_prefix('0') {
                    Some(rest) => (true, rest),
                    None => (false, width),
                };
                let digits: usize = digits.parse().map_err(|_| {
                    format!(
                        "{context}: the name template placeholder {{{spec}}} needs a numeric width"
                    )
                })?;
                if !(1..=6).contains(&digits) {
                    return Err(format!(
                        "{context}: the name template placeholder {{{spec}}} needs a width between 1 and 6"
                    ));
                }
                Ok(if zero_padded {
                    format!("{index:0width$}", width = digits)
                } else {
                    format!("{index:width$}", width = digits)
                })
            }
        },
        "title" => Ok(title.to_owned()),
        "artist" => Ok(artist.to_owned()),
        "album" => Ok(album.to_owned()),
        other => Err(format!(
            "{context}: unknown placeholder {{{other}}} in the name template; use index, title, artist or album"
        )),
    }
}

/// Make one rendered name safe to use as a file name.
pub fn sanitize_name(name: &str) -> String {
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
    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        "track".to_owned()
    } else {
        trimmed
    }
}

/// Refuse any path carrying a parent-directory component before it can
/// escape the directory the caller asked for.
fn reject_parent_dir(path: &Path) -> R<()> {
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(format!(
            "audio_track_splitter: refusing the path {} because it contains '..'",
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

/// Refuse a destination that is a symlink, an existing file the caller did
/// not ask to update in place, or the source file itself.
fn ensure_writable_output(target: &Path, source: &Path, in_place: bool) -> R<()> {
    reject_parent_dir(target)?;
    match std::fs::symlink_metadata(target) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "audio_track_splitter: refusing to write through the symlink {}",
                    target.display()
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Cannot inspect {}: {error}", target.display())),
    }
    if !in_place && resolves_to_same_file(target, source) {
        return Err(format!(
            "audio_track_splitter: refusing to overwrite the source file {}",
            source.display()
        ));
    }
    if !in_place && std::fs::symlink_metadata(target).is_ok() {
        return Err(format!(
            "audio_track_splitter: refusing to overwrite the existing file {}",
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
                    "audio_track_splitter: refusing to write into the symlink {}",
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

/// Report the tracks of one input without writing any audio.
fn analyze(request: &SplitRequest, policy: &SplitPolicy) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .ok_or("audio_track_splitter: the analyze action needs an input file")?;
    let budget = crate::memory_budget::shared_system_policy();
    let loaded = load(path, false, &budget)?;
    let boundaries = detect_boundaries(&loaded.track, policy)?;
    let total_frames = loaded.track.frames() as u64;
    let spans = track_spans(total_frames, &boundaries);
    let rate = loaded.track.sample_rate.max(1);
    let tracks: Vec<Value> = spans
        .iter()
        .enumerate()
        .map(|(index, &(start, end))| {
            json!({
                "index": index + 1,
                "start_frame": start,
                "end_frame": end,
                "start_seconds": round_seconds(start, rate),
                "end_seconds": round_seconds(end, rate),
                "duration_seconds": round_seconds(end - start, rate),
                "start_boundary": if index == 0 { "start" } else { boundaries[index - 1].kind.label() },
                "end_boundary": if index + 1 == spans.len() { "end" } else { boundaries[index].kind.label() },
            })
        })
        .collect();
    Ok(json!({
        "action": "analyze",
        "input": loaded.path,
        "format": loaded.format.name(),
        "sample_rate": rate,
        "channels": loaded.track.channels,
        "bit_depth": loaded.track.bit_depth,
        "duration_seconds": round_seconds(total_frames, rate),
        "track_count": tracks.len(),
        "tracks": tracks,
        "resource_budget": resource_budget_summary(&budget, 1, None),
    }))
}

/// Create a unique sibling temp file beside `target`, write `bytes`, call
/// `sync_all`, and return the temp path for atomic rename on commit.
fn stage_sibling_temp(target: &Path, bytes: &[u8]) -> R<PathBuf> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let leaf = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "output".to_owned());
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
            Err(err) => return Err(format!("Cannot stage temp file for {}: {err}", target.display())),
        }
    }
    Err(format!(
        "Cannot allocate unique temporary file for {}",
        target.display()
    ))
}

/// Atomically write `bytes` to `target` via sibling temp file + `sync_all` +
/// `rename`, cleaning up the temp file on any error so an existing file is
/// never truncated or corrupted on failure.
fn write_atomic(target: &Path, bytes: &[u8]) -> R<()> {
    let tmp = stage_sibling_temp(target, bytes)?;
    if let Err(err) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("Cannot commit {}: {err}", target.display()));
    }
    Ok(())
}

/// Guard tracking staged sibling temp files across a multi-file `split` so
/// any error during encoding, staging, or commit cleans up all temporary and
/// partially committed outputs without leaving a broken set behind.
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
                return Err(format!("Cannot commit {}: {err}", final_path.display()));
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

/// Split one input into one file per detected track.
///
/// Every track is encoded, verified, and staged to a sibling temporary file
/// in R16-budgeted parallel batches before a single destination path is
/// committed, so a failure part way through leaves no partial set behind and
/// encoded track buffers never accumulate unboundedly in RAM under Standard
/// or Performance ceilings. In YOLO mode software memory and worker caps are
/// lifted to saturate all available CPU cores.
fn split(request: &SplitRequest, policy: &SplitPolicy) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .ok_or("audio_track_splitter: the split action needs an input file")?;
    let budget = crate::memory_budget::shared_system_policy();
    let loaded = load(path, true, &budget)?;
    let boundaries = detect_boundaries(&loaded.track, policy)?;
    let total_frames = loaded.track.frames() as u64;
    let spans = track_spans(total_frames, &boundaries);
    let rate = loaded.track.sample_rate.max(1);
    let channels = loaded.track.channels.max(1);

    let requested = match request.output_format.as_deref() {
        Some(value) => OutputFormat::from_option(value)?,
        None => OutputFormat::Source,
    };
    let out_format = resolve_output_format(requested, loaded.format, loaded.codec.as_deref())?;

    let input_tags = &loaded.tags;
    let write_tags = request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS);
    let template = request
        .name_template
        .clone()
        .unwrap_or_else(|| DEFAULT_NAME_TEMPLATE.to_owned());
    let title = input_tags
        .title
        .clone()
        .unwrap_or_else(|| file_stem(&loaded.path));
    let artist = input_tags.artist.clone().unwrap_or_default();
    let album = input_tags.album.clone().unwrap_or_default();

    let out_dir = match request.output_dir.as_deref() {
        Some(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => Path::new(&loaded.path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    ensure_output_dir(&out_dir)?;

    // Build and validate every destination plan before encoding so filename
    // collisions and overwrite refusals fail fast without wasting CPU.
    struct TrackPlan {
        start: u64,
        end: u64,
        file_path: PathBuf,
        tags: TrackTags,
        receipt: Value,
        estimated_bytes: u64,
    }
    let source_path = Path::new(&loaded.path);
    let mut plans: Vec<TrackPlan> = Vec::with_capacity(spans.len());
    let mut seen_names: BTreeMap<String, usize> = BTreeMap::new();
    for (index, &(start, end)) in spans.iter().enumerate() {
        let mut tags = TrackTags::default();
        if write_tags {
            tags = input_tags.clone();
            tags.track_number = Some((index + 1) as u16);
            tags.track_total = Some(spans.len() as u16);
        }
        let name = render_name(
            "audio_track_splitter",
            &template,
            index + 1,
            &title,
            &artist,
            &album,
        )?;
        let file_name = sanitize_name(&name);
        let file_path = out_dir.join(format!("{}.{}", file_name, out_format.extension()));
        if let Some(previous) = seen_names.insert(file_name.clone(), index + 1) {
            return Err(format!(
                "audio_track_splitter: the name template gives tracks {previous} and {} the same file name; include {{index}} to tell them apart",
                index + 1
            ));
        }
        ensure_writable_output(&file_path, source_path, false)?;
        let end_boundary = if index + 1 == spans.len() {
            "end"
        } else {
            boundaries[index].kind.label()
        };
        let receipt = json!({
            "index": index + 1,
            "path": file_path.to_string_lossy(),
            "file_name": format!("{}.{}", file_name, out_format.extension()),
            "start_seconds": round_seconds(start, rate),
            "end_seconds": round_seconds(end, rate),
            "duration_seconds": round_seconds(end - start, rate),
            "end_boundary": end_boundary,
        });
        let estimated_bytes = estimate_track_working_bytes(
            out_format,
            end.saturating_sub(start),
            channels,
            loaded.track.bit_depth,
            loaded.track.float,
        );
        plans.push(TrackPlan {
            start,
            end,
            file_path,
            tags,
            receipt,
            estimated_bytes,
        });
    }
    let sheet_path = if request.track_sheet.unwrap_or(false) {
        Some(out_dir.join(format!("{}.tracks.json", file_stem(&loaded.path))))
    } else {
        None
    };
    if let Some(sheet_path) = &sheet_path {
        ensure_writable_output(sheet_path, source_path, false)?;
    }

    let track_estimates: Vec<u64> = plans.iter().map(|p| p.estimated_bytes).collect();
    let batches = plan_encode_batches(&budget, &track_estimates, loaded.pcm_bytes);
    let workers = split_worker_count(&budget, plans.len());

    let out_dir_existed = out_dir.exists();
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Cannot create {}: {e}", out_dir.display()))?;

    let encode_and_stage = |plan: &TrackPlan| -> R<PathBuf> {
        let start_idx = plan.start as usize * channels;
        let end_idx = plan.end as usize * channels;
        let slice = &loaded.track.samples[start_idx..end_idx];
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(slice.len())
            .map_err(|_| format!("Cannot allocate {} samples for split track", slice.len()))?;
        samples.extend_from_slice(slice);
        let mut track = PcmTrack::new(rate, channels, samples);
        track.bit_depth = loaded.track.bit_depth;
        track.float = loaded.track.float;
        track.language = loaded.track.language;
        let bytes = render_output(out_format, &track, &plan.tags, 0)?;
        stage_sibling_temp(&plan.file_path, &bytes)
    };

    let mut staged = StagedSet::new(plans.len() + usize::from(sheet_path.is_some()));
    let mut run_batches = || -> R<()> {
        for batch in &batches {
            let batch_bytes: u64 = batch
                .iter()
                .map(|&idx| plans[idx].estimated_bytes)
                .fold(0u64, u64::saturating_add);
            let _batch_lease = acquire_budget(&budget, "encode_batch", batch_bytes)?;
            let batch_workers = workers.min(batch.len()).max(1);
            if batch_workers <= 1 {
                for &idx in batch {
                    let tmp = encode_and_stage(&plans[idx])?;
                    staged.push(tmp, plans[idx].file_path.clone());
                }
            } else {
                let cursor = AtomicUsize::new(0);
                let plans_ref = &plans;
                let batch_ref = batch.as_slice();
                let worker_fn = &encode_and_stage;
                let worker_results: Vec<Vec<(usize, R<PathBuf>)>> = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(batch_workers);
                    for _ in 0..batch_workers {
                        handles.push(scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let pos = cursor.fetch_add(1, Ordering::Relaxed);
                                if pos >= batch_ref.len() {
                                    break;
                                }
                                let idx = batch_ref[pos];
                                local.push((pos, worker_fn(&plans_ref[idx])));
                            }
                            local
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|handle| handle.join().unwrap_or_default())
                        .collect()
                });
                let mut slots: Vec<Option<R<PathBuf>>> = (0..batch.len()).map(|_| None).collect();
                for group in worker_results {
                    for (pos, res) in group {
                        slots[pos] = Some(res);
                    }
                }
                let mut first_err: Option<String> = None;
                for (pos, slot) in slots.into_iter().enumerate() {
                    match slot {
                        Some(Ok(tmp)) => staged.push(tmp, plans[batch[pos]].file_path.clone()),
                        Some(Err(err)) => {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                        None => {
                            if first_err.is_none() {
                                first_err = Some(
                                    "audio_track_splitter: track worker did not produce output"
                                        .into(),
                                );
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
            }
        }
        Ok(())
    };

    if let Err(err) = run_batches() {
        drop(staged);
        if !out_dir_existed {
            let _ = std::fs::remove_dir(&out_dir);
        }
        return Err(err);
    }

    let receipts: Vec<Value> = plans.iter().map(|p| p.receipt.clone()).collect();
    let track_sheet = if let Some(sheet_path) = sheet_path {
        let sheet = json!({
            "input": loaded.path,
            "format": out_format.name(),
            "sample_rate": rate,
            "channels": channels,
            "tracks": receipts,
        });
        let sheet_bytes = serde_json::to_vec_pretty(&sheet).map_err(|e| e.to_string())?;
        let tmp_sheet = stage_sibling_temp(&sheet_path, &sheet_bytes)?;
        staged.push(tmp_sheet, sheet_path.clone());
        Some(sheet_path.to_string_lossy().into_owned())
    } else {
        None
    };

    staged.commit()?;

    Ok(json!({
        "action": "split",
        "input": loaded.path,
        "output_format": out_format.name(),
        "track_count": receipts.len(),
        "files": receipts,
        "track_sheet": track_sheet,
        "resource_budget": resource_budget_summary(&budget, workers, Some(batches.len())),
    }))
}

/// Remove leading ID3v2 tag(s) from an MPEG file, accounting for the optional
/// 10-byte ID3v2.4 footer flag and keeping the frame stream untouched.
fn strip_id3v2(bytes: &[u8]) -> R<Vec<u8>> {
    let mut pos = 0usize;
    while bytes.len().saturating_sub(pos) >= 10 && &bytes[pos..pos + 3] == b"ID3" {
        if (bytes[pos + 6] | bytes[pos + 7] | bytes[pos + 8] | bytes[pos + 9]) & 0x80 != 0 {
            return Err("The MPEG file carries an invalid ID3v2 synchsafe size".into());
        }
        let size = ((bytes[pos + 6] as u32) << 21)
            | ((bytes[pos + 7] as u32) << 14)
            | ((bytes[pos + 8] as u32) << 7)
            | (bytes[pos + 9] as u32);
        let footer = if bytes[pos + 3] >= 4 && (bytes[pos + 5] & 0x10) != 0 {
            10usize
        } else {
            0usize
        };
        let end = pos
            .checked_add(10)
            .and_then(|v| v.checked_add(size as usize))
            .and_then(|v| v.checked_add(footer))
            .ok_or("The MPEG file carries an overflowing ID3v2 size")?;
        if end > bytes.len() {
            return Err("The MPEG file carries a truncated ID3v2 tag".into());
        }
        pos = end;
    }
    Ok(bytes[pos..].to_vec())
}

/// Atomically write the tagged bytes to the request's output path or back over
/// the input via sibling temporary file + `sync_all` + `rename`.
fn write_target(input: &str, output: Option<&str>, bytes: &[u8]) -> R<String> {
    let (target, in_place) = match output {
        Some(path) if !path.trim().is_empty() => (PathBuf::from(path), false),
        _ => (PathBuf::from(input), true),
    };
    reject_parent_dir(&target)?;
    ensure_writable_output(&target, Path::new(input), in_place)?;
    if let Some(parent) = target
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    }
    write_atomic(&target, bytes)?;
    Ok(target.to_string_lossy().into_owned())
}

/// The tag form one input container carries its tags in.
fn input_tag_form(format: InputFormat) -> &'static str {
    match format {
        InputFormat::Mp3 => tag_form(OutputFormat::Mp3),
        InputFormat::Flac => tag_form(OutputFormat::Flac),
        InputFormat::Ogg => tag_form(OutputFormat::Ogg),
        InputFormat::Mp4 => tag_form(OutputFormat::M4a),
        InputFormat::Aiff => tag_form(OutputFormat::Aiff),
        InputFormat::Wav | InputFormat::Mkv | InputFormat::Sol => tag_form(OutputFormat::Wav),
    }
}

/// Re-tag one existing media file in place or at a new path without decoding
/// or re-encoding any audio or video streams.
///
/// The file's own playback tags are the base and the request's explicit tags
/// win over them; with tags off the playback tags are stripped. Every
/// supported container — MPEG Layer II/III (ID3v2.4), FLAC (`VORBIS_COMMENT`),
/// Ogg Vorbis & Ogg Opus (comment header packet), MP4/M4A/MOV (`moov/udta/meta/ilst`
/// with full `stco`/`co64` rebasing across all video/audio/auxiliary tracks),
/// and AIFF/AIFF-C (`ID3 ` chunk) — is patched losslessly and committed
/// atomically. A container this operation writes no tag block for is reported
/// honestly instead of being rewritten.
fn tag(request: &SplitRequest) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .ok_or("audio_track_splitter: the tag action needs an input file")?;
    reject_parent_dir(Path::new(path))?;
    if let Some(output) = request.output.as_deref() {
        reject_parent_dir(Path::new(output))?;
    }
    let budget = crate::memory_budget::shared_system_policy();
    let meta = std::fs::metadata(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let file_bytes = meta.len();
    // Reserve input + patched output working set against the active R16 budget.
    let _tag_lease = acquire_budget(&budget, "tag", file_bytes.saturating_mul(2))?;
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let format = detect_format(&bytes).ok_or_else(|| {
        format!("{path}: the file carries no audio signature this operation reads")
    })?;
    let write_tags = request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS);

    // Determine the exact container family so an explicit output path cannot
    // mislabel an MP2 as MP3, a QuickTime MOV as M4A, or a video MP4 as an
    // audio-only M4A.
    let ogg_codec = if format == InputFormat::Ogg {
        stream::detect_ogg_codec(&bytes)
    } else {
        None
    };
    let mpeg_layer = if format == InputFormat::Mp3 {
        audio_codecs::mpeg_audio::detect_mpeg_layer(&bytes)
    } else {
        None
    };
    let mp4_has_video = format == InputFormat::Mp4 && mp4_audio::mp4_has_video_track(&bytes);
    let mp4_is_mov = format == InputFormat::Mp4
        && (mp4_audio::mp4_is_quicktime(&bytes)
            || Path::new(path)
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("mov")));

    let container = match format {
        InputFormat::Mp3 => match mpeg_layer {
            Some(2) => Some(audio_codecs::AudioFormat::Mp2),
            _ => Some(audio_codecs::AudioFormat::Mp3),
        },
        InputFormat::Flac => Some(audio_codecs::AudioFormat::Flac),
        InputFormat::Ogg => match ogg_codec {
            Some("opus") => Some(audio_codecs::AudioFormat::Opus),
            Some("flac") => None,
            _ => Some(audio_codecs::AudioFormat::Ogg),
        },
        InputFormat::Mp4 => {
            if mp4_is_mov {
                Some(audio_codecs::AudioFormat::Mov)
            } else if mp4_has_video {
                Some(audio_codecs::AudioFormat::Mp4)
            } else {
                Some(audio_codecs::AudioFormat::M4a)
            }
        }
        InputFormat::Aiff => Some(audio_codecs::AudioFormat::Aiff),
        InputFormat::Wav | InputFormat::Mkv | InputFormat::Sol => None,
    };
    if let (Some(output), Some(container)) = (&request.output, container) {
        let target = Path::new(output);
        if target.extension().is_some() {
            let resolved =
                audio_codecs::AudioFormat::resolve_output(target, Some(container.extension()))
                    .map_err(|e| format!("audio_track_splitter: {e}"))?;
            if mp4_has_video && resolved == audio_codecs::AudioFormat::M4a {
                return Err(
                    "audio_track_splitter: refusing to write a video MP4 into an audio-only .m4a output path"
                        .into(),
                );
            }
        }
    }

    let mut tags = TrackTags::default();
    if write_tags {
        if let Some(explicit) = &request.tags {
            tags = explicit.clone();
        }
        let existing = read_input_tags(format, &bytes);
        tags.overlay(&existing);
    }

    let written = match format {
        InputFormat::Mp3 => {
            let frames = strip_id3v2(&bytes)?;
            let layer = mpeg_layer
                .or_else(|| audio_codecs::mpeg_audio::detect_mpeg_layer(&frames))
                .ok_or("The MPEG file carries no valid Layer II or Layer III frames")?;
            audio_codecs::mpeg_audio::verify_mpeg_audio(&frames, layer)?;
            let out = tags::prepend_id3v2(frames, &tags);
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Flac => {
            let out = audio_codecs::flac::patch_flac_comments(&bytes, &tags.vorbis_comments())?;
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Ogg => {
            if ogg_codec == Some("flac") {
                return Ok(json!({
                    "action": "tag",
                    "input": path,
                    "output": null,
                    "tagged": false,
                    "tag_form": input_tag_form(format),
                    "note": "the Ogg FLAC container has no tag writer in this operation",
                    "resource_budget": resource_budget_summary(&budget, 1, None),
                }));
            }
            let out = audio_codecs::ogg::patch_ogg_comments(&bytes, &tags.vorbis_comments())?;
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Mp4 => {
            let out = mp4_audio::patch_mp4_tags(&bytes, &tags)?;
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Aiff => {
            let id3 = tags::build_id3v2(&tags);
            let out = audio_codecs::aiff::patch_id3_chunk(&bytes, id3.as_deref())?;
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Wav | InputFormat::Mkv | InputFormat::Sol => {
            return Ok(json!({
                "action": "tag",
                "input": path,
                "output": null,
                "tagged": false,
                "tag_form": input_tag_form(format),
                "note": "the container has no tag block this operation writes",
                "resource_budget": resource_budget_summary(&budget, 1, None),
            }));
        }
    };

    Ok(json!({
        "action": "tag",
        "input": path,
        "output": written,
        "tagged": true,
        "tag_form": input_tag_form(format),
        "fields_written": tags.vorbis_comments().len(),
        "resource_budget": resource_budget_summary(&budget, 1, None),
    }))
}

/// Report the defaults this operation applies and what it carries.
///
/// The defaults reported are the ones the operation would run with right
/// now: the persisted settings when no explicit field replaces them, the
/// built-in defaults when nothing is persisted.
fn status(request: &SplitRequest) -> R<Value> {
    let budget = crate::memory_budget::shared_system_policy();
    let max_workers = split_worker_count(&budget, usize::MAX);
    let mut output_formats = vec!["source"];
    output_formats.extend(WRITABLE_FORMATS.iter().copied());
    let mut tag_forms = Map::new();
    for name in ["mp3", "flac", "ogg", "m4a", "m4b", "alac", "wav", "aiff"] {
        let format = OutputFormat::from_option(name)?;
        tag_forms.insert(name.to_owned(), json!(tag_form(format)));
    }
    // The codec layer's full format registry: every identifier the settings
    // and the controls accept, with the capability each format carries.
    // `source` and `auto` name no container of their own and are absent.
    let mut format_registry = Vec::new();
    for choice in audio_codecs::FORMAT_CHOICES {
        if let Some(format) = audio_codecs::AudioFormat::from_extension(choice) {
            format_registry.push(json!({
                "format": choice,
                "extension": format.extension(),
                "video": format.supports_video(),
                "multi_track": format.supports_multi_track(),
            }));
        }
    }
    Ok(json!({
        "action": "status",
        "defaults": {
            "silence_threshold_db": request.silence_threshold_db.unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB),
            "min_silence_seconds": request.min_silence_seconds.unwrap_or(DEFAULT_MIN_SILENCE_SECONDS),
            "detect_fades": request.detect_fades.unwrap_or(DEFAULT_DETECT_FADES),
            "padding_ms": request.padding_ms.unwrap_or(DEFAULT_PADDING_MS),
            "output_format": request.output_format.clone().unwrap_or_else(|| DEFAULT_OUTPUT_FORMAT.to_owned()),
            "name_template": request.name_template.clone().unwrap_or_else(|| DEFAULT_NAME_TEMPLATE.to_owned()),
            "write_tags": request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS),
        },
        "input_formats": READABLE_FORMATS,
        "output_formats": output_formats,
        "tag_forms": tag_forms,
        "format_registry": format_registry,
        "boundaries": ["start", "silence", "fade", "manual", "end"],
        "resource_budget": resource_budget_summary(&budget, max_workers, None),
    }))
}
