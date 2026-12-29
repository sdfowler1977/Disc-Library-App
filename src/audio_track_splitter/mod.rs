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
    decode_input, detect_format, render_output, resolve_output_format, InputFormat, OutputFormat,
    R, READABLE_FORMATS, WRITABLE_FORMATS,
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
    let request: SplitRequest =
        serde_json::from_value(input.clone()).map_err(|e| format!("audio_track_splitter: {e}"))?;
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
    let request: SplitRequest =
        serde_json::from_value(input.clone()).map_err(|e| format!("audio_track_splitter: {e}"))?;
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
        render_name(
            "audio_track_splitter",
            template,
            1,
            "title",
            "artist",
            "album",
        )?;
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
fn resource_budget_summary(policy: &BudgetPolicy, workers: usize, batches: Option<usize>) -> Value {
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
    let encoded_est = samples
        .saturating_mul(bytes_per_sample)
        .saturating_add(65_536);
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
            (
                codec,
                decode_input(InputFormat::Mp3, &bytes, Path::new(path))?,
            )
        }
        other => (None, decode_input(other, &bytes, Path::new(path))?),
    };
    // Release raw container bytes and their budget lease before accounting for
    // the decoded PCM buffer so we avoid double-counting both buffers.
    drop(bytes);
    drop(input_lease);
    if track.frames() == 0 {
        return Err(format!("{path}: the file decoded to zero audio frames"));
    }
    let pcm_bytes = (track.samples.len() as u64).saturating_mul(std::mem::size_of::<f32>() as u64);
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
                if boundaries.iter().any(|b| {
                    b.gap
                        .is_some_and(|(start, end)| frame >= start && frame < end)
                }) {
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
            if let Some(position) = pending
                .iter()
                .position(|&frame| frame > start && frame < end)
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
        cleaned.push(
            if character.is_control()
                || matches!(
                    character,
                    '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
                )
            {
                ' '
            } else {
                character
            },
        );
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
        InputFormat::Wav | InputFormat::Mkv => tag_form(OutputFormat::Wav),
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
        InputFormat::Wav | InputFormat::Mkv => None,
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
        InputFormat::Wav | InputFormat::Mkv => {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pcm(sample_rate: u32, channels: usize, frames: usize, freq: f64) -> PcmTrack {
        let mut samples = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            let t = i as f64 / f64::from(sample_rate);
            let v = (std::f64::consts::TAU * freq * t).sin() as f32 * 0.4;
            for _ in 0..channels {
                samples.push(v);
            }
        }
        let mut track = PcmTrack::new(sample_rate, channels, samples);
        track.bit_depth = 16;
        track
    }

    #[test]
    fn ogg_vorbis_and_opus_tags_roundtrip_including_multisegment_comments() {
        let track = test_pcm(48_000, 2, 12_000, 440.0);
        let long_comment = "A".repeat(320);
        let tags = TrackTags {
            title: Some("Opening Set".to_owned()),
            artist: Some("Ensemble North".to_owned()),
            album_artist: Some("Festival Cast".to_owned()),
            album: Some("Winter Broadcast".to_owned()),
            track_number: Some(2),
            track_total: Some(7),
            disc_number: Some(1),
            disc_total: Some(2),
            year: Some(2026),
            genre: Some("Jazz".to_owned()),
            comment: Some(long_comment.clone()),
            ..TrackTags::default()
        };

        let vorbis_bytes = audio_codecs::ogg::encode_ogg_vorbis_with_comments(
            std::slice::from_ref(&track),
            160,
            &tags.vorbis_comments(),
        )
        .unwrap();
        assert_eq!(stream::detect_ogg_codec(&vorbis_bytes), Some("vorbis"));
        let parsed_vorbis = tags::parse_ogg_tags(&vorbis_bytes).expect("vorbis tags parsed");
        assert_eq!(parsed_vorbis, tags);

        let opus_bytes = audio_codecs::opus::encode_ogg_opus(
            std::slice::from_ref(&track),
            128,
            &tags.vorbis_comments(),
        )
        .unwrap();
        assert_eq!(stream::detect_ogg_codec(&opus_bytes), Some("opus"));
        assert_eq!(
            resolve_output_format(OutputFormat::Source, InputFormat::Ogg, Some("opus")).unwrap(),
            OutputFormat::Opus
        );
        let parsed_opus = tags::parse_ogg_tags(&opus_bytes).expect("opus tags parsed");
        assert_eq!(parsed_opus, tags);
    }

    #[test]
    fn mp4_m4a_and_alac_tags_roundtrip_and_mdat_box_size_matches_file() {
        let track = test_pcm(48_000, 2, 8_192, 330.0);
        let tags = TrackTags {
            title: Some("Track One".to_owned()),
            artist: Some("Quartet".to_owned()),
            album_artist: Some("Quartet".to_owned()),
            album: Some("Studio Session".to_owned()),
            track_number: Some(3),
            track_total: Some(9),
            disc_number: Some(1),
            disc_total: Some(1),
            year: Some(2025),
            genre: Some("Acoustic".to_owned()),
            comment: Some("Live room take".to_owned()),
            ..TrackTags::default()
        };

        for codec in [mp4_audio::M4aCodec::Aac, mp4_audio::M4aCodec::Alac] {
            let bytes = mp4_audio::write_m4a(&track, &tags, codec, 0).unwrap();
            let parsed = mp4_audio::read_mp4_tags(&bytes).expect("mp4 tags parsed");
            assert_eq!(parsed, tags);

            // Walk top-level ISO BMFF boxes and verify exact size coverage through EOF.
            let mut pos = 0usize;
            let mut saw_mdat = false;
            while pos + 8 <= bytes.len() {
                let size = u32::from_be_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]) as usize;
                assert!(size >= 8, "invalid box size {size} at {pos}");
                assert!(
                    pos + size <= bytes.len(),
                    "box at {pos} with size {size} overruns file len {}",
                    bytes.len()
                );
                if &bytes[pos + 4..pos + 8] == b"mdat" {
                    saw_mdat = true;
                }
                pos += size;
            }
            assert!(saw_mdat, "missing mdat box");
            assert_eq!(
                pos,
                bytes.len(),
                "mdat box size must cover entire payload through EOF"
            );
        }
    }

    #[test]
    fn id3v22_tags_parse_with_six_byte_frame_headers() {
        let mut body = Vec::new();
        let mut push_v22 = |id: &[u8; 3], text: &str| {
            let payload_len = 1 + text.len();
            body.extend_from_slice(id);
            body.push(((payload_len >> 16) & 0xff) as u8);
            body.push(((payload_len >> 8) & 0xff) as u8);
            body.push((payload_len & 0xff) as u8);
            body.push(0x00); // ISO-8859-1
            body.extend_from_slice(text.as_bytes());
        };
        push_v22(b"TT2", "Vintage Title");
        push_v22(b"TP1", "Vintage Artist");
        push_v22(b"TAL", "Vintage Album");
        push_v22(b"TRK", "4/10");
        push_v22(b"TYE", "1998");

        let sz = body.len() as u32;
        let mut tag = Vec::new();
        tag.extend_from_slice(b"ID3");
        tag.push(2); // v2.2
        tag.push(0);
        tag.push(0);
        tag.push(((sz >> 21) & 0x7f) as u8);
        tag.push(((sz >> 14) & 0x7f) as u8);
        tag.push(((sz >> 7) & 0x7f) as u8);
        tag.push((sz & 0x7f) as u8);
        tag.extend_from_slice(&body);

        let parsed = tags::parse_id3v2(&tag).expect("v2.2 parsed");
        assert_eq!(parsed.title.as_deref(), Some("Vintage Title"));
        assert_eq!(parsed.artist.as_deref(), Some("Vintage Artist"));
        assert_eq!(parsed.album.as_deref(), Some("Vintage Album"));
        assert_eq!(parsed.track_number, Some(4));
        assert_eq!(parsed.track_total, Some(10));
        assert_eq!(parsed.year, Some(1998));
    }

    #[test]
    fn mkv_walk_handles_zero_byte_elements_and_decodes_pcm_int_lit() {
        fn ebml_vint_size(len: usize) -> Vec<u8> {
            if len < 0x7f {
                vec![0x80 | (len as u8)]
            } else if len < 0x3fff {
                vec![0x40 | ((len >> 8) as u8), (len & 0xff) as u8]
            } else {
                vec![
                    0x20 | ((len >> 16) as u8),
                    ((len >> 8) & 0xff) as u8,
                    (len & 0xff) as u8,
                ]
            }
        }
        fn elem(id: &[u8], body: &[u8]) -> Vec<u8> {
            let mut out = id.to_vec();
            out.extend_from_slice(&ebml_vint_size(body.len()));
            out.extend_from_slice(body);
            out
        }

        // EBML header + Segment containing a 0-byte Void element BEFORE Tracks and Cluster.
        let ebml_hdr = elem(&[0x1A, 0x45, 0xDF, 0xA3], &elem(&[0x42, 0x82], b"matroska"));
        let void_zero = elem(&[0xEC], &[]);
        let mut audio_settings = Vec::new();
        audio_settings.extend(elem(&[0xB5], &48_000.0f32.to_be_bytes()));
        audio_settings.extend(elem(&[0x9F], &[1]));
        audio_settings.extend(elem(&[0x62, 0x64], &[16]));
        let mut track_entry = Vec::new();
        track_entry.extend(elem(&[0xD7], &[1]));
        track_entry.extend(elem(&[0x83], &[2])); // Audio
        track_entry.extend(elem(&[0x86], b"A_PCM/INT/LIT"));
        track_entry.extend(elem(&[0xE1], &audio_settings));
        let tracks = elem(&[0x16, 0x54, 0xAE, 0x6B], &elem(&[0xAE], &track_entry));

        let mut block_body = vec![0x81, 0x00, 0x00, 0x00]; // track 1, ts=0, flags=0
        for i in 0..512 {
            let s = ((std::f64::consts::TAU * 440.0 * (i as f64) / 48_000.0).sin() * 16_000.0)
                .round() as i16;
            block_body.extend_from_slice(&s.to_le_bytes());
        }
        let cluster = elem(&[0x1F, 0x43, 0xB6, 0x75], &elem(&[0xA3], &block_body));
        let mut seg_body = Vec::new();
        seg_body.extend(void_zero);
        seg_body.extend(tracks);
        seg_body.extend(cluster);
        let mut mkv = ebml_hdr;
        mkv.extend(elem(&[0x18, 0x53, 0x80, 0x67], &seg_body));

        let decoded = mkv_audio::read_mkv_audio(&mkv).expect("MKV PCM decoded past 0-byte Void");
        assert_eq!(decoded.codec, "A_PCM/INT/LIT");
        assert_eq!(decoded.track.sample_rate, 48_000);
        assert_eq!(decoded.track.channels, 1);
        assert_eq!(decoded.track.bit_depth, 16);
        assert_eq!(decoded.track.frames(), 512);
    }

    fn ebml_vint_size_test(len: usize) -> Vec<u8> {
        if len < 0x7f {
            vec![0x80 | (len as u8)]
        } else if len < 0x3fff {
            vec![0x40 | ((len >> 8) as u8), (len & 0xff) as u8]
        } else {
            vec![
                0x20 | ((len >> 16) as u8),
                ((len >> 8) & 0xff) as u8,
                (len & 0xff) as u8,
            ]
        }
    }

    fn ebml_elem_test(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&ebml_vint_size_test(body.len()));
        out.extend_from_slice(body);
        out
    }

    fn build_mkv_audio_test(
        codec_id: &str,
        sample_rate: f32,
        channels: u8,
        bit_depth_in_audio: Option<u8>,
        blocks: &[Vec<u8>],
    ) -> Vec<u8> {
        let ebml_hdr = ebml_elem_test(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &ebml_elem_test(&[0x42, 0x82], b"matroska"),
        );
        let mut audio_settings = Vec::new();
        audio_settings.extend(ebml_elem_test(&[0xB5], &sample_rate.to_be_bytes()));
        audio_settings.extend(ebml_elem_test(&[0x9F], &[channels]));
        if let Some(depth) = bit_depth_in_audio {
            audio_settings.extend(ebml_elem_test(&[0x62, 0x64], &[depth]));
        }
        let mut track_entry = Vec::new();
        track_entry.extend(ebml_elem_test(&[0xD7], &[1]));
        track_entry.extend(ebml_elem_test(&[0x83], &[2])); // Audio
        track_entry.extend(ebml_elem_test(&[0x86], codec_id.as_bytes()));
        track_entry.extend(ebml_elem_test(&[0xE1], &audio_settings));
        let tracks = ebml_elem_test(
            &[0x16, 0x54, 0xAE, 0x6B],
            &ebml_elem_test(&[0xAE], &track_entry),
        );
        let mut cluster_body = Vec::new();
        for payload in blocks {
            let mut block_body = Vec::with_capacity(4 + payload.len());
            block_body.extend_from_slice(&[0x81, 0x00, 0x00, 0x00]); // track 1, ts=0, flags=0
            block_body.extend_from_slice(payload);
            cluster_body.extend(ebml_elem_test(&[0xA3], &block_body));
        }
        let cluster = ebml_elem_test(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body);
        let mut seg_body = Vec::new();
        seg_body.extend(tracks);
        seg_body.extend(cluster);
        let mut mkv = ebml_hdr;
        mkv.extend(ebml_elem_test(&[0x18, 0x53, 0x80, 0x67], &seg_body));
        mkv
    }

    #[test]
    fn mkv_pcm_reads_audio_bit_depth_for_24bit_32bit_and_float() {
        let frames = 512usize;
        let rate = 48_000.0f64;

        // 1. 24-bit little-endian stereo PCM (BitDepth inside Audio 0xE1)
        let mut expected_s24le = Vec::with_capacity(frames * 2);
        let mut payload_s24le = Vec::with_capacity(frames * 2 * 3);
        for i in 0..frames {
            let t = i as f64 / rate;
            let l = ((std::f64::consts::TAU * 440.0 * t).sin() * 0.5) as f32;
            let r = ((std::f64::consts::TAU * 660.0 * t).sin() * 0.4) as f32;
            for s in [l, r] {
                expected_s24le.push(s);
                let q = (s * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                payload_s24le.push((q & 0xFF) as u8);
                payload_s24le.push(((q >> 8) & 0xFF) as u8);
                payload_s24le.push(((q >> 16) & 0xFF) as u8);
            }
        }
        let mkv_24le =
            build_mkv_audio_test("A_PCM/INT/LIT", 48_000.0, 2, Some(24), &[payload_s24le]);
        let dec_24le = mkv_audio::read_mkv_audio(&mkv_24le).expect("24-bit LE MKV PCM decoded");
        assert_eq!(dec_24le.track.bit_depth, 24);
        assert!(!dec_24le.track.float);
        assert_eq!(dec_24le.track.sample_rate, 48_000);
        assert_eq!(dec_24le.track.channels, 2);
        assert_eq!(dec_24le.track.frames(), frames);
        let max_err_24le = dec_24le
            .track
            .samples
            .iter()
            .zip(&expected_s24le)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_24le < 1e-5,
            "24-bit LE max sample error too high: {max_err_24le}"
        );

        // 2. 24-bit big-endian mono PCM
        let mut expected_mono = Vec::with_capacity(frames);
        let mut payload_s24be = Vec::with_capacity(frames * 3);
        let mut payload_s32le = Vec::with_capacity(frames * 4);
        let mut payload_f32le = Vec::with_capacity(frames * 4);
        let mut payload_f64le = Vec::with_capacity(frames * 8);
        for i in 0..frames {
            let t = i as f64 / rate;
            let s64 = (std::f64::consts::TAU * 330.0 * t).sin() * 0.6;
            let s = s64 as f32;
            expected_mono.push(s);
            let q24 = (s * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            payload_s24be.push(((q24 >> 16) & 0xFF) as u8);
            payload_s24be.push(((q24 >> 8) & 0xFF) as u8);
            payload_s24be.push((q24 & 0xFF) as u8);

            let q32 = (s64 * 2_147_483_648.0)
                .round()
                .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32;
            payload_s32le.extend_from_slice(&q32.to_le_bytes());
            payload_f32le.extend_from_slice(&s.to_le_bytes());
            payload_f64le.extend_from_slice(&s64.to_le_bytes());
        }

        let mkv_24be =
            build_mkv_audio_test("A_PCM/INT/BIG", 48_000.0, 1, Some(24), &[payload_s24be]);
        let dec_24be = mkv_audio::read_mkv_audio(&mkv_24be).expect("24-bit BE MKV PCM decoded");
        assert_eq!(dec_24be.track.bit_depth, 24);
        assert!(!dec_24be.track.float);
        assert_eq!(dec_24be.track.frames(), frames);
        let max_err_24be = dec_24be
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_24be < 1e-5,
            "24-bit BE max sample error too high: {max_err_24be}"
        );

        // 3. 32-bit little-endian integer PCM
        let mkv_32le =
            build_mkv_audio_test("A_PCM/INT/LIT", 48_000.0, 1, Some(32), &[payload_s32le]);
        let dec_32le = mkv_audio::read_mkv_audio(&mkv_32le).expect("32-bit int MKV PCM decoded");
        assert_eq!(dec_32le.track.bit_depth, 32);
        assert!(!dec_32le.track.float);
        assert_eq!(dec_32le.track.frames(), frames);
        let max_err_32le = dec_32le
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_32le < 1e-5,
            "32-bit int max sample error too high: {max_err_32le}"
        );

        // 4. 32-bit IEEE float PCM
        let mkv_f32 =
            build_mkv_audio_test("A_PCM/FLOAT/IEEE", 48_000.0, 1, Some(32), &[payload_f32le]);
        let dec_f32 = mkv_audio::read_mkv_audio(&mkv_f32).expect("32-bit float MKV PCM decoded");
        assert_eq!(dec_f32.track.bit_depth, 32);
        assert!(dec_f32.track.float);
        assert_eq!(dec_f32.track.frames(), frames);
        let max_err_f32 = dec_f32
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_f32 < 1e-6,
            "32-bit float max sample error too high: {max_err_f32}"
        );

        // 5. 64-bit IEEE float PCM
        let mkv_f64 =
            build_mkv_audio_test("A_PCM/FLOAT/IEEE", 48_000.0, 1, Some(64), &[payload_f64le]);
        let dec_f64 = mkv_audio::read_mkv_audio(&mkv_f64).expect("64-bit float MKV PCM decoded");
        assert_eq!(dec_f64.track.bit_depth, 64);
        assert!(dec_f64.track.float);
        assert_eq!(dec_f64.track.frames(), frames);
        let max_err_f64 = dec_f64
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_f64 < 1e-6,
            "64-bit float max sample error too high: {max_err_f64}"
        );
    }

    #[test]
    fn mkv_lossy_container_bit_depth_does_not_clobber_decoded_width() {
        let track = test_pcm(48_000, 2, 4_096, 440.0);
        let ogg_bytes = audio_codecs::ogg::encode_ogg_vorbis(std::slice::from_ref(&track), 160)
            .expect("vorbis encoded");
        let packets = tags::first_stream_packets(&ogg_bytes, 64).expect("vorbis packets");
        assert!(packets.len() >= 4, "need header + audio packets");

        // Many muxers record BitDepth=32 in Matroska Audio for float-decoded lossy streams.
        let mkv = build_mkv_audio_test("A_VORBIS", 48_000.0, 2, Some(32), &packets);
        let decoded = mkv_audio::read_mkv_audio(&mkv).expect("MKV Vorbis decoded");
        assert_eq!(decoded.codec, "A_VORBIS");
        assert_eq!(decoded.track.bit_depth, 16);
        assert!(!decoded.track.float);

        // Lossless split targets that reject 32-bit integer PCM must still succeed.
        let empty = TrackTags::default();
        render_output(OutputFormat::Aiff, &decoded.track, &empty, 0)
            .expect("AIFF render from MKV Vorbis succeeds");
        render_output(OutputFormat::Flac, &decoded.track, &empty, 0)
            .expect("FLAC render from MKV Vorbis succeeds");
    }

    #[test]
    fn vorbis_comment_reads_description_with_comment_precedence() {
        fn build_vc_block(fields: &[&str]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&0u32.to_le_bytes()); // empty vendor
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for field in fields {
                out.extend_from_slice(&(field.len() as u32).to_le_bytes());
                out.extend_from_slice(field.as_bytes());
            }
            out
        }

        // Standard Vorbis comment DESCRIPTION key populates comment.
        let desc_only = build_vc_block(&["TITLE=Song", "DESCRIPTION=OrigComment"]);
        let parsed = tags::parse_vorbis_comment(&desc_only).expect("desc parsed");
        assert_eq!(parsed.title.as_deref(), Some("Song"));
        assert_eq!(parsed.comment.as_deref(), Some("OrigComment"));

        // Case-insensitive description key works.
        let lower_desc = build_vc_block(&["description=LowerDesc"]);
        let parsed = tags::parse_vorbis_comment(&lower_desc).expect("lower desc parsed");
        assert_eq!(parsed.comment.as_deref(), Some("LowerDesc"));

        // Explicit COMMENT wins over DESCRIPTION regardless of order.
        let desc_then_comment =
            build_vc_block(&["DESCRIPTION=FromDesc", "COMMENT=ExplicitComment"]);
        let parsed = tags::parse_vorbis_comment(&desc_then_comment).expect("both parsed");
        assert_eq!(parsed.comment.as_deref(), Some("ExplicitComment"));

        let comment_then_desc =
            build_vc_block(&["COMMENT=ExplicitComment", "DESCRIPTION=FromDesc"]);
        let parsed = tags::parse_vorbis_comment(&comment_then_desc).expect("both parsed");
        assert_eq!(parsed.comment.as_deref(), Some("ExplicitComment"));

        // Ogg Vorbis and Ogg Opus containers carrying DESCRIPTION parse comment cleanly.
        let track = test_pcm(48_000, 2, 8_192, 440.0);
        let raw_fields = vec![
            ("TITLE".to_owned(), "OrigTitle".to_owned()),
            ("ARTIST".to_owned(), "OrigArtist".to_owned()),
            ("DESCRIPTION".to_owned(), "OrigDescComment".to_owned()),
        ];
        let vorbis_bytes = audio_codecs::ogg::encode_ogg_vorbis_with_comments(
            std::slice::from_ref(&track),
            160,
            &raw_fields,
        )
        .unwrap();
        let parsed_vorbis = tags::parse_ogg_tags(&vorbis_bytes).expect("vorbis tags parsed");
        assert_eq!(parsed_vorbis.comment.as_deref(), Some("OrigDescComment"));

        let opus_bytes =
            audio_codecs::opus::encode_ogg_opus(std::slice::from_ref(&track), 128, &raw_fields)
                .unwrap();
        let parsed_opus = tags::parse_ogg_tags(&opus_bytes).expect("opus tags parsed");
        assert_eq!(parsed_opus.comment.as_deref(), Some("OrigDescComment"));
    }

    #[test]
    fn validate_defaults_enforces_saved_default_allowlist() {
        let valid = json!({
            "silence_threshold_db": -48.0,
            "min_silence_seconds": 0.5,
            "detect_fades": false,
            "padding_ms": 25,
            "output_format": "flac",
            "name_template": "{index:03} - {title}",
            "write_tags": false
        });
        validate_defaults(valid.as_object().unwrap()).expect("all seven saved defaults pass");
        validate_defaults(json!({}).as_object().unwrap()).expect("empty defaults pass");

        for disallowed in [
            json!({"input": "/tmp/a.wav"}),
            json!({"output_dir": "/tmp/out"}),
            json!({"output": "/tmp/out.flac"}),
            json!({"action": "split"}),
            json!({"track_sheet": true}),
            json!({"manual_splits": [1.5]}),
            json!({"tags": {"title": "Track"}}),
            json!({"bogus": 1}),
            json!({"silence_threshold_db": -48.0, "track_sheet": true}),
            json!({"silence_threshold_db": null}),
        ] {
            let err = validate_defaults(disallowed.as_object().unwrap())
                .expect_err(&format!("must refuse {disallowed}"));
            assert!(
                err.contains("audio_track_splitter:"),
                "error names operation: {err}"
            );
        }
    }

    #[test]
    fn validate_default_field_enforces_bounds_and_output_format_choices() {
        for (field, value) in [
            ("silence_threshold_db", json!(-120.0)),
            ("silence_threshold_db", json!(-48.0)),
            ("silence_threshold_db", json!(0.0)),
            ("min_silence_seconds", json!(0.05)),
            ("min_silence_seconds", json!(30.0)),
            ("detect_fades", json!(true)),
            ("detect_fades", json!(false)),
            ("padding_ms", json!(0)),
            ("padding_ms", json!(10_000)),
            ("name_template", json!("{index:03} - {artist} - {title}")),
            ("write_tags", json!(true)),
            ("write_tags", json!(false)),
        ] {
            validate_default_field(field, value.clone())
                .unwrap_or_else(|e| panic!("valid dotted field {field}={value} failed: {e}"));
        }
        for choice in OUTPUT_FORMAT_CHOICES {
            validate_default_field("output_format", json!(choice))
                .unwrap_or_else(|e| panic!("OUTPUT_FORMAT_CHOICES entry {choice:?} failed: {e}"));
        }

        for (field, value) in [
            ("silence_threshold_db", json!(-150.0)),
            ("silence_threshold_db", json!(0.5)),
            ("min_silence_seconds", json!(0.0)),
            ("min_silence_seconds", json!(-1.0)),
            ("min_silence_seconds", json!(50.0)),
            ("padding_ms", json!(-5)),
            ("padding_ms", json!(20_000)),
            ("output_format", json!("mkv")),
            ("output_format", json!("ac3")),
            ("output_format", json!("wave")),
            ("output_format", json!("aif")),
            ("output_format", json!("m4v")),
            ("output_format", json!("mka")),
            ("output_format", json!("mov")),
            ("name_template", json!("{bad}")),
            ("name_template", json!("{index")),
            ("name_template", json!("{index:09}")),
            ("name_template", json!("{index:abc}")),
            ("input", json!("/tmp/a.wav")),
            ("track_sheet", json!(true)),
            ("silence_threshold_db", Value::Null),
        ] {
            let err = validate_default_field(field, value.clone()).expect_err(&format!(
                "invalid dotted field {field}={value} must be refused"
            ));
            assert!(
                err.contains("audio_track_splitter:"),
                "error names operation for {field}={value}: {err}"
            );
        }
    }

    #[test]
    fn vorbis_comment_preserves_track_and_disc_totals_regardless_of_order() {
        fn build_vc_block(fields: &[&str]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&0u32.to_le_bytes()); // empty vendor
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for field in fields {
                out.extend_from_slice(&(field.len() as u32).to_le_bytes());
                out.extend_from_slice(field.as_bytes());
            }
            out
        }

        // Totals BEFORE numbers: bare TRACKNUMBER / DISCNUMBER must not wipe totals.
        let totals_first = build_vc_block(&[
            "TITLE=Side A",
            "TRACKTOTAL=10",
            "TRACKNUMBER=2",
            "DISCTOTAL=3",
            "DISCNUMBER=1",
        ]);
        let parsed_totals_first =
            tags::parse_vorbis_comment(&totals_first).expect("totals-first parsed");
        assert_eq!(parsed_totals_first.title.as_deref(), Some("Side A"));
        assert_eq!(parsed_totals_first.track_number, Some(2));
        assert_eq!(parsed_totals_first.track_total, Some(10));
        assert_eq!(parsed_totals_first.disc_number, Some(1));
        assert_eq!(parsed_totals_first.disc_total, Some(3));

        // Numbers BEFORE totals: exact same parsed result.
        let numbers_first = build_vc_block(&[
            "TITLE=Side A",
            "TRACKNUMBER=2",
            "TRACKTOTAL=10",
            "DISCNUMBER=1",
            "DISCTOTAL=3",
        ]);
        let parsed_numbers_first =
            tags::parse_vorbis_comment(&numbers_first).expect("numbers-first parsed");
        assert_eq!(parsed_numbers_first, parsed_totals_first);

        // Standard TOTALTRACKS / TOTALDISCS aliases preceding numbers also survive.
        let aliases_first = build_vc_block(&[
            "TOTALTRACKS=12",
            "TRACKNUMBER=4",
            "TOTALDISCS=2",
            "DISCNUMBER=2",
        ]);
        let parsed_aliases = tags::parse_vorbis_comment(&aliases_first).expect("aliases parsed");
        assert_eq!(parsed_aliases.track_number, Some(4));
        assert_eq!(parsed_aliases.track_total, Some(12));
        assert_eq!(parsed_aliases.disc_number, Some(2));
        assert_eq!(parsed_aliases.disc_total, Some(2));

        // Slash notation continues to populate both number and total.
        let slash_form = build_vc_block(&["TRACKNUMBER=5/11", "DISCNUMBER=2/4"]);
        let parsed_slash = tags::parse_vorbis_comment(&slash_form).expect("slash parsed");
        assert_eq!(parsed_slash.track_number, Some(5));
        assert_eq!(parsed_slash.track_total, Some(11));
        assert_eq!(parsed_slash.disc_number, Some(2));
        assert_eq!(parsed_slash.disc_total, Some(4));

        // Real FLAC, Ogg Vorbis, and Ogg Opus streams carrying totals before numbers.
        let track = test_pcm(48_000, 2, 8_192, 440.0);
        let reverse_fields = vec![
            ("TITLE".to_owned(), "Order Test".to_owned()),
            ("TRACKTOTAL".to_owned(), "9".to_owned()),
            ("TRACKNUMBER".to_owned(), "3".to_owned()),
            ("DISCTOTAL".to_owned(), "2".to_owned()),
            ("DISCNUMBER".to_owned(), "1".to_owned()),
        ];

        let flac_bytes =
            audio_codecs::flac::encode_flac_with_comments(&track, &reverse_fields).unwrap();
        let parsed_flac = tags::parse_flac_tags(&flac_bytes).expect("flac tags parsed");
        assert_eq!(parsed_flac.track_number, Some(3));
        assert_eq!(parsed_flac.track_total, Some(9));
        assert_eq!(parsed_flac.disc_number, Some(1));
        assert_eq!(parsed_flac.disc_total, Some(2));

        let vorbis_bytes = audio_codecs::ogg::encode_ogg_vorbis_with_comments(
            std::slice::from_ref(&track),
            160,
            &reverse_fields,
        )
        .unwrap();
        let parsed_vorbis = tags::parse_ogg_tags(&vorbis_bytes).expect("vorbis tags parsed");
        assert_eq!(parsed_vorbis.track_number, Some(3));
        assert_eq!(parsed_vorbis.track_total, Some(9));
        assert_eq!(parsed_vorbis.disc_number, Some(1));
        assert_eq!(parsed_vorbis.disc_total, Some(2));

        let opus_bytes =
            audio_codecs::opus::encode_ogg_opus(std::slice::from_ref(&track), 128, &reverse_fields)
                .unwrap();
        let parsed_opus = tags::parse_ogg_tags(&opus_bytes).expect("opus tags parsed");
        assert_eq!(parsed_opus.track_number, Some(3));
        assert_eq!(parsed_opus.track_total, Some(9));
        assert_eq!(parsed_opus.disc_number, Some(1));
        assert_eq!(parsed_opus.disc_total, Some(2));
    }

    fn iso_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(body);
        out
    }

    fn iso_full_box(fourcc: &[u8; 4], ver: u8, flags: u32, body: &[u8]) -> Vec<u8> {
        let mut fb = Vec::with_capacity(4 + body.len());
        fb.push(ver);
        fb.push(((flags >> 16) & 0xFF) as u8);
        fb.push(((flags >> 8) & 0xFF) as u8);
        fb.push((flags & 0xFF) as u8);
        fb.extend_from_slice(body);
        iso_box(fourcc, &fb)
    }

    /// Build a multi-track MP4 or QuickTime MOV carrying BOTH a `vide` track
    /// (with deterministic payload bytes) and a real AAC-LC `soun` track,
    /// optional `moov`-after-`mdat` ordering, plus `chpl` chapters and `covr`
    /// artwork inside `udta`.
    fn build_video_plus_audio_iso(quicktime: bool, moov_after_mdat: bool) -> (Vec<u8>, Vec<u8>) {
        let pcm = test_pcm(48_000, 2, 8_192, 440.0);
        let init_tags = TrackTags {
            title: Some("Initial Clip".to_owned()),
            artist: Some("Camera Crew".to_owned()),
            ..TrackTags::default()
        };
        let audio_m4a = mp4_audio::write_m4a(&pcm, &init_tags, mp4_audio::M4aCodec::Aac, 0)
            .expect("encode audio m4a");
        // Extract the audio trak and audio mdat payload from audio_m4a.
        let mut pos = 0usize;
        let mut audio_moov_body = Vec::new();
        let mut audio_mdat_payload = Vec::new();
        while pos + 8 <= audio_m4a.len() {
            let sz = u32::from_be_bytes(audio_m4a[pos..pos + 4].try_into().unwrap()) as usize;
            let fourcc = &audio_m4a[pos + 4..pos + 8];
            if fourcc == b"moov" {
                audio_moov_body = audio_m4a[pos + 8..pos + sz].to_vec();
            } else if fourcc == b"mdat" {
                audio_mdat_payload = audio_m4a[pos + 8..pos + sz].to_vec();
            }
            pos += sz;
        }
        let mut mvhd_raw = Vec::new();
        let mut audio_trak_raw = Vec::new();
        let mut udta_raw = Vec::new();
        let mut mpos = 0usize;
        while mpos + 8 <= audio_moov_body.len() {
            let sz =
                u32::from_be_bytes(audio_moov_body[mpos..mpos + 4].try_into().unwrap()) as usize;
            let fourcc = &audio_moov_body[mpos + 4..mpos + 8];
            let slice = &audio_moov_body[mpos..mpos + sz];
            if fourcc == b"mvhd" {
                mvhd_raw = slice.to_vec();
            } else if fourcc == b"trak" {
                audio_trak_raw = slice.to_vec();
            } else if fourcc == b"udta" {
                udta_raw = slice.to_vec();
            }
            mpos += sz;
        }

        // Inject a `covr` artwork atom inside udta/meta/ilst and a `chpl` box inside udta.
        let covr_data = iso_full_box(b"data", 0, 13, b"\x00\x00\x00\x00FAKEJPEGDATA");
        let covr_atom = iso_box(b"covr", &covr_data);
        let chpl_atom = iso_box(b"chpl", &[0, 0, 0, 0, 0, 0, 0, 0]);
        let mut custom_udta_body = chpl_atom;
        // Take existing meta from udta_raw and append covr into ilst.
        let meta_raw = &udta_raw[8..];
        let meta_hdr = &meta_raw[8..12]; // version+flags
        let mut meta_children = Vec::new();
        let mut mp = 12usize;
        while mp + 8 <= meta_raw.len() {
            let sz = u32::from_be_bytes(meta_raw[mp..mp + 4].try_into().unwrap()) as usize;
            let fourcc = &meta_raw[mp + 4..mp + 8];
            if fourcc == b"ilst" {
                let mut ilst_body = meta_raw[mp + 8..mp + sz].to_vec();
                ilst_body.extend_from_slice(&covr_atom);
                meta_children.extend_from_slice(&iso_box(b"ilst", &ilst_body));
            } else {
                meta_children.extend_from_slice(&meta_raw[mp..mp + sz]);
            }
            mp += sz;
        }
        let mut meta_full = meta_hdr.to_vec();
        meta_full.extend_from_slice(&meta_children);
        custom_udta_body.extend_from_slice(&iso_box(b"meta", &meta_full));
        let custom_udta = iso_box(b"udta", &custom_udta_body);

        // Build a synthetic video track payload + vide trak pointing at video_offset.
        let video_payload: Vec<u8> = (0..1024).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let combined_mdat_payload = {
            let mut m = Vec::with_capacity(video_payload.len() + audio_mdat_payload.len());
            m.extend_from_slice(&video_payload);
            m.extend_from_slice(&audio_mdat_payload);
            m
        };
        let mdat_box = iso_box(b"mdat", &combined_mdat_payload);

        let ftyp_body = if quicktime {
            b"qt  \x00\x00\x02\x00qt  ".to_vec()
        } else {
            b"isom\x00\x00\x02\x00isommp41".to_vec()
        };
        let ftyp_box = iso_box(b"ftyp", &ftyp_body);

        let build_vide_trak = |vide_off: u32| -> Vec<u8> {
            let tkhd = iso_full_box(b"tkhd", 0, 3, &[0u8; 80]);
            let mdhd = iso_full_box(b"mdhd", 0, 0, &[0u8; 20]);
            let mut hdlr_body = vec![0u8; 4];
            hdlr_body.extend_from_slice(b"vide");
            hdlr_body.extend_from_slice(&[0u8; 12]);
            hdlr_body.extend_from_slice(b"VideoHandler\0");
            let hdlr = iso_full_box(b"hdlr", 0, 0, &hdlr_body);
            let vmhd = iso_full_box(b"vmhd", 0, 1, &[0u8; 8]);
            let stsd = iso_full_box(b"stsd", 0, 0, &{
                let mut b = vec![0, 0, 0, 1];
                b.extend_from_slice(&iso_box(b"avc1", &[0u8; 78]));
                b
            });
            let stts = iso_full_box(b"stts", 0, 0, &[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 3, 232]);
            let stsc = iso_full_box(
                b"stsc",
                0,
                0,
                &[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
            );
            let mut stsz_body = vec![0u8; 8];
            stsz_body[4..8].copy_from_slice(&1u32.to_be_bytes());
            stsz_body.extend_from_slice(&(video_payload.len() as u32).to_be_bytes());
            let stsz = iso_full_box(b"stsz", 0, 0, &stsz_body);
            let mut stco_body = Vec::new();
            stco_body.extend_from_slice(&1u32.to_be_bytes());
            stco_body.extend_from_slice(&vide_off.to_be_bytes());
            let stco = iso_full_box(b"stco", 0, 0, &stco_body);
            let mut stbl_body = Vec::new();
            stbl_body.extend_from_slice(&stsd);
            stbl_body.extend_from_slice(&stts);
            stbl_body.extend_from_slice(&stsc);
            stbl_body.extend_from_slice(&stsz);
            stbl_body.extend_from_slice(&stco);
            let stbl = iso_box(b"stbl", &stbl_body);
            let mut minf_body = Vec::new();
            minf_body.extend_from_slice(&vmhd);
            minf_body.extend_from_slice(&stbl);
            let minf = iso_box(b"minf", &minf_body);
            let mut mdia_body = Vec::new();
            mdia_body.extend_from_slice(&mdhd);
            mdia_body.extend_from_slice(&hdlr);
            mdia_body.extend_from_slice(&minf);
            let mdia = iso_box(b"mdia", &mdia_body);
            let mut trak_body = Vec::new();
            trak_body.extend_from_slice(&tkhd);
            trak_body.extend_from_slice(&mdia);
            iso_box(b"trak", &trak_body)
        };

        // Patch the audio trak's single stco entry to point to audio_offset inside combined mdat.
        let patch_single_stco = |trak: &[u8], new_off: u32| -> Vec<u8> {
            let mut out = trak.to_vec();
            let pos = out
                .windows(4)
                .position(|w| w == b"stco")
                .expect("stco in audio trak");
            out[pos + 12..pos + 16].copy_from_slice(&new_off.to_be_bytes());
            out
        };

        // First compute moov size with placeholder offsets.
        let dummy_vide = build_vide_trak(0);
        let dummy_moov = {
            let mut b = Vec::new();
            b.extend_from_slice(&mvhd_raw);
            b.extend_from_slice(&dummy_vide);
            b.extend_from_slice(&audio_trak_raw);
            b.extend_from_slice(&custom_udta);
            iso_box(b"moov", &b)
        };

        let mdat_payload_start = if moov_after_mdat {
            ftyp_box.len() + 8
        } else {
            ftyp_box.len() + dummy_moov.len() + 8
        };
        let vide_off = mdat_payload_start as u32;
        let audio_off = (mdat_payload_start + video_payload.len()) as u32;

        let real_vide = build_vide_trak(vide_off);
        let real_audio = patch_single_stco(&audio_trak_raw, audio_off);
        let real_moov = {
            let mut b = Vec::new();
            b.extend_from_slice(&mvhd_raw);
            b.extend_from_slice(&real_vide);
            b.extend_from_slice(&real_audio);
            b.extend_from_slice(&custom_udta);
            iso_box(b"moov", &b)
        };
        assert_eq!(real_moov.len(), dummy_moov.len());

        let mut file = Vec::new();
        file.extend_from_slice(&ftyp_box);
        if moov_after_mdat {
            file.extend_from_slice(&mdat_box);
            file.extend_from_slice(&real_moov);
        } else {
            file.extend_from_slice(&real_moov);
            file.extend_from_slice(&mdat_box);
        }
        (file, combined_mdat_payload)
    }

    fn extract_mdat_payload(bytes: &[u8]) -> Vec<u8> {
        let mut pos = 0usize;
        while pos + 8 <= bytes.len() {
            let sz = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            if &bytes[pos + 4..pos + 8] == b"mdat" {
                return bytes[pos + 8..pos + sz].to_vec();
            }
            pos += sz;
        }
        panic!("missing mdat box");
    }

    fn extract_vide_stco_offset(bytes: &[u8]) -> u32 {
        let mut pos = 0usize;
        while pos + 8 <= bytes.len() {
            let sz = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            if &bytes[pos + 4..pos + 8] == b"moov" {
                let moov = &bytes[pos + 8..pos + sz];
                let mut mp = 0usize;
                while mp + 8 <= moov.len() {
                    let msz = u32::from_be_bytes(moov[mp..mp + 4].try_into().unwrap()) as usize;
                    if &moov[mp + 4..mp + 8] == b"trak" {
                        let trak = &moov[mp..mp + msz];
                        if trak.windows(4).any(|w| w == b"vide") {
                            let stco = trak
                                .windows(4)
                                .position(|w| w == b"stco")
                                .expect("vide stco");
                            return u32::from_be_bytes(
                                trak[stco + 12..stco + 16].try_into().unwrap(),
                            );
                        }
                    }
                    mp += msz;
                }
            }
            pos += sz;
        }
        panic!("missing vide track");
    }

    fn budget_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn unit_scratch(label: &str) -> PathBuf {
        let seq = RESOURCE_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ats-unit-{label}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create unit scratch dir");
        dir
    }

    #[test]
    fn mp4_and_mov_tag_preserves_video_track_artwork_chapters_and_mdat_byte_for_byte() {
        let _lock = budget_test_lock();
        let dir = unit_scratch("mp4-mov-video");

        for (label, quicktime, moov_after_mdat, ext) in [
            ("mp4-faststart", false, false, "mp4"),
            ("mp4-moov-end", false, true, "mp4"),
            ("mov-faststart", true, false, "mov"),
        ] {
            let (raw, expected_mdat) = build_video_plus_audio_iso(quicktime, moov_after_mdat);
            assert!(
                mp4_audio::mp4_has_video_track(&raw),
                "{label} starts with vide"
            );
            let file_path = dir.join(format!("{label}.{ext}"));
            std::fs::write(&file_path, &raw).unwrap();

            // In-place tag updating title and adding album.
            let resp = operation(&json!({
                "action": "tag",
                "input": file_path.to_string_lossy(),
                "tags": {
                    "title": "Retagged Concert Video With A Much Longer Title",
                    "album": "World Tour Archive",
                    "year": 2026
                }
            }))
            .unwrap_or_else(|e| panic!("{label} in-place tag failed: {e}"));
            assert_eq!(resp["tagged"], json!(true));

            let after = std::fs::read(&file_path).unwrap();
            assert!(
                mp4_audio::mp4_has_video_track(&after),
                "{label} must preserve vide track after in-place tag"
            );
            assert_eq!(
                extract_mdat_payload(&after),
                expected_mdat,
                "{label} mdat payload must stay byte-for-byte identical"
            );
            // Verify rebased vide stco offset still points to exact video bytes!
            let vide_off = extract_vide_stco_offset(&after) as usize;
            assert_eq!(
                &after[vide_off..vide_off + 1024],
                &expected_mdat[..1024],
                "{label} vide stco must point to exact video payload"
            );
            // Verify audio track still reads and decodes cleanly.
            let audio = mp4_audio::read_mp4_audio(&after).expect("audio track still readable");
            assert_eq!(audio.codec, "mp4a");
            let decoded = mp4_audio::decode_mp4_audio(&audio).expect("audio track decodes");
            assert!(decoded.frames() > 0);
            // Verify updated tags merged with pre-existing artist.
            let parsed = mp4_audio::read_mp4_tags(&after).expect("tags readable");
            assert_eq!(
                parsed.title.as_deref(),
                Some("Retagged Concert Video With A Much Longer Title")
            );
            assert_eq!(parsed.artist.as_deref(), Some("Camera Crew"));
            assert_eq!(parsed.album.as_deref(), Some("World Tour Archive"));
            assert_eq!(parsed.year, Some(2026));
            // Verify non-managed covr artwork and chpl chapter atoms survived!
            assert!(
                after.windows(12).any(|w| w == b"FAKEJPEGDATA"),
                "{label} covr artwork must survive tag"
            );
            assert!(
                after.windows(4).any(|w| w == b"chpl"),
                "{label} chpl chapters must survive tag"
            );

            // Refusing to write a video MP4 into an audio-only .m4a path.
            if !quicktime {
                let bad_m4a = dir.join(format!("{label}-bad.m4a"));
                let err = operation(&json!({
                    "action": "tag",
                    "input": file_path.to_string_lossy(),
                    "output": bad_m4a.to_string_lossy(),
                    "tags": {"title": "Wrong Ext"}
                }))
                .expect_err("video MP4 must not be written to .m4a");
                assert!(err.contains(".m4a"), "unexpected error: {err}");
            }

            // Explicit same-container copy works too (including .mov -> .mov).
            let copy_path = dir.join(format!("{label}-copy.{ext}"));
            let copy_resp = operation(&json!({
                "action": "tag",
                "input": file_path.to_string_lossy(),
                "output": copy_path.to_string_lossy(),
                "write_tags": false
            }))
            .unwrap_or_else(|e| panic!("{label} copy strip failed: {e}"));
            assert_eq!(copy_resp["tagged"], json!(true));
            assert_eq!(copy_resp["fields_written"], json!(0));
            let stripped = std::fs::read(&copy_path).unwrap();
            assert!(mp4_audio::mp4_has_video_track(&stripped));
            assert_eq!(extract_mdat_payload(&stripped), expected_mdat);
            let stripped_tags = mp4_audio::read_mp4_tags(&stripped).unwrap_or_default();
            assert!(
                stripped_tags.is_empty(),
                "managed playback tags must be stripped"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn malformed_wav_one_frame_manual_splits_and_short_id3v23_ext_never_panic() {
        let _lock = budget_test_lock();
        let dir = unit_scratch("no-panics");

        // 1. 4-bit WAV (fmt.bits = 4): must return clean Err, never panic with chunk size 0.
        let mut wav_4bit = Vec::new();
        wav_4bit.extend_from_slice(b"RIFF");
        wav_4bit.extend_from_slice(&44u32.to_le_bytes());
        wav_4bit.extend_from_slice(b"WAVEfmt ");
        wav_4bit.extend_from_slice(&16u32.to_le_bytes());
        wav_4bit.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav_4bit.extend_from_slice(&1u16.to_le_bytes()); // 1 ch
        wav_4bit.extend_from_slice(&44_100u32.to_le_bytes());
        wav_4bit.extend_from_slice(&22_050u32.to_le_bytes());
        wav_4bit.extend_from_slice(&1u16.to_le_bytes());
        wav_4bit.extend_from_slice(&4u16.to_le_bytes()); // 4-bit!
        wav_4bit.extend_from_slice(b"data");
        wav_4bit.extend_from_slice(&8u32.to_le_bytes());
        wav_4bit.extend_from_slice(&[0u8; 8]);
        let err = stream::read_wav(&wav_4bit).expect_err("4-bit WAV must fail cleanly");
        assert!(err.contains("bit depth 4"), "unexpected error: {err}");

        // 2. 1-frame valid 16-bit WAV with manual_splits: must succeed cleanly, never panic!
        let mut one_frame_pcm = PcmTrack::new(44_100, 1, vec![0.25]);
        one_frame_pcm.bit_depth = 16;
        let one_frame_wav = stream::write_wav(&one_frame_pcm).unwrap();
        let one_frame_path = dir.join("one_frame.wav");
        std::fs::write(&one_frame_path, &one_frame_wav).unwrap();
        let analyzed = operation(&json!({
            "action": "analyze",
            "input": one_frame_path.to_string_lossy(),
            "manual_splits": [0.5]
        }))
        .expect("1-frame WAV with manual_splits must succeed without panicking");
        assert_eq!(analyzed["track_count"], json!(1));
        assert_eq!(analyzed["tracks"][0]["end_frame"], json!(1));

        // 3. ID3v2.3 extended-header MP3 with size=2 (< 4 bytes): must not panic!
        let pcm = test_pcm(44_100, 2, 4_608, 440.0);
        let raw_mp3 = audio_codecs::mpeg_audio::encode_mp3(&pcm, 128).unwrap();
        let mut bad_id3 = Vec::new();
        bad_id3.extend_from_slice(b"ID3");
        bad_id3.push(3); // v2.3
        bad_id3.push(0);
        bad_id3.push(0x40); // extended header flag
        bad_id3.extend_from_slice(&[0, 0, 0, 2]); // body len = 2 (< 4!)
        bad_id3.extend_from_slice(&[0x00, 0x00]);
        bad_id3.extend_from_slice(&raw_mp3);
        assert!(tags::parse_id3v2(&bad_id3).is_none());

        let bad_mp3_path = dir.join("short_ext_v23.mp3");
        std::fs::write(&bad_mp3_path, &bad_id3).unwrap();
        let tagged = operation(&json!({
            "action": "tag",
            "input": bad_mp3_path.to_string_lossy(),
            "tags": {"title": "Recovered"}
        }))
        .expect("tagging ID3v2.3 short-ext-header MP3 must not panic");
        assert_eq!(tagged["tagged"], json!(true));
        let parsed = tags::parse_id3v2(&std::fs::read(&bad_mp3_path).unwrap()).unwrap();
        assert_eq!(parsed.title.as_deref(), Some("Recovered"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_pcm_wav_format_codes_are_rejected() {
        let make_wav_with_code = |format_code: u16, bits: u16| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"RIFF");
            buf.extend_from_slice(&52u32.to_le_bytes());
            buf.extend_from_slice(b"WAVEfmt ");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&format_code.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&8_000u32.to_le_bytes());
            buf.extend_from_slice(&8_000u32.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&bits.to_le_bytes());
            buf.extend_from_slice(b"data");
            buf.extend_from_slice(&16u32.to_le_bytes());
            buf.extend_from_slice(&[0x55u8; 16]);
            buf
        };

        for (label, code, bits) in [
            ("A-law", 6u16, 8u16),
            ("mu-law", 7, 8),
            ("MS ADPCM", 2, 4),
            ("MP3-in-WAV", 0x0055, 16),
        ] {
            let wav = make_wav_with_code(code, bits);
            let err = stream::read_wav(&wav)
                .expect_err(&format!("{label} (format_code={code}) must be rejected"));
            assert!(
                err.contains("Unsupported WAVE format code"),
                "{label} error must name unsupported format code: {err}"
            );
        }
    }

    #[test]
    fn lossless_tag_preserves_m4a_opus_vorbis_flac_and_aiff_bit_depths() {
        let _lock = budget_test_lock();
        let dir = unit_scratch("lossless-tag");
        let pcm = test_pcm(48_000, 2, 12_000, 440.0);

        // 1. M4A (AAC-LC): mdat bytes must be 100% identical after tagging!
        let m4a_in =
            mp4_audio::write_m4a(&pcm, &TrackTags::default(), mp4_audio::M4aCodec::Aac, 0).unwrap();
        let mdat_before = extract_mdat_payload(&m4a_in);
        let m4a_path = dir.join("song.m4a");
        std::fs::write(&m4a_path, &m4a_in).unwrap();
        operation(&json!({
            "action": "tag",
            "input": m4a_path.to_string_lossy(),
            "tags": {"title": "Lossless M4A Tag", "artist": "No Reencode"}
        }))
        .unwrap();
        let m4a_after = std::fs::read(&m4a_path).unwrap();
        assert_eq!(
            extract_mdat_payload(&m4a_after),
            mdat_before,
            "M4A mdat must be byte-identical after tag"
        );
        assert_eq!(
            mp4_audio::read_mp4_tags(&m4a_after)
                .unwrap()
                .title
                .as_deref(),
            Some("Lossless M4A Tag")
        );

        // 2. Ogg Opus & Ogg Vorbis: compressed audio packets must be 100% identical!
        for (ext, bytes, audio_pkt_start) in [
            (
                "opus",
                audio_codecs::opus::encode_ogg_opus(std::slice::from_ref(&pcm), 128, &[]).unwrap(),
                2usize,
            ),
            (
                "ogg",
                audio_codecs::ogg::encode_ogg_vorbis(std::slice::from_ref(&pcm), 160).unwrap(),
                3usize,
            ),
        ] {
            let before_streams = audio_codecs::ogg::demux_ogg(&bytes).unwrap();
            let before_audio = before_streams[0].packets[audio_pkt_start..].to_vec();
            let p = dir.join(format!("song.{ext}"));
            std::fs::write(&p, &bytes).unwrap();
            // Tag with a large comment that crosses multiple Ogg lacing segments!
            let big_comment = "Z".repeat(700);
            operation(&json!({
                "action": "tag",
                "input": p.to_string_lossy(),
                "tags": {"title": "Lossless Ogg Tag", "comment": big_comment}
            }))
            .unwrap();
            let after = std::fs::read(&p).unwrap();
            let after_streams = audio_codecs::ogg::demux_ogg(&after).unwrap();
            assert_eq!(
                after_streams[0].packets[audio_pkt_start..],
                before_audio[..],
                "{ext} compressed audio packets must be byte-identical after tag"
            );
            let parsed = tags::parse_ogg_tags(&after).unwrap();
            assert_eq!(parsed.title.as_deref(), Some("Lossless Ogg Tag"));
            assert_eq!(parsed.comment.as_deref(), Some(big_comment.as_str()));
        }

        // 3. FLAC: STREAMINFO + extra PADDING block + raw FLAC audio frames stay byte-identical!
        let raw_flac = audio_codecs::flac::encode_flac(&pcm).unwrap();
        // Find where audio frames begin (after last metadata block).
        let flac_audio_offset = |data: &[u8]| -> usize {
            let mut p = 4usize;
            while p + 4 <= data.len() {
                let last = (data[p] & 0x80) != 0;
                let len = ((data[p + 1] as usize) << 16)
                    | ((data[p + 2] as usize) << 8)
                    | data[p + 3] as usize;
                p += 4 + len;
                if last {
                    break;
                }
            }
            p
        };
        let flac_frames_before = raw_flac[flac_audio_offset(&raw_flac)..].to_vec();
        let flac_streaminfo_before = raw_flac[8..42].to_vec();
        let flac_path = dir.join("song.flac");
        std::fs::write(&flac_path, &raw_flac).unwrap();
        operation(&json!({
            "action": "tag",
            "input": flac_path.to_string_lossy(),
            "tags": {"title": "Lossless FLAC Tag"}
        }))
        .unwrap();
        let flac_after = std::fs::read(&flac_path).unwrap();
        assert_eq!(&flac_after[8..42], &flac_streaminfo_before[..]);
        assert_eq!(
            &flac_after[flac_audio_offset(&flac_after)..],
            &flac_frames_before[..],
            "FLAC audio frames must be byte-identical after tag"
        );
        audio_codecs::flac::verify_flac(&flac_after).expect("patched FLAC verifies cleanly");

        // 4. AIFF 16-bit int and 32-bit int: COMM bit depth & SSND bytes stay 100% identical!
        let build_raw_aiff = |bits: u16, frames: usize| -> Vec<u8> {
            let stride = usize::from(bits) / 8;
            let mut comm = Vec::new();
            comm.extend_from_slice(&1u16.to_be_bytes());
            comm.extend_from_slice(&(frames as u32).to_be_bytes());
            comm.extend_from_slice(&bits.to_be_bytes());
            // 48000.0 as 80-bit IEEE extended big-endian: exp=0x400E, mant=0xBB80000000000000
            comm.extend_from_slice(&[0x40, 0x0E, 0xBB, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
            let mut ssnd = vec![0u8; 8 + frames * stride];
            for i in 0..frames * stride {
                ssnd[8 + i] = ((i * 29 + 7) & 0xFF) as u8;
            }
            let mut body = Vec::new();
            body.extend_from_slice(b"AIFF");
            body.extend_from_slice(b"COMM");
            body.extend_from_slice(&(comm.len() as u32).to_be_bytes());
            body.extend_from_slice(&comm);
            body.extend_from_slice(b"SSND");
            body.extend_from_slice(&(ssnd.len() as u32).to_be_bytes());
            body.extend_from_slice(&ssnd);
            let mut out = Vec::new();
            out.extend_from_slice(b"FORM");
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            out.extend_from_slice(&body);
            out
        };
        for bits in [16u16, 32u16] {
            let raw_aiff = build_raw_aiff(bits, 256);
            let aiff_path = dir.join(format!("master_{bits}bit.aiff"));
            std::fs::write(&aiff_path, &raw_aiff).unwrap();
            operation(&json!({
                "action": "tag",
                "input": aiff_path.to_string_lossy(),
                "tags": {"title": format!("{bits}-bit Master")}
            }))
            .unwrap();
            let after = std::fs::read(&aiff_path).unwrap();
            let decoded = audio_codecs::aiff::decode_aiff(&after).unwrap();
            assert_eq!(
                decoded.bit_depth, bits as u8,
                "{bits}-bit AIFF bit depth must NOT mutate or truncate on tag"
            );
            assert!(!decoded.float);
            assert_eq!(
                tags::parse_aiff_tags(&after).unwrap().title.as_deref(),
                Some(format!("{bits}-bit Master").as_str())
            );
            // Strip tags and verify file returns to byte-for-byte original!
            operation(&json!({
                "action": "tag",
                "input": aiff_path.to_string_lossy(),
                "write_tags": false
            }))
            .unwrap();
            assert_eq!(
                std::fs::read(&aiff_path).unwrap(),
                raw_aiff,
                "{bits}-bit AIFF stripped of ID3 must match original bytes verbatim"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mp2_tag_source_split_and_id3v24_footer_mp3_succeed() {
        let _lock = budget_test_lock();
        let dir = unit_scratch("mp2-and-v24-footer");

        // 1. Valid MP2 file: in-place tag, explicit .mp2 tag, reject .mp3 copy, and source split.
        let pcm = test_pcm(48_000, 2, 12_000, 440.0);
        let raw_mp2 = audio_codecs::mpeg_audio::encode_mp2(&pcm, 192).unwrap();
        let mp2_path = dir.join("broadcast.mp2");
        std::fs::write(&mp2_path, &raw_mp2).unwrap();

        let in_place = operation(&json!({
            "action": "tag",
            "input": mp2_path.to_string_lossy(),
            "tags": {"title": "DVD Track", "artist": "Broadcast"}
        }))
        .expect("in-place MP2 tag must succeed");
        assert_eq!(in_place["tagged"], json!(true));
        let tagged_mp2 = std::fs::read(&mp2_path).unwrap();
        audio_codecs::mpeg_audio::verify_mpeg_audio(&tagged_mp2, 2).unwrap();
        assert_eq!(
            strip_id3v2(&tagged_mp2).unwrap(),
            raw_mp2,
            "MP2 frames must stay byte-identical"
        );
        assert_eq!(
            tags::parse_id3v2(&tagged_mp2).unwrap().title.as_deref(),
            Some("DVD Track")
        );

        let mp2_copy = dir.join("broadcast_copy.mp2");
        operation(&json!({
            "action": "tag",
            "input": mp2_path.to_string_lossy(),
            "output": mp2_copy.to_string_lossy(),
            "tags": {"album": "Archive"}
        }))
        .expect("explicit .mp2 tag copy must succeed");
        audio_codecs::mpeg_audio::verify_mpeg_audio(&std::fs::read(&mp2_copy).unwrap(), 2).unwrap();

        let wrong_ext = dir.join("wrong.mp3");
        operation(&json!({
            "action": "tag",
            "input": mp2_path.to_string_lossy(),
            "output": wrong_ext.to_string_lossy(),
            "tags": {"title": "Bad"}
        }))
        .expect_err("tagging MP2 to .mp3 extension must be refused");

        // Source-format split of MP2 stays MP2.
        let split_dir = dir.join("mp2-split");
        let split_res = operation(&json!({
            "action": "split",
            "input": mp2_path.to_string_lossy(),
            "output_dir": split_dir.to_string_lossy(),
            "output_format": "source"
        }))
        .expect("MP2 source split succeeds");
        assert_eq!(split_res["output_format"], json!("mp2"));

        // 2. Valid MP3 with ID3v2.4 footer flag (0x10) + 10-byte `3DI` footer.
        let raw_mp3 = audio_codecs::mpeg_audio::encode_mp3(&pcm, 128).unwrap();
        let base_tag = tags::build_id3v2(&TrackTags {
            title: Some("Footer Song".to_owned()),
            ..TrackTags::default()
        })
        .unwrap();
        let mut with_footer = base_tag.clone();
        with_footer[5] |= 0x10; // set ID3v2.4 footer flag
        let mut footer = with_footer[0..10].to_vec();
        footer[0..3].copy_from_slice(b"3DI");
        with_footer.extend_from_slice(&footer);
        with_footer.extend_from_slice(&raw_mp3);

        let footer_mp3_path = dir.join("id3v24_footer.mp3");
        std::fs::write(&footer_mp3_path, &with_footer).unwrap();
        let analyzed = operation(&json!({
            "action": "analyze",
            "input": footer_mp3_path.to_string_lossy()
        }))
        .expect("analyze on ID3v2.4-with-footer MP3 succeeds");
        assert_eq!(analyzed["track_count"], json!(1));

        let retagged = operation(&json!({
            "action": "tag",
            "input": footer_mp3_path.to_string_lossy(),
            "tags": {"artist": "Footer Artist"}
        }))
        .expect("tag on ID3v2.4-with-footer MP3 must succeed");
        assert_eq!(retagged["tagged"], json!(true));
        let retagged_bytes = std::fs::read(&footer_mp3_path).unwrap();
        audio_codecs::mpeg_audio::verify_mpeg_audio(&retagged_bytes, 3).unwrap();
        assert_eq!(strip_id3v2(&retagged_bytes).unwrap(), raw_mp3);
        let parsed = tags::parse_id3v2(&retagged_bytes).unwrap();
        assert_eq!(parsed.title.as_deref(), Some("Footer Song"));
        assert_eq!(parsed.artist.as_deref(), Some("Footer Artist"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn r16_budget_enforces_standard_ceiling_batches_and_yolo_lifts_caps() {
        let _lock = budget_test_lock();
        let saved = crate::memory_budget::shared_config();
        struct Restore(crate::memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        let dir = unit_scratch("r16-budget");
        // Build a 3-track WAV (~4.6s @ 44.1 kHz mono = ~405 KB WAV, ~811 KB decoded f32 PCM).
        let rate = 44_100u32;
        let mut samples = Vec::new();
        for (idx, freq) in [220.0f64, 330.0, 440.0].into_iter().enumerate() {
            for i in 0..rate as usize {
                let s =
                    (std::f64::consts::TAU * freq * i as f64 / f64::from(rate)).sin() as f32 * 0.5;
                samples.push(s);
            }
            if idx < 2 {
                samples.extend(std::iter::repeat_n(
                    0.0f32,
                    (0.8 * f64::from(rate)) as usize,
                ));
            }
        }
        let mut track = PcmTrack::new(rate, 1, samples);
        track.bit_depth = 16;
        let wav_bytes = stream::write_wav(&track).unwrap();
        let wav_path = dir.join("set.wav");
        std::fs::write(&wav_path, &wav_bytes).unwrap();

        // 1. Tight ceiling in Standard mode refuses before writing any file.
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(100_000),
            reserve: None,
        });
        let refused_dir = dir.join("refused");
        let err = operation(&json!({
            "action": "split",
            "input": wav_path.to_string_lossy(),
            "output_dir": refused_dir.to_string_lossy(),
            "output_format": "wav"
        }))
        .expect_err("over-ceiling Standard split must refuse cleanly");
        assert!(
            err.contains("memory budget ceiling"),
            "unexpected error: {err}"
        );
        assert!(!refused_dir.exists(), "refused split must create no output");

        // 2. Intermediate ceiling in Standard mode fits PCM + 1 track batch at a time (batches > 1).
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(1_450_000),
            reserve: None,
        });
        let std_dir = dir.join("std");
        let std_res = operation(&json!({
            "action": "split",
            "input": wav_path.to_string_lossy(),
            "output_dir": std_dir.to_string_lossy(),
            "output_format": "wav"
        }))
        .expect("budgeted Standard split succeeds in batches");
        assert_eq!(std_res["track_count"], json!(3));
        assert_eq!(std_res["resource_budget"]["mode"], json!("standard"));
        assert_eq!(
            std_res["resource_budget"]["software_caps_lifted"],
            json!(false)
        );
        assert!(
            std_res["resource_budget"]["workers"].as_u64().unwrap() <= 2,
            "Standard mode caps parallel workers: {}",
            std_res["resource_budget"]
        );
        assert!(
            std_res["resource_budget"]["batches"].as_u64().unwrap() > 1,
            "tight Standard ceiling must stream tracks in multiple batches: {}",
            std_res["resource_budget"]
        );

        // 3. Performance mode reports performance policy cleanly.
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: ResourceMode::Performance,
            ceiling: crate::memory_budget::Ceiling::Auto,
            reserve: None,
        });
        let perf_status = operation(&json!({"action": "status"})).unwrap();
        assert_eq!(perf_status["resource_budget"]["mode"], json!("performance"));
        assert_eq!(
            perf_status["resource_budget"]["software_caps_lifted"],
            json!(false)
        );

        // 4. YOLO mode lifts even the 100 KB configured ceiling and runs in a single wave.
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: crate::memory_budget::Ceiling::Bytes(100_000),
            reserve: None,
        });
        let yolo_dir = dir.join("yolo");
        let yolo_res = operation(&json!({
            "action": "split",
            "input": wav_path.to_string_lossy(),
            "output_dir": yolo_dir.to_string_lossy(),
            "output_format": "wav"
        }))
        .expect("YOLO split lifts software memory ceiling");
        assert_eq!(yolo_res["track_count"], json!(3));
        assert_eq!(yolo_res["resource_budget"]["mode"], json!("yolo"));
        assert_eq!(yolo_res["resource_budget"]["ceiling_bytes"], Value::Null);
        assert_eq!(
            yolo_res["resource_budget"]["software_caps_lifted"],
            json!(true)
        );
        assert_eq!(yolo_res["resource_budget"]["batches"], json!(1));
        assert_eq!(
            yolo_res["resource_budget"]["workers"].as_u64().unwrap() as usize,
            crate::memory_budget::host_cpu_cores().min(3)
        );

        // 5. Verify on-demand unloading: zero audio_track_splitter entries remain resident.
        let status_after = crate::memory_budget::shared_status();
        assert!(
            status_after
                .modules
                .iter()
                .all(|m| !m.name.starts_with("audio_track_splitter.")),
            "splitter leases must unload on demand: {:?}",
            status_after.modules
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manual_point_named_rejects_unknown_fields_and_accepts_valid_named_points() {
        let dir = unit_scratch("manual-point-strict");
        let wav_path = dir.join("tone.wav");
        let rate = 44_100u32;
        let samples: Vec<f32> = (0..(rate * 2))
            .map(|i| (std::f64::consts::TAU * 440.0 * (i as f64 / rate as f64)).sin() as f32 * 0.5)
            .collect();
        let mut pcm = PcmTrack::new(rate, 1, samples);
        pcm.bit_depth = 16;
        std::fs::write(&wav_path, stream::write_wav(&pcm).unwrap()).unwrap();

        // Valid bare number and valid named object both work.
        let ok = operation(&json!({
            "action": "analyze",
            "input": wav_path.to_string_lossy(),
            "manual_splits": [0.5, {"seconds": 1.25}]
        }))
        .expect("valid bare and named manual_splits must succeed");
        assert_eq!(ok["track_count"], json!(3));

        // Unknown fields on a named manual_splits object must be rejected.
        let err = operation(&json!({
            "action": "analyze",
            "input": wav_path.to_string_lossy(),
            "manual_splits": [{"seconds": 1.0, "bogus": 999}]
        }))
        .expect_err("unknown field in ManualPoint::Named must be rejected");
        assert!(!err.trim().is_empty(), "rejection error must be non-empty");

        // Missing required `seconds` field must also be rejected.
        operation(&json!({
            "action": "analyze",
            "input": wav_path.to_string_lossy(),
            "manual_splits": [{}]
        }))
        .expect_err("empty object in manual_splits must be rejected");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
