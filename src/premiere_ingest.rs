//! Premiere Pro ingest pre-work and proxy companion.
//!
//! The module turns a captured or downloaded file into the material an
//! editing session can open: a constant-frame-rate mezzanine whose picture
//! times and sound line up, multichannel stems cut against that picture, and
//! an optional low-resolution companion the editor can relink to the master.
//!
//! Everything here is native to the product. Pictures are decoded, retimed
//! and re-encoded by the product's own codecs, sound is decoded by the
//! product's own decoders, and no external program is involved at any point.

pub mod cfr;
pub mod dnxhr;
mod dnxhr_tables;
pub mod mezzanine;
pub mod presets;
pub mod proxy;
pub mod stems;

use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The result every action reports through.
pub type R<T> = Result<T, String>;

/// The actions this operation runs.
pub const ACTIONS: &[&str] = &["status", "analyze", "plan", "render", "split", "proxy"];

/// The mezzanine codecs the ingest pre-work writes.
pub const CODEC_CHOICES: &[&str] = presets::CODEC_KEYS;

/// The presets the ingest pre-work offers.
pub const PRESET_CHOICES: &[&str] = &[
    "prores_422_master",
    "prores_hq_master",
    "prores_proxy_edit",
    "dnxhr_lb_master",
    "dnxhr_hq_master",
    "dnxhr_sq_master",
    "dnxhr_hqx_master",
    "h264_vbr_1pass_1080p",
    "h264_vbr_2pass_1080p",
    "h264_vbr_1pass_4k",
    "h264_vbr_2pass_4k",
    "h264_crf_18",
];

/// The rate controls the ingest pre-work drives the encoder with.
pub const RATE_CONTROL_CHOICES: &[&str] = &["vbr_1pass", "vbr_2pass", "crf", "cqp"];

/// The frame rates the picture can be locked to.
pub const FRAME_RATE_CHOICES: &[&str] = cfr::FRAME_RATES;

/// The ways the stems can be cut.
pub const STEM_LAYOUT_CHOICES: &[&str] = &["track", "channel"];

/// The scales the edit proxy can be written at.
pub const PROXY_SCALE_CHOICES: &[&str] = &["half", "quarter", "eighth"];

/// The resource modes a run can work in.
pub const RESOURCE_MODE_CHOICES: &[&str] = &["standard", "performance", "yolo"];

/// The merged request one operation run works from.
///
/// The built-in defaults, the persisted operation settings and the explicit
/// request fields arrive already combined, so the request is read as it
/// comes and every field is validated here.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IngestRequest {
    /// Which action to run: `status`, `analyze`, `plan`, `render`, `split` or
    /// `proxy`.
    #[serde(default)]
    pub action: Option<String>,
    /// The file the work is done on.
    #[serde(default)]
    pub input: Option<String>,
    /// The file the mezzanine or the proxy is written to.
    #[serde(default)]
    pub output: Option<String>,
    /// The directory the stems are written to; the input's own directory when
    /// it is absent.
    #[serde(default)]
    pub output_dir: Option<String>,
    /// The constant frame rate the picture is locked to, such as `24` or
    /// `23.976`.
    #[serde(default)]
    pub frame_rate: Option<String>,
    /// The mezzanine codec: a ProRes profile, a DNxHR profile or `h264`.
    #[serde(default)]
    pub codec: Option<String>,
    /// The rate control: `vbr_1pass`, `vbr_2pass`, `crf` or `cqp`.
    #[serde(default)]
    pub rate_control: Option<String>,
    /// The target bitrate in kilobits per second.
    #[serde(default)]
    pub target_bitrate: Option<u32>,
    /// The peak bitrate ceiling in kilobits per second.
    #[serde(default)]
    pub max_bitrate: Option<u32>,
    /// The rate factor of the `crf` rate control.
    #[serde(default)]
    pub crf: Option<u8>,
    /// A named preset that fills the unset codec and rate control fields.
    #[serde(default)]
    pub preset: Option<String>,
    /// How the stems are cut: `track` keeps one file per track, `channel`
    /// writes one file per channel.
    #[serde(default)]
    pub stem_layout: Option<String>,
    /// How much smaller the proxy picture is: `half`, `quarter` or `eighth`.
    #[serde(default)]
    pub proxy_scale: Option<String>,
    /// The resource mode the run works in: `standard`, `performance` or
    /// `yolo`. The product's own mode is used when it is absent.
    #[serde(default)]
    pub resource_mode: Option<String>,
}

/// Run one ingest pre-work operation.
///
/// The action decides what happens; invalid input is refused with the reason
/// and writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: IngestRequest = serde_json::from_value(input.clone())
        .map_err(|e| format!("premiere_ingest: {e}"))?;
    match request.action.as_deref().unwrap_or("status") {
        "status" => status(&request),
        "analyze" => analyze(&request),
        "plan" => plan(&request),
        "render" => mezzanine::render(&request),
        "split" => stems::split(&request),
        "proxy" => proxy::render(&request),
        other => Err(format!(
            "premiere_ingest: unknown action {other:?}; expected one of {}",
            ACTIONS.join(", ")
        )),
    }
}

/// The fields that may be persisted as saved defaults for `premiere_ingest`.
///
/// The request-specific fields (`action`, `input`, `output`, `output_dir`)
/// belong to single runs and are rejected by both persistence validation and
/// runtime default loading through this shared allowlist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "frame_rate",
    "codec",
    "rate_control",
    "target_bitrate",
    "max_bitrate",
    "crf",
    "preset",
    "stem_layout",
    "proxy_scale",
    "resource_mode",
];

/// Validate one saved operation document against this operation's saved
/// defaults allowlist and value bounds.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "premiere_ingest: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!(
                "premiere_ingest: saved default `{key}` cannot be null"
            ));
        }
    }
    let request: IngestRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|e| format!("premiere_ingest: {e}"))?;
    presets::resolve_codec(request.codec.as_deref())?;
    presets::resolve_rate_control(request.rate_control.as_deref())?;
    presets::resolve_preset(request.preset.as_deref())?;
    cfr::resolve_rate(request.frame_rate.as_deref().unwrap_or("24"))?;
    stems::resolve_layout(request.stem_layout.as_deref())?;
    proxy::resolve_scale(request.proxy_scale.as_deref())?;
    resolve_resource_mode(request.resource_mode.as_deref())?;
    Ok(())
}

/// Validate one dotted `premiere_ingest.<field>` setting value using the
/// same rules enforced on whole-document saved defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// The resource mode one run works in.
///
/// The product's own mode is the default, so a run that names none behaves
/// like the rest of the product.
pub fn resolve_resource_mode(requested: Option<&str>) -> R<crate::memory_budget::ResourceMode> {
    match requested {
        None => Ok(crate::memory_budget::shared_config().mode),
        Some(raw) => crate::memory_budget::ResourceMode::parse(raw).ok_or_else(|| {
            format!(
                "premiere_ingest: resource_mode must be standard, performance or yolo, got {raw:?}"
            )
        }),
    }
}

/// How many pictures are encoded at once in the given resource mode.
///
/// The mode only changes how much work runs at the same time. The pictures
/// that come out are the same in every mode.
pub fn worker_count(mode: crate::memory_budget::ResourceMode) -> usize {
    let cores = crate::memory_budget::host_cpu_cores().max(1);
    match mode {
        crate::memory_budget::ResourceMode::Standard => cores.min(2).max(1),
        crate::memory_budget::ResourceMode::Performance => cores.min(8).max(2),
        crate::memory_budget::ResourceMode::Yolo => cores.max(1),
    }
}

/// The path the request works on.
pub fn input_path(request: &IngestRequest) -> R<PathBuf> {
    let raw = request
        .input
        .as_deref()
        .ok_or_else(|| "premiere_ingest: the action needs an input file".to_owned())?;
    let path = PathBuf::from(raw);
    if !path.is_file() {
        return Err(format!(
            "premiere_ingest: the input {} is not a file",
            path.display()
        ));
    }
    Ok(path)
}

/// The file the request writes, defaulting to the input's own name beside
/// the input with the given suffix.
pub fn output_path(request: &IngestRequest, suffix: &str) -> R<PathBuf> {
    if let Some(raw) = request.output.as_deref() {
        let path = PathBuf::from(raw);
        if path.as_os_str().is_empty() {
            return Err("premiere_ingest: the output path is empty".to_owned());
        }
        return Ok(path);
    }
    let input = input_path(request)?;
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "output".to_owned());
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    Ok(parent.join(format!("{stem}{suffix}")))
}

/// The report the status action returns.
fn status(request: &IngestRequest) -> R<Value> {
    let mode = resolve_resource_mode(request.resource_mode.as_deref())?;
    Ok(json!({
        "action": "status",
        "actions": ACTIONS,
        "codecs": presets::codec_catalog(),
        "presets": presets::preset_catalog(),
        "rate_controls": presets::rate_control_catalog(),
        "frame_rates": cfr::frame_rate_catalog(),
        "stem_layouts": stems::layout_catalog(),
        "proxy_scales": proxy::scale_catalog(),
        "resource_mode": mode.key(),
        "workers": worker_count(mode),
        "note": "The resource mode changes how much work runs at once; the pictures and the sound it writes are the same in every mode.",
    }))
}

/// The report the analyze action returns.
fn analyze(request: &IngestRequest) -> R<Value> {
    let input = input_path(request)?;
    let timing = cfr::analyze_source(&input)?;
    Ok(json!({
        "action": "analyze",
        "input": input.display().to_string(),
        "container": timing.container,
        "width": timing.width,
        "height": timing.height,
        "frames": timing.frames,
        "variable_frame_rate": timing.variable_frame_rate,
        "nominal_frame_rate": timing.nominal_rate.key(),
        "average_frame_rate": timing.average_rate.key(),
        "frame_duration_ms": timing.frame_duration_ms,
        "distinct_frame_durations": timing.distinct_frame_durations,
        "shortest_frame_ms": timing.shortest_frame_ms,
        "longest_frame_ms": timing.longest_frame_ms,
        "duration_ms": timing.duration_ms,
        "start_delay_ms": timing.start_delay_ms,
        "audio_tracks": timing
            .audio_tracks
            .iter()
            .map(|track| track.to_value())
            .collect::<Vec<Value>>(),
    }))
}

/// The report the plan action returns.
fn plan(request: &IngestRequest) -> R<Value> {
    let input = input_path(request)?;
    let timing = cfr::analyze_source(&input)?;
    // A request that names no frame rate is locking the picture to the
    // rate it was shot at, which is what the mezzanine is written with.
    let rate = match request.frame_rate.as_deref() {
        Some(raw) => cfr::resolve_rate(raw)?,
        None => timing.nominal_rate,
    };
    let plan = cfr::plan_constant_rate(&timing, rate)?;
    Ok(json!({
        "action": "plan",
        "input": input.display().to_string(),
        "frame_rate": rate.key(),
        "source_frames": plan.source_frames,
        "output_frames": plan.output_frames,
        "duplicated_frames": plan.duplicated_frames,
        "dropped_frames": plan.dropped_frames,
        "output_duration_ms": plan.output_duration_ms,
        "frame_duration_ms": rate.frame_duration_ms(),
        "note": plan.note,
    }))
}
