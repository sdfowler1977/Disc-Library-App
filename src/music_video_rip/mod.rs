//! Finding the music videos inside one recording, cutting them out and
//! tagging them.
//!
//! A capture of a music-video channel is one long file that holds several
//! videos back to back, and the file itself says nothing about where one
//! ends and the next begins. This module finds the boundaries from the
//! recording, cuts each music video into its own file, and writes what is
//! known about each one - the artist, the title, the album, the cover and
//! the words - into the file it produced.
//!
//! The finding is in [`detect`], the cutting is in [`cut`] and [`reencode`],
//! the naming is in [`identify`], and the words are in [`lyrics`].
//!
//! Nothing outside the product is used: every container is read and written
//! by this product's own code, and no external program runs at any point.

pub mod cut;
pub mod detect;
pub mod identify;
pub mod lyrics;
pub mod reencode;

use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::audio_track_splitter::tags::{CoverImage, TrackTags};
pub type R<T> = Result<T, String>;
use crate::media_pipeline::types::MediaTags;

use detect::DetectSettings;

/// The name this operation is known by.
pub const OPERATION: &str = "music_video_rip";

/// The actions this operation runs.
pub const ACTIONS: &[&str] = &["status", "detect", "rip", "identify", "lyrics"];

/// The ways a clip may be cut out of a recording.
pub const CUT_MODES: &[&str] = &["stream_copy", "reencode"];

/// The containers a clip may be written in.
pub const CONTAINERS: &[&str] = &["source", "mp4", "mkv"];

/// The places the words of a song may be read from.
pub const LYRICS_SOURCES: &[&str] = &["auto", "embedded", "sidecar", "none"];

/// The container a clip is written in when no setting replaces it.
const DEFAULT_CONTAINER: &str = "source";

/// The way a clip is cut out when no setting replaces it.
const DEFAULT_CUT_MODE: &str = "stream_copy";

/// The file name a clip is given when no setting replaces it.
const DEFAULT_NAME_TEMPLATE: &str = "{index:02} - {title}";

/// The place the words of a song are read from when no setting replaces it.
const DEFAULT_LYRICS_SOURCE: &str = "auto";

/// Whether the clips carry playback tags when no setting replaces it.
const DEFAULT_WRITE_TAGS: bool = true;

/// Whether the clips carry cover art when no setting replaces it.
const DEFAULT_WRITE_COVER: bool = true;

/// Whether a words file is written beside the clip when no setting replaces
/// it.
const DEFAULT_WRITE_LYRICS_SIDECAR: bool = true;

/// Whether an existing file is written over when no setting replaces it.
const DEFAULT_OVERWRITE: bool = false;

/// The rate the pictures are coded at when no setting replaces it, in
/// kilobits a second.
const DEFAULT_VIDEO_BITRATE_KBPS: u32 = 4_000;

/// The rate the sound is coded at when no setting replaces it, in kilobits a
/// second.
const DEFAULT_AUDIO_BITRATE_KBPS: u32 = 192;

/// The operation input, with every field this operation understands.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RipRequest {
    /// Which of the five actions to run. It defaults to `rip`.
    #[serde(default)]
    pub action: Option<String>,
    /// The recording to work on.
    #[serde(default)]
    pub input: Option<String>,
    /// The directory the clips are written to; the recording's own directory
    /// when it is absent.
    #[serde(default)]
    pub output_dir: Option<String>,
    /// The path a words file is written to.
    #[serde(default)]
    pub output: Option<String>,
    /// The container the clips carry: `source` keeps the recording's own.
    #[serde(default)]
    pub container: Option<String>,
    /// The way the clips are cut: `stream_copy` copies the encoded samples,
    /// `reencode` codes the clip again.
    #[serde(default)]
    pub cut_mode: Option<String>,
    /// The file name template the clips are named by.
    #[serde(default)]
    pub name_template: Option<String>,
    /// Where the words of a song are read from.
    #[serde(default)]
    pub lyrics_source: Option<String>,
    /// The directory the library catalog is read from.
    #[serde(default)]
    pub catalog_dir: Option<String>,
    /// The cover art written into the clips.
    #[serde(default)]
    pub cover_path: Option<String>,
    /// Whether the clips carry playback tags.
    #[serde(default)]
    pub write_tags: Option<bool>,
    /// Whether the clips carry cover art.
    #[serde(default)]
    pub write_cover: Option<bool>,
    /// Whether a words file is written beside each clip.
    #[serde(default)]
    pub write_lyrics_sidecar: Option<bool>,
    /// Whether an existing file is written over.
    #[serde(default)]
    pub overwrite: Option<bool>,
    /// The rate the pictures are coded at, in kilobits a second.
    #[serde(default)]
    pub video_bitrate_kbps: Option<u32>,
    /// The rate the sound is coded at, in kilobits a second.
    #[serde(default)]
    pub audio_bitrate_kbps: Option<u32>,
    /// How eagerly a boundary is kept, between nothing and everything.
    #[serde(default)]
    pub sensitivity: Option<f64>,
    /// The shortest clip that is kept.
    #[serde(default)]
    pub min_clip_ms: Option<u64>,
    /// The longest clip that is kept.
    #[serde(default)]
    pub max_clip_ms: Option<u64>,
    /// The level at or below which a window counts as silent.
    #[serde(default)]
    pub silence_db: Option<f64>,
    /// The shortest silence that separates two clips.
    #[serde(default)]
    pub min_silence_ms: Option<u64>,
    /// The span around a boundary in which two measures count as one.
    #[serde(default)]
    pub boundary_window_ms: Option<u64>,
    /// The confidence a boundary must reach when nothing is known of it.
    #[serde(default)]
    pub confidence_floor: Option<f64>,
    /// How much the sensitivity moves the confidence a boundary needs.
    #[serde(default)]
    pub confidence_span: Option<f64>,
    /// The span of one window of sound level.
    #[serde(default)]
    pub level_window_ms: Option<u64>,
    /// The distance between one window of sound level and the next.
    #[serde(default)]
    pub level_hop_ms: Option<u64>,
    /// The size of the transform the spectrum is measured with.
    #[serde(default)]
    pub fft_size: Option<u32>,
    /// The distance between one spectral frame and the next.
    #[serde(default)]
    pub frame_hop_ms: Option<u64>,
    /// The spectral peak floor, in percent.
    #[serde(default)]
    pub peak_floor_percent: Option<u32>,
    /// The spectral peaks one frame contributes.
    #[serde(default)]
    pub peaks_per_frame: Option<u32>,
    /// The slack two peaks may carry and still count as one peak.
    #[serde(default)]
    pub peak_tolerance: Option<u32>,
    /// The share of peaks that must change for a spectrum to count as
    /// changed, in percent.
    #[serde(default)]
    pub spectral_change_percent: Option<u32>,
    /// The span around a beat in which a boundary may sit.
    #[serde(default)]
    pub onset_match_ms: Option<u64>,
    /// The slowest tempo the detection will believe, in beats a minute.
    #[serde(default)]
    pub tempo_min_bpm: Option<f64>,
    /// The fastest tempo the detection will believe, in beats a minute.
    #[serde(default)]
    pub tempo_max_bpm: Option<f64>,
    /// The width and height of the grid a picture is reduced to.
    #[serde(default)]
    pub grid_size: Option<u32>,
    /// The luma at or below which a pixel counts as dark.
    #[serde(default)]
    pub black_luma: Option<u32>,
    /// The mean luma movement at or above which one picture is a shot
    /// change against the next.
    #[serde(default)]
    pub shot_change_level: Option<u32>,
    /// The mean luma movement at or below which a picture counts as still.
    #[serde(default)]
    pub still_level: Option<u32>,
    /// The still pictures in a row that make a title card.
    #[serde(default)]
    pub title_card_frames: Option<u32>,
    /// The share of extreme pixels at or above which a still picture is a
    /// title card, in percent.
    #[serde(default)]
    pub title_card_extreme_percent: Option<u32>,
    /// The corner movement at or above which an overlay is said to have
    /// changed.
    #[serde(default)]
    pub overlay_change_level: Option<u32>,
    /// How much a silence at a boundary weighs.
    #[serde(default)]
    pub silence_weight: Option<f64>,
    /// How much a change of spectrum at a boundary weighs.
    #[serde(default)]
    pub spectral_weight: Option<f64>,
    /// How much a beat at a boundary weighs.
    #[serde(default)]
    pub onset_weight: Option<f64>,
    /// How much a shot change at a boundary weighs.
    #[serde(default)]
    pub shot_weight: Option<f64>,
    /// How much a title card at a boundary weighs.
    #[serde(default)]
    pub title_card_weight: Option<f64>,
    /// How much a change of letterbox at a boundary weighs.
    #[serde(default)]
    pub letterbox_weight: Option<f64>,
    /// How much a change of overlay at a boundary weighs.
    #[serde(default)]
    pub overlay_weight: Option<f64>,
}

/// Run one music video rip operation.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: RipRequest =
        serde_json::from_value(input.clone()).map_err(|e| format!("music_video_rip: {e}"))?;
    let settings = detect_settings_from(&request)?;
    match request.action.as_deref().unwrap_or("rip") {
        "status" => status(&request),
        "detect" => detect_action(&request, &settings),
        "rip" => rip(&request, &settings),
        "identify" => identify_action(&request),
        "lyrics" => lyrics_action(&request),
        other => Err(format!(
            "music_video_rip: unknown action {other:?}; expected status, detect, rip, identify or lyrics"
        )),
    }
}

/// The fields that may be persisted as saved defaults for
/// `music_video_rip`. The fields that name one invocation - `action`,
/// `input`, `output_dir`, `output` and `cover_path` - belong to a single
/// run and are refused by both persistence validation and runtime default
/// loading through this shared allowlist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "container",
    "cut_mode",
    "name_template",
    "lyrics_source",
    "write_tags",
    "write_cover",
    "write_lyrics_sidecar",
    "overwrite",
    "video_bitrate_kbps",
    "audio_bitrate_kbps",
    "sensitivity",
    "min_clip_ms",
    "max_clip_ms",
    "silence_db",
    "min_silence_ms",
    "boundary_window_ms",
    "confidence_floor",
    "confidence_span",
    "level_window_ms",
    "level_hop_ms",
    "fft_size",
    "frame_hop_ms",
    "peak_floor_percent",
    "peaks_per_frame",
    "peak_tolerance",
    "spectral_change_percent",
    "onset_match_ms",
    "tempo_min_bpm",
    "tempo_max_bpm",
    "grid_size",
    "black_luma",
    "shot_change_level",
    "still_level",
    "title_card_frames",
    "title_card_extreme_percent",
    "overlay_change_level",
    "silence_weight",
    "spectral_weight",
    "onset_weight",
    "shot_weight",
    "title_card_weight",
    "letterbox_weight",
    "overlay_weight",
];

/// Validate one saved operation document against this operation's saved
/// defaults allowlist and value bounds.
///
/// Any key outside [`SAVED_DEFAULT_FIELDS`], any null value, or any value
/// that fails the type and range checks is refused here before it can be
/// written to `studio.json` or redirect a later run.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "music_video_rip: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!(
                "music_video_rip: saved default `{key}` cannot be null"
            ));
        }
    }
    let request: RipRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|e| format!("music_video_rip: {e}"))?;
    detect_settings_from(&request)?;
    check_name_template(&request)?;
    check_choices(&request)?;
    Ok(())
}

/// Validate one dotted `music_video_rip.<field>` setting value using the
/// exact same [`validate_defaults`] rules enforced on whole-JSON saved
/// defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// The detection settings one request asks for, over the defaults.
fn detect_settings_from(request: &RipRequest) -> R<DetectSettings> {
    let mut settings = DetectSettings::default();
    if let Some(value) = request.sensitivity {
        settings.sensitivity = value;
    }
    if let Some(value) = request.min_clip_ms {
        settings.min_clip_ms = value;
    }
    if let Some(value) = request.max_clip_ms {
        settings.max_clip_ms = value;
    }
    if let Some(value) = request.silence_db {
        settings.silence_db = value;
    }
    if let Some(value) = request.min_silence_ms {
        settings.min_silence_ms = value;
    }
    if let Some(value) = request.boundary_window_ms {
        settings.boundary_window_ms = value;
    }
    if let Some(value) = request.confidence_floor {
        settings.confidence_floor = value;
    }
    if let Some(value) = request.confidence_span {
        settings.confidence_span = value;
    }
    if let Some(value) = request.level_window_ms {
        settings.level_window_ms = value;
    }
    if let Some(value) = request.level_hop_ms {
        settings.level_hop_ms = value;
    }
    if let Some(value) = request.fft_size {
        settings.fft_size = value;
    }
    if let Some(value) = request.frame_hop_ms {
        settings.frame_hop_ms = value;
    }
    if let Some(value) = request.peak_floor_percent {
        settings.peak_floor_percent = value;
    }
    if let Some(value) = request.peaks_per_frame {
        settings.peaks_per_frame = value;
    }
    if let Some(value) = request.peak_tolerance {
        settings.peak_tolerance = value;
    }
    if let Some(value) = request.spectral_change_percent {
        settings.spectral_change_percent = value;
    }
    if let Some(value) = request.onset_match_ms {
        settings.onset_match_ms = value;
    }
    if let Some(value) = request.tempo_min_bpm {
        settings.tempo_min_bpm = value;
    }
    if let Some(value) = request.tempo_max_bpm {
        settings.tempo_max_bpm = value;
    }
    if let Some(value) = request.grid_size {
        settings.grid_size = value;
    }
    if let Some(value) = request.black_luma {
        settings.black_luma = value;
    }
    if let Some(value) = request.shot_change_level {
        settings.shot_change_level = value;
    }
    if let Some(value) = request.still_level {
        settings.still_level = value;
    }
    if let Some(value) = request.title_card_frames {
        settings.title_card_frames = value;
    }
    if let Some(value) = request.title_card_extreme_percent {
        settings.title_card_extreme_percent = value;
    }
    if let Some(value) = request.overlay_change_level {
        settings.overlay_change_level = value;
    }
    if let Some(value) = request.silence_weight {
        settings.silence_weight = value;
    }
    if let Some(value) = request.spectral_weight {
        settings.spectral_weight = value;
    }
    if let Some(value) = request.onset_weight {
        settings.onset_weight = value;
    }
    if let Some(value) = request.shot_weight {
        settings.shot_weight = value;
    }
    if let Some(value) = request.title_card_weight {
        settings.title_card_weight = value;
    }
    if let Some(value) = request.letterbox_weight {
        settings.letterbox_weight = value;
    }
    if let Some(value) = request.overlay_weight {
        settings.overlay_weight = value;
    }
    check_detect_settings(&settings)?;
    Ok(settings)
}

/// Refuse a detection setting that cannot be measured with.
fn check_detect_settings(settings: &DetectSettings) -> R<()> {
    if !settings.sensitivity.is_finite() || !(0.0..=1.0).contains(&settings.sensitivity) {
        return Err(format!(
            "music_video_rip: sensitivity must be between 0 and 1, got {}",
            settings.sensitivity
        ));
    }
    if !settings.silence_db.is_finite() || !(-120.0..=0.0).contains(&settings.silence_db) {
        return Err(format!(
            "music_video_rip: silence_db must be a level between -120 and 0, got {}",
            settings.silence_db
        ));
    }
    if !settings.confidence_floor.is_finite() || !(0.0..=1.0).contains(&settings.confidence_floor) {
        return Err(format!(
            "music_video_rip: confidence_floor must be between 0 and 1, got {}",
            settings.confidence_floor
        ));
    }
    if !settings.confidence_span.is_finite() || !(0.0..=1.0).contains(&settings.confidence_span) {
        return Err(format!(
            "music_video_rip: confidence_span must be between 0 and 1, got {}",
            settings.confidence_span
        ));
    }
    if !settings.tempo_min_bpm.is_finite() || settings.tempo_min_bpm <= 0.0 {
        return Err(format!(
            "music_video_rip: tempo_min_bpm must be above zero, got {}",
            settings.tempo_min_bpm
        ));
    }
    if !settings.tempo_max_bpm.is_finite() || settings.tempo_max_bpm < settings.tempo_min_bpm {
        return Err(format!(
            "music_video_rip: tempo_max_bpm must be at least tempo_min_bpm, got {}",
            settings.tempo_max_bpm
        ));
    }
    for (name, value) in [
        ("silence_weight", settings.silence_weight),
        ("spectral_weight", settings.spectral_weight),
        ("onset_weight", settings.onset_weight),
        ("shot_weight", settings.shot_weight),
        ("title_card_weight", settings.title_card_weight),
        ("letterbox_weight", settings.letterbox_weight),
        ("overlay_weight", settings.overlay_weight),
    ] {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(format!(
                "music_video_rip: {name} must be between 0 and 1, got {value}"
            ));
        }
    }
    if settings.fft_size < 16 {
        return Err(format!(
            "music_video_rip: fft_size must be at least 16, got {}",
            settings.fft_size
        ));
    }
    if settings.grid_size < 2 {
        return Err(format!(
            "music_video_rip: grid_size must be at least 2, got {}",
            settings.grid_size
        ));
    }
    if settings.title_card_frames == 0 {
        return Err("music_video_rip: title_card_frames must be at least 1".into());
    }
    if settings.peaks_per_frame == 0 {
        return Err("music_video_rip: peaks_per_frame must be at least 1".into());
    }
    if settings.level_window_ms == 0 || settings.level_hop_ms == 0 {
        return Err("music_video_rip: level_window_ms and level_hop_ms must be above zero".into());
    }
    Ok(())
}

/// Refuse a name template that cannot be rendered.
fn check_name_template(request: &RipRequest) -> R<()> {
    let Some(template) = request.name_template.as_deref() else {
        return Ok(());
    };
    render_name(template, 1, "title", "artist", "album")?;
    Ok(())
}

/// Refuse a choice the operation does not carry.
fn check_choices(request: &RipRequest) -> R<()> {
    if let Some(container) = request.container.as_deref() {
        if !CONTAINERS.contains(&container) {
            return Err(format!(
                "music_video_rip: unknown container {container:?}; expected one of {}",
                CONTAINERS.join(", ")
            ));
        }
    }
    if let Some(mode) = request.cut_mode.as_deref() {
        if !CUT_MODES.contains(&mode) {
            return Err(format!(
                "music_video_rip: unknown cut_mode {mode:?}; expected one of {}",
                CUT_MODES.join(", ")
            ));
        }
    }
    if let Some(source) = request.lyrics_source.as_deref() {
        if !LYRICS_SOURCES.contains(&source) {
            return Err(format!(
                "music_video_rip: unknown lyrics_source {source:?}; expected one of {}",
                LYRICS_SOURCES.join(", ")
            ));
        }
    }
    Ok(())
}

/// Report what this operation does and the defaults it runs under.
fn status(request: &RipRequest) -> R<Value> {
    let defaults = DetectSettings::default();
    Ok(json!({
        "action": "status",
        "actions": ACTIONS,
        "cut_modes": CUT_MODES,
        "containers": CONTAINERS,
        "lyrics_sources": LYRICS_SOURCES,
        "defaults": {
            "container": request.container.clone().unwrap_or_else(|| DEFAULT_CONTAINER.to_owned()),
            "cut_mode": request.cut_mode.clone().unwrap_or_else(|| DEFAULT_CUT_MODE.to_owned()),
            "name_template": request.name_template.clone().unwrap_or_else(|| DEFAULT_NAME_TEMPLATE.to_owned()),
            "lyrics_source": request.lyrics_source.clone().unwrap_or_else(|| DEFAULT_LYRICS_SOURCE.to_owned()),
            "write_tags": request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS),
            "write_cover": request.write_cover.unwrap_or(DEFAULT_WRITE_COVER),
            "write_lyrics_sidecar": request.write_lyrics_sidecar.unwrap_or(DEFAULT_WRITE_LYRICS_SIDECAR),
            "overwrite": request.overwrite.unwrap_or(DEFAULT_OVERWRITE),
            "video_bitrate_kbps": request.video_bitrate_kbps.unwrap_or(DEFAULT_VIDEO_BITRATE_KBPS),
            "audio_bitrate_kbps": request.audio_bitrate_kbps.unwrap_or(DEFAULT_AUDIO_BITRATE_KBPS),
            "sensitivity": defaults.sensitivity,
            "min_clip_ms": defaults.min_clip_ms,
            "max_clip_ms": defaults.max_clip_ms,
            "silence_db": defaults.silence_db,
            "min_silence_ms": defaults.min_silence_ms,
            "boundary_window_ms": defaults.boundary_window_ms,
        },
        "evidence": ["silence", "spectrum_change", "beat", "opening_repeat", "shot_change", "title_card", "letterbox_change", "overlay_change"],
    }))
}

/// Find the music videos inside a recording and report them.
fn detect_action(request: &RipRequest, settings: &DetectSettings) -> R<Value> {
    let input = input_path(request)?;
    let detection = detect::detect(&input, settings)?;
    Ok(json!({
        "action": "detect",
        "input": input.display().to_string(),
        "duration_ms": detection.duration_ms,
        "segments": detection.segments.iter().map(segment_json).collect::<Vec<_>>(),
        "rejected": detection.rejected.iter().map(|rejected| json!({
            "time_ms": rejected.time_ms,
            "confidence": rejected.confidence,
            "reason": rejected.reason,
        })).collect::<Vec<_>>(),
    }))
}

/// One detected music video, as the report states it.
fn segment_json(segment: &detect::Segment) -> Value {
    json!({
        "index": segment.index,
        "start_ms": segment.start_ms,
        "end_ms": segment.end_ms,
        "duration_ms": segment.duration_ms(),
        "confidence": segment.confidence,
        "audio": {
            "available": segment.audio.available,
            "silence": segment.audio.silence,
            "spectral_change": segment.audio.spectral_change,
            "onset_aligned": segment.audio.onset_aligned,
            "tempo_bpm": segment.audio.tempo_bpm,
            "opening_repeat": segment.audio.repeat_match,
        },
        "video": {
            "available": segment.video.available,
            "shot_change": segment.video.shot_change,
            "title_card": segment.video.title_card,
            "letterbox_change": segment.video.letterbox_change,
            "overlay_change": segment.video.overlay_change,
        },
    })
}

/// Report what a recording says about itself.
fn identify_action(request: &RipRequest) -> R<Value> {
    let input = input_path(request)?;
    let catalog_dir = catalog_dir(request)?;
    let identity = identify::identify(&input, catalog_dir.as_deref())?;
    Ok(json!({
        "action": "identify",
        "input": input.display().to_string(),
        "artist": identity.artist,
        "artist_source": identity.artist_source.name(),
        "title": identity.title,
        "title_source": identity.title_source.name(),
        "album": identity.album,
        "album_source": identity.album_source.name(),
    }))
}

/// Report the words of a song, and write them beside the file when asked.
fn lyrics_action(request: &RipRequest) -> R<Value> {
    let input = input_path(request)?;
    let source = request.lyrics_source.as_deref().unwrap_or(DEFAULT_LYRICS_SOURCE);
    let found = lyrics::read_for(&input, source)?;
    let mut written = None;
    if let Some(output) = request.output.as_deref() {
        if found.lyrics.is_timed() {
            let path = PathBuf::from(output);
            let text = lyrics::format_lrc(&found.lyrics);
            std::fs::write(&path, text)
                .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
            written = Some(path.display().to_string());
        }
    }
    Ok(json!({
        "action": "lyrics",
        "input": input.display().to_string(),
        "source": found.source,
        "found": !found.lyrics.is_empty(),
        "timed": found.lyrics.is_timed(),
        "line_count": found.lyrics.lines.len(),
        "plain_lines": found.lyrics.plain.len(),
        "metadata": found.lyrics.metadata,
        "lines": found.lyrics.lines.iter().map(|line| json!({
            "time_ms": line.time_ms,
            "text": line.text,
        })).collect::<Vec<_>>(),
        "written": written,
    }))
}

/// Cut every music video out of a recording and write what is known about
/// each one into the file it produced.
fn rip(request: &RipRequest, settings: &DetectSettings) -> R<Value> {
    let input = input_path(request)?;
    let output_dir = output_dir(request, &input)?;
    std::fs::create_dir_all(&output_dir)
        .map_err(|e| format!("Cannot create {}: {e}", output_dir.display()))?;
    let container = container_for(request, &input)?;
    let cut_mode = request.cut_mode.as_deref().unwrap_or(DEFAULT_CUT_MODE);
    let template = request
        .name_template
        .clone()
        .unwrap_or_else(|| DEFAULT_NAME_TEMPLATE.to_owned());
    let write_tags = request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS);
    let write_cover = request.write_cover.unwrap_or(DEFAULT_WRITE_COVER);
    let write_sidecar = request.write_lyrics_sidecar.unwrap_or(DEFAULT_WRITE_LYRICS_SIDECAR);
    let overwrite = request.overwrite.unwrap_or(DEFAULT_OVERWRITE);
    let lyrics_source = request.lyrics_source.as_deref().unwrap_or(DEFAULT_LYRICS_SOURCE);
    let catalog = catalog_dir(request)?;
    let video_bitrate = request.video_bitrate_kbps.unwrap_or(DEFAULT_VIDEO_BITRATE_KBPS);
    let audio_bitrate = request.audio_bitrate_kbps.unwrap_or(DEFAULT_AUDIO_BITRATE_KBPS);

    let detection = detect::detect(&input, settings)?;
    let identity = identify::identify(&input, catalog.as_deref())?;
    let cover = if write_cover {
        cover_for(request, &input)?
    } else {
        None
    };
    let words = lyrics::read_for(&input, lyrics_source)?;

    let artist = identity.artist.clone().unwrap_or_default();
    let album = identity.album.clone().unwrap_or_default();
    let mut clips = Vec::new();
    for segment in &detection.segments {
        let title = identity
            .title
            .clone()
            .unwrap_or_else(|| file_stem(&input));
        let name = render_name(&template, segment.index, &title, &artist, &album)?;
        let file_name = format!("{}.{}", sanitize_name(&name), container.extension());
        let target = safe_output_path(&output_dir, &file_name, overwrite)?;
        // The words belong to the whole recording, so the times of the lines
        // are moved back by the moment the clip starts. A cut that copies
        // the pictures begins at the last key frame at or before the
        // boundary, so the clip starts a little before the boundary.
        let clip_start = if cut_mode == "reencode" || container != cut::Container::Mp4 {
            segment.start_ms
        } else {
            cut::clip_start_ms(&input, segment.start_ms).unwrap_or(segment.start_ms)
        };
        let clip_words = words.lyrics.shifted(clip_start as i64);
        let track_tags = if write_tags {
            TrackTags {
                title: Some(title.clone()),
                artist: non_empty(&artist),
                album: non_empty(&album),
                lyrics: clip_words.tag_text(),
                cover: cover.clone(),
                ..TrackTags::default()
            }
        } else {
            TrackTags::default()
        };
        let media_tags = MediaTags {
            title,
            ..MediaTags::default()
        };
        let outcome = match cut_mode {
            "reencode" => reencode::cut_mp4_reencoded(
                &input,
                &target,
                segment.start_ms,
                segment.end_ms,
                video_bitrate,
                audio_bitrate,
                &media_tags,
                &track_tags,
            )?,
            _ => cut::cut(
                &input,
                &target,
                segment.start_ms,
                segment.end_ms,
                container,
                &media_tags,
                &track_tags,
            )?,
        };
        let mut sidecar = None;
        if write_sidecar && clip_words.is_timed() {
            // The words are written beside the clip, under the name the
            // clip itself has.
            let sidecar_path = target.with_extension("lrc");
            std::fs::write(&sidecar_path, lyrics::format_lrc(&clip_words))
                .map_err(|e| format!("Cannot write {}: {e}", sidecar_path.display()))?;
            sidecar = Some(sidecar_path.display().to_string());
        }
        clips.push(json!({
            "index": segment.index,
            "path": outcome.path.display().to_string(),
            "start_ms": outcome.start_ms,
            "end_ms": outcome.end_ms,
            "duration_ms": outcome.end_ms.saturating_sub(outcome.start_ms),
            "confidence": segment.confidence,
            "bytes": outcome.bytes,
            "container": outcome.container.name(),
            "video_samples": outcome.video_samples,
            "audio_tracks": outcome.audio_tracks,
            "subtitle_tracks": outcome.subtitle_tracks,
            "notes": outcome.notes,
            "lyrics": {
                "source": words.source,
                "found": !words.lyrics.is_empty(),
                "timed": words.lyrics.is_timed(),
                "sidecar": sidecar,
            },
            "cover": cover.is_some(),
        }));
    }

    Ok(json!({
        "action": "rip",
        "input": input.display().to_string(),
        "output_dir": output_dir.display().to_string(),
        "duration_ms": detection.duration_ms,
        "cut_mode": cut_mode,
        "container": container.name(),
        "identity": {
            "artist": identity.artist,
            "artist_source": identity.artist_source.name(),
            "title": identity.title,
            "title_source": identity.title_source.name(),
            "album": identity.album,
            "album_source": identity.album_source.name(),
        },
        "clips": clips,
        "rejected": detection.rejected.iter().map(|rejected| json!({
            "time_ms": rejected.time_ms,
            "confidence": rejected.confidence,
            "reason": rejected.reason,
        })).collect::<Vec<_>>(),
    }))
}

/// The recording the operation works on.
fn input_path(request: &RipRequest) -> R<PathBuf> {
    let value = request
        .input
        .as_deref()
        .ok_or("music_video_rip: the operation needs the recording to work on")?;
    reject_parent_dir(Path::new(value))?;
    let path = PathBuf::from(value);
    if !path.is_file() {
        return Err(format!(
            "music_video_rip: {} is not a file that can be read",
            path.display()
        ));
    }
    Ok(path)
}

/// The directory the clips are written to.
fn output_dir(request: &RipRequest, input: &Path) -> R<PathBuf> {
    let value = match request.output_dir.as_deref() {
        Some(value) => PathBuf::from(value),
        None => input
            .parent()
            .map(Path::to_path_buf)
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    reject_parent_dir(&value)?;
    Ok(value)
}

/// The library catalog the operation reads.
fn catalog_dir(request: &RipRequest) -> R<Option<PathBuf>> {
    match request.catalog_dir.as_deref() {
        Some(value) => {
            reject_parent_dir(Path::new(value))?;
            Ok(Some(PathBuf::from(value)))
        }
        None => Ok(None),
    }
}

/// The container the clips are written in.
fn container_for(request: &RipRequest, input: &Path) -> R<cut::Container> {
    let name = request.container.as_deref().unwrap_or(DEFAULT_CONTAINER);
    if name == "source" {
        let bytes = std::fs::read(input)
            .map_err(|e| format!("Cannot read {}: {e}", input.display()))?;
        return Ok(
            match crate::audio_track_splitter::stream::detect_format(&bytes) {
                Some(crate::audio_track_splitter::stream::InputFormat::Mkv) => cut::Container::Mkv,
                _ => cut::Container::Mp4,
            },
        );
    }
    cut::Container::from_name(name)
        .ok_or_else(|| format!("music_video_rip: unknown container {name:?}"))
}

/// The cover art written into the clips.
fn cover_for(request: &RipRequest, input: &Path) -> R<Option<CoverImage>> {
    let path = match request.cover_path.as_deref() {
        Some(value) => PathBuf::from(value),
        None => {
            let sidecar = input.with_extension("jpg");
            if !sidecar.is_file() {
                return Ok(None);
            }
            sidecar
        }
    };
    reject_parent_dir(&path)?;
    if !path.is_file() {
        return Ok(None);
    }
    let data = std::fs::read(&path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    if data.is_empty() {
        return Ok(None);
    }
    let mime = match path.extension().and_then(|extension| extension.to_str()) {
        Some("png") => "image/png",
        _ => "image/jpeg",
    };
    Ok(Some(CoverImage {
        mime: mime.to_owned(),
        data,
    }))
}

/// The name of a file without its directory or its suffix.
fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "clip".to_owned())
}

/// A value that is not empty, or nothing.
fn non_empty(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Render one output file name from the template.
fn render_name(template: &str, index: usize, title: &str, artist: &str, album: &str) -> R<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!("music_video_rip: the name template has an unclosed placeholder at byte {open}")
        })?;
        out.push_str(&render_placeholder(&after[..close], index, title, artist, album)?);
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Render one `{placeholder}` of the name template.
fn render_placeholder(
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
                        "music_video_rip: the name template placeholder {{{spec}}} needs a numeric width"
                    )
                })?;
                if !(1..=6).contains(&digits) {
                    return Err(format!(
                        "music_video_rip: the name template placeholder {{{spec}}} needs a width between 1 and 6"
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
            "music_video_rip: unknown placeholder {{{other}}} in the name template; use index, title, artist or album"
        )),
    }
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
    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        "clip".to_owned()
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
            "music_video_rip: refusing the path {} because it contains '..'",
            path.display()
        ));
    }
    Ok(())
}

/// The path one clip is written to, refused when it cannot be written.
///
/// A clip never overwrites a file that is already there unless the caller
/// asked for it, and a clip never lands on a link: a link is followed by
/// whatever it points at, and the file behind it may be something else
/// entirely.
fn safe_output_path(directory: &Path, file_name: &str, overwrite: bool) -> R<PathBuf> {
    if file_name.is_empty() {
        return Err("music_video_rip: the clip carries no file name".into());
    }
    if file_name.contains('/') || file_name.contains('\\') {
        return Err(format!(
            "music_video_rip: refusing the file name {file_name:?} because it holds a path separator"
        ));
    }
    if file_name == "." || file_name == ".." {
        return Err(format!(
            "music_video_rip: refusing the file name {file_name:?}"
        ));
    }
    let target = directory.join(file_name);
    reject_parent_dir(&target)?;
    if let Ok(metadata) = std::fs::symlink_metadata(&target) {
        if metadata.file_type().is_symlink() {
            return Err(format!(
                "music_video_rip: refusing to write {} because it is a link",
                target.display()
            ));
        }
        if !overwrite {
            return Err(format!(
                "music_video_rip: {} is already there; choose another name or allow writing over it",
                target.display()
            ));
        }
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_ones_the_product_ships() {
        let defaults = DetectSettings::default();
        assert_eq!(defaults.sensitivity, 0.5);
        assert_eq!(defaults.min_clip_ms, 10_000);
        assert_eq!(defaults.max_clip_ms, 600_000);
        assert_eq!(DEFAULT_CUT_MODE, "stream_copy");
        assert_eq!(DEFAULT_LYRICS_SOURCE, "auto");
    }

    #[test]
    fn a_name_template_is_rendered() {
        let name = render_name("{index:02} - {artist} - {title}", 3, "The Song", "The Artist", "The Album")
            .expect("the name renders");
        assert_eq!(name, "03 - The Artist - The Song");
    }

    #[test]
    fn an_unknown_placeholder_is_refused() {
        let error = render_name("{band}", 1, "title", "artist", "album")
            .expect_err("the placeholder is unknown");
        assert!(error.contains("unknown placeholder"));
    }

    #[test]
    fn a_parent_directory_in_a_path_is_refused() {
        let error = reject_parent_dir(Path::new("/tmp/../etc/passwd")).expect_err("the path escapes");
        assert!(error.contains(".."));
    }

    #[test]
    fn a_file_name_with_a_separator_is_refused() {
        let error = safe_output_path(Path::new("/tmp"), "a/b.mp4", false)
            .expect_err("the name holds a separator");
        assert!(error.contains("path separator"));
    }

    #[test]
    fn an_existing_file_is_not_written_over_without_asking() {
        let directory = std::env::temp_dir().join("music_video_rip_safe_output");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).expect("the directory is made");
        let target = directory.join("clip.mp4");
        std::fs::write(&target, b"held").expect("the file is written");
        let error = safe_output_path(&directory, "clip.mp4", false).expect_err("the file is there");
        assert!(error.contains("already there"));
        let allowed = safe_output_path(&directory, "clip.mp4", true).expect("writing over is allowed");
        assert_eq!(allowed, target);
        let _ = std::fs::remove_dir_all(&directory);
    }

    #[test]
    fn a_saved_default_outside_the_allowlist_is_refused() {
        let mut values = Map::new();
        values.insert("action".to_owned(), json!("rip"));
        let error = validate_defaults(&values).expect_err("the field is not a saved default");
        assert!(error.contains("unknown field"));
    }

    #[test]
    fn a_null_saved_default_is_refused() {
        let mut values = Map::new();
        values.insert("cut_mode".to_owned(), Value::Null);
        let error = validate_defaults(&values).expect_err("the value is null");
        assert!(error.contains("cannot be null"));
    }

    #[test]
    fn an_unknown_choice_is_refused() {
        let mut values = Map::new();
        values.insert("cut_mode".to_owned(), json!("handbrake"));
        let error = validate_defaults(&values).expect_err("the choice is unknown");
        assert!(error.contains("unknown cut_mode"));
    }

    #[test]
    fn the_saved_defaults_are_the_ones_the_operation_reads() {
        for field in SAVED_DEFAULT_FIELDS {
            assert!(
                !matches!(*field, "action" | "input" | "output" | "output_dir" | "cover_path"),
                "{field} names one run and is not a saved default"
            );
        }
    }
}
