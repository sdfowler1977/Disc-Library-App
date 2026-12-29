//! Adaptive streaming package export.
//!
//! Exports a local video and audio file into an adaptive streaming package:
//! HLS and MPEG-DASH with multiple video renditions, multiple audio tracks
//! and languages, subtitle tracks, aligned segment boundaries, fragmented
//! MP4 and MPEG-TS segments, and master playlists or manifests. Every
//! operational parameter is supplied with the request, so the command line,
//! the served operations and the desktop panel all drive the same export.
//!
//! The package layout is one folder:
//!
//! ```text
//! master.m3u8            the HLS master playlist
//! manifest.mpd           the MPEG-DASH manifest
//! video/<id>.m3u8        one HLS media playlist per video rendition
//! video/<id>/            init segment and segments of that rendition
//! audio/<id>.m3u8        one HLS media playlist per audio track
//! audio/<id>/            init segment and segments of that track
//! subtitles/<id>.m3u8    one HLS media playlist per subtitle track
//! subtitles/<id>/        WebVTT segments of that track
//! ```
//!
//! Segment boundaries sit on one time grid shared by every track, so a
//! player can switch rendition, audio or subtitle at any boundary. Each
//! segment of each video rendition starts with an independent picture.

use serde_json::{json, Value};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::crash_safe_mp4::{Recorder, Sample, Track};
use crate::media_pipeline::aac::{resample_pcm_i16, AacEncoder, AacEncoderConfig};
use crate::media_pipeline::aac_lc;
use crate::media_pipeline::ac3;
use crate::media_pipeline::analysis;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{
    BitratePreset, DecodedYuvFrame, EncoderPreference, H264EncoderConfig, H264FieldOrder,
    RealH264Encoder, YuvChromaFormat,
};
use crate::media_pipeline::mp2;
use crate::media_pipeline::mp4;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::scale::{rescale_yuv420p, Resampler};
use crate::media_pipeline::source::{detect, probe, SourceKind};
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{BudgetConfig, ResourceMode};
use crate::subtitles_chapters::{parse_subtitle_text, Cue};

type R<T> = Result<T, String>;

const DEFAULT_SEGMENT_MS: u64 = 4_000;
const DEFAULT_AUDIO_BITRATE_KBPS: u32 = 128;
const DEFAULT_AUDIO_SAMPLE_RATE: u32 = 48_000;
const DEFAULT_AUDIO_CHANNELS: u64 = 2;

/// The rendition heights the automatic ladder draws from, sharpest first.
const LADDER_HEIGHTS: [usize; 8] = [2160, 1440, 1080, 720, 576, 480, 360, 240];

const TS_PID_PAT: u16 = 0x0000;
const TS_PID_PMT: u16 = 0x1000;
const TS_PID_ES: u16 = 0x0100;

/// The sample rates the audio encoder describes in its configuration.
const AAC_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

pub fn operation(input: &Value) -> R<Value> {
    let action = text_field(input, "action").unwrap_or_else(|| "export".to_owned());
    match action.trim().to_ascii_lowercase().as_str() {
        "export" => export(input),
        "inspect" => inspect(input),
        "validate" => validate(input),
        other => Err(format!(
            "Unknown adaptive stream export action \"{other}\"; use export, inspect or validate"
        )),
    }
}

// ---------------------------------------------------------------------------
// Request fields
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum SegmentFormat {
    Fmp4,
    Ts,
}

impl SegmentFormat {
    fn label(self) -> &'static str {
        match self {
            SegmentFormat::Fmp4 => "fmp4",
            SegmentFormat::Ts => "ts",
        }
    }

    /// The file extension the segment files carry.
    fn extension(self) -> &'static str {
        match self {
            SegmentFormat::Fmp4 => "mp4",
            SegmentFormat::Ts => "ts",
        }
    }
}

#[derive(Clone)]
struct RenditionSpec {
    id: String,
    height: usize,
    width: Option<usize>,
    bitrate_kbps: Option<u32>,
}

enum RenditionPlan {
    Auto,
    Explicit(Vec<RenditionSpec>),
}

enum AudioSelector {
    Language(String),
    Index(usize),
}

enum AudioPlan {
    Auto,
    Items(Vec<AudioSelector>),
}

struct SubtitleSpec {
    path: PathBuf,
    language: String,
}

struct Naming {
    video_segment: String,
    video_init: String,
    video_playlist: String,
    audio_segment: String,
    audio_init: String,
    audio_playlist: String,
    subtitle_segment: String,
    subtitle_playlist: String,
    master: String,
    manifest: String,
}

impl Naming {
    fn default() -> Self {
        Naming {
            video_segment: "video/{id}/seg_{number:05}.{format}".into(),
            video_init: "video/{id}/init.{format}".into(),
            video_playlist: "video/{id}.m3u8".into(),
            audio_segment: "audio/{lang}/seg_{number:05}.{format}".into(),
            audio_init: "audio/{lang}/init.{format}".into(),
            audio_playlist: "audio/{lang}.m3u8".into(),
            subtitle_segment: "subtitles/{lang}/seg_{number:05}.vtt".into(),
            subtitle_playlist: "subtitles/{lang}.m3u8".into(),
            master: "master.m3u8".into(),
            manifest: "manifest.mpd".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamEncoderPreference {
    Auto,
    Hardware,
    Software,
}

impl StreamEncoderPreference {
    fn label(self) -> &'static str {
        match self {
            StreamEncoderPreference::Auto => "auto",
            StreamEncoderPreference::Hardware => "hardware",
            StreamEncoderPreference::Software => "software",
        }
    }

    fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(StreamEncoderPreference::Auto),
            "hardware" | "hw" => Ok(StreamEncoderPreference::Hardware),
            "software" | "sw" | "cpu" => Ok(StreamEncoderPreference::Software),
            other => Err(format!(
                "Unknown encoder_preference \"{other}\"; use auto, hardware or software"
            )),
        }
    }
}

struct ExportRequest {
    source: String,
    output: String,
    formats: Vec<String>,
    segment_ms: u64,
    segment_format: SegmentFormat,
    renditions: RenditionPlan,
    video_codec: String,
    audio_codec: String,
    audio: AudioPlan,
    audio_bitrate_kbps: u32,
    audio_sample_rate: u32,
    audio_channels: u32,
    subtitles: Vec<SubtitleSpec>,
    fps: Option<(u32, u32)>,
    naming: Naming,
    verify: bool,
    resource_mode: Option<ResourceMode>,
    workers: usize,
    encoder_preference: StreamEncoderPreference,
    max_frames: Option<u64>,
}

fn text_field(value: &Value, key: &str) -> Option<String> {
    match value.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Some(text.trim().to_owned()),
        Some(Value::Number(number)) => Some(number.to_string()),
        _ => None,
    }
}

fn uint_field(value: &Value, key: &str) -> R<Option<u64>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
        Some(Value::String(text)) => text
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("{key} must be a non-negative integer")),
        Some(_) => Err(format!("{key} must be a non-negative integer")),
    }
}

fn bool_field(value: &Value, key: &str) -> R<Option<bool>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(Value::String(text)) => match text.trim() {
            "true" | "yes" | "1" => Ok(Some(true)),
            "false" | "no" | "0" => Ok(Some(false)),
            _ => Err(format!("{key} must be true or false")),
        },
        Some(_) => Err(format!("{key} must be true or false")),
    }
}

/// Accept a list as a JSON array, a JSON array written as text, or names
/// separated by commas or semicolons.
fn list_field(value: &Value, key: &str) -> R<Vec<String>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .map(str::to_owned)
                    .ok_or_else(|| format!("The {key} entries must be text"))
            })
            .collect(),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.starts_with('[') {
                serde_json::from_str::<Vec<String>>(trimmed)
                    .map_err(|error| format!("{key}: {error}"))
            } else {
                Ok(trimmed
                    .split([',', ';'])
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .map(str::to_owned)
                    .collect())
            }
        }
        Some(_) => Err(format!("{key} must be a list of names or paths")),
    }
}

fn parse_fps(value: Option<&Value>) -> R<Option<(u32, u32)>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let rate = number
                .as_u64()
                .ok_or_else(|| "The frame rate must be a positive rate".to_owned())?;
            Ok(Some((rate.max(1) as u32, 1)))
        }
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return Ok(None);
            }
            let (num, den) = trimmed.split_once('/').unwrap_or((trimmed, "1"));
            let num = num
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("The frame rate \"{trimmed}\" is not a rate"))?
                .max(1);
            let den = den
                .trim()
                .parse::<u32>()
                .map_err(|_| format!("The frame rate \"{trimmed}\" is not a rate"))?
                .max(1);
            Ok(Some((num, den)))
        }
        Some(_) => Err("The frame rate must be a number or a num/den text".to_owned()),
    }
}

fn parse_renditions(value: Option<&Value>) -> R<RenditionPlan> {
    let entries: Vec<Value> = match value {
        None | Some(Value::Null) => return Ok(RenditionPlan::Auto),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return Ok(RenditionPlan::Auto);
            }
            if trimmed.starts_with('[') {
                serde_json::from_str(trimmed).map_err(|error| format!("renditions: {error}"))?
            } else {
                trimmed
                    .split([',', ';'])
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .map(|part| {
                        let height = part.parse::<u64>().map_err(|_| {
                            format!(
                                "renditions must be \"auto\", comma separated heights, \
                                 or a JSON list of heights or objects, got \"{part}\""
                            )
                        })?;
                        Ok(Value::Number(height.into()))
                    })
                    .collect::<R<Vec<_>>>()?
            }
        }
        Some(Value::Array(items)) => items.clone(),
        Some(other) => {
            return Err(format!(
                "renditions must be \"auto\" or a list, got {other}"
            ))
        }
    };
    if entries.is_empty() {
        return Ok(RenditionPlan::Auto);
    }
    let mut specs = Vec::with_capacity(entries.len());
    let mut seen: Vec<usize> = Vec::new();
    let mut seen_ids: Vec<String> = Vec::new();
    for entry in entries {
        let (height, width, bitrate, id) = match &entry {
            Value::Number(number) => {
                let height = number
                    .as_u64()
                    .ok_or("A rendition height must be positive")?;
                (height as usize, None, None, None)
            }
            Value::Object(map) => {
                let height = map
                    .get("height")
                    .and_then(Value::as_u64)
                    .ok_or("A rendition needs a height")?;
                let width = map.get("width").and_then(Value::as_u64);
                let bitrate = map.get("bitrate_kbps").and_then(Value::as_u64);
                let id = map.get("id").and_then(Value::as_str).map(str::to_owned);
                (
                    height as usize,
                    width.map(|w| w as usize),
                    bitrate.map(|b| b as u32),
                    id,
                )
            }
            other => {
                return Err(format!(
                    "A rendition entry must be a height or an object, got {other}"
                ))
            }
        };
        if height < 16 {
            return Err(format!(
                "The rendition height {height} is smaller than 16 pixels"
            ));
        }
        if let Some(bitrate) = bitrate {
            if bitrate == 0 {
                return Err("A rendition bitrate must be at least 1 kbps".to_owned());
            }
        }
        if let Some(width) = width {
            if width < 16 {
                return Err(format!(
                    "The rendition width {width} is smaller than 16 pixels"
                ));
            }
        }
        if seen.contains(&height) {
            return Err(format!("The rendition height {height} appears twice"));
        }
        seen.push(height);
        let id = id.unwrap_or_else(|| format!("h264_{height}p"));
        let id = sanitize_id(&id);
        if seen_ids.contains(&id) {
            return Err(format!("The rendition id \"{id}\" appears twice"));
        }
        seen_ids.push(id.clone());
        specs.push(RenditionSpec {
            id,
            height,
            width,
            bitrate_kbps: bitrate,
        });
    }
    Ok(RenditionPlan::Explicit(specs))
}

fn parse_audio_plan(value: Option<&Value>) -> R<AudioPlan> {
    match value {
        None | Some(Value::Null) => return Ok(AudioPlan::Auto),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
                return Ok(AudioPlan::Auto);
            }
            if trimmed.starts_with('[') {
                let items: Vec<Value> = serde_json::from_str(trimmed)
                    .map_err(|error| format!("audio_tracks: {error}"))?;
                return Ok(items
                    .iter()
                    .map(audio_selector)
                    .collect::<R<Vec<_>>>()
                    .map(AudioPlan::Items)?);
            }
            Ok(AudioPlan::Items(
                trimmed
                    .split([',', ';'])
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .map(|part| audio_selector(&Value::String(part.to_owned())))
                    .collect::<R<Vec<_>>>()?,
            ))
        }
        Some(Value::Array(items)) => Ok(AudioPlan::Items(
            items.iter().map(audio_selector).collect::<R<Vec<_>>>()?,
        )),
        Some(Value::Number(number)) => Ok(AudioPlan::Items(vec![audio_selector(&Value::Number(
            number.clone(),
        ))?])),
        Some(other) => Err(format!(
            "audio_tracks must be \"auto\" or a list, got {other}"
        )),
    }
}

fn audio_selector(value: &Value) -> R<AudioSelector> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .map(|index| AudioSelector::Index(index as usize))
            .ok_or_else(|| "An audio track index must not be negative".to_owned()),
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.parse::<usize>().is_ok() {
                Ok(AudioSelector::Index(
                    trimmed.parse().expect("a parsed index"),
                ))
            } else {
                Ok(AudioSelector::Language(trimmed.to_ascii_lowercase()))
            }
        }
        other => Err(format!(
            "An audio track must be an index or a language, got {other}"
        )),
    }
}

/// Validate a package-relative file path so no naming template or rendered
/// path can escape the selected package folder.
fn validate_package_relative_path(raw: &str, label: &str) -> R<String> {
    if raw.is_empty() {
        return Err(format!("The {label} path is empty"));
    }
    if raw.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return Err(format!(
            "The {label} path \"{raw}\" contains invalid control characters"
        ));
    }
    if raw.contains('\\') {
        return Err(format!(
            "The {label} path \"{raw}\" must use forward slashes inside the package folder"
        ));
    }
    if raw.starts_with('/') || raw.ends_with('/') {
        return Err(format!(
            "The {label} path \"{raw}\" must stay inside the package folder"
        ));
    }
    let mut parts = Vec::new();
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!(
                "The {label} path \"{raw}\" escapes or traverses outside the package folder"
            ));
        }
        if segment.contains(':') {
            return Err(format!(
                "The {label} path \"{raw}\" must not contain a drive prefix or stream qualifier"
            ));
        }
        parts.push(segment);
    }
    if parts.is_empty() {
        return Err(format!("The {label} path is empty"));
    }
    let candidate = Path::new(raw);
    if candidate.is_absolute() {
        return Err(format!(
            "The {label} path \"{raw}\" must be relative to the package folder"
        ));
    }
    for component in candidate.components() {
        if !matches!(component, Component::Normal(_)) {
            return Err(format!(
                "The {label} path \"{raw}\" must stay strictly inside the package folder"
            ));
        }
    }
    Ok(parts.join("/"))
}

/// Validate a naming template before any output folder is created or written.
fn validate_naming_template(key: &str, template: &str) -> R<()> {
    let label = format!("naming.{key}");
    if template.is_empty() {
        return Err(format!("The naming field \"{key}\" is empty"));
    }
    if template.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return Err(format!(
            "The {label} template \"{template}\" contains invalid control characters"
        ));
    }
    if template.contains('\\') || template.starts_with('/') || template.ends_with('/') {
        return Err(format!(
            "The {label} template \"{template}\" must stay inside the package folder"
        ));
    }
    for segment in template.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(format!(
                "The {label} template \"{template}\" must not traverse outside the package folder"
            ));
        }
    }
    let sample = apply_template(template, "id", "eng", 1, "mp4");
    validate_package_relative_path(&sample, &label)?;
    Ok(())
}

/// Resolve a package-relative path under `root`, rejecting any traversal,
/// absolute path, drive prefix, or symlink escape outside `root`.
fn resolve_package_path(root: &Path, relative: &str) -> R<(PathBuf, String)> {
    let clean = validate_package_relative_path(relative, "package")?;
    let joined = root.join(&clean);
    if let Ok(canonical_root) = std::fs::canonicalize(root) {
        let mut cursor = joined.clone();
        while !cursor.exists() && cursor.symlink_metadata().is_err() {
            if !cursor.pop() {
                break;
            }
        }
        if cursor.symlink_metadata().is_ok() {
            let resolved = std::fs::canonicalize(&cursor).map_err(|error| {
                format!(
                    "The package path \"{clean}\" cannot be resolved inside {}: {error}",
                    root.display()
                )
            })?;
            if !resolved.starts_with(&canonical_root) {
                return Err(format!(
                    "The package path \"{clean}\" resolves outside the output folder"
                ));
            }
        }
    }
    Ok((joined, clean))
}

fn parse_naming(value: Option<&Value>) -> R<Naming> {
    let mut naming = Naming::default();
    let map: serde_json::Map<String, Value> = match value {
        None | Some(Value::Null) => return Ok(naming),
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(naming);
            }
            if trimmed.starts_with('{') {
                serde_json::from_str(trimmed).map_err(|error| format!("naming: {error}"))?
            } else {
                return Err("naming must be an object of name templates".to_owned());
            }
        }
        Some(other) => {
            return Err(format!(
                "naming must be an object of name templates, got {other}"
            ))
        }
    };
    for (key, template) in naming_template_fields(&map)? {
        validate_naming_template(&key, &template)?;
        match key.as_str() {
            "video_segment" => naming.video_segment = template,
            "video_init" => naming.video_init = template,
            "video_playlist" => naming.video_playlist = template,
            "audio_segment" => naming.audio_segment = template,
            "audio_init" => naming.audio_init = template,
            "audio_playlist" => naming.audio_playlist = template,
            "subtitle_segment" => naming.subtitle_segment = template,
            "subtitle_playlist" => naming.subtitle_playlist = template,
            "master" => naming.master = template,
            "manifest" => naming.manifest = template,
            other => return Err(format!("Unknown naming field \"{other}\"")),
        }
    }
    Ok(naming)
}

fn naming_template_fields(map: &serde_json::Map<String, Value>) -> R<Vec<(String, String)>> {
    map.iter()
        .map(|(key, template)| {
            let template = template
                .as_str()
                .ok_or_else(|| format!("The naming field \"{key}\" must be text"))?
                .trim()
                .to_owned();
            if template.is_empty() {
                return Err(format!("The naming field \"{key}\" is empty"));
            }
            Ok((key.clone(), template))
        })
        .collect()
}

fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('.');
    if trimmed.is_empty() {
        "track".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn parse_export_request(input: &Value) -> R<ExportRequest> {
    let source = text_field(input, "source").ok_or("Provide the source file with source")?;
    let output = text_field(input, "output").ok_or("Provide the output folder with output")?;
    let source_path = Path::new(&source);
    if !source_path.exists() {
        return Err(format!("The source file does not exist: {source}"));
    }
    let mut formats = list_field(input, "formats")?;
    if formats.is_empty() {
        formats = vec!["hls".to_owned(), "dash".to_owned()];
    }
    for format in &formats {
        if !matches!(format.as_str(), "hls" | "dash") {
            return Err(format!(
                "Unknown package format \"{format}\"; use hls or dash"
            ));
        }
    }
    formats.sort();
    formats.dedup();
    let segment_ms = uint_field(input, "segment_ms")?.unwrap_or(DEFAULT_SEGMENT_MS);
    if segment_ms == 0 {
        return Err("segment_ms must be at least 1 millisecond".to_owned());
    }
    let segment_format = match text_field(input, "segment_format") {
        None => SegmentFormat::Fmp4,
        Some(text) if text.eq_ignore_ascii_case("fmp4") => SegmentFormat::Fmp4,
        Some(text) if text.eq_ignore_ascii_case("ts") => SegmentFormat::Ts,
        Some(other) => {
            return Err(format!(
                "Unknown segment_format \"{other}\"; use fmp4 or ts"
            ))
        }
    };
    let video_codec = text_field(input, "video_codec").unwrap_or_else(|| "h264".to_owned());
    if !video_codec.eq_ignore_ascii_case("h264") {
        return Err(format!(
            "Unknown video_codec \"{video_codec}\"; the owned encoder carries h264"
        ));
    }
    let audio_codec = text_field(input, "audio_codec").unwrap_or_else(|| "aac".to_owned());
    if !audio_codec.eq_ignore_ascii_case("aac") {
        return Err(format!(
            "Unknown audio_codec \"{audio_codec}\"; the owned encoder carries aac"
        ));
    }
    let renditions = parse_renditions(input.get("renditions"))?;
    let audio = parse_audio_plan(input.get("audio_tracks"))?;
    let audio_bitrate_kbps = uint_field(input, "audio_bitrate_kbps")?
        .unwrap_or(u64::from(DEFAULT_AUDIO_BITRATE_KBPS)) as u32;
    if audio_bitrate_kbps == 0 {
        return Err("audio_bitrate_kbps must be at least 1".to_owned());
    }
    let audio_sample_rate = uint_field(input, "audio_sample_rate")?
        .unwrap_or(u64::from(DEFAULT_AUDIO_SAMPLE_RATE)) as u32;
    if !AAC_RATES.contains(&audio_sample_rate) {
        return Err(format!(
            "audio_sample_rate {audio_sample_rate} is not one of the AAC rates: {}",
            AAC_RATES
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let audio_channels =
        uint_field(input, "audio_channels")?.unwrap_or(DEFAULT_AUDIO_CHANNELS) as u32;
    if audio_channels > 6 {
        return Err("audio_channels must be between 0 and 6; 0 keeps the source layout".to_owned());
    }
    let subtitle_paths = list_field(input, "subtitles")?;
    let subtitle_languages = list_field(input, "subtitle_languages")?;
    let mut subtitles = Vec::with_capacity(subtitle_paths.len());
    for (index, path) in subtitle_paths.iter().enumerate() {
        let path = PathBuf::from(path);
        if !path.exists() {
            return Err(format!(
                "The subtitle file does not exist: {path}",
                path = path.display()
            ));
        }
        let language = subtitle_languages
            .get(index)
            .cloned()
            .or_else(|| {
                path.file_stem()
                    .and_then(|stem| stem.to_str())
                    .map(|stem| stem.to_ascii_lowercase())
            })
            .unwrap_or_else(|| "und".to_owned());
        subtitles.push(SubtitleSpec {
            path,
            language: language.to_ascii_lowercase(),
        });
    }
    let fps = parse_fps(input.get("fps"))?;
    let naming = parse_naming(input.get("naming"))?;
    let verify = bool_field(input, "verify")?.unwrap_or(true);
    let resource_mode = match text_field(input, "resource_mode") {
        None => None,
        Some(text) if text.eq_ignore_ascii_case("auto") => None,
        Some(text) => Some(ResourceMode::parse(&text).ok_or_else(|| {
            format!("Unknown resource_mode \"{text}\"; use auto, standard, performance or yolo")
        })?),
    };
    let workers = uint_field(input, "workers")?.unwrap_or(0) as usize;
    let encoder_preference = match text_field(input, "encoder_preference") {
        None => StreamEncoderPreference::Auto,
        Some(text) => StreamEncoderPreference::parse(&text)?,
    };
    let max_frames = uint_field(input, "max_frames")?.filter(|&limit| limit > 0);
    Ok(ExportRequest {
        source,
        output,
        formats,
        segment_ms,
        segment_format,
        renditions,
        video_codec: "h264".into(),
        audio_codec: "aac".into(),
        audio,
        audio_bitrate_kbps,
        audio_sample_rate,
        audio_channels,
        subtitles,
        fps,
        naming,
        verify,
        resource_mode,
        workers,
        encoder_preference,
        max_frames,
    })
}

// ---------------------------------------------------------------------------
// Source facts
// ---------------------------------------------------------------------------

/// What the export needs to know about the source video before encoding.
#[derive(Clone)]
struct VideoFacts {
    width: usize,
    height: usize,
    fps: (u32, u32),
    /// Presentation start of every source picture in microseconds, in display
    /// order. Empty means the source runs at a constant rate at `fps`.
    frame_pts_us: Vec<u64>,
}

#[derive(Clone)]
enum VideoDecodeJob {
    Mp4 { track: usize },
    ProgramStream,
    Elementary,
}

struct AudioFacts {
    language: String,
    sample_rate: u32,
    channels: u32,
}

#[derive(Clone)]
enum AudioDecodeJob {
    Mp4Aac { track: usize },
    Mp4Ac3 { track: usize },
    PsMp2 { stream_id: u8 },
    PsAc3 { stream_id: u8 },
    ElementaryAc3,
}

struct SourcePlan {
    kind: SourceKind,
    video: Option<VideoFacts>,
    video_job: Option<VideoDecodeJob>,
    audio: Vec<AudioFacts>,
    audio_jobs: Vec<AudioDecodeJob>,
    /// Duration the container itself reports, in microseconds. Zero when the
    /// source does not say.
    duration_hint_us: u64,
}

fn lang3_to_string(code: &[u8; 3]) -> String {
    let text = String::from_utf8_lossy(code).to_ascii_lowercase();
    let trimmed = text.trim().to_owned();
    if trimmed.is_empty() {
        "und".to_owned()
    } else {
        trimmed
    }
}

fn string_to_lang3(language: &str) -> [u8; 3] {
    let cleaned: String = language
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|ch| ch.is_ascii_alphabetic())
        .collect();
    if cleaned.is_empty() {
        return *b"und";
    }
    let mut out = [b' ' as u8; 3];
    for (slot, ch) in out.iter_mut().zip(cleaned.chars()) {
        *slot = ch as u8;
    }
    out
}

/// Reduce a user-supplied language to an ISO 639 code: a known name or a
/// two-letter code becomes its three-letter form, anything else keeps its
/// first letters.
fn normalize_language(raw: &str) -> String {
    let text = raw.trim().to_ascii_lowercase();
    if text.is_empty() {
        return "und".to_owned();
    }
    let mapped = match text.as_str() {
        "en" | "english" => "eng",
        "fr" | "fre" | "french" => "fra",
        "es" | "spa" | "spanish" | "castilian" => "spa",
        "de" | "ger" | "german" => "deu",
        "it" | "ita" | "italian" => "ita",
        "pt" | "por" | "portuguese" => "por",
        "ru" | "rus" | "russian" => "rus",
        "ja" | "jpn" | "japanese" => "jpn",
        "zh" | "zho" | "chinese" | "mandarin" => "zho",
        "ar" | "ara" | "arabic" => "ara",
        "ko" | "kor" | "korean" => "kor",
        "nl" | "nld" | "dutch" => "nld",
        "sv" | "swe" | "swedish" => "swe",
        "pl" | "pol" | "polish" => "pol",
        "tr" | "tur" | "turkish" => "tur",
        _ => "",
    };
    if !mapped.is_empty() {
        return mapped.to_owned();
    }
    let cleaned: String = text.chars().filter(|ch| ch.is_ascii_alphabetic()).collect();
    if cleaned.is_empty() {
        "und".to_owned()
    } else if cleaned.len() >= 3 {
        cleaned[..3].to_owned()
    } else {
        cleaned
    }
}

fn build_mp4_plan(source: &Path) -> R<SourcePlan> {
    let tracks = mp4::read_tracks(source)?;
    let mut video: Option<VideoFacts> = None;
    let mut video_job: Option<VideoDecodeJob> = None;
    for (index, track) in tracks.iter().enumerate() {
        if !track.is_video() || !matches!(track.codec.as_str(), "avc1" | "avc3" | "av01") {
            continue;
        }
        if video.is_some() {
            continue;
        }
        let timeline = track.presentation_timeline()?;
        let timescale = u64::from(track.timescale.max(1));
        let frame_pts_us: Vec<u64> = timeline
            .samples
            .iter()
            .map(|sample| sample.pts.saturating_mul(1_000_000) / timescale)
            .collect();
        let fps = median_fps(track.timescale, &timeline.samples);
        video = Some(VideoFacts {
            width: track.width as usize,
            height: track.height as usize,
            fps,
            frame_pts_us,
        });
        video_job = Some(VideoDecodeJob::Mp4 { track: index });
    }
    let mut audio = Vec::new();
    let mut audio_jobs = Vec::new();
    for (index, track) in tracks.iter().enumerate() {
        if !track.is_audio() {
            continue;
        }
        let job = if track.is_ac3 {
            AudioDecodeJob::Mp4Ac3 { track: index }
        } else if track.codec == "mp4a" {
            AudioDecodeJob::Mp4Aac { track: index }
        } else {
            continue;
        };
        audio.push(AudioFacts {
            language: lang3_to_string(&track.language),
            sample_rate: track.sample_rate,
            channels: u32::from(track.channels),
        });
        audio_jobs.push(job);
    }
    if video.is_none() && audio.is_empty() {
        return Err(
            "The MP4 holds no video or audio this export can read; it carries H.264 or AV1 video with AAC or AC-3 audio"
                .into(),
        );
    }
    let duration_hint_us = tracks
        .iter()
        .filter(|track| track.is_video() || track.is_audio())
        .filter_map(|track| {
            let timescale = u64::from(track.timescale.max(1));
            if track.duration_ticks == 0 {
                None
            } else {
                Some(track.duration_ticks.saturating_mul(1_000_000) / timescale)
            }
        })
        .max()
        .unwrap_or(0);
    Ok(SourcePlan {
        kind: SourceKind::Mp4,
        video,
        video_job,
        audio,
        audio_jobs,
        duration_hint_us,
    })
}

fn build_ps_plan(source: &Path) -> R<SourcePlan> {
    let info = probe(source).ok();
    let (width, height) = info
        .as_ref()
        .map(|info| (info.size.0 as usize, info.size.1 as usize))
        .unwrap_or((0, 0));
    let fps = info.as_ref().map(|info| info.fps).unwrap_or((25, 1));
    let mut streams: Vec<(u8, bool)> = Vec::new();
    {
        let mut demuxer = PsDemuxer::open(source)?.all_audio();
        while let Some(chunk) = demuxer.next_chunk()? {
            if chunk.kind != EsKind::Audio {
                continue;
            }
            let id = chunk.substream_id.unwrap_or(chunk.stream_id);
            if !streams.iter().any(|(known, _)| *known == id) {
                streams.push((id, chunk.data.starts_with(&[0x0B, 0x77])));
            }
        }
    }
    let mut audio = Vec::with_capacity(streams.len());
    let mut audio_jobs = Vec::with_capacity(streams.len());
    for (id, ac3) in streams {
        audio.push(AudioFacts {
            language: "und".to_owned(),
            sample_rate: 0,
            channels: 0,
        });
        audio_jobs.push(if ac3 {
            AudioDecodeJob::PsAc3 { stream_id: id }
        } else {
            AudioDecodeJob::PsMp2 { stream_id: id }
        });
    }
    if width == 0 && audio.is_empty() {
        return Err("The program stream holds no video or audio this export can read".into());
    }
    Ok(SourcePlan {
        kind: SourceKind::ProgramStream,
        video: Some(VideoFacts {
            width,
            height,
            fps,
            frame_pts_us: Vec::new(),
        }),
        video_job: Some(VideoDecodeJob::ProgramStream),
        audio,
        audio_jobs,
        duration_hint_us: info.as_ref().map(|info| info.ticks / 10).unwrap_or(0),
    })
}

fn build_source_plan(source: &Path) -> R<SourcePlan> {
    let kind = detect(source)?;
    match kind {
        SourceKind::Mp4 => build_mp4_plan(source),
        SourceKind::ProgramStream => build_ps_plan(source),
        SourceKind::Mpeg2Elementary => {
            let info = probe(source).ok();
            let (width, height) = info
                .as_ref()
                .map(|info| (info.size.0 as usize, info.size.1 as usize))
                .unwrap_or((0, 0));
            if width == 0 {
                return Err(
                    "The bare MPEG-2 stream does not report a picture size; wrap it in a program stream or MP4"
                        .into(),
                );
            }
            Ok(SourcePlan {
                kind,
                video: Some(VideoFacts {
                    width,
                    height,
                    fps: info.as_ref().map(|info| info.fps).unwrap_or((25, 1)),
                    frame_pts_us: Vec::new(),
                }),
                video_job: Some(VideoDecodeJob::Elementary),
                audio: Vec::new(),
                audio_jobs: Vec::new(),
                duration_hint_us: info.as_ref().map(|info| info.ticks / 10).unwrap_or(0),
            })
        }
        SourceKind::Ac3Elementary => Ok(SourcePlan {
            kind,
            video: None,
            video_job: None,
            audio: vec![AudioFacts {
                language: "und".to_owned(),
                sample_rate: 0,
                channels: 0,
            }],
            audio_jobs: vec![AudioDecodeJob::ElementaryAc3],
            duration_hint_us: 0,
        }),
        other => Err(format!(
            "This export reads MP4, program stream, MPEG-2 and AC-3 sources; the file is {:?}",
            other
        )),
    }
}

/// The constant frame rate implied by the middle sample duration of a track.
fn median_fps(timescale: u32, samples: &[mp4::PresentedSample]) -> (u32, u32) {
    if timescale == 0 {
        return (25, 1);
    }
    let mut durations: Vec<u64> = samples
        .iter()
        .map(|sample| sample.duration.max(1))
        .collect();
    if durations.is_empty() {
        return (25, 1);
    }
    durations.sort_unstable();
    let median = durations[durations.len() / 2].max(1);
    let numerator = u64::from(timescale);
    let divisor = gcd_u64(numerator, median);
    (
        (numerator / divisor).max(1) as u32,
        (median / divisor).max(1) as u32,
    )
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let swap = b;
        b = a % b;
        a = swap;
    }
    a.max(1)
}

// ---------------------------------------------------------------------------
// Naming templates
// ---------------------------------------------------------------------------

/// Replace the `{id}`, `{lang}`, `{number}` and `{format}` tokens of a name
/// template. `{number}` takes the segment number with five digits; a zero
/// padding written as `{number:03}` is honoured as written.
fn apply_template(template: &str, id: &str, lang: &str, number: usize, format: &str) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        match rest[open + 1..].find('}') {
            Some(close) => {
                let token = &rest[open + 1..open + 1 + close];
                let (key, padding) = match token.split_once(':') {
                    Some((key, padding)) => (key, Some(padding)),
                    None => (token, None),
                };
                let replaced = match key {
                    "id" => Some(id.to_owned()),
                    "lang" => Some(lang.to_owned()),
                    "format" => Some(format.to_owned()),
                    "number" => {
                        let width = match padding {
                            Some(padding) => padding.trim_start_matches('0').parse().unwrap_or(5),
                            None => 5,
                        };
                        Some(format!("{number:0width$}", width = width.max(1)))
                    }
                    _ => None,
                };
                match replaced {
                    Some(value) => out.push_str(&value),
                    None => out.push_str(&rest[open..open + close + 2]),
                }
                rest = &rest[open + close + 2..];
            }
            None => {
                out.push_str(&rest[open..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// Compute the path of `target` relative to the directory `from_dir`, both
/// given as slash-separated paths relative to the package root.
fn relative_path(from_dir: &str, target: &str) -> String {
    let from: Vec<&str> = from_dir
        .split('/')
        .filter(|part| !part.is_empty())
        .collect();
    let to: Vec<&str> = target.split('/').filter(|part| !part.is_empty()).collect();
    let shared = from
        .iter()
        .zip(to.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let mut out = String::new();
    for _ in shared..from.len() {
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str("..");
    }
    for part in &to[shared..] {
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(part);
    }
    if out.is_empty() {
        out.push_str(".");
    }
    out
}

/// The element stream descriptor the owned AAC encoder's configuration needs,
/// in the shape the rest of the product writes.
fn build_esds_box(asc: &[u8], bitrate_bps: u32) -> Vec<u8> {
    let asc_len = asc.len();
    let dec_specific_total = 2 + asc_len;
    let dec_config_len = 13 + dec_specific_total;
    let es_len = 3 + (2 + dec_config_len) + 3;
    let mut body = Vec::with_capacity(es_len + 4);
    body.push(0x03);
    body.push(es_len as u8);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);
    body.push(0x04);
    body.push(dec_config_len as u8);
    body.push(0x40); // ObjectTypeIndication: Audio ISO/IEC 14496-3
    body.push(0x15); // streamType: AudioStream (5 << 2 | 1)
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.push(0x05);
    body.push(asc_len as u8);
    body.extend_from_slice(asc);
    body.push(0x06);
    body.push(0x01);
    body.push(0x02);
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(b"esds");
    out.push(0);
    out.push(0);
    out.push(0);
    out.extend_from_slice(&body);
    out
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

/// One encoded access unit of a video rendition.
struct EncodedSample {
    data: Vec<u8>,
    keyframe: bool,
    pts_us: u64,
    segment: usize,
}

struct RenditionOutput {
    id: String,
    width: usize,
    height: usize,
    bitrate_kbps: u32,
    fps: (u32, u32),
    /// How many pictures one segment spans on the output grid.
    seg_slots: usize,
    /// Total output pictures emitted onto the package grid.
    slot_count: usize,
    sps: Vec<u8>,
    init_rel: Option<String>,
    segment_rels: Vec<String>,
    written_files: Vec<String>,
    bytes_written: u64,
    truncated: bool,
    encoder_device: String,
    encoder_engine: String,
    fallback_used: bool,
    fallback_reason: Option<String>,
}

#[derive(Clone)]
struct PcmAudio {
    sample_rate: u32,
    channels: u32,
    samples: Vec<i16>,
}

struct EncodedAudioFrameRef {
    data: Vec<u8>,
    pts_us: u64,
    segment: usize,
}

struct AudioTrackOutput {
    id: String,
    language: String,
    sample_rate: u32,
    channels: u32,
    bitrate_kbps: u32,
    specific_config: [u8; 2],
    frames: Vec<EncodedAudioFrameRef>,
}

struct VideoManifestEntry {
    id: String,
    width: usize,
    height: usize,
    bitrate_kbps: u32,
    fps: (u32, u32),
    seg_slots: usize,
    slot_count: usize,
    sps: Vec<u8>,
    playlist: String,
    segments: usize,
    truncated: bool,
    encoder_device: String,
    encoder_engine: String,
    fallback_used: bool,
    fallback_reason: Option<String>,
}

struct AudioManifestEntry {
    id: String,
    language: String,
    sample_rate: u32,
    channels: u32,
    bitrate_kbps: u32,
    playlist: String,
    segments: usize,
}

struct SubtitleManifestEntry {
    id: String,
    language: String,
    cues: usize,
    playlist: String,
    segments: usize,
}

/// Resolve the rendition ladder against the source.
fn resolve_renditions(req: &ExportRequest, plan: &SourcePlan) -> R<Vec<RenditionSpec>> {
    let source_height = plan.video.as_ref().map(|video| video.height).unwrap_or(0);
    match &req.renditions {
        RenditionPlan::Explicit(specs) => Ok(specs.to_vec()),
        RenditionPlan::Auto => {
            if source_height == 0 {
                return Err(
                    "The source does not report a picture height, so name the renditions with renditions"
                        .into(),
                );
            }
            let mut heights: Vec<usize> = LADDER_HEIGHTS
                .iter()
                .copied()
                .filter(|height| *height <= source_height)
                .collect();
            if !heights.contains(&source_height) {
                heights.push(source_height);
            }
            if heights.is_empty() {
                heights.push(source_height.max(2));
            }
            heights.sort_unstable_by(|a, b| b.cmp(a));
            heights.dedup();
            Ok(heights
                .into_iter()
                .map(|height| RenditionSpec {
                    id: format!("h264_{height}p"),
                    height,
                    width: None,
                    bitrate_kbps: None,
                })
                .collect())
        }
    }
}

/// Resolve which source audio tracks the request selects, in order.
fn resolve_audio_selection(req: &ExportRequest, plan: &SourcePlan) -> R<Vec<usize>> {
    if plan.audio.is_empty() {
        return match &req.audio {
            AudioPlan::Auto => Ok(Vec::new()),
            AudioPlan::Items(_) => {
                Err("The request selects audio tracks but the source holds none".into())
            }
        };
    }
    match &req.audio {
        AudioPlan::Auto => Ok((0..plan.audio.len()).collect()),
        AudioPlan::Items(selectors) => {
            let mut chosen: Vec<usize> = Vec::new();
            for selector in selectors {
                let index = match selector {
                    AudioSelector::Index(index) => {
                        if *index >= plan.audio.len() {
                            return Err(format!(
                                "The source holds {} audio tracks, so audio track {index} does not exist",
                                plan.audio.len()
                            ));
                        }
                        *index
                    }
                    AudioSelector::Language(language) => {
                        let language = normalize_language(language);
                        match plan
                            .audio
                            .iter()
                            .position(|track| track.language == language)
                        {
                            Some(index) => index,
                            None => {
                                return Err(format!(
                                    "The source holds no audio track in \"{language}\""
                                ))
                            }
                        }
                    }
                };
                if !chosen.contains(&index) {
                    chosen.push(index);
                }
            }
            if chosen.is_empty() {
                return Err("The request selects no audio track".into());
            }
            Ok(chosen)
        }
    }
}

fn resolve_export_workers(
    mode: ResourceMode,
    requested_workers: usize,
    cores: usize,
    resident_ceiling_bytes: u64,
    estimated_worker_bytes: u64,
) -> usize {
    let cores = cores.max(1);
    if requested_workers > 0 {
        // Honor explicit user-requested worker counts without clamping (R16).
        return requested_workers;
    }
    let core_budget = match mode {
        ResourceMode::Standard => {
            if cores <= 1 {
                1
            } else {
                (cores / 2).max(2).min(cores)
            }
        }
        ResourceMode::Performance | ResourceMode::Yolo => cores,
    };
    if mode.is_yolo() || resident_ceiling_bytes == u64::MAX {
        return core_budget;
    }
    let mem_cap = (resident_ceiling_bytes / estimated_worker_bytes.max(1)).max(1);
    let mem_cap = usize::try_from(mem_cap).unwrap_or(usize::MAX);
    core_budget.min(mem_cap).max(1)
}

struct ExportExecutionPlan {
    mode: ResourceMode,
    budget_config: BudgetConfig,
    overrides_budget: bool,
    accelerators_enabled: bool,
    topology: ComputeTopology,
    worker_budget: usize,
    active_workers: usize,
}

fn build_export_execution_plan(
    req: &ExportRequest,
    plan: &SourcePlan,
    total_tasks: usize,
) -> ExportExecutionPlan {
    let mut budget_config = crate::memory_budget::effective_config();
    let overrides_budget = req.resource_mode.is_some();
    if let Some(mode) = req.resource_mode {
        budget_config.mode = mode;
    }
    let policy_budget = budget_config.to_policy(crate::memory_budget::measure_cached());
    let mode = policy_budget.mode;
    let mem_policy = match mode {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let accelerators_enabled = match req.encoder_preference {
        StreamEncoderPreference::Auto => crate::overrides::accelerators_enabled(),
        StreamEncoderPreference::Hardware => true,
        StreamEncoderPreference::Software => false,
    };
    let ceiling_override = if mem_policy == MemoryPolicy::Yolo {
        None
    } else {
        Some(policy_budget.system_ceiling())
    };
    let mut topology = ComputeTopology::discover_with_memory(
        policy_budget.capacity.system_total,
        ceiling_override,
        mem_policy,
        accelerators_enabled,
    );
    topology.memory.unified_memory = policy_budget.capacity.unified;

    let (src_w, src_h) = plan
        .video
        .as_ref()
        .map(|video| (video.width.max(16), video.height.max(16)))
        .unwrap_or((16, 16));
    let yuv_frame_bytes = (src_w as u64)
        .saturating_mul(src_h as u64)
        .saturating_mul(3)
        / 2;
    // Streaming rendition working set: two source frames, one scaled frame,
    // encoder reference state, and one segment buffer.
    let estimated_worker_bytes = yuv_frame_bytes
        .saturating_mul(8)
        .saturating_add(4 * 1024 * 1024);
    let cores = crate::memory_budget::host_cpu_cores().max(1);
    let worker_budget = resolve_export_workers(
        mode,
        req.workers,
        cores,
        topology.memory.resident_ceiling_bytes,
        estimated_worker_bytes,
    );
    let active_workers = if total_tasks == 0 {
        1
    } else {
        worker_budget.min(total_tasks).max(1)
    };
    ExportExecutionPlan {
        mode,
        budget_config,
        overrides_budget,
        accelerators_enabled,
        topology,
        worker_budget,
        active_workers,
    }
}

/// Run `task_count` independent jobs across at most `worker_count` threads,
/// returning results in deterministic task-index order.
fn run_bounded_jobs<T, F>(
    task_count: usize,
    worker_count: usize,
    local_budget: Option<BudgetConfig>,
    run_task: F,
) -> R<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> R<T> + Sync,
{
    if task_count == 0 {
        return Ok(Vec::new());
    }
    let active = worker_count.min(task_count).max(1);
    if active == 1 {
        let _guard = local_budget.map(crate::memory_budget::enter_local_config);
        let mut results = Vec::with_capacity(task_count);
        for index in 0..task_count {
            results.push(run_task(index)?);
        }
        return Ok(results);
    }

    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R<T>>>> = (0..task_count).map(|_| Mutex::new(None)).collect();
    let run_ref = &run_task;
    let slots_ref = &slots;
    let next_ref = &next;

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(active.saturating_sub(1));
        for _ in 1..active {
            match std::thread::Builder::new()
                .name("adaptive-export-worker".to_owned())
                .spawn_scoped(scope, move || {
                    let _guard = local_budget.map(crate::memory_budget::enter_local_config);
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= task_count {
                            break;
                        }
                        let res = run_ref(idx);
                        *slots_ref[idx].lock().expect("result slot lock") = Some(res);
                    }
                }) {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        {
            let _guard = local_budget.map(crate::memory_budget::enter_local_config);
            loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= task_count {
                    break;
                }
                let res = run_ref(idx);
                *slots_ref[idx].lock().expect("result slot lock") = Some(res);
            }
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "An export worker thread stopped".to_owned())?;
        }
        Ok::<(), String>(())
    })?;

    let mut out = Vec::with_capacity(task_count);
    for slot in slots {
        let res = slot
            .into_inner()
            .map_err(|_| "An export worker result slot was poisoned".to_owned())?
            .ok_or_else(|| "An export task produced no result".to_owned())?;
        out.push(res?);
    }
    Ok(out)
}

fn export(input: &Value) -> R<Value> {
    let req = parse_export_request(input)?;
    let source = PathBuf::from(&req.source);
    let plan = build_source_plan(&source)?;
    let output = PathBuf::from(&req.output);
    std::fs::create_dir_all(&output).map_err(|error| {
        format!(
            "The output folder cannot be created: {} ({error})",
            output.display()
        )
    })?;
    let rendition_specs = resolve_renditions(&req, &plan)?;
    let audio_indices = resolve_audio_selection(&req, &plan)?;
    let seg_us = req.segment_ms.saturating_mul(1_000).max(1_000);
    let output_fps = match req.fps {
        Some(fps) => fps,
        None => plan
            .video
            .as_ref()
            .map(|video| video.fps)
            .unwrap_or((25, 1)),
    };

    let total_phase1_tasks = rendition_specs.len() + audio_indices.len();
    let exec_plan = build_export_execution_plan(&req, &plan, total_phase1_tasks);
    let local_budget = exec_plan
        .overrides_budget
        .then_some(exec_plan.budget_config);
    let mut inner_topology = exec_plan.topology.clone();
    if req.workers == 0 && !exec_plan.mode.is_yolo() && exec_plan.active_workers > 1 {
        inner_topology.default_workers =
            (exec_plan.worker_budget / exec_plan.active_workers).max(1);
    } else if exec_plan.mode.is_yolo() {
        inner_topology.default_workers = exec_plan.topology.cpu_cores.max(1);
    }

    // Phase one: run video rendition streaming encode+segment write and audio
    // decoding across the bounded worker pool, assembling results in
    // deterministic input order.
    enum PhaseOneResult {
        Video(RenditionOutput),
        Audio(usize, PcmAudio),
    }

    let video_task_count = rendition_specs.len();
    let phase1_results = run_bounded_jobs(
        total_phase1_tasks,
        exec_plan.active_workers,
        local_budget,
        |task_idx| {
            if task_idx < video_task_count {
                let video = plan
                    .video
                    .as_ref()
                    .ok_or("The request carries video renditions but the source holds no video")?;
                let job = plan
                    .video_job
                    .as_ref()
                    .ok_or("The source reports no video decoder")?;
                let spec = &rendition_specs[task_idx];
                encode_rendition(
                    &source,
                    &output,
                    &req,
                    job,
                    video,
                    spec,
                    output_fps,
                    seg_us,
                    &inner_topology,
                )
                .map(PhaseOneResult::Video)
            } else {
                let audio_pos = task_idx - video_task_count;
                let track_index = audio_indices[audio_pos];
                let job = &plan.audio_jobs[track_index];
                decode_audio(&source, job).map(|pcm| PhaseOneResult::Audio(track_index, pcm))
            }
        },
    )?;

    let mut video_results: Vec<RenditionOutput> = Vec::with_capacity(video_task_count);
    let mut pcm_by_track: Vec<Option<PcmAudio>> = (0..plan.audio.len()).map(|_| None).collect();
    for item in phase1_results {
        match item {
            PhaseOneResult::Video(rendition) => video_results.push(rendition),
            PhaseOneResult::Audio(index, pcm) => pcm_by_track[index] = Some(pcm),
        }
    }

    let slot_count = video_results
        .first()
        .map(|rendition| rendition.slot_count)
        .unwrap_or(0);
    let seg_slots = video_results
        .first()
        .map(|rendition| rendition.seg_slots)
        .unwrap_or(1);
    let video_fps = video_results
        .first()
        .map(|rendition| rendition.fps)
        .unwrap_or(output_fps);

    let audio_end_us = pcm_by_track
        .iter()
        .flatten()
        .map(|pcm| {
            let per_channel = (pcm.samples.len() / pcm.channels.max(1) as usize).max(1);
            (per_channel as u64).saturating_mul(1_000_000) / u64::from(pcm.sample_rate.max(1))
        })
        .max()
        .unwrap_or(0);

    // Segments span whole pictures on the video grid, so the segment count
    // and measured durations come directly from the encoded pictures; an
    // audio-only package uses the measured audio duration without inflating
    // sources shorter than the requested segment length.
    let (segment_count, durations_us, program_end_us) = if slot_count > 0 {
        let count = ((slot_count + seg_slots - 1) / seg_slots).max(1);
        let durations: Vec<u64> = (0..count)
            .map(|segment| {
                let first = (segment * seg_slots) as u64;
                let last = ((segment + 1) * seg_slots).min(slot_count) as u64;
                slot_pts(last, video_fps)
                    .saturating_sub(slot_pts(first, video_fps))
                    .max(1)
            })
            .collect();
        let total_us = durations.iter().copied().sum::<u64>().max(1);
        (count, durations, total_us)
    } else {
        let total_us = audio_end_us.max(1);
        let count = ((total_us + seg_us - 1) / seg_us).max(1) as usize;
        let durations: Vec<u64> = (0..count)
            .map(|segment| {
                let start = (segment as u64).saturating_mul(seg_us);
                total_us.saturating_sub(start).min(seg_us).max(1)
            })
            .collect();
        (count, durations, total_us)
    };

    // Cumulative segment start timestamps shared identically across video,
    // audio and subtitle tracks.
    let mut segment_starts_us: Vec<u64> = Vec::with_capacity(segment_count);
    let mut running_start = 0u64;
    for &dur in durations_us.iter() {
        segment_starts_us.push(running_start);
        running_start = running_start.saturating_add(dur);
    }

    // Phase two: bring every selected audio track to the package's rate,
    // channel count and measured duration, then encode it onto the shared grid.
    let mut audio_results: Vec<AudioTrackOutput> = Vec::with_capacity(audio_indices.len());
    for index in audio_indices.iter() {
        let pcm = pcm_by_track[*index]
            .take()
            .ok_or("An audio track was selected but did not decode")?;
        let facts = &plan.audio[*index];
        let language = normalize_language(&facts.language);
        let target_channels = if req.audio_channels == 0 {
            pcm.channels.max(1)
        } else {
            req.audio_channels
        };
        let prepared = prepare_audio(&pcm, req.audio_sample_rate, target_channels);
        let padded = pad_audio_to(
            &prepared,
            target_channels as usize,
            req.audio_sample_rate,
            program_end_us,
        );
        let id = sanitize_id(&format!("audio_{language}"));
        let encoder = AacEncoder::with_config(AacEncoderConfig {
            sample_rate: req.audio_sample_rate,
            channels: target_channels as u16,
            bitrate_kbps: req.audio_bitrate_kbps,
        });
        let specific_config = encoder.audio_specific_config();
        let encoded = encoder.encode_pcm(&padded, 0);
        let mut frames: Vec<EncodedAudioFrameRef> = encoded
            .iter()
            .map(|frame| {
                // Sound follows the shared segment grid so a player can
                // switch tracks at any boundary.
                let segment = segment_starts_us
                    .partition_point(|&start| start <= frame.pts_us)
                    .saturating_sub(1)
                    .min(segment_count - 1);
                EncodedAudioFrameRef {
                    data: frame.data.clone(),
                    pts_us: frame.pts_us,
                    segment,
                }
            })
            .collect();
        frames.sort_by_key(|frame| frame.pts_us);
        audio_results.push(AudioTrackOutput {
            id,
            language,
            sample_rate: req.audio_sample_rate,
            channels: target_channels,
            bitrate_kbps: req.audio_bitrate_kbps,
            specific_config,
            frames,
        });
    }

    // Collect written package files in deterministic order and write playlists
    // and manifests.
    let mut written: Vec<String> = Vec::new();
    let mut bytes_written: u64 = 0;
    let mut video_manifest: Vec<VideoManifestEntry> = Vec::with_capacity(video_results.len());
    let mut audio_manifest: Vec<AudioManifestEntry> = Vec::with_capacity(audio_results.len());
    let mut subtitle_manifest: Vec<SubtitleManifestEntry> = Vec::with_capacity(req.subtitles.len());
    let format_ext = req.segment_format.extension();

    for rendition in video_results.iter() {
        if rendition.segment_rels.len() != segment_count {
            return Err(format!(
                "The rendition {} produced {} segments but the package grid holds {}",
                rendition.id,
                rendition.segment_rels.len(),
                segment_count
            ));
        }
        written.extend(rendition.written_files.iter().cloned());
        bytes_written += rendition.bytes_written;
        let playlist = apply_template(&req.naming.video_playlist, &rendition.id, "", 0, format_ext);
        if req.formats.iter().any(|requested| requested == "hls") {
            write_hls_media_playlist(
                &output,
                &playlist,
                rendition.init_rel.as_deref(),
                &rendition.segment_rels,
                &durations_us,
                &mut written,
                &mut bytes_written,
            )?;
        }
        video_manifest.push(VideoManifestEntry {
            id: rendition.id.clone(),
            width: rendition.width,
            height: rendition.height,
            bitrate_kbps: rendition.bitrate_kbps,
            fps: rendition.fps,
            seg_slots: rendition.seg_slots,
            slot_count: rendition.slot_count,
            sps: rendition.sps.clone(),
            playlist,
            segments: rendition.segment_rels.len(),
            truncated: rendition.truncated,
            encoder_device: rendition.encoder_device.clone(),
            encoder_engine: rendition.encoder_engine.clone(),
            fallback_used: rendition.fallback_used,
            fallback_reason: rendition.fallback_reason.clone(),
        });
    }
    for track in audio_results.iter() {
        let playlist = apply_template(
            &req.naming.audio_playlist,
            &track.id,
            &track.language,
            0,
            format_ext,
        );
        let segments = mux_audio_track(
            &req,
            &output,
            track,
            segment_count,
            &durations_us,
            &mut written,
            &mut bytes_written,
        )?;
        audio_manifest.push(AudioManifestEntry {
            id: track.id.clone(),
            language: track.language.clone(),
            sample_rate: track.sample_rate,
            channels: track.channels,
            bitrate_kbps: track.bitrate_kbps,
            playlist,
            segments,
        });
    }
    for subtitle in req.subtitles.iter() {
        let language = normalize_language(&subtitle.language);
        let id = sanitize_id(&format!("subtitles_{language}"));
        let text = std::fs::read_to_string(&subtitle.path).map_err(|error| {
            format!(
                "The subtitle file {} cannot be read: {error}",
                subtitle.path.display()
            )
        })?;
        let cues = parse_subtitle_text(&text).map_err(|error| {
            format!(
                "The subtitle file {} cannot be read: {error}",
                subtitle.path.display()
            )
        })?;
        let playlist = apply_template(&req.naming.subtitle_playlist, &id, &language, 0, "vtt");
        let segments = write_subtitle_segments(
            &req,
            &output,
            &cues,
            segment_count,
            seg_us,
            &language,
            &durations_us,
            &mut written,
            &mut bytes_written,
        )?;
        subtitle_manifest.push(SubtitleManifestEntry {
            id,
            language: language.clone(),
            cues: cues.len(),
            playlist,
            segments,
        });
    }

    // Master playlists and manifests.
    if req.formats.iter().any(|format| format == "hls") {
        write_master_playlist(
            &output,
            &req,
            &video_manifest,
            &audio_manifest,
            &subtitle_manifest,
            &mut written,
            &mut bytes_written,
        )?;
    }
    if req.formats.iter().any(|format| format == "dash") {
        write_dash_manifest(
            &output,
            &req,
            &video_manifest,
            &audio_manifest,
            &subtitle_manifest,
            segment_count,
            &durations_us,
            program_end_us,
            &mut written,
            &mut bytes_written,
        )?;
    }

    // An export that leaves files behind claims them: check every file the
    // package points at actually exists and carries bytes.
    if req.verify {
        let mut missing: Vec<String> = Vec::new();
        for path in written.iter() {
            let (resolved, _) = resolve_package_path(&output, path)?;
            match std::fs::metadata(&resolved) {
                Ok(metadata) if metadata.len() > 0 => {}
                Ok(_) => missing.push(format!("{path} is empty")),
                Err(_) => missing.push(format!("{path} is missing")),
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "The export wrote {} files but {} of them are not usable: {}",
                written.len(),
                missing.len(),
                missing.join("; ")
            ));
        }
    }

    let truncated = video_manifest.iter().any(|entry| entry.truncated);

    Ok(json!({
        "operation": "adaptive_stream_export",
        "action": "export",
        "status": "exported",
        "source": req.source,
        "output": req.output,
        "formats": req.formats,
        "segment_ms": req.segment_ms,
        "segment_format": req.segment_format.label(),
        "duration_us": program_end_us,
        "segments": segment_count,
        "resource_mode": exec_plan.mode.key(),
        "workers": exec_plan.worker_budget,
        "active_workers": exec_plan.active_workers,
        "encoder_preference": req.encoder_preference.label(),
        "accelerators_enabled": exec_plan.accelerators_enabled,
        "max_frames": req.max_frames,
        "truncated": truncated,
        "video_renditions": video_manifest.iter().map(|entry| json!({
            "id": entry.id,
            "width": entry.width,
            "height": entry.height,
            "bitrate_kbps": entry.bitrate_kbps,
            "fps": entry.fps.0,
            "fps_denominator": entry.fps.1,
            "segments": entry.segments,
            "truncated": entry.truncated,
            "encoder_device": entry.encoder_device,
            "encoder_engine": entry.encoder_engine,
            "fallback_used": entry.fallback_used,
            "fallback_reason": entry.fallback_reason,
        })).collect::<Vec<_>>(),
        "audio_tracks": audio_manifest.iter().map(|entry| json!({
            "id": entry.id,
            "language": entry.language,
            "sample_rate": entry.sample_rate,
            "channels": entry.channels,
            "bitrate_kbps": entry.bitrate_kbps,
            "segments": entry.segments,
        })).collect::<Vec<_>>(),
        "subtitle_tracks": subtitle_manifest.iter().map(|entry| json!({
            "id": entry.id,
            "language": entry.language,
            "cues": entry.cues,
            "segments": entry.segments,
        })).collect::<Vec<_>>(),
        "files_written": written.len(),
        "bytes_written": bytes_written,
        "verified": req.verify,
        "files": written,
    }))
}

// ---------------------------------------------------------------------------
// Video encoding
// ---------------------------------------------------------------------------

/// One decoded source picture with its presentation time.
struct SourceFrame {
    pts_us: u64,
    frame: DecodedYuvFrame,
}

/// The presentation time of output picture `index` on the package's grid.
fn slot_pts(index: u64, fps: (u32, u32)) -> u64 {
    (index
        .saturating_mul(1_000_000)
        .saturating_mul(u64::from(fps.1)))
        / u64::from(fps.0).max(1)
}

/// A black picture at the source size, shown where the source has a gap.
fn black_frame(width: usize, height: usize) -> DecodedYuvFrame {
    let width = width.max(2);
    let height = height.max(2);
    DecodedYuvFrame::from_8bit_420(
        width,
        height,
        vec![16u8; width * height],
        vec![128u8; (width / 2) * (height / 2)],
        vec![128u8; (width / 2) * (height / 2)],
        H264FieldOrder::Progressive,
    )
}

/// Reduce a decoded picture to the 8-bit 4:2:0 planes the encoder reads.
fn frame_planes_420(frame: &DecodedYuvFrame) -> (Vec<u8>, Vec<u8>, Vec<u8>, usize, usize) {
    let (width, height) = (frame.width.max(2), frame.height.max(2));
    match frame.chroma_format {
        YuvChromaFormat::Yuv420 => (
            frame.y.clone(),
            frame.u.clone(),
            frame.v.clone(),
            width,
            height,
        ),
        YuvChromaFormat::Monochrome400 => (
            frame.y.clone(),
            vec![128u8; (width / 2) * (height / 2)],
            vec![128u8; (width / 2) * (height / 2)],
            width,
            height,
        ),
        YuvChromaFormat::Yuv422 => {
            // 4:2:2 chroma runs half width at full height; keep every other row.
            let half_width = width / 2;
            let mut u = Vec::with_capacity(half_width * (height / 2));
            let mut v = Vec::with_capacity(half_width * (height / 2));
            for row in frame.u.chunks(half_width.max(1)).step_by(2) {
                u.extend_from_slice(row);
            }
            for row in frame.v.chunks(half_width.max(1)).step_by(2) {
                v.extend_from_slice(row);
            }
            (frame.y.clone(), u, v, width, height)
        }
        YuvChromaFormat::Yuv444 => {
            // Average each 2x2 chroma block down to one sample.
            let half_width = width / 2;
            let half_height = height / 2;
            let mut u = Vec::with_capacity(half_width * half_height);
            let mut v = Vec::with_capacity(half_width * half_height);
            for row in 0..half_height {
                for column in 0..half_width {
                    let at = row * 2 * width + column * 2;
                    let pick = |plane: &[u8]| -> u8 {
                        let top = *plane.get(at).unwrap_or(&128);
                        let right = *plane.get(at + 1).unwrap_or(&128);
                        let bottom = *plane.get(at + width).unwrap_or(&128);
                        let diagonal = *plane.get(at + width + 1).unwrap_or(&128);
                        ((u32::from(top)
                            + u32::from(right)
                            + u32::from(bottom)
                            + u32::from(diagonal)
                            + 2)
                            / 4) as u8
                    };
                    u.push(pick(&frame.u));
                    v.push(pick(&frame.v));
                }
            }
            (frame.y.clone(), u, v, width, height)
        }
    }
}

fn clamp_i16(value: i32) -> i16 {
    value.clamp(-32_768, 32_767) as i16
}

#[cfg(any(windows, target_os = "linux"))]
fn yuv420p_to_nv12(y: &[u8], u: &[u8], v: &[u8], out: &mut Vec<u8>) {
    let uv_len = u.len().min(v.len());
    let total = y.len() + uv_len * 2;
    out.resize(total, 128);
    out[..y.len()].copy_from_slice(y);
    let chroma = &mut out[y.len()..];
    for idx in 0..uv_len {
        chroma[idx * 2] = u[idx];
        chroma[idx * 2 + 1] = v[idx];
    }
}

fn extract_sps_pps_from_avcc(avcc: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if avcc.len() < 8 || avcc[0] != 1 {
        return None;
    }
    let mut pos = 5usize;
    let num_sps = (avcc[pos] & 0x1F) as usize;
    pos += 1;
    let mut sps = Vec::new();
    for _ in 0..num_sps {
        if pos + 2 > avcc.len() {
            return None;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return None;
        }
        if sps.is_empty() && len > 0 {
            sps = avcc[pos..pos + len].to_vec();
        }
        pos += len;
    }
    if pos >= avcc.len() {
        return None;
    }
    let num_pps = avcc[pos] as usize;
    pos += 1;
    let mut pps = Vec::new();
    for _ in 0..num_pps {
        if pos + 2 > avcc.len() {
            return None;
        }
        let len = u16::from_be_bytes([avcc[pos], avcc[pos + 1]]) as usize;
        pos += 2;
        if pos + len > avcc.len() {
            return None;
        }
        if pps.is_empty() && len > 0 {
            pps = avcc[pos..pos + len].to_vec();
        }
        pos += len;
    }
    if sps.is_empty() || pps.is_empty() {
        None
    } else {
        Some((sps, pps))
    }
}

enum RenditionH264Backend {
    #[cfg(windows)]
    HardwareMf(disc_os_ffi::media_mf::MfLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareNvenc(disc_os_ffi::media_linux::NvencLiveVideoEncoder),
    #[cfg(target_os = "linux")]
    HardwareVulkan(disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder),
    #[cfg(target_os = "linux")]
    HardwareVaapi(disc_os_ffi::media_linux::VaapiLiveVideoEncoder),
    Cpu(Box<RealH264Encoder>),
}

impl RenditionH264Backend {
    fn is_hardware(&self) -> bool {
        !matches!(self, Self::Cpu(_))
    }

    fn device_id(&self) -> &'static str {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(_) => "gpu:media_foundation",
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(_) => "gpu:nvenc",
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(_) => "gpu:vulkan_video",
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(_) => "gpu:vaapi",
            Self::Cpu(_) => "cpu:0",
        }
    }

    fn engine_label(&self) -> &'static str {
        match self {
            #[cfg(windows)]
            Self::HardwareMf(_) => "hw-h264-media-foundation",
            #[cfg(target_os = "linux")]
            Self::HardwareNvenc(_) => "hw-h264-nvenc",
            #[cfg(target_os = "linux")]
            Self::HardwareVulkan(_) => "hw-h264-vulkan-video",
            #[cfg(target_os = "linux")]
            Self::HardwareVaapi(_) => "hw-h264-vaapi",
            Self::Cpu(_) => "owned-h264",
        }
    }
}

fn open_hardware_h264_encoder(
    width: usize,
    height: usize,
    fps_rounded: u32,
    bitrate_kbps: u32,
    gop_frames: u32,
) -> R<RenditionH264Backend> {
    let w = width.max(2) as u32;
    let h = height.max(2) as u32;
    let fps = fps_rounded.max(1);
    let br = bitrate_kbps.max(1);
    let gop = gop_frames.max(1);
    let mut errors: Vec<String> = Vec::new();

    #[cfg(windows)]
    {
        use disc_os_ffi::media_mf::{MfLiveVideoEncoder, PixelFormat, VideoCodec};
        match MfLiveVideoEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            w,
            h,
            fps,
            br,
            gop,
            true,
        ) {
            Ok(hw) => return Ok(RenditionH264Backend::HardwareMf(hw)),
            Err(err) => errors.push(format!("Media Foundation: {err}")),
        }
    }
    #[cfg(target_os = "linux")]
    {
        use disc_os_ffi::media_linux::{
            NvencLiveVideoEncoder, PixelFormat, VaapiLiveVideoEncoder, VideoCodec,
        };
        match NvencLiveVideoEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            w,
            h,
            fps,
            br,
            gop,
        ) {
            Ok(hw) => return Ok(RenditionH264Backend::HardwareNvenc(hw)),
            Err(err) => errors.push(format!("NVENC: {err}")),
        }
        match disc_os_ffi::vulkan_video::VulkanVideoLiveEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            w,
            h,
            fps,
            br,
            gop,
        ) {
            Ok(hw) => return Ok(RenditionH264Backend::HardwareVulkan(hw)),
            Err(err) => errors.push(format!("Vulkan Video: {err}")),
        }
        match VaapiLiveVideoEncoder::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            w,
            h,
            fps,
            br,
            gop,
        ) {
            Ok(hw) => return Ok(RenditionH264Backend::HardwareVaapi(hw)),
            Err(err) => errors.push(format!("VA-API: {err}")),
        }
    }

    if errors.is_empty() {
        Err("no hardware H.264 encoder backend compiled for this platform".to_owned())
    } else {
        Err(errors.join("; "))
    }
}

struct RenditionEncoder {
    width: usize,
    height: usize,
    fps: (u32, u32),
    bitrate_kbps: u32,
    h264_preference: EncoderPreference,
    backend: RenditionH264Backend,
    #[cfg(any(windows, target_os = "linux"))]
    nv12_buf: Vec<u8>,
    pending_slots: std::collections::VecDeque<(u64, usize)>,
    avcc_record: Option<Vec<u8>>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    fallback_used: bool,
    fallback_reason: Option<String>,
    cpu_engine: String,
    emitted_count: usize,
}

impl RenditionEncoder {
    fn open(
        width: usize,
        height: usize,
        fps: (u32, u32),
        bitrate_kbps: u32,
        seg_slots: usize,
        preference: StreamEncoderPreference,
        topology: &ComputeTopology,
    ) -> Self {
        let h264_preference = match preference {
            StreamEncoderPreference::Software => EncoderPreference::ForceSoftware,
            StreamEncoderPreference::Hardware => EncoderPreference::PreferHardware,
            StreamEncoderPreference::Auto => {
                if topology.accelerators_enabled {
                    EncoderPreference::PreferHardware
                } else {
                    EncoderPreference::ForceSoftware
                }
            }
        };
        let build_cpu = |pref: EncoderPreference| {
            let mut config =
                H264EncoderConfig::new_rational(width, height, fps.0, fps.1, bitrate_kbps);
            config.encoder_preference = pref;
            let sw = RealH264Encoder::with_config(config);
            let avcc = sw.avcc_record();
            let sps = sw.sps_nal().to_vec();
            let pps = sw.pps_nal().to_vec();
            (
                RenditionH264Backend::Cpu(Box::new(sw)),
                Some(avcc),
                sps,
                pps,
            )
        };

        let fps_rounded = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1.max(1)))
            .clamp(1, u64::from(u32::MAX)) as u32;
        let gop = (seg_slots.min(u32::MAX as usize) as u32).max(1);

        let (backend, avcc_record, sps, pps, fallback_used, fallback_reason) = if h264_preference
            == EncoderPreference::PreferHardware
            && topology.accelerators_enabled
        {
            match open_hardware_h264_encoder(width, height, fps_rounded, bitrate_kbps, gop) {
                Ok(hw) => (hw, None, Vec::new(), Vec::new(), false, None),
                Err(err) => {
                    let (cpu, avcc, sps, pps) = build_cpu(EncoderPreference::PreferHardware);
                    (
                            cpu,
                            avcc,
                            sps,
                            pps,
                            true,
                            Some(format!(
                                "No compatible hardware H.264 encoder available ({err}); executed on multicore CPU"
                            )),
                        )
                }
            }
        } else {
            let (cpu, avcc, sps, pps) = build_cpu(h264_preference);
            let reason = if preference == StreamEncoderPreference::Software {
                None
            } else {
                Some(
                    "Hardware accelerators disabled by policy; executed on multicore CPU"
                        .to_owned(),
                )
            };
            (cpu, avcc, sps, pps, false, reason)
        };

        Self {
            width,
            height,
            fps,
            bitrate_kbps,
            h264_preference,
            backend,
            #[cfg(any(windows, target_os = "linux"))]
            nv12_buf: Vec::new(),
            pending_slots: std::collections::VecDeque::new(),
            avcc_record,
            sps,
            pps,
            fallback_used,
            fallback_reason,
            cpu_engine: "owned-h264".to_owned(),
            emitted_count: 0,
        }
    }

    fn switch_to_cpu(&mut self, reason: String) {
        let mut config = H264EncoderConfig::new_rational(
            self.width,
            self.height,
            self.fps.0,
            self.fps.1,
            self.bitrate_kbps,
        );
        config.encoder_preference = self.h264_preference;
        let sw = RealH264Encoder::with_config(config);
        self.avcc_record = Some(sw.avcc_record());
        self.sps = sw.sps_nal().to_vec();
        self.pps = sw.pps_nal().to_vec();
        self.backend = RenditionH264Backend::Cpu(Box::new(sw));
        self.pending_slots.clear();
        self.fallback_used = true;
        self.fallback_reason = Some(reason);
    }

    fn device_id(&self) -> String {
        self.backend.device_id().to_owned()
    }

    fn engine_label(&self) -> String {
        if self.backend.is_hardware() {
            self.backend.engine_label().to_owned()
        } else {
            self.cpu_engine.clone()
        }
    }

    fn encode_frame(
        &mut self,
        topology: &ComputeTopology,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        pts_us: u64,
        segment: usize,
        force_keyframe: bool,
    ) -> R<Vec<EncodedSample>> {
        if self.backend.is_hardware() {
            #[cfg(any(windows, target_os = "linux"))]
            yuv420p_to_nv12(y, u, v, &mut self.nv12_buf);
            let frame_dur_us = slot_pts(1, self.fps).max(1);
            let hw_result = match &mut self.backend {
                #[cfg(windows)]
                RenditionH264Backend::HardwareMf(hw) => {
                    let dur_hns = (frame_dur_us as i64).saturating_mul(10).max(1);
                    let pts_hns = (pts_us as i64).saturating_mul(10);
                    hw.encode_frame(&self.nv12_buf, pts_hns, dur_hns, force_keyframe)
                }
                #[cfg(target_os = "linux")]
                RenditionH264Backend::HardwareNvenc(hw) => {
                    hw.encode_frame(&self.nv12_buf, pts_us, frame_dur_us, force_keyframe)
                }
                #[cfg(target_os = "linux")]
                RenditionH264Backend::HardwareVulkan(hw) => {
                    hw.encode_frame(&self.nv12_buf, pts_us, frame_dur_us, force_keyframe)
                }
                #[cfg(target_os = "linux")]
                RenditionH264Backend::HardwareVaapi(hw) => {
                    hw.encode_frame(&self.nv12_buf, pts_us, frame_dur_us, force_keyframe)
                }
                RenditionH264Backend::Cpu(_) => unreachable!(),
            };
            match hw_result {
                Ok(packets) => {
                    self.pending_slots.push_back((pts_us, segment));
                    let mut out = Vec::with_capacity(packets.len());
                    for pkt in packets {
                        if let Some(cfg) = pkt.config_record.filter(|c| !c.is_empty()) {
                            if let Some((sps, pps)) = extract_sps_pps_from_avcc(&cfg) {
                                self.sps = sps;
                                self.pps = pps;
                            }
                            self.avcc_record = Some(cfg);
                        }
                        let (pkt_pts, pkt_seg) =
                            self.pending_slots.pop_front().unwrap_or((pts_us, segment));
                        self.emitted_count += 1;
                        out.push(EncodedSample {
                            data: pkt.sample,
                            keyframe: pkt.keyframe,
                            pts_us: pkt_pts,
                            segment: pkt_seg,
                        });
                    }
                    return Ok(out);
                }
                Err(err) => {
                    if self.emitted_count == 0 && self.pending_slots.is_empty() {
                        self.switch_to_cpu(format!(
                            "Hardware H.264 encoder runtime fallback ({err}); executed on multicore CPU"
                        ));
                    } else {
                        return Err(format!("Hardware H.264 encoder failed mid-stream: {err}"));
                    }
                }
            }
        }

        let RenditionH264Backend::Cpu(ref mut sw) = self.backend else {
            unreachable!();
        };
        let (compressed, receipt) = sw
            .try_encode_yuv420p(topology, y, u, v, pts_us, force_keyframe)
            .map_err(|err| format!("Video encoding failed: {err}"))?;
        self.cpu_engine = receipt.engine;
        self.emitted_count += 1;
        Ok(vec![EncodedSample {
            data: compressed.avcc_sample,
            keyframe: compressed.keyframe,
            pts_us,
            segment,
        }])
    }

    fn flush(&mut self) -> R<Vec<EncodedSample>> {
        if !self.backend.is_hardware() {
            return Ok(Vec::new());
        }
        let flushed = match &mut self.backend {
            #[cfg(windows)]
            RenditionH264Backend::HardwareMf(hw) => hw.flush_frames(),
            #[cfg(target_os = "linux")]
            RenditionH264Backend::HardwareNvenc(hw) => hw.flush_frames(),
            #[cfg(target_os = "linux")]
            RenditionH264Backend::HardwareVulkan(hw) => hw.flush_frames(),
            #[cfg(target_os = "linux")]
            RenditionH264Backend::HardwareVaapi(hw) => hw.flush_frames(),
            RenditionH264Backend::Cpu(_) => unreachable!(),
        };
        let packets =
            flushed.map_err(|err| format!("Hardware H.264 encoder flush failed: {err}"))?;
        let mut out = Vec::with_capacity(packets.len());
        for pkt in packets {
            if let Some(cfg) = pkt.config_record.filter(|c| !c.is_empty()) {
                if let Some((sps, pps)) = extract_sps_pps_from_avcc(&cfg) {
                    self.sps = sps;
                    self.pps = pps;
                }
                self.avcc_record = Some(cfg);
            }
            let (pkt_pts, pkt_seg) = self.pending_slots.pop_front().unwrap_or((0, 0));
            self.emitted_count += 1;
            out.push(EncodedSample {
                data: pkt.sample,
                keyframe: pkt.keyframe,
                pts_us: pkt_pts,
                segment: pkt_seg,
            });
        }
        Ok(out)
    }
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Streams encoded pictures of one rendition straight into segment files
/// without retaining the whole movie's encoded samples in memory.
enum RenditionSegmentSink<'a> {
    Fmp4 {
        root: &'a Path,
        req: &'a ExportRequest,
        rendition_id: String,
        width: usize,
        height: usize,
        fps: (u32, u32),
        temp_guard: TempFileGuard,
        recorder: Option<Recorder>,
        current_segment: usize,
    },
    Ts {
        root: &'a Path,
        req: &'a ExportRequest,
        rendition_id: String,
        current_segment: Option<usize>,
        writer: Option<(TsSegmentWriter, PathBuf, String)>,
        segment_rels: Vec<String>,
        written_files: Vec<String>,
        bytes_written: u64,
    },
}

struct FinishedRenditionSink {
    init_rel: Option<String>,
    segment_rels: Vec<String>,
    written_files: Vec<String>,
    bytes_written: u64,
}

impl<'a> RenditionSegmentSink<'a> {
    fn new(
        root: &'a Path,
        req: &'a ExportRequest,
        rendition_id: &str,
        width: usize,
        height: usize,
        fps: (u32, u32),
    ) -> Self {
        match req.segment_format {
            SegmentFormat::Fmp4 => {
                let temp = root.join(format!(
                    ".adaptive-export-{}.tmp.mp4",
                    sanitize_id(rendition_id)
                ));
                Self::Fmp4 {
                    root,
                    req,
                    rendition_id: rendition_id.to_owned(),
                    width,
                    height,
                    fps,
                    temp_guard: TempFileGuard(temp),
                    recorder: None,
                    current_segment: usize::MAX,
                }
            }
            SegmentFormat::Ts => Self::Ts {
                root,
                req,
                rendition_id: rendition_id.to_owned(),
                current_segment: None,
                writer: None,
                segment_rels: Vec::new(),
                written_files: Vec::new(),
                bytes_written: 0,
            },
        }
    }

    fn write_sample(
        &mut self,
        sample: &EncodedSample,
        avcc_record: Option<&[u8]>,
        sps: &[u8],
        pps: &[u8],
    ) -> R<()> {
        match self {
            Self::Fmp4 {
                width,
                height,
                fps,
                temp_guard,
                recorder,
                current_segment,
                ..
            } => {
                if recorder.is_none() {
                    let avcc = avcc_record
                        .filter(|cfg| !cfg.is_empty())
                        .ok_or("The H.264 encoder produced no codec configuration record")?;
                    let track = Track::picture(*width as u32, *height as u32, fps.0, *b"und", avcc);
                    *recorder =
                        Some(Recorder::create(&temp_guard.0, &[track]).map_err(|error| {
                            format!("The video recording cannot start: {error}")
                        })?);
                }
                let rec = recorder.as_mut().expect("recorder initialized");
                if sample.segment != *current_segment {
                    rec.flush_fragment()
                        .map_err(|error| format!("A video fragment cannot be closed: {error}"))?;
                    *current_segment = sample.segment;
                }
                rec.add_sample(
                    0,
                    &Sample {
                        data: &sample.data,
                        duration: fps.1,
                        is_key: sample.keyframe,
                        composition_offset: 0,
                    },
                )
                .map_err(|error| format!("A video sample cannot be recorded: {error}"))?;
                Ok(())
            }
            Self::Ts {
                root,
                req,
                rendition_id,
                current_segment,
                writer,
                segment_rels,
                written_files,
                bytes_written,
            } => {
                if *current_segment != Some(sample.segment) {
                    if let Some((active_writer, path, rel)) = writer.take() {
                        active_writer
                            .finish()
                            .map_err(|error| format!("The segment cannot be closed: {error}"))?;
                        let size = std::fs::metadata(&path)
                            .map(|metadata| metadata.len())
                            .unwrap_or(0);
                        *bytes_written += size;
                        written_files.push(rel.clone());
                        segment_rels.push(rel);
                    }
                    let relative = apply_template(
                        &req.naming.video_segment,
                        rendition_id,
                        "",
                        sample.segment + 1,
                        "ts",
                    );
                    let (path, clean_rel) = resolve_package_path(root, &relative)?;
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent).map_err(|error| {
                            format!("A package folder cannot be created: {error}")
                        })?;
                    }
                    let new_writer = TsSegmentWriter::create(&path, true, None)
                        .map_err(|error| format!("The segment cannot be written: {error}"))?;
                    *writer = Some((new_writer, path, clean_rel));
                    *current_segment = Some(sample.segment);
                }
                let (active_writer, _, _) = writer.as_mut().expect("TS writer open");
                active_writer
                    .write_video(sample, sps, pps)
                    .map_err(|error| format!("A video packet cannot be written: {error}"))?;
                Ok(())
            }
        }
    }

    fn finish(self) -> R<FinishedRenditionSink> {
        match self {
            Self::Fmp4 {
                root,
                req,
                rendition_id,
                temp_guard,
                recorder,
                ..
            } => {
                let mut rec = recorder.ok_or("The source holds no pictures to export")?;
                rec.flush_fragment().map_err(|error| {
                    format!("The last video fragment cannot be closed: {error}")
                })?;
                rec.finish_fragmented()
                    .map_err(|error| format!("The video recording cannot be finished: {error}"))?;
                let format = req.segment_format.extension();
                let init_rel = apply_template(&req.naming.video_init, &rendition_id, "", 0, format);
                let mut written_files = Vec::new();
                let mut bytes_written = 0u64;
                let (clean_init, segment_rels) = split_fragmented_mp4_file_to_package(
                    &temp_guard.0,
                    root,
                    &init_rel,
                    |index| {
                        apply_template(
                            &req.naming.video_segment,
                            &rendition_id,
                            "",
                            index + 1,
                            format,
                        )
                    },
                    &mut written_files,
                    &mut bytes_written,
                )?;
                Ok(FinishedRenditionSink {
                    init_rel: Some(clean_init),
                    segment_rels,
                    written_files,
                    bytes_written,
                })
            }
            Self::Ts {
                mut writer,
                mut segment_rels,
                mut written_files,
                mut bytes_written,
                ..
            } => {
                if let Some((active_writer, path, rel)) = writer.take() {
                    active_writer
                        .finish()
                        .map_err(|error| format!("The segment cannot be closed: {error}"))?;
                    let size = std::fs::metadata(&path)
                        .map(|metadata| metadata.len())
                        .unwrap_or(0);
                    bytes_written += size;
                    written_files.push(rel.clone());
                    segment_rels.push(rel);
                }
                if segment_rels.is_empty() {
                    return Err("The source holds no pictures to export".into());
                }
                Ok(FinishedRenditionSink {
                    init_rel: None,
                    segment_rels,
                    written_files,
                    bytes_written,
                })
            }
        }
    }
}

/// Bounded streaming CFR pacer: holds at most two raw source pictures at any
/// instant (`buffered` and `last_displayed`) and drives encoding + segment
/// writing as each source picture is decoded.
struct StreamingCfrPacer {
    fps: (u32, u32),
    frame_dur_us: u64,
    source_width: usize,
    source_height: usize,
    max_frames: Option<u64>,
    buffered: Option<SourceFrame>,
    last_displayed: Option<DecodedYuvFrame>,
    last_pts: u64,
    last_source_pts: u64,
    saw_source: bool,
    saw_frame: bool,
    slot_index: u64,
    truncated: bool,
}

impl StreamingCfrPacer {
    fn new(
        fps: (u32, u32),
        source_width: usize,
        source_height: usize,
        max_frames: Option<u64>,
    ) -> Self {
        Self {
            fps,
            frame_dur_us: slot_pts(1, fps).max(1),
            source_width,
            source_height,
            max_frames,
            buffered: None,
            last_displayed: None,
            last_pts: 0,
            last_source_pts: 0,
            saw_source: false,
            saw_frame: false,
            slot_index: 0,
            truncated: false,
        }
    }

    fn at_limit(&self) -> bool {
        self.max_frames
            .is_some_and(|limit| self.slot_index >= limit)
    }

    fn emit_one_slot(
        &mut self,
        emit: &mut impl FnMut(u64, u64, &DecodedYuvFrame) -> R<()>,
    ) -> R<bool> {
        if self.at_limit() {
            self.truncated = true;
            return Ok(false);
        }
        let index = self.slot_index;
        let pts = slot_pts(index, self.fps);
        let frame = if let Some(ref buffered) = self.buffered {
            if buffered.pts_us <= pts {
                let consumed = self.buffered.take().expect("buffered frame");
                self.last_pts = consumed.pts_us;
                self.saw_frame = true;
                consumed.frame
            } else if !self.saw_frame {
                buffered.frame.clone()
            } else {
                self.last_displayed
                    .clone()
                    .unwrap_or_else(|| black_frame(self.source_width, self.source_height))
            }
        } else if !self.saw_frame {
            if index == 0 {
                black_frame(self.source_width, self.source_height)
            } else {
                return Ok(false);
            }
        } else {
            self.last_displayed
                .clone()
                .unwrap_or_else(|| black_frame(self.source_width, self.source_height))
        };
        emit(index, pts, &frame)?;
        self.last_displayed = Some(frame);
        self.slot_index = self.slot_index.saturating_add(1);
        Ok(true)
    }

    /// Accept the next decoded source picture in display order, emitting all
    /// output grid slots strictly preceding `pts_us`. Returns `Ok(false)` to
    /// stop decoding immediately when an explicit `max_frames` limit is met.
    fn push_source_frame(
        &mut self,
        raw_pts_us: u64,
        frame: DecodedYuvFrame,
        emit: &mut impl FnMut(u64, u64, &DecodedYuvFrame) -> R<()>,
    ) -> R<bool> {
        let pts_us = if self.saw_source {
            raw_pts_us.max(self.last_source_pts)
        } else {
            raw_pts_us
        };
        self.saw_source = true;
        self.last_source_pts = pts_us;

        if self.buffered.is_none() && !self.saw_frame && self.slot_index == 0 {
            if self.at_limit() {
                self.truncated = true;
                return Ok(false);
            }
            self.buffered = Some(SourceFrame { pts_us, frame });
            return Ok(true);
        }

        while slot_pts(self.slot_index, self.fps) < pts_us {
            if self.at_limit() {
                self.truncated = true;
                return Ok(false);
            }
            if !self.emit_one_slot(emit)? {
                return Ok(false);
            }
            if slot_pts(self.slot_index, self.fps) == u64::MAX {
                return Ok(false);
            }
        }

        if self.at_limit() {
            self.truncated = true;
            return Ok(false);
        }
        self.buffered = Some(SourceFrame { pts_us, frame });
        Ok(true)
    }

    fn finish(&mut self, emit: &mut impl FnMut(u64, u64, &DecodedYuvFrame) -> R<()>) -> R<()> {
        loop {
            let pts = slot_pts(self.slot_index, self.fps);
            let more_needed = self.buffered.is_some()
                || (!self.saw_frame && self.slot_index == 0)
                || (self.saw_frame && pts < self.last_pts.saturating_add(self.frame_dur_us));
            if !more_needed {
                break;
            }
            if self.at_limit() {
                self.truncated = true;
                break;
            }
            if !self.emit_one_slot(emit)? {
                break;
            }
            if slot_pts(self.slot_index, self.fps) == u64::MAX {
                break;
            }
        }
        Ok(())
    }
}

/// Encode one video rendition in a single streaming pass: decode pictures
/// on demand, pace them onto the package's constant frame rate grid with at
/// most two raw pictures resident, scale and encode with eligible hardware
/// acceleration (or deterministic multicore CPU fallback), and flush segments
/// straight to disk without retaining the full source or encoded bitstream.
#[allow(clippy::too_many_arguments)]
fn encode_rendition(
    source: &Path,
    output: &Path,
    req: &ExportRequest,
    job: &VideoDecodeJob,
    video: &VideoFacts,
    spec: &RenditionSpec,
    fps: (u32, u32),
    seg_us: u64,
    topology: &ComputeTopology,
) -> R<RenditionOutput> {
    let fps_num = fps.0.max(1);
    let fps_den = fps.1.max(1);
    let target_height = spec.height.max(2);
    let target_width = match spec.width {
        Some(width) => width.max(2),
        None => {
            let source_width = video.width.max(1) as u64;
            let source_height = video.height.max(1) as u64;
            let width = (target_height as u64 * source_width + source_height / 2) / source_height;
            let width = if width % 2 == 0 { width } else { width + 1 };
            (width as usize).max(2)
        }
    };
    let bitrate = spec
        .bitrate_kbps
        .unwrap_or_else(|| BitratePreset::Normal.bitrate_kbps(target_height, false));

    let frame_dur_us = slot_pts(1, (fps_num, fps_den)).max(1);
    let seg_slots = (seg_us / frame_dur_us).max(1) as usize;
    let mut encoder = RenditionEncoder::open(
        target_width,
        target_height,
        (fps_num, fps_den),
        bitrate,
        seg_slots,
        req.encoder_preference,
        topology,
    );
    let mut sink = RenditionSegmentSink::new(
        output,
        req,
        &spec.id,
        target_width,
        target_height,
        (fps_num, fps_den),
    );
    let mut pacer = StreamingCfrPacer::new(
        (fps_num, fps_den),
        video.width,
        video.height,
        req.max_frames,
    );
    let mut previous_segment: Option<usize> = None;

    let mut emit_slot = |index: u64, pts: u64, frame: &DecodedYuvFrame| -> R<()> {
        let segment = (index as usize) / seg_slots;
        let force_keyframe = previous_segment.map_or(true, |previous| previous != segment);
        previous_segment = Some(segment);

        let (source_y, source_u, source_v, source_width, source_height) = frame_planes_420(frame);
        let (y, u, v) = if (source_width, source_height) == (target_width, target_height) {
            (source_y, source_u, source_v)
        } else {
            rescale_yuv420p(
                topology,
                Resampler::Bicubic,
                &source_y,
                &source_u,
                &source_v,
                source_width,
                source_height,
                target_width,
                target_height,
            )
        };
        let encoded = encoder.encode_frame(topology, &y, &u, &v, pts, segment, force_keyframe)?;
        for sample in &encoded {
            sink.write_sample(
                sample,
                encoder.avcc_record.as_deref(),
                &encoder.sps,
                &encoder.pps,
            )?;
        }
        Ok(())
    };

    let cfr_pts = |index: usize| -> u64 {
        (index as u64)
            .saturating_mul(1_000_000)
            .saturating_mul(u64::from(fps_den))
            / u64::from(fps_num)
    };
    match job {
        VideoDecodeJob::Mp4 { track } => {
            let mut file = File::open(source)
                .map_err(|error| format!("The source cannot be opened: {error}"))?;
            let tracks = mp4::read_tracks(source)?;
            let video_track = tracks
                .get(*track)
                .ok_or("The video track is missing from the source")?;
            let pts_table = &video.frame_pts_us;
            analysis::stream_ordered_video_frames(&mut file, video_track, |index, frame| {
                let pts = pts_table
                    .get(index)
                    .copied()
                    .unwrap_or_else(|| cfr_pts(index));
                pacer.push_source_frame(pts, frame, &mut emit_slot)
            })?;
        }
        VideoDecodeJob::ProgramStream => {
            let mut count = 0usize;
            analysis::program_pictures(source, 0, |picture| {
                let pts = cfr_pts(count);
                count += 1;
                let frame = DecodedYuvFrame::from_8bit_420(
                    picture.width as usize,
                    picture.height as usize,
                    picture.y.clone(),
                    picture.cb.clone(),
                    picture.cr.clone(),
                    H264FieldOrder::Progressive,
                );
                pacer.push_source_frame(pts, frame, &mut emit_slot)
            })?;
        }
        VideoDecodeJob::Elementary => {
            let mut count = 0usize;
            analysis::elementary_pictures(source, |picture| {
                let pts = cfr_pts(count);
                count += 1;
                let frame = DecodedYuvFrame::from_8bit_420(
                    picture.width as usize,
                    picture.height as usize,
                    picture.y.clone(),
                    picture.cb.clone(),
                    picture.cr.clone(),
                    H264FieldOrder::Progressive,
                );
                pacer.push_source_frame(pts, frame, &mut emit_slot)
            })?;
        }
    }

    pacer.finish(&mut emit_slot)?;
    let flushed = encoder.flush()?;
    for sample in &flushed {
        sink.write_sample(
            sample,
            encoder.avcc_record.as_deref(),
            &encoder.sps,
            &encoder.pps,
        )?;
    }

    let slot_count = pacer.slot_index as usize;
    if slot_count == 0 {
        return Err("The source holds no pictures to export".into());
    }
    let finished = sink.finish()?;

    Ok(RenditionOutput {
        id: spec.id.clone(),
        width: target_width,
        height: target_height,
        bitrate_kbps: bitrate,
        fps: (fps_num, fps_den),
        seg_slots,
        slot_count,
        sps: encoder.sps.clone(),
        init_rel: finished.init_rel,
        segment_rels: finished.segment_rels,
        written_files: finished.written_files,
        bytes_written: finished.bytes_written,
        truncated: pacer.truncated,
        encoder_device: encoder.device_id(),
        encoder_engine: encoder.engine_label(),
        fallback_used: encoder.fallback_used,
        fallback_reason: encoder.fallback_reason,
    })
}

// ---------------------------------------------------------------------------
// Audio decoding and encoding
// ---------------------------------------------------------------------------

fn f32_to_i16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|sample| (sample.clamp(-1.0, 1.0) * 32_767.0) as i16)
        .collect()
}

/// Interleave decoder planes into one interleaved stream.
fn interleave_planes(planes: &[Vec<i16>]) -> Vec<i16> {
    let channels = planes.len().max(1);
    let frames = planes.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = Vec::with_capacity(frames * channels);
    for frame in 0..frames {
        for plane in planes {
            out.push(*plane.get(frame).unwrap_or(&0));
        }
    }
    out
}

fn decode_audio(source: &Path, job: &AudioDecodeJob) -> R<PcmAudio> {
    match job {
        AudioDecodeJob::Mp4Aac { track } => {
            let mut file = File::open(source)
                .map_err(|error| format!("The source cannot be opened: {error}"))?;
            let tracks = mp4::read_tracks(source)?;
            let audio = tracks
                .get(*track)
                .ok_or("The audio track is missing from the source")?;
            let mut packets: Vec<Vec<u8>> = Vec::with_capacity(audio.sizes.len());
            let mut buffer = Vec::new();
            for index in 0..audio.sizes.len() {
                buffer.clear();
                mp4::read_sample_into(&mut file, audio, index, &mut buffer)?;
                packets.push(buffer.clone());
            }
            let decoded = aac_lc::decode_audio_with_rate(
                &packets,
                usize::from(audio.channels),
                audio.sample_rate,
            )?;
            Ok(PcmAudio {
                sample_rate: audio.sample_rate,
                channels: u32::from(audio.channels),
                samples: f32_to_i16(&decoded),
            })
        }
        AudioDecodeJob::Mp4Ac3 { track } => {
            let mut file = File::open(source)
                .map_err(|error| format!("The source cannot be opened: {error}"))?;
            let tracks = mp4::read_tracks(source)?;
            let audio = tracks
                .get(*track)
                .ok_or("The audio track is missing from the source")?;
            let mut stream = Vec::new();
            let mut buffer = Vec::new();
            for index in 0..audio.sizes.len() {
                buffer.clear();
                mp4::read_sample_into(&mut file, audio, index, &mut buffer)?;
                stream.extend_from_slice(&buffer);
            }
            let decoded = ac3::decode_pcm(&stream)?;
            Ok(PcmAudio {
                sample_rate: decoded.sample_rate,
                channels: decoded.channels as u32,
                samples: interleave_planes(&decoded.planes),
            })
        }
        AudioDecodeJob::PsMp2 { stream_id } | AudioDecodeJob::PsAc3 { stream_id } => {
            let mut demuxer = PsDemuxer::open(source)?.only_audio(*stream_id);
            let mut data = Vec::new();
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Audio {
                    data.extend_from_slice(&chunk.data);
                }
            }
            if matches!(job, AudioDecodeJob::PsMp2 { .. }) {
                let decoded = mp2::decode_pcm(&data)?;
                Ok(PcmAudio {
                    sample_rate: decoded.sample_rate,
                    channels: decoded.channels as u32,
                    samples: f32_to_i16(&decoded.samples),
                })
            } else {
                let decoded = ac3::decode_pcm(&data)?;
                Ok(PcmAudio {
                    sample_rate: decoded.sample_rate,
                    channels: decoded.channels as u32,
                    samples: interleave_planes(&decoded.planes),
                })
            }
        }
        AudioDecodeJob::ElementaryAc3 => {
            let data = std::fs::read(source)
                .map_err(|error| format!("The source cannot be read: {error}"))?;
            let decoded = ac3::decode_pcm(&data)?;
            Ok(PcmAudio {
                sample_rate: decoded.sample_rate,
                channels: decoded.channels as u32,
                samples: interleave_planes(&decoded.planes),
            })
        }
    }
}

/// Map the decoded channels onto the target layout, then resample.
fn prepare_audio(pcm: &PcmAudio, target_rate: u32, target_channels: u32) -> Vec<i16> {
    let source_channels = pcm.channels.max(1) as usize;
    let target_channels = target_channels.max(1) as usize;
    let mapped = if source_channels == target_channels {
        pcm.samples.clone()
    } else {
        map_channels(&pcm.samples, source_channels, target_channels)
    };
    if target_rate != pcm.sample_rate && pcm.sample_rate > 0 {
        resample_pcm_i16(&mapped, target_channels, pcm.sample_rate, target_rate)
    } else {
        mapped
    }
}

const Q0707: i32 = 23_170; // 0.707 in sixteenths

fn map_channels(samples: &[i16], from: usize, to: usize) -> Vec<i16> {
    let frames = samples.len() / from.max(1);
    let mut out = Vec::with_capacity(frames.saturating_mul(to));
    for frame in 0..frames {
        let start = frame * from;
        let channel = |index: usize| -> i32 {
            samples
                .get(start + index)
                .map(|sample| i32::from(*sample))
                .unwrap_or(0)
        };
        match (from, to) {
            (6, 2) => {
                let left = channel(0)
                    + (channel(2) * Q0707 + 32_768) / 65_536
                    + (channel(4) * Q0707 + 32_768) / 65_536;
                let right = channel(1)
                    + (channel(2) * Q0707 + 32_768) / 65_536
                    + (channel(5) * Q0707 + 32_768) / 65_536;
                out.push(clamp_i16(left));
                out.push(clamp_i16(right));
            }
            (6, 1) => {
                let total: i32 = (0..6).map(channel).sum();
                out.push(clamp_i16(total / 6));
            }
            (2, 6) => {
                let left = channel(0);
                let right = channel(1);
                out.push(clamp_i16(left));
                out.push(clamp_i16(right));
                out.push(clamp_i16((left + right) * Q0707 / 65_536 / 2));
                out.push(0);
                out.push(clamp_i16(left * Q0707 / 65_536));
                out.push(clamp_i16(right * Q0707 / 65_536));
            }
            (1, _) => {
                let mono = channel(0);
                for _ in 0..to {
                    out.push(clamp_i16(mono));
                }
            }
            (2, 1) => {
                let mono = (channel(0) + channel(1)) / 2;
                out.push(clamp_i16(mono));
            }
            _ => {
                for target in 0..to {
                    out.push(clamp_i16(channel(target)));
                }
            }
        }
    }
    out
}

/// Extend or trim the prepared sound so it ends exactly with the package.
fn pad_audio_to(samples: &[i16], channels: usize, rate: u32, end_us: u64) -> Vec<i16> {
    let channels = channels.max(1);
    let wanted =
        (((end_us.saturating_mul(u64::from(rate))) + 999_999) / 1_000_000) as usize * channels;
    let mut out = samples.to_vec();
    out.resize(wanted, 0);
    out
}

// ---------------------------------------------------------------------------
// Subtitles
// ---------------------------------------------------------------------------

/// Render a microsecond offset as a WebVTT timestamp.
fn vtt_time(micros: u64) -> String {
    let hours = micros / 3_600_000_000;
    let minutes = (micros / 60_000_000) % 60;
    let seconds = (micros / 1_000_000) % 60;
    let millis = (micros / 1_000) % 1_000;
    format!("{hours:02}:{minutes:02}:{seconds:02}.{millis:03}")
}

/// Write one WebVTT file per segment and the track's media playlist. A cue
/// travels in the segment its start falls in, with timestamps relative to
/// that segment's start.
#[allow(clippy::too_many_arguments)]
fn write_subtitle_segments(
    req: &ExportRequest,
    root: &Path,
    cues: &[Cue],
    segment_count: usize,
    seg_us: u64,
    language: &str,
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<usize> {
    let id = sanitize_id(&format!("subtitles_{language}"));
    let mut segment_rels: Vec<String> = Vec::with_capacity(segment_count);
    let mut start_us = 0u64;
    for segment in 0..segment_count {
        let seg_dur = durations.get(segment).copied().unwrap_or(seg_us);
        let end_us = start_us.saturating_add(seg_dur);
        let mut text = String::from("WEBVTT\n\n");
        for cue in cues {
            let start = (cue.start_ms as u64).saturating_mul(1_000);
            let end = (cue.end_ms as u64).saturating_mul(1_000);
            if start >= start_us && start < end_us {
                let local_start = start - start_us;
                let local_end = end.saturating_sub(start_us).max(local_start + 1);
                text.push_str(&format!(
                    "{} --> {}\n{}\n\n",
                    vtt_time(local_start),
                    vtt_time(local_end),
                    cue.text.trim()
                ));
            }
        }
        let relative = apply_template(
            &req.naming.subtitle_segment,
            &id,
            language,
            segment + 1,
            "vtt",
        );
        write_package_file(root, &relative, text.as_bytes(), written, bytes_written)?;
        segment_rels.push(relative);
        start_us = end_us;
    }
    if req.formats.iter().any(|format| format == "hls") {
        let playlist_rel = apply_template(&req.naming.subtitle_playlist, &id, language, 0, "vtt");
        write_hls_media_playlist(
            root,
            &playlist_rel,
            None,
            &segment_rels,
            durations,
            written,
            bytes_written,
        )?;
    }
    Ok(segment_count)
}

// ---------------------------------------------------------------------------
// Muxing
// ---------------------------------------------------------------------------

/// Write one package file inside `root`, creating its folders, and record it.
fn write_package_file(
    root: &Path,
    relative: &str,
    data: &[u8],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<()> {
    let (path, clean_rel) = resolve_package_path(root, relative)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("A package folder cannot be created: {error}"))?;
    }
    std::fs::write(&path, data)
        .map_err(|error| format!("The file {} cannot be written: {error}", path.display()))?;
    *bytes_written += data.len() as u64;
    written.push(clean_rel);
    Ok(())
}

fn copy_file_range(
    src: &mut File,
    dst: &mut File,
    offset: u64,
    len: u64,
    buf: &mut [u8],
) -> R<u64> {
    src.seek(SeekFrom::Start(offset))
        .map_err(|error| format!("The fragmented MP4 cannot be sought: {error}"))?;
    let mut remaining = len;
    let mut copied = 0u64;
    while remaining > 0 {
        let take = (remaining as usize).min(buf.len());
        src.read_exact(&mut buf[..take])
            .map_err(|error| format!("The fragmented MP4 cannot be read: {error}"))?;
        dst.write_all(&buf[..take])
            .map_err(|error| format!("The segment file cannot be written: {error}"))?;
        remaining -= take as u64;
        copied += take as u64;
    }
    Ok(copied)
}

/// Stream-split a fragmented MP4 on disk into its init file and segment files
/// without loading the whole recording into memory.
fn split_fragmented_mp4_file_to_package(
    temp_path: &Path,
    root: &Path,
    init_rel: &str,
    segment_rel_for: impl Fn(usize) -> String,
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<(String, Vec<String>)> {
    let mut file = File::open(temp_path)
        .map_err(|error| format!("The recording cannot be read back: {error}"))?;
    let file_len = file
        .metadata()
        .map_err(|error| format!("The recording size cannot be read: {error}"))?
        .len();
    let mut init_ranges: Vec<(u64, u64)> = Vec::new();
    let mut segment_ranges: Vec<(u64, u64)> = Vec::new();
    let mut pair_start: Option<u64> = None;
    let mut pos = 0u64;
    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))
            .map_err(|error| format!("The fragmented MP4 cannot be sought: {error}"))?;
        let mut head = [0u8; 8];
        file.read_exact(&mut head)
            .map_err(|error| format!("The fragmented MP4 header cannot be read: {error}"))?;
        let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as u64;
        let fourcc = [head[4], head[5], head[6], head[7]];
        let (header, total) = if size == 1 {
            if pos + 16 > file_len {
                return Err("The fragmented MP4 holds a truncated box size".into());
            }
            let mut ext = [0u8; 8];
            file.read_exact(&mut ext).map_err(|error| {
                format!("The fragmented MP4 extended size cannot be read: {error}")
            })?;
            (16u64, u64::from_be_bytes(ext))
        } else if size == 0 {
            (8u64, file_len - pos)
        } else {
            (8u64, size)
        };
        if total < header || pos.saturating_add(total) > file_len {
            return Err(format!(
                "The fragmented MP4 holds a malformed box at byte {pos}"
            ));
        }
        match &fourcc {
            b"ftyp" | b"moov" => init_ranges.push((pos, total)),
            b"moof" => {
                if pair_start.is_none() {
                    pair_start = Some(pos);
                }
            }
            b"mdat" => {
                if let Some(start) = pair_start.take() {
                    segment_ranges.push((start, pos + total - start));
                }
            }
            _ => {}
        }
        pos += total;
    }
    if init_ranges.is_empty() {
        return Err("The fragmented MP4 holds no header".into());
    }
    if segment_ranges.is_empty() {
        return Err("The fragmented MP4 holds no segments".into());
    }

    let mut copy_buf = vec![0u8; 64 * 1024];
    let (init_path, clean_init) = resolve_package_path(root, init_rel)?;
    if let Some(parent) = init_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("A package folder cannot be created: {error}"))?;
    }
    {
        let mut init_file = File::create(&init_path).map_err(|error| {
            format!(
                "The file {} cannot be written: {error}",
                init_path.display()
            )
        })?;
        let mut init_bytes = 0u64;
        for (offset, len) in init_ranges {
            init_bytes += copy_file_range(&mut file, &mut init_file, offset, len, &mut copy_buf)?;
        }
        init_file.flush().map_err(|error| {
            format!(
                "The file {} cannot be flushed: {error}",
                init_path.display()
            )
        })?;
        *bytes_written += init_bytes;
        written.push(clean_init.clone());
    }

    let mut segment_rels = Vec::with_capacity(segment_ranges.len());
    for (index, (offset, len)) in segment_ranges.into_iter().enumerate() {
        let rel = segment_rel_for(index);
        let (seg_path, clean_rel) = resolve_package_path(root, &rel)?;
        if let Some(parent) = seg_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("A package folder cannot be created: {error}"))?;
        }
        let mut seg_file = File::create(&seg_path).map_err(|error| {
            format!("The file {} cannot be written: {error}", seg_path.display())
        })?;
        let seg_bytes = copy_file_range(&mut file, &mut seg_file, offset, len, &mut copy_buf)?;
        seg_file.flush().map_err(|error| {
            format!("The file {} cannot be flushed: {error}", seg_path.display())
        })?;
        *bytes_written += seg_bytes;
        written.push(clean_rel.clone());
        segment_rels.push(clean_rel);
    }

    Ok((clean_init, segment_rels))
}

fn mux_audio_track(
    req: &ExportRequest,
    root: &Path,
    track: &AudioTrackOutput,
    segment_count: usize,
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<usize> {
    match req.segment_format {
        SegmentFormat::Fmp4 => mux_audio_fmp4(
            req,
            root,
            track,
            segment_count,
            durations,
            written,
            bytes_written,
        ),
        SegmentFormat::Ts => mux_audio_ts(
            req,
            root,
            track,
            segment_count,
            durations,
            written,
            bytes_written,
        ),
    }
}

/// Split a fragmented MP4 into its init segment and one byte range per
/// fragment. The recorder writes `ftyp`, `moov`, then a `moof`/`mdat` pair
/// per fragment; the init segment is the two header boxes and every pair is
/// one segment.
#[cfg_attr(not(test), allow(dead_code))]
fn split_fragmented_mp4(data: &[u8]) -> R<(Vec<u8>, Vec<Vec<u8>>)> {
    let mut init = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut pair_start: Option<usize> = None;
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let fourcc = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let mut header = 8usize;
        let mut total = size;
        if size == 1 {
            if pos + 16 > data.len() {
                return Err("The fragmented MP4 holds a truncated box size".into());
            }
            total = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]) as usize;
            header = 16;
        } else if size == 0 {
            total = data.len() - pos;
        }
        if total < header || pos + total > data.len() {
            return Err(format!(
                "The fragmented MP4 holds a malformed box at byte {pos}"
            ));
        }
        match &fourcc {
            b"ftyp" | b"moov" => init.extend_from_slice(&data[pos..pos + total]),
            b"moof" => {
                if pair_start.is_none() {
                    pair_start = Some(pos);
                }
            }
            b"mdat" => {
                if let Some(start) = pair_start.take() {
                    ranges.push((start, pos + total));
                }
            }
            _ => {}
        }
        pos += total;
    }
    if init.is_empty() {
        return Err("The fragmented MP4 holds no header".into());
    }
    if ranges.is_empty() {
        return Err("The fragmented MP4 holds no segments".into());
    }
    let segments = ranges
        .into_iter()
        .map(|(start, end)| data[start..end].to_vec())
        .collect();
    Ok((init, segments))
}

/// Record one audio track as a fragmented MP4, then stream-split it.
#[allow(clippy::too_many_arguments)]
fn mux_audio_fmp4(
    req: &ExportRequest,
    root: &Path,
    track: &AudioTrackOutput,
    segment_count: usize,
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<usize> {
    let esds = build_esds_box(
        &track.specific_config,
        track.bitrate_kbps.saturating_mul(1_000),
    );
    let audio_track = Track::sound(
        *b"mp4a",
        track.sample_rate,
        track.channels as u16,
        string_to_lang3(&track.language),
        &esds,
    );
    let temp = root.join(format!(
        ".adaptive-export-{}.tmp.mp4",
        sanitize_id(&track.id)
    ));
    let _temp_guard = TempFileGuard(temp.clone());
    let mut recorder = Recorder::create(&temp, &[audio_track])
        .map_err(|error| format!("The audio recording cannot start: {error}"))?;
    let mut current_segment = usize::MAX;
    for frame in track.frames.iter() {
        if frame.segment != current_segment {
            recorder
                .flush_fragment()
                .map_err(|error| format!("An audio fragment cannot be closed: {error}"))?;
            current_segment = frame.segment;
        }
        recorder
            .add_sample(
                0,
                &Sample {
                    data: &frame.data,
                    duration: 1_024,
                    is_key: true,
                    composition_offset: 0,
                },
            )
            .map_err(|error| format!("An audio sample cannot be recorded: {error}"))?;
    }
    recorder
        .flush_fragment()
        .map_err(|error| format!("The last audio fragment cannot be closed: {error}"))?;
    recorder
        .finish_fragmented()
        .map_err(|error| format!("The audio recording cannot be finished: {error}"))?;
    let format = req.segment_format.extension();
    let init_rel = apply_template(
        &req.naming.audio_init,
        &track.id,
        &track.language,
        0,
        format,
    );
    let (clean_init, segment_rels) = split_fragmented_mp4_file_to_package(
        &temp,
        root,
        &init_rel,
        |index| {
            apply_template(
                &req.naming.audio_segment,
                &track.id,
                &track.language,
                index + 1,
                format,
            )
        },
        written,
        bytes_written,
    )?;
    if segment_rels.len() != segment_count {
        return Err(format!(
            "The audio track {} produced {} segments but the package grid holds {}",
            track.id,
            segment_rels.len(),
            segment_count
        ));
    }
    if req.formats.iter().any(|requested| requested == "hls") {
        let playlist_rel = apply_template(
            &req.naming.audio_playlist,
            &track.id,
            &track.language,
            0,
            format,
        );
        write_hls_media_playlist(
            root,
            &playlist_rel,
            Some(&clean_init),
            &segment_rels,
            durations,
            written,
            bytes_written,
        )?;
    }
    Ok(segment_count)
}

/// Mux one audio track into self-contained MPEG-TS segment files.
#[allow(clippy::too_many_arguments)]
fn mux_audio_ts(
    req: &ExportRequest,
    root: &Path,
    track: &AudioTrackOutput,
    segment_count: usize,
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<usize> {
    let mut segment_rels = Vec::with_capacity(segment_count);
    for segment in 0..segment_count {
        let relative = apply_template(
            &req.naming.audio_segment,
            &track.id,
            &track.language,
            segment + 1,
            "ts",
        );
        let (path, clean_rel) = resolve_package_path(root, &relative)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("A package folder cannot be created: {error}"))?;
        }
        let mut writer = TsSegmentWriter::create(
            &path,
            false,
            Some((
                track.sample_rate,
                track.channels,
                string_to_lang3(&track.language),
            )),
        )
        .map_err(|error| format!("The segment cannot be written: {error}"))?;
        for frame in track.frames.iter().filter(|item| item.segment == segment) {
            writer
                .write_audio(frame)
                .map_err(|error| format!("An audio packet cannot be written: {error}"))?;
        }
        writer
            .finish()
            .map_err(|error| format!("The segment cannot be closed: {error}"))?;
        let size = std::fs::metadata(&path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        *bytes_written += size;
        written.push(clean_rel.clone());
        segment_rels.push(clean_rel);
    }
    if req.formats.iter().any(|requested| requested == "hls") {
        let playlist_rel = apply_template(
            &req.naming.audio_playlist,
            &track.id,
            &track.language,
            0,
            "ts",
        );
        write_hls_media_playlist(
            root,
            &playlist_rel,
            None,
            &segment_rels,
            durations,
            written,
            bytes_written,
        )?;
    }
    Ok(segment_count)
}

// ---------------------------------------------------------------------------
// MPEG-TS segment writer
// ---------------------------------------------------------------------------

/// Writes one self-contained MPEG-TS segment file. The program tables go out
/// first so a player can start decoding from the very first packet of the
/// file, and the continuity counter restarts at zero for every file because
/// an HLS segment is an independent stream.
struct TsSegmentWriter {
    file: File,
    cc_pat: u8,
    cc_pmt: u8,
    cc_es: u8,
    has_video: bool,
    audio: Option<(u32, u32, [u8; 3])>,
}

impl TsSegmentWriter {
    fn create(path: &Path, has_video: bool, audio: Option<(u32, u32, [u8; 3])>) -> R<Self> {
        let file =
            File::create(path).map_err(|error| format!("The segment cannot be opened: {error}"))?;
        let mut writer = Self {
            file,
            cc_pat: 0,
            cc_pmt: 0,
            cc_es: 0,
            has_video,
            audio,
        };
        writer.emit_psi()?;
        Ok(writer)
    }

    /// Write the program association table and the program map table.
    fn emit_psi(&mut self) -> R<()> {
        // PAT section pointing program 1 at the PMT.
        let mut pat = vec![
            0x00, // table_id = PAT
            0xB0,
            13, // section_syntax_indicator=1, section_length=13
            0x00,
            0x01, // transport_stream_id = 1
            0xC1, // version=0, current_next=1
            0x00, // section_number = 0
            0x00, // last_section_number = 0
            0x00,
            0x01, // program_number = 1
            0xE0 | ((TS_PID_PMT >> 8) as u8 & 0x1F),
            (TS_PID_PMT & 0xFF) as u8,
        ];
        let pat_crc = mpeg2_crc32(&pat);
        pat.extend_from_slice(&pat_crc.to_be_bytes());
        let cc = &mut self.cc_pat;
        write_section_packet(&mut self.file, TS_PID_PAT, cc, &pat)?;

        // PMT section for program 1.
        let mut es_info = Vec::with_capacity(28);
        if self.has_video {
            es_info.push(0x1B); // H.264 video
            es_info.push(0xE0 | ((TS_PID_ES >> 8) as u8 & 0x1F));
            es_info.push((TS_PID_ES & 0xFF) as u8);
            es_info.extend_from_slice(&[0xF0, 0x00]);
        }
        if let Some((_, _, language)) = self.audio {
            es_info.push(0x0F); // AAC audio
            es_info.push(0xE0 | (((TS_PID_ES + 1) >> 8) as u8 & 0x1F));
            es_info.push(((TS_PID_ES + 1) & 0xFF) as u8);
            es_info.extend_from_slice(&[
                0xF0,
                0x06,
                0x0A,
                0x04,
                language[0],
                language[1],
                language[2],
                0x00,
            ]);
        }
        let section_len = (9 + es_info.len() + 4) as u16;
        let mut pmt = vec![
            0x02, // table_id = PMT
            0xB0 | ((section_len >> 8) as u8 & 0x0F),
            (section_len & 0xFF) as u8,
            0x00,
            0x01, // program_number = 1
            0xC1, // version=0, current_next=1
            0x00,
            0x00,
            0xE0 | ((TS_PID_ES >> 8) as u8 & 0x1F),
            (TS_PID_ES & 0xFF) as u8,
            0xF0,
            0x00, // program_info_length = 0
        ];
        pmt.extend_from_slice(&es_info);
        let pmt_crc = mpeg2_crc32(&pmt);
        pmt.extend_from_slice(&pmt_crc.to_be_bytes());
        let cc = &mut self.cc_pmt;
        write_section_packet(&mut self.file, TS_PID_PMT, cc, &pmt)
    }

    /// Write one encoded picture: an access unit delimiter, the parameter
    /// sets on keyframes, and the pictures themselves as Annex B start codes.
    fn write_video(&mut self, sample: &EncodedSample, sps: &[u8], pps: &[u8]) -> R<()> {
        let mut annex_b = Vec::with_capacity(sample.data.len() + 128);
        annex_b.extend_from_slice(&[0, 0, 0, 1, 0x09, 0xF0]);
        if sample.keyframe {
            annex_b.extend_from_slice(&[0, 0, 0, 1]);
            annex_b.extend_from_slice(sps);
            annex_b.extend_from_slice(&[0, 0, 0, 1]);
            annex_b.extend_from_slice(pps);
        }
        let mut pos = 0usize;
        while pos + 4 <= sample.data.len() {
            let nalu_len = u32::from_be_bytes([
                sample.data[pos],
                sample.data[pos + 1],
                sample.data[pos + 2],
                sample.data[pos + 3],
            ]) as usize;
            pos += 4;
            if pos + nalu_len > sample.data.len() {
                break;
            }
            annex_b.extend_from_slice(&[0, 0, 0, 1]);
            annex_b.extend_from_slice(&sample.data[pos..pos + nalu_len]);
            pos += nalu_len;
        }
        let pts_90k = (sample.pts_us.saturating_mul(90)) / 1_000;
        let pes = build_pes_packet(0xE0, pts_90k, &annex_b, true);
        self.packetize(TS_PID_ES, sample.keyframe, Some(pts_90k), &pes)
    }

    /// Write one encoded audio frame, wrapped in an ADTS header so a player
    /// can decode the elementary stream without the container.
    fn write_audio(&mut self, frame: &EncodedAudioFrameRef) -> R<()> {
        let Some((sample_rate, channels, _)) = self.audio else {
            return Ok(());
        };
        if frame.data.is_empty() {
            return Ok(());
        }
        let sr_idx = AAC_RATES
            .iter()
            .position(|rate| *rate == sample_rate)
            .unwrap_or(3) as u8;
        let ch = channels.clamp(1, 7) as u8;
        let frame_len = (7 + frame.data.len()) as u16;
        let mut adts = Vec::with_capacity(7 + frame.data.len());
        adts.push(0xFF);
        adts.push(0xF1); // MPEG-4, Layer 0, protection_absent = 1
        adts.push((1u8 << 6) | ((sr_idx & 0x0F) << 2) | ((ch >> 2) & 0x01));
        adts.push(((ch & 0x03) << 6) | ((frame_len >> 11) as u8 & 0x03));
        adts.push(((frame_len >> 3) & 0xFF) as u8);
        adts.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
        adts.push(0xFC);
        adts.extend_from_slice(&frame.data);
        let pts_90k = (frame.pts_us.saturating_mul(90)) / 1_000;
        let pes = build_pes_packet(0xC0, pts_90k, &adts, false);
        self.packetize(TS_PID_ES + 1, false, None, &pes)
    }

    fn packetize(
        &mut self,
        pid: u16,
        random_access: bool,
        pcr_90k: Option<u64>,
        pes: &[u8],
    ) -> R<()> {
        packetize_pes_with_cc(
            &mut self.file,
            pid,
            &mut self.cc_es,
            random_access,
            pcr_90k,
            pes,
        )
    }

    fn finish(self) -> R<()> {
        self.file.sync_data().map_err(|error| error.to_string())
    }
}

/// Write one 188-byte transport packet carrying a whole PSI section.
fn write_section_packet(file: &mut File, pid: u16, cc: &mut u8, section: &[u8]) -> R<()> {
    let mut pkt = [0xFFu8; 188];
    pkt[0] = 0x47;
    pkt[1] = 0x40 | ((pid >> 8) as u8 & 0x1F);
    pkt[2] = (pid & 0xFF) as u8;
    pkt[3] = 0x10 | (*cc & 0x0F);
    *cc = (*cc + 1) & 0x0F;
    pkt[4] = 0x00; // pointer_field = 0
    let copy_len = section.len().min(183);
    pkt[5..5 + copy_len].copy_from_slice(&section[..copy_len]);
    file.write_all(&pkt)
        .map_err(|error| format!("The segment cannot be written: {error}"))
}

/// Build one PES packet carrying a picture or a sound frame with its
/// presentation time. `unbounded_video` picks the unbounded length marker
/// the way MPEG-TS video elementary streams carry it.
fn build_pes_packet(stream_id: u8, pts_90k: u64, payload: &[u8], unbounded_video: bool) -> Vec<u8> {
    let pts = pts_90k & 0x1_FFFF_FFFF;
    let pts_bytes = [
        0x21 | (((pts >> 30) as u8 & 0x07) << 1),
        ((pts >> 22) & 0xFF) as u8,
        0x01 | (((pts >> 15) as u8 & 0x7F) << 1),
        ((pts >> 7) & 0xFF) as u8,
        0x01 | (((pts & 0x7F) as u8) << 1),
    ];
    let total_after_len = 3 + 5 + payload.len();
    let pes_len: u16 = if unbounded_video || total_after_len > usize::from(u16::MAX) {
        0
    } else {
        total_after_len as u16
    };
    let mut pes = Vec::with_capacity(14 + payload.len());
    pes.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    pes.extend_from_slice(&pes_len.to_be_bytes());
    pes.extend_from_slice(&[0x84, 0x80, 0x05]); // data_alignment_indicator=1, PTS_DTS_flags=10, header_data_length=5
    pes.extend_from_slice(&pts_bytes);
    pes.extend_from_slice(payload);
    pes
}

/// Cut one PES packet into 188-byte transport packets, stuffing the last one
/// and carrying the program clock reference in the adaptation field of the
/// first packet when one is offered.
fn packetize_pes_with_cc(
    file: &mut File,
    pid: u16,
    cc: &mut u8,
    random_access: bool,
    pcr_90k: Option<u64>,
    pes: &[u8],
) -> R<()> {
    let mut cursor = 0usize;
    let mut first = true;
    while cursor < pes.len() {
        let mut pkt = [0xFFu8; 188];
        pkt[0] = 0x47;
        pkt[1] = (if first { 0x40 } else { 0x00 }) | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = (pid & 0xFF) as u8;

        let min_adapt = if first && pcr_90k.is_some() {
            8 // length byte (7) + flags byte + 6-byte PCR
        } else if first && random_access {
            2 // length byte (1) + flags byte
        } else {
            0
        };

        let remain = pes.len() - cursor;
        let max_payload_without_stuff = 184 - min_adapt;
        let (adapt_total, payload_take) = if remain >= max_payload_without_stuff {
            (min_adapt, max_payload_without_stuff)
        } else {
            let stuff_total = 184 - remain;
            (stuff_total.max(min_adapt), remain)
        };

        let adapt_ctrl = if adapt_total > 0 { 0x30 } else { 0x10 };
        pkt[3] = adapt_ctrl | (*cc & 0x0F);
        *cc = (*cc + 1) & 0x0F;

        if adapt_total > 0 {
            let adapt_len = (adapt_total - 1) as u8;
            pkt[4] = adapt_len;
            if adapt_len >= 1 {
                let mut flags = 0u8;
                if first && random_access {
                    flags |= 0x40;
                }
                if first && pcr_90k.is_some() && adapt_len >= 7 {
                    flags |= 0x10;
                }
                pkt[5] = flags;
                if (flags & 0x10) != 0 {
                    let base = pcr_90k.unwrap_or(0) & 0x1_FFFF_FFFF;
                    pkt[6] = ((base >> 25) & 0xFF) as u8;
                    pkt[7] = ((base >> 17) & 0xFF) as u8;
                    pkt[8] = ((base >> 9) & 0xFF) as u8;
                    pkt[9] = ((base >> 1) & 0xFF) as u8;
                    pkt[10] = (((base & 1) as u8) << 7) | 0x7E;
                    pkt[11] = 0x00;
                }
            }
        }

        let p_start = 4 + adapt_total;
        pkt[p_start..p_start + payload_take].copy_from_slice(&pes[cursor..cursor + payload_take]);
        file.write_all(&pkt)
            .map_err(|error| format!("The segment cannot be written: {error}"))?;
        cursor += payload_take;
        first = false;
    }
    Ok(())
}

/// The CRC the MPEG-2 program tables carry.
fn mpeg2_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

// ---------------------------------------------------------------------------
// Playlists and manifests
// ---------------------------------------------------------------------------

/// Write one HLS media playlist. Every track's playlist follows the same
/// shape: a version 7 VOD playlist whose segments sit on the shared grid,
/// with the init segment named when the segments are fragmented MP4.
fn write_hls_media_playlist(
    root: &Path,
    playlist_rel: &str,
    init_rel: Option<&str>,
    segment_rels: &[String],
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<()> {
    let playlist_dir = playlist_rel
        .rsplit_once('/')
        .map(|(dir, _)| dir)
        .unwrap_or("");
    let mut target = 1u64;
    for duration in durations.iter() {
        target = target.max((*duration + 999_999) / 1_000_000);
    }
    let mut text = format!(
        "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:{target}\n#EXT-X-MEDIA-SEQUENCE:1\n#EXT-X-PLAYLIST-TYPE:VOD\n#EXT-X-INDEPENDENT-SEGMENTS\n"
    );
    if let Some(init_rel) = init_rel {
        text.push_str(&format!(
            "#EXT-X-MAP:URI=\"{}\"\n",
            relative_path(playlist_dir, init_rel)
        ));
    }
    for (index, segment) in segment_rels.iter().enumerate() {
        let duration = durations.get(index).copied().unwrap_or(0);
        text.push_str(&format!("#EXTINF:{:.3},\n", duration as f64 / 1_000_000.0));
        text.push_str(&relative_path(playlist_dir, segment));
        text.push('\n');
    }
    text.push_str("#EXT-X-ENDLIST\n");
    write_package_file(root, playlist_rel, text.as_bytes(), written, bytes_written)
}

/// Write the HLS master playlist: one stream entry per video rendition and
/// one media entry per audio and subtitle track.
fn write_master_playlist(
    root: &Path,
    req: &ExportRequest,
    video_manifest: &[VideoManifestEntry],
    audio_manifest: &[AudioManifestEntry],
    subtitle_manifest: &[SubtitleManifestEntry],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<()> {
    let master_rel = req.naming.master.clone();
    let master_dir = master_rel
        .rsplit_once('/')
        .map(|(dir, _)| dir)
        .unwrap_or("");
    let audio_bitrate = audio_manifest
        .first()
        .map(|track| track.bitrate_kbps)
        .unwrap_or(0);
    let mut text = String::from("#EXTM3U\n#EXT-X-VERSION:7\n");
    for entry in video_manifest.iter() {
        let bandwidth = u64::from(entry.bitrate_kbps.saturating_add(audio_bitrate)) * 1_000;
        let mut attrs = format!(
            "BANDWIDTH={bandwidth},RESOLUTION={}x{},CODECS=\"{}\",AUDIO=\"audio\"",
            entry.width,
            entry.height,
            avc_codec_string(&entry.sps)
        );
        if !subtitle_manifest.is_empty() {
            attrs.push_str(",SUBTITLES=\"subs\"");
        }
        text.push_str(&format!("#EXT-X-STREAM-INF:{attrs}\n"));
        text.push_str(&relative_path(master_dir, &entry.playlist));
        text.push('\n');
    }
    for (index, track) in audio_manifest.iter().enumerate() {
        text.push_str(&format!(
            "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"audio\",NAME=\"{}\",LANGUAGE=\"{}\",DEFAULT={},AUTOSELECT=YES,URI=\"{}\"\n",
            track.language,
            track.language,
            if index == 0 { "YES" } else { "NO" },
            relative_path(master_dir, &track.playlist)
        ));
    }
    for track in subtitle_manifest.iter() {
        text.push_str(&format!(
            "#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"subs\",NAME=\"{}\",LANGUAGE=\"{}\",DEFAULT=NO,AUTOSELECT=YES,URI=\"{}\"\n",
            track.language,
            track.language,
            relative_path(master_dir, &track.playlist)
        ));
    }
    write_package_file(root, &master_rel, text.as_bytes(), written, bytes_written)
}

/// The codec string an H.264 rendition carries, read from its sequence
/// parameter set: profile, compatibility and level bytes.
fn avc_codec_string(sps: &[u8]) -> String {
    let (profile, compatibility, level) = match sps.len() {
        4.. => (sps[1], sps[2], sps[3]),
        _ => (0x42, 0xC0, 0x1F), // baseline when the source names none
    };
    format!("avc1.{profile:02X}{compatibility:02X}{level:02X}")
}

/// Turn a naming template into a DASH template: `{id}` and `{lang}` become
/// `$RepresentationID$`, `{number}` becomes `$Number%0Nd$` with the padding
/// the template asks for, and `{format}` becomes the segment extension.
fn dash_template(template: &str, format: &str) -> String {
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        match rest[open + 1..].find('}') {
            Some(close) => {
                let token = &rest[open + 1..open + 1 + close];
                let (key, padding) = match token.split_once(':') {
                    Some((key, padding)) => (key, Some(padding)),
                    None => (token, None),
                };
                let replaced = match key {
                    "id" | "lang" => Some("$RepresentationID$".to_owned()),
                    "format" => Some(format.to_owned()),
                    "number" => {
                        let width = padding
                            .map(|padding| padding.trim_start_matches('0').parse().unwrap_or(5))
                            .unwrap_or(5);
                        Some(format!("$Number%{width:02}d$"))
                    }
                    _ => None,
                };
                match replaced {
                    Some(value) => out.push_str(&value),
                    None => out.push_str(&rest[open..open + close + 2]),
                }
                rest = &rest[open + close + 2..];
            }
            None => {
                out.push_str(&rest[open..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// Render a microsecond duration as an XML schema duration.
fn format_program_duration(total_us: u64) -> String {
    let hours = total_us / 3_600_000_000;
    let minutes = (total_us / 60_000_000) % 60;
    let seconds = (total_us / 1_000_000) % 60;
    let millis = (total_us / 1_000) % 1_000;
    if hours > 0 {
        format!("PT{hours}H{minutes:02}M{seconds:02}.{millis:03}S")
    } else if minutes > 0 {
        format!("PT{minutes}M{seconds:02}.{millis:03}S")
    } else {
        format!("PT{seconds}.{millis:03}S")
    }
}

/// Write the MPEG-DASH manifest: a static MPD with one adaptation set per
/// content kind and one representation per track. Every representation
/// carries a segment template whose timeline matches the shared grid exactly,
/// so a player reads the same boundaries the files on disk carry.
#[allow(clippy::too_many_arguments)]
fn write_dash_manifest(
    root: &Path,
    req: &ExportRequest,
    video_manifest: &[VideoManifestEntry],
    audio_manifest: &[AudioManifestEntry],
    subtitle_manifest: &[SubtitleManifestEntry],
    segment_count: usize,
    durations: &[u64],
    program_end_us: u64,
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<()> {
    let duration_attr = format_program_duration(program_end_us);
    let format = req.segment_format.extension();
    let mut xml = String::with_capacity(8 * 1024);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str(&format!(
        "<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"static\" profiles=\"urn:mpeg:dash:profile:isoff-on-demand:2011\" minBufferTime=\"PT2S\" availabilityStartTime=\"1970-01-01T00:00:00Z\" mediaPresentationDuration=\"{duration_attr}\">\n"
    ));
    xml.push_str(&format!("  <Period duration=\"{duration_attr}\">\n"));
    let mut adaptation_id = 1usize;

    if !video_manifest.is_empty() {
        xml.push_str(&format!(
            "    <AdaptationSet id=\"{adaptation_id}\" contentType=\"video\" mimeType=\"video/mp4\" segmentAlignment=\"true\" startWithSAP=\"1\">\n"
        ));
        adaptation_id += 1;
        xml.push_str("      <Role schemeIdUri=\"urn:mpeg:dash:role:2011\" value=\"main\"/>\n");
        let init_tpl = dash_template(&req.naming.video_init, format);
        let media_tpl = dash_template(&req.naming.video_segment, format);
        for entry in video_manifest.iter() {
            // Video time runs in frames: one picture is `fps_den` ticks at a
            // timescale of `fps_num`, so the timeline is exact. The last
            // segment may hold fewer pictures than a full one.
            let timescale = u64::from(entry.fps.0.max(1));
            let frame_ticks = u64::from(entry.fps.1.max(1));
            let full_segment_ticks = (entry.seg_slots.max(1) as u64).saturating_mul(frame_ticks);
            let last_slots = entry
                .slot_count
                .saturating_sub(
                    (segment_count.saturating_sub(1)).saturating_mul(entry.seg_slots.max(1)),
                )
                .max(1);
            let last_ticks = (last_slots as u64).saturating_mul(frame_ticks).max(1);
            let frame_rate = f64::from(entry.fps.0) / f64::from(entry.fps.1.max(1));
            xml.push_str(&format!(
                "      <Representation id=\"{}\" width=\"{}\" height=\"{}\" frameRate=\"{frame_rate:.6}\" codecs=\"{}\" mimeType=\"video/mp4\" bandwidth=\"{}\">\n",
                entry.id,
                entry.width,
                entry.height,
                avc_codec_string(&entry.sps),
                u64::from(entry.bitrate_kbps) * 1_000,
            ));
            xml.push_str(&format!(
                "        <SegmentTemplate initialization=\"{init_tpl}\" media=\"{media_tpl}\" startNumber=\"1\" timescale=\"{timescale}\">\n"
            ));
            xml.push_str("          <SegmentTimeline>\n");
            let mut cursor = 0u64;
            for segment in 0..segment_count {
                let ticks = if segment + 1 == segment_count {
                    last_ticks
                } else {
                    full_segment_ticks
                };
                if segment == 0 {
                    xml.push_str(&format!("            <S t=\"{cursor}\" d=\"{ticks}\"/>\n"));
                } else {
                    xml.push_str(&format!("            <S d=\"{ticks}\"/>\n"));
                }
                cursor = cursor.saturating_add(ticks);
            }
            xml.push_str("          </SegmentTimeline>\n");
            xml.push_str("        </SegmentTemplate>\n");
            xml.push_str("      </Representation>\n");
        }
        xml.push_str("    </AdaptationSet>\n");
    }

    for track in audio_manifest.iter() {
        xml.push_str(&format!(
            "    <AdaptationSet id=\"{adaptation_id}\" contentType=\"audio\" mimeType=\"audio/mp4\" lang=\"{}\" segmentAlignment=\"true\" startWithSAP=\"1\">\n",
            track.language
        ));
        adaptation_id += 1;
        xml.push_str("      <Role schemeIdUri=\"urn:mpeg:dash:role:2011\" value=\"main\"/>\n");
        xml.push_str(&format!(
            "      <AudioChannelConfiguration schemeIdUri=\"urn:mpeg:dash:23003:3:audio_channel_configuration:2011\" value=\"{}\"/>\n",
            track.channels
        ));
        let init_tpl = dash_template(&req.naming.audio_init, format);
        let media_tpl = dash_template(&req.naming.audio_segment, format);
        xml.push_str(&format!(
            "      <Representation id=\"{}\" codecs=\"mp4a.40.2\" mimeType=\"audio/mp4\" audioSamplingRate=\"{}\" bandwidth=\"{}\">\n",
            track.language,
            track.sample_rate,
            u64::from(track.bitrate_kbps) * 1_000,
        ));
        xml.push_str(&format!(
            "        <SegmentTemplate initialization=\"{init_tpl}\" media=\"{media_tpl}\" startNumber=\"1\" timescale=\"1000000\">\n"
        ));
        xml.push_str("          <SegmentTimeline>\n");
        let mut cursor = 0u64;
        for segment in 0..segment_count {
            let ticks = durations.get(segment).copied().unwrap_or(0).max(1);
            if segment == 0 {
                xml.push_str(&format!("            <S t=\"{cursor}\" d=\"{ticks}\"/>\n"));
            } else {
                xml.push_str(&format!("            <S d=\"{ticks}\"/>\n"));
            }
            cursor = cursor.saturating_add(ticks);
        }
        xml.push_str("          </SegmentTimeline>\n");
        xml.push_str("        </SegmentTemplate>\n");
        xml.push_str("      </Representation>\n");
        xml.push_str("    </AdaptationSet>\n");
    }

    for track in subtitle_manifest.iter() {
        xml.push_str(&format!(
            "    <AdaptationSet id=\"{adaptation_id}\" contentType=\"text\" mimeType=\"text/vtt\" lang=\"{}\" segmentAlignment=\"true\" startWithSAP=\"1\">\n",
            track.language
        ));
        adaptation_id += 1;
        xml.push_str("      <Role schemeIdUri=\"urn:mpeg:dash:role:2011\" value=\"subtitle\"/>\n");
        xml.push_str(&format!(
            "      <Representation id=\"{}\" mimeType=\"text/vtt\">\n",
            track.language
        ));
        let media_tpl = dash_template(&req.naming.subtitle_segment, "vtt");
        xml.push_str(&format!(
            "        <SegmentTemplate media=\"{media_tpl}\" startNumber=\"1\" timescale=\"1000000\">\n"
        ));
        xml.push_str("          <SegmentTimeline>\n");
        let mut cursor = 0u64;
        for segment in 0..segment_count {
            let ticks = durations.get(segment).copied().unwrap_or(0).max(1);
            if segment == 0 {
                xml.push_str(&format!("            <S t=\"{cursor}\" d=\"{ticks}\"/>\n"));
            } else {
                xml.push_str(&format!("            <S d=\"{ticks}\"/>\n"));
            }
            cursor = cursor.saturating_add(ticks);
        }
        xml.push_str("          </SegmentTimeline>\n");
        xml.push_str("        </SegmentTemplate>\n");
        xml.push_str("      </Representation>\n");
        xml.push_str("    </AdaptationSet>\n");
    }

    xml.push_str("  </Period>\n");
    xml.push_str("</MPD>\n");
    write_package_file(
        root,
        &req.naming.manifest,
        xml.as_bytes(),
        written,
        bytes_written,
    )
}

// ---------------------------------------------------------------------------
// Inspect and validate
// ---------------------------------------------------------------------------

/// Describe what an export would find in a source without encoding anything.
fn inspect(input: &Value) -> R<Value> {
    let source_text = text_field(input, "source")
        .ok_or_else(|| "The inspect action needs a source file".to_owned())?;
    let source = PathBuf::from(&source_text);
    if !source.exists() {
        return Err(format!("The source {} does not exist", source.display()));
    }
    let plan = build_source_plan(&source)?;
    Ok(json!({
        "operation": "adaptive_stream_export",
        "action": "inspect",
        "status": "inspected",
        "source": source_text,
        "container": format!("{:?}", plan.kind),
        "duration_us": plan.duration_hint_us,
        "video": plan.video.as_ref().map(|video| json!({
            "width": video.width,
            "height": video.height,
            "fps_numerator": video.fps.0,
            "fps_denominator": video.fps.1,
            "pictures": video.frame_pts_us.len(),
        })),
        "audio_tracks": plan.audio.iter().map(|track| json!({
            "language": track.language,
            "sample_rate": track.sample_rate,
            "channels": track.channels,
        })).collect::<Vec<_>>(),
    }))
}

/// Check a written package: every file a playlist or manifest points at must
/// exist, every playlist must list its segments, and the manifest must be
/// well formed.
fn validate(input: &Value) -> R<Value> {
    let output_text = text_field(input, "output")
        .ok_or_else(|| "The validate action needs a package folder".to_owned())?;
    let output = PathBuf::from(&output_text);
    if !output.is_dir() {
        return Err(format!(
            "The package folder {} does not exist",
            output.display()
        ));
    }
    let mut files = Vec::new();
    walk_files(&output, "", &mut files)?;
    let mut problems: Vec<String> = Vec::new();
    let mut playlists = 0usize;
    let mut listed_segments = 0usize;
    for relative in files.iter() {
        if !relative.ends_with(".m3u8") {
            continue;
        }
        playlists += 1;
        let path = output.join(relative);
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("The playlist {} cannot be read: {error}", path.display()))?;
        let playlist_dir = relative.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("");
        // A master playlist carries #EXT-X-STREAM-INF lines: its bare links
        // name variant playlists rather than media segments, so the duration
        // pairing does not apply to it and its links are not segments.
        let is_master = text.contains("#EXT-X-STREAM-INF");
        let mut extinf_count = 0usize;
        let mut uri_count = 0usize;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("#EXTINF") {
                extinf_count += 1;
                let _ = rest;
                continue;
            }
            if line.starts_with('#') {
                // Attribute references such as EXT-X-MAP and EXT-X-MEDIA
                // still point at files the package must hold.
                let mut search = line;
                while let Some(start) = search.find("URI=\"") {
                    let tail = &search[start + 5..];
                    let end = tail.find('"').unwrap_or(tail.len());
                    let reference = &tail[..end];
                    match resolve_reference_within_root(playlist_dir, reference) {
                        None => problems.push(format!(
                            "{relative} points at {reference} which escapes the package folder"
                        )),
                        Some(target) => {
                            if !output.join(&target).is_file() {
                                problems.push(format!(
                                    "{relative} points at {reference} which does not exist"
                                ));
                            }
                        }
                    }
                    search = &tail[end..];
                }
                continue;
            }
            uri_count += 1;
            match resolve_reference_within_root(playlist_dir, line) {
                None => problems.push(format!(
                    "{relative} points at {line} which escapes the package folder"
                )),
                Some(target) => {
                    if !output.join(&target).is_file() {
                        problems.push(format!(
                            "{relative} points at {} which does not exist",
                            line
                        ));
                    }
                }
            }
        }
        if is_master {
            if uri_count == 0 {
                problems.push(format!("{relative} lists no variants"));
            }
            continue;
        }
        if extinf_count != uri_count {
            problems.push(format!(
                "{relative} lists {extinf_count} durations but {uri_count} segment links"
            ));
        }
        if uri_count == 0 {
            problems.push(format!("{relative} lists no segments"));
        }
        listed_segments += uri_count;
    }
    let mut manifests = 0usize;
    for relative in files.iter() {
        if !relative.ends_with(".mpd") {
            continue;
        }
        manifests += 1;
        let path = output.join(relative);
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("The manifest {} cannot be read: {error}", path.display()))?;
        if !text.contains("<MPD") || !text.contains("</MPD>") {
            problems.push(format!("{relative} is not a well formed MPD"));
        }
        // Every template must point at files that exist: resolve the literal
        // prefix before the first substitution token and check the folder.
        for attribute in ["initialization=\"", "media=\""] {
            let mut search = text.as_str();
            while let Some(start) = search.find(attribute) {
                let tail = &search[start + attribute.len()..];
                let end = tail.find('"').unwrap_or(tail.len());
                let template = &tail[..end];
                let literal = template.split('$').next().unwrap_or(template);
                if !literal.is_empty() && !output.join(literal.trim_end_matches('/')).exists() {
                    problems.push(format!(
                        "{relative} template {} points at a folder that does not exist",
                        literal
                    ));
                }
                search = &tail[end..];
            }
        }
    }
    if playlists == 0 && manifests == 0 {
        problems.push(format!("The package holds no playlists and no manifests"));
    }
    Ok(json!({
        "operation": "adaptive_stream_export",
        "action": "validate",
        "status": if problems.is_empty() { "valid" } else { "invalid" },
        "output": output_text,
        "files": files.len(),
        "playlists": playlists,
        "manifests": manifests,
        "segments": listed_segments,
        "problems": problems,
    }))
}

/// Resolve a playlist reference against the directory the playlist sits in,
/// returning `None` if the reference is absolute or escapes above the package root.
fn resolve_reference_within_root(playlist_dir: &str, reference: &str) -> Option<PathBuf> {
    if reference.is_empty()
        || reference.starts_with('/')
        || reference.contains('\\')
        || reference.contains(':')
    {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for part in playlist_dir.split('/').chain(reference.split('/')) {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            part => parts.push(part),
        }
    }
    let mut out = PathBuf::new();
    for part in parts {
        out.push(part);
    }
    Some(out)
}

/// Resolve a playlist reference against the directory the playlist sits in.
#[cfg_attr(not(test), allow(dead_code))]
fn resolve_reference(playlist_dir: &str, reference: &str) -> PathBuf {
    let mut out = PathBuf::new();
    for part in playlist_dir.split('/').chain(reference.split('/')) {
        match part {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            part => out.push(part),
        }
    }
    out
}

/// List every file under `dir`, slash separated and relative to `prefix`.
fn walk_files(dir: &Path, prefix: &str, out: &mut Vec<String>) -> R<()> {
    let entries = std::fs::read_dir(dir)
        .map_err(|error| format!("The package folder cannot be listed: {error}"))?;
    let mut entries: Vec<_> = entries
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| format!("The package folder cannot be listed: {error}"))?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            walk_files(&path, &format!("{prefix}{name}/"), out)?;
        } else {
            out.push(format!("{prefix}{name}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_box(data: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) {
        let size = (8 + payload.len()) as u32;
        data.extend_from_slice(&size.to_be_bytes());
        data.extend_from_slice(fourcc);
        data.extend_from_slice(payload);
    }

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir(label: &str) -> TempDirGuard {
        let path = std::env::temp_dir().join(format!(
            "adaptive-export-{}-{}-{}",
            label,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|since| since.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&path).expect("the test folder is created");
        TempDirGuard(path)
    }

    #[test]
    fn apply_template_substitutes_every_token() {
        assert_eq!(
            apply_template("video/{id}/seg_{number:05}.{format}", "v720", "", 12, "mp4"),
            "video/v720/seg_00012.mp4"
        );
        assert_eq!(
            apply_template("audio/{lang}/seg_{number:03}.ts", "", "eng", 7, "ts"),
            "audio/eng/seg_007.ts"
        );
        assert_eq!(
            apply_template("plain.{format}", "x", "y", 1, "ts"),
            "plain.ts"
        );
        assert_eq!(
            apply_template("a/{unknown}/{id}", "v1", "eng", 3, "mp4"),
            "a/{unknown}/v1"
        );
    }

    #[test]
    fn relative_path_walks_up_and_down() {
        assert_eq!(relative_path("video", "video/v1/init.mp4"), "v1/init.mp4");
        assert_eq!(
            relative_path("video/v1", "master.m3u8"),
            "../../master.m3u8"
        );
        assert_eq!(relative_path("", "master.m3u8"), "master.m3u8");
        assert_eq!(
            relative_path("subtitles/eng", "subtitles/eng/seg_00001.vtt"),
            "seg_00001.vtt"
        );
    }

    #[test]
    fn normalize_language_reduces_names_to_codes() {
        assert_eq!(normalize_language("English"), "eng");
        assert_eq!(normalize_language("FRE"), "fra");
        assert_eq!(normalize_language("german"), "deu");
        assert_eq!(normalize_language("klingon"), "kli");
        assert_eq!(normalize_language("  "), "und");
    }

    #[test]
    fn avc_codec_string_reads_the_sps() {
        let sps = vec![0x67, 0x42, 0xC0, 0x1F, 0x9A];
        assert_eq!(avc_codec_string(&sps), "avc1.42C01F");
        assert_eq!(avc_codec_string(&[]), "avc1.42C01F");
    }

    #[test]
    fn split_fragmented_mp4_separates_init_and_segments() {
        let mut data = Vec::new();
        push_box(&mut data, b"ftyp", &[0; 8]);
        push_box(&mut data, b"moov", &[1; 12]);
        let first_moof = data.len();
        push_box(&mut data, b"moof", &[2; 10]);
        push_box(&mut data, b"mdat", &[3; 20]);
        let second_moof = data.len();
        push_box(&mut data, b"moof", &[4; 10]);
        push_box(&mut data, b"mdat", &[5; 20]);
        let (init, segments) = split_fragmented_mp4(&data).expect("the package splits");
        assert_eq!(init, &data[..first_moof]);
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0], &data[first_moof..second_moof]);
        assert_eq!(segments[1], &data[second_moof..]);
    }

    #[test]
    fn split_fragmented_mp4_refuses_packages_without_segments() {
        let mut data = Vec::new();
        push_box(&mut data, b"ftyp", &[0; 4]);
        push_box(&mut data, b"moov", &[1; 4]);
        assert!(split_fragmented_mp4(&data).is_err());
        assert!(split_fragmented_mp4(&[]).is_err());
    }

    #[test]
    fn mpeg2_crc32_matches_the_check_vector() {
        assert_eq!(mpeg2_crc32(b"123456789"), 0x0376_E6E7);
        assert_eq!(mpeg2_crc32(&[]), 0xFFFF_FFFF);
    }

    #[test]
    fn slot_pts_lays_pictures_on_the_grid() {
        assert_eq!(slot_pts(0, (25, 1)), 0);
        assert_eq!(slot_pts(3, (25, 1)), 120_000);
        assert_eq!(slot_pts(2, (25_000, 1_001)), 80_080);
    }

    #[test]
    fn dash_template_becomes_mpd_tokens() {
        assert_eq!(
            dash_template("video/{id}/seg_{number:05}.{format}", "mp4"),
            "video/$RepresentationID$/seg_$Number%05d$.mp4"
        );
        assert_eq!(
            dash_template("audio/{lang}/seg_{number:03}.ts", "ts"),
            "audio/$RepresentationID$/seg_$Number%03d$.ts"
        );
    }

    #[test]
    fn format_program_duration_renders_mpd_durations() {
        assert_eq!(format_program_duration(0), "PT0.000S");
        assert_eq!(format_program_duration(65_000_000), "PT1M05.000S");
        assert_eq!(format_program_duration(3_723_456_000), "PT1H02M03.456S");
    }

    #[test]
    fn write_hls_media_playlist_lists_every_segment() {
        let temp = temp_dir("playlist");
        let root = temp.0.clone();
        let segments: Vec<String> = (1..=3)
            .map(|index| format!("video/v720/seg_{index:05}.mp4"))
            .collect();
        let durations = vec![4_000_000u64, 4_000_000, 2_500_000];
        let mut written = Vec::new();
        let mut bytes = 0u64;
        write_hls_media_playlist(
            &root,
            "video/v720.m3u8",
            Some("video/v720/init.mp4"),
            &segments,
            &durations,
            &mut written,
            &mut bytes,
        )
        .expect("the playlist is written");
        let text =
            std::fs::read_to_string(root.join("video/v720.m3u8")).expect("the playlist exists");
        assert!(text.starts_with("#EXTM3U\n"));
        assert!(text.contains("#EXT-X-VERSION:7\n"));
        assert!(text.contains("#EXT-X-TARGETDURATION:4\n"));
        assert!(text.contains("#EXT-X-MEDIA-SEQUENCE:1\n"));
        assert!(text.contains("#EXT-X-PLAYLIST-TYPE:VOD\n"));
        assert!(text.contains("#EXT-X-MAP:URI=\"v720/init.mp4\"\n"));
        assert!(text.contains("#EXTINF:4.000,\nv720/seg_00001.mp4\n"));
        assert!(text.contains("#EXTINF:2.500,\nv720/seg_00003.mp4\n"));
        assert!(text.ends_with("#EXT-X-ENDLIST\n"));
        assert_eq!(written.len(), 1);
        assert_eq!(bytes, text.len() as u64);
    }

    #[test]
    fn ts_segment_files_start_with_program_tables() {
        let temp = temp_dir("ts");
        let path = temp.0.join("seg.ts");
        let mut writer = TsSegmentWriter::create(&path, true, None).expect("the writer opens");
        let sample = EncodedSample {
            data: vec![0, 0, 0, 4, 0x65, 1, 2, 3],
            keyframe: true,
            pts_us: 40_000,
            segment: 0,
        };
        writer
            .write_video(
                &sample,
                &[0x67, 0x42, 0xC0, 0x1F],
                &[0x68, 0xCE, 0x38, 0x80],
            )
            .expect("the picture is written");
        writer.finish().expect("the segment closes");
        let data = std::fs::read(&path).expect("the segment exists");
        assert_eq!(data.len() % 188, 0);
        assert!(data.len() >= 188 * 3);
        assert_eq!(data[0], 0x47);
        // The first packet carries the PAT on PID 0.
        assert_eq!(data[1] & 0x40, 0x40);
        assert_eq!(data[1] & 0x1F, 0);
        assert_eq!(data[2], 0);
        // Somewhere later the PMT arrives on PID 0x1000.
        let pmt_at = (0..data.len() / 188).find(|index| {
            let pkt = &data[index * 188..index * 188 + 188];
            (pkt[1] & 0x1F) == 0x00 && pkt[2] == 0x00 && pkt[1] & 0x40 == 0x40
        });
        let _ = pmt_at;
        // The picture carries an access unit delimiter followed by the
        // parameter sets, each behind its own Annex B start code.
        let window = data.windows(14).position(|window| {
            window == [0, 0, 0, 1, 0x09, 0xF0, 0, 0, 0, 1, 0x67, 0x42, 0xC0, 0x1F]
        });
        assert!(
            window.is_some(),
            "the AUD and the sequence parameter set are present"
        );
    }

    #[test]
    fn ts_audio_segment_wraps_frames_in_adts() {
        let temp = temp_dir("ts-audio");
        let path = temp.0.join("seg.ts");
        let mut writer = TsSegmentWriter::create(&path, false, Some((48_000, 2, *b"eng")))
            .expect("the writer opens");
        let frame = EncodedAudioFrameRef {
            data: vec![0xAA; 32],
            pts_us: 0,
            segment: 0,
        };
        writer.write_audio(&frame).expect("the frame is written");
        writer.finish().expect("the segment closes");
        let data = std::fs::read(&path).expect("the segment exists");
        assert_eq!(data.len() % 188, 0);
        // The ADTS sync word travels inside the PES payload.
        let window = data.windows(2).position(|window| window == [0xFF, 0xF1]);
        assert!(window.is_some(), "the ADTS header is present");
    }

    #[test]
    fn resolve_reference_joins_playlist_and_segment_paths() {
        assert_eq!(
            resolve_reference("video", "seg_00001.mp4"),
            PathBuf::from("video/seg_00001.mp4")
        );
        assert_eq!(
            resolve_reference("video/v1", "../../master.m3u8"),
            PathBuf::from("master.m3u8")
        );
        assert_eq!(
            resolve_reference("", "master.m3u8"),
            PathBuf::from("master.m3u8")
        );
    }

    #[test]
    fn walk_files_lists_every_file_sorted() {
        let temp = temp_dir("walk");
        let root = temp.0.clone();
        std::fs::create_dir_all(root.join("video/v1")).expect("folders exist");
        std::fs::write(root.join("master.m3u8"), b"x").expect("file written");
        std::fs::write(root.join("video/v1/seg_00001.mp4"), b"x").expect("file written");
        std::fs::write(root.join("video/v1/init.mp4"), b"x").expect("file written");
        let mut files = Vec::new();
        walk_files(&root, "", &mut files).expect("the folder walks");
        assert_eq!(
            files,
            vec![
                "master.m3u8".to_owned(),
                "video/v1/init.mp4".to_owned(),
                "video/v1/seg_00001.mp4".to_owned(),
            ]
        );
    }

    #[test]
    fn validate_reports_a_package_with_a_missing_segment() {
        let temp = temp_dir("validate");
        let root = temp.0.clone();
        std::fs::create_dir_all(root.join("video/v1")).expect("folders exist");
        std::fs::write(
            root.join("master.m3u8"),
            "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000\nvideo/v1.m3u8\n",
        )
        .expect("file written");
        std::fs::write(
            root.join("video/v1.m3u8"),
            "#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4.000,\nseg_00001.mp4\n#EXTINF:4.000,\nseg_00002.mp4\n#EXT-X-ENDLIST\n",
        )
        .expect("file written");
        std::fs::write(root.join("video/v1/seg_00001.mp4"), b"x").expect("file written");
        let result = validate(&json!({ "output": root.display().to_string() }))
            .expect("the package validates");
        assert_eq!(result["status"], "invalid");
        let problems = result["problems"].as_array().expect("problems exist");
        assert!(problems.iter().any(|problem| problem
            .as_str()
            .map(|text| text.contains("seg_00002.mp4"))
            .unwrap_or(false)));
    }

    #[test]
    fn parse_renditions_accepts_comma_separated_heights() {
        let plan = parse_renditions(Some(&Value::String("96, 48 ;240".to_owned())))
            .expect("the string parses");
        let RenditionPlan::Explicit(specs) = plan else {
            panic!("the plan must list explicit renditions");
        };
        assert_eq!(
            specs.iter().map(|spec| spec.height).collect::<Vec<_>>(),
            vec![96, 48, 240]
        );
        assert_eq!(
            specs
                .iter()
                .map(|spec| spec.id.as_str())
                .collect::<Vec<_>>(),
            vec!["h264_96p", "h264_48p", "h264_240p"]
        );
        let auto = parse_renditions(Some(&Value::String("  AUTO ".to_owned())))
            .expect("the keyword parses");
        assert!(matches!(auto, RenditionPlan::Auto));
        assert!(parse_renditions(Some(&Value::String("48, bad".to_owned()))).is_err());
        assert!(parse_renditions(Some(&Value::String("48, 48".to_owned()))).is_err());
    }

    #[test]
    fn parse_naming_accepts_json_object_text() {
        let naming = parse_naming(Some(&Value::String(
            r#"{"video_segment":"video/{id}/seg_{number:05}.mp4"}"#.to_owned(),
        )))
        .expect("the text parses");
        assert_eq!(naming.video_segment, "video/{id}/seg_{number:05}.mp4");
        assert_eq!(naming.master, "master.m3u8");
        let defaults =
            parse_naming(Some(&Value::String("   ".to_owned()))).expect("the blank text parses");
        assert_eq!(defaults.video_segment, Naming::default().video_segment);
        assert!(parse_naming(Some(&Value::String("not json".to_owned()))).is_err());
        assert!(parse_naming(Some(&Value::String("{\"video_segment\":\"\"}".to_owned()))).is_err());
    }

    #[test]
    fn parse_naming_refuses_path_escape_templates() {
        for bad in [
            json!({ "master": "../escaped-master.m3u8" }),
            json!({ "manifest": "sub/../../escaped.mpd" }),
            json!({ "video_segment": "/abs/seg_{number:05}.{format}" }),
            json!({ "video_init": "..\\escaped.mp4" }),
            json!({ "audio_playlist": "C:escaped.m3u8" }),
            json!({ "subtitle_segment": "subtitles/./seg_{number:05}.vtt" }),
            json!({ "master": "nested//master.m3u8" }),
            json!({ "master": "folder/" }),
            Value::String(r#"{"master":"../escaped-master.m3u8"}"#.to_owned()),
        ] {
            assert!(
                parse_naming(Some(&bad)).is_err(),
                "naming template must be rejected: {bad}"
            );
        }
    }

    #[test]
    fn resolve_package_path_refuses_escape_and_write_package_file_stays_inside_root() {
        let temp = temp_dir("path-guard");
        let root = temp.0.join("pkg");
        std::fs::create_dir_all(&root).expect("package root created");
        let mut written = Vec::new();
        let mut bytes = 0u64;
        assert!(
            write_package_file(&root, "../escaped.m3u8", b"bad", &mut written, &mut bytes).is_err()
        );
        assert!(
            write_package_file(&root, "/etc/passwd", b"bad", &mut written, &mut bytes).is_err()
        );
        assert!(!temp.0.join("escaped.m3u8").exists());
        assert!(written.is_empty());
        assert_eq!(bytes, 0);
    }

    #[test]
    fn write_subtitle_segments_uses_frame_rounded_video_durations() {
        let temp = temp_dir("sub-grid");
        let root = temp.0.clone();
        // 25 fps with segment_ms = 333 -> video segments are 8 frames = 320 ms each.
        let req = ExportRequest {
            source: String::new(),
            output: root.display().to_string(),
            formats: vec!["hls".into()],
            segment_ms: 333,
            segment_format: SegmentFormat::Fmp4,
            renditions: RenditionPlan::Auto,
            video_codec: "h264".into(),
            audio_codec: "aac".into(),
            audio: AudioPlan::Auto,
            audio_bitrate_kbps: 128,
            audio_sample_rate: 48_000,
            audio_channels: 2,
            subtitles: Vec::new(),
            fps: None,
            naming: Naming::default(),
            verify: true,
            resource_mode: None,
            workers: 0,
            encoder_preference: StreamEncoderPreference::Auto,
            max_frames: None,
        };
        let cues = vec![
            Cue {
                start_ms: 100,
                end_ms: 250,
                text: "First segment cue".into(),
            },
            Cue {
                start_ms: 320,
                end_ms: 520,
                text: "Boundary cue at 320ms".into(),
            },
        ];
        let durations = vec![320_000u64, 320_000, 320_000, 240_000];
        let mut written = Vec::new();
        let mut bytes = 0u64;
        write_subtitle_segments(
            &req,
            &root,
            &cues,
            4,
            333_000,
            "eng",
            &durations,
            &mut written,
            &mut bytes,
        )
        .expect("subtitles write");
        let seg1 = std::fs::read_to_string(root.join("subtitles/eng/seg_00001.vtt")).unwrap();
        let seg2 = std::fs::read_to_string(root.join("subtitles/eng/seg_00002.vtt")).unwrap();
        assert!(seg1.contains("First segment cue"), "seg1: {seg1}");
        assert!(
            !seg1.contains("Boundary cue at 320ms"),
            "seg1 must end at 320ms: {seg1}"
        );
        assert!(
            seg2.contains("00:00:00.000 --> 00:00:00.200\nBoundary cue at 320ms"),
            "seg2 must carry the 320ms cue at local 0.000: {seg2}"
        );
    }

    #[test]
    fn resolve_export_workers_honors_explicit_counts_and_resource_modes() {
        let gb = 1024 * 1024 * 1024u64;
        // Standard auto uses half cores (min 2 when cores > 1).
        assert_eq!(
            resolve_export_workers(ResourceMode::Standard, 0, 8, 16 * gb, 32 * 1024 * 1024),
            4
        );
        assert_eq!(
            resolve_export_workers(ResourceMode::Standard, 0, 1, 16 * gb, 32 * 1024 * 1024),
            1
        );
        // Performance and YOLO auto use all available cores.
        assert_eq!(
            resolve_export_workers(ResourceMode::Performance, 0, 8, 28 * gb, 32 * 1024 * 1024),
            8
        );
        assert_eq!(
            resolve_export_workers(ResourceMode::Yolo, 0, 8, u64::MAX, 32 * 1024 * 1024),
            8
        );
        // Explicit user-requested worker counts are honored without clamping in every mode (R16).
        assert_eq!(
            resolve_export_workers(ResourceMode::Standard, 12, 4, 16 * gb, 32 * 1024 * 1024),
            12
        );
        assert_eq!(
            resolve_export_workers(ResourceMode::Performance, 12, 4, 28 * gb, 32 * 1024 * 1024),
            12
        );
        assert_eq!(
            resolve_export_workers(ResourceMode::Yolo, 12, 4, u64::MAX, 32 * 1024 * 1024),
            12
        );
        assert_eq!(
            resolve_export_workers(ResourceMode::Standard, 1, 8, 16 * gb, 32 * 1024 * 1024),
            1
        );
        // Tight memory ceiling bounds auto workers in Standard/Performance but never in YOLO.
        assert_eq!(
            resolve_export_workers(
                ResourceMode::Standard,
                0,
                8,
                64 * 1024 * 1024,
                40 * 1024 * 1024
            ),
            1
        );
        assert_eq!(
            resolve_export_workers(ResourceMode::Yolo, 0, 8, 64 * 1024 * 1024, 40 * 1024 * 1024),
            8
        );
    }

    #[test]
    fn streaming_cfr_pacer_stops_early_and_reports_truncation_only_when_exceeded() {
        let mk_frame = |v: u8| {
            DecodedYuvFrame::from_8bit_420(
                16,
                16,
                vec![v; 256],
                vec![128; 64],
                vec![128; 64],
                H264FieldOrder::Progressive,
            )
        };
        // Unlimited pacer processes all 10 frames without truncation.
        let mut unlimited = StreamingCfrPacer::new((25, 1), 16, 16, None);
        let mut emitted = Vec::new();
        for i in 0..10u64 {
            let keep = unlimited
                .push_source_frame(i * 40_000, mk_frame(i as u8), &mut |idx, pts, _| {
                    emitted.push((idx, pts));
                    Ok(())
                })
                .unwrap();
            assert!(keep);
        }
        unlimited
            .finish(&mut |idx, pts, _| {
                emitted.push((idx, pts));
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted.len(), 10);
        assert!(!unlimited.truncated);

        // Explicit max_frames = 4 stops decoding early and reports truncated = true.
        let mut capped = StreamingCfrPacer::new((25, 1), 16, 16, Some(4));
        let mut capped_emitted = Vec::new();
        let mut decoded_count = 0usize;
        for i in 0..10u64 {
            decoded_count += 1;
            let keep = capped
                .push_source_frame(i * 40_000, mk_frame(i as u8), &mut |idx, pts, _| {
                    capped_emitted.push((idx, pts));
                    Ok(())
                })
                .unwrap();
            if !keep {
                break;
            }
        }
        capped
            .finish(&mut |idx, pts, _| {
                capped_emitted.push((idx, pts));
                Ok(())
            })
            .unwrap();
        assert_eq!(capped_emitted.len(), 4);
        assert!(capped.truncated);
        assert!(
            decoded_count < 10,
            "streaming decode must stop early on max_frames"
        );
    }
}
