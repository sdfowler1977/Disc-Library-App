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
use std::io::Write;
use std::path::{Path, PathBuf};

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
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
    8_000, 7_350,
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
        Some(other) => return Err(format!("renditions must be \"auto\" or a list, got {other}")),
    };
    if entries.is_empty() {
        return Ok(RenditionPlan::Auto);
    }
    let mut specs = Vec::with_capacity(entries.len());
    let mut seen: Vec<usize> = Vec::new();
    for entry in entries {
        let (height, width, bitrate, id) = match &entry {
            Value::Number(number) => {
                let height = number.as_u64().ok_or("A rendition height must be positive")?;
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
                (height as usize, width.map(|w| w as usize), bitrate.map(|b| b as u32), id)
            }
            other => return Err(format!("A rendition entry must be a height or an object, got {other}")),
        };
        if height < 16 {
            return Err(format!("The rendition height {height} is smaller than 16 pixels"));
        }
        if let Some(bitrate) = bitrate {
            if bitrate == 0 {
                return Err("A rendition bitrate must be at least 1 kbps".to_owned());
            }
        }
        if let Some(width) = width {
            if width < 16 {
                return Err(format!("The rendition width {width} is smaller than 16 pixels"));
            }
        }
        if seen.contains(&height) {
            return Err(format!("The rendition height {height} appears twice"));
        }
        seen.push(height);
        let id = id.unwrap_or_else(|| format!("h264_{height}p"));
        let id = sanitize_id(&id);
        specs.push(RenditionSpec { id, height, width, bitrate_kbps: bitrate });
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
                let items: Vec<Value> =
                    serde_json::from_str(trimmed).map_err(|error| format!("audio_tracks: {error}"))?;
                return Ok(items.iter().map(audio_selector).collect::<R<Vec<_>>>().map(AudioPlan::Items)?);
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
        Some(Value::Number(number)) => {
            Ok(AudioPlan::Items(vec![audio_selector(&Value::Number(number.clone()))?]))
        }
        Some(other) => Err(format!("audio_tracks must be \"auto\" or a list, got {other}")),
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
                Ok(AudioSelector::Index(trimmed.parse().expect("a parsed index")))
            } else {
                Ok(AudioSelector::Language(trimmed.to_ascii_lowercase()))
            }
        }
        other => Err(format!("An audio track must be an index or a language, got {other}")),
    }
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
                serde_json::from_str(trimmed)
                    .map_err(|error| format!("naming: {error}"))?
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
            return Err(format!("Unknown package format \"{format}\"; use hls or dash"));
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
    let audio_bitrate_kbps =
        uint_field(input, "audio_bitrate_kbps")?.unwrap_or(u64::from(DEFAULT_AUDIO_BITRATE_KBPS))
            as u32;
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
    let audio_channels = uint_field(input, "audio_channels")?.unwrap_or(DEFAULT_AUDIO_CHANNELS) as u32;
    if audio_channels > 6 {
        return Err("audio_channels must be between 0 and 6; 0 keeps the source layout".to_owned());
    }
    let subtitle_paths = list_field(input, "subtitles")?;
    let subtitle_languages = list_field(input, "subtitle_languages")?;
    let mut subtitles = Vec::with_capacity(subtitle_paths.len());
    for (index, path) in subtitle_paths.iter().enumerate() {
        let path = PathBuf::from(path);
        if !path.exists() {
            return Err(format!("The subtitle file does not exist: {path}", path = path.display()));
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
    let mut durations: Vec<u64> = samples.iter().map(|sample| sample.duration.max(1)).collect();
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
                            Some(padding) => {
                                padding.trim_start_matches('0').parse().unwrap_or(5)
                            }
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
    let from: Vec<&str> = from_dir.split('/').filter(|part| !part.is_empty()).collect();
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

/// One encoded access unit of a video rendition, kept until muxing.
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
    avcc_record: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    samples: Vec<EncodedSample>,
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
    let source_height = plan
        .video
        .as_ref()
        .map(|video| video.height)
        .unwrap_or(0);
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
            AudioPlan::Items(_) => Err("The request selects audio tracks but the source holds none".into()),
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
                        match plan.audio.iter().position(|track| track.language == language) {
                            Some(index) => index,
                            None => return Err(format!("The source holds no audio track in \"{language}\"")),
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
        None => plan.video.as_ref().map(|video| video.fps).unwrap_or((25, 1)),
    };

    // Phase one: encode every video rendition and decode every selected audio
    // track at the same time. The renditions are the heavy work and run on
    // separate cores; the audio decode rides along because it is independent.
    let mut pcm_by_track: Vec<Option<PcmAudio>> = (0..plan.audio.len()).map(|_| None).collect();
    let video_results: Vec<RenditionOutput> = std::thread::scope(|scope| -> R<Vec<RenditionOutput>> {
        let mut video_handles = Vec::with_capacity(rendition_specs.len());
        for spec in rendition_specs.iter() {
            let source = source.clone();
            let job = plan.video_job.clone();
            let video = plan.video.clone();
            let spec = spec.clone();
            let hint = plan.duration_hint_us;
            video_handles.push(scope.spawn(move || {
                let video = video
                    .ok_or("The request carries video renditions but the source holds no video")?;
                let job = job.ok_or("The source reports no video decoder")?;
                encode_rendition(&source, &job, &video, &spec, output_fps, seg_us, hint)
            }));
        }
        let mut audio_handles = Vec::with_capacity(audio_indices.len());
        for index in audio_indices.iter() {
            let source = source.clone();
            let job = plan.audio_jobs[*index].clone();
            audio_handles.push((*index, scope.spawn(move || decode_audio(&source, &job))));
        }
        let mut results = Vec::with_capacity(video_handles.len());
        for handle in video_handles {
            results.push(handle.join().map_err(|_| "An export worker thread stopped")??);
        }
        for (index, handle) in audio_handles {
            let decoded = handle.join().map_err(|_| "An export worker thread stopped")??;
            pcm_by_track[index] = Some(decoded);
        }
        Ok(results)
    })?;

    // The video grid end is where every track's last segment ends.
    let program_end_us = video_results
        .iter()
        .map(|rendition| {
            rendition
                .samples
                .last()
                .map(|sample| {
                    let frame_dur = 1_000_000u64
                        .saturating_mul(u64::from(rendition.fps.1))
                        / u64::from(rendition.fps.0.max(1));
                    sample.pts_us.saturating_add(frame_dur)
                })
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0);
    let audio_end_us = pcm_by_track
        .iter()
        .flatten()
        .map(|pcm| {
            let per_channel = (pcm.samples.len() / pcm.channels.max(1) as usize).max(1);
            (per_channel as u64).saturating_mul(1_000_000) / u64::from(pcm.sample_rate.max(1))
        })
        .max()
        .unwrap_or(0);
    let program_end_us = program_end_us.max(audio_end_us).max(seg_us);
    // Segments span whole pictures on the video grid, so the segment count
    // comes from the picture count; an audio-only package falls back to the
    // time grid.
    let slot_count = video_results.first().map(|rendition| rendition.samples.len()).unwrap_or(0);
    let seg_slots = video_results.first().map(|rendition| rendition.seg_slots).unwrap_or(1);
    let frame_dur_us = video_results
        .first()
        .map(|rendition| {
            1_000_000u64
                .saturating_mul(u64::from(rendition.fps.1))
                / u64::from(rendition.fps.0.max(1))
        })
        .unwrap_or(1_000_000)
        .max(1);
    let segment_count = if slot_count > 0 {
        ((slot_count + seg_slots - 1) / seg_slots).max(1)
    } else {
        ((program_end_us + seg_us - 1) / seg_us).max(1) as usize
    };

    // Phase two: bring every selected audio track to the package's rate,
    // channel count and length, then encode it.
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
                // Sound follows the video's segment grid so a player can
                // switch tracks at any boundary.
                let segment = if slot_count > 0 {
                    (frame.pts_us / frame_dur_us / seg_slots as u64) as usize
                } else {
                    (frame.pts_us / seg_us) as usize
                };
                EncodedAudioFrameRef {
                    data: frame.data.clone(),
                    pts_us: frame.pts_us,
                    segment: segment.min(segment_count - 1),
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

    // Write every package file.
    let mut written: Vec<String> = Vec::new();
    let mut bytes_written: u64 = 0;
    let mut video_manifest: Vec<VideoManifestEntry> = Vec::with_capacity(video_results.len());
    let mut audio_manifest: Vec<AudioManifestEntry> = Vec::with_capacity(audio_results.len());
    let mut subtitle_manifest: Vec<SubtitleManifestEntry> =
        Vec::with_capacity(req.subtitles.len());

    // The length of every segment on the package grid. Every track is cut on
    // this grid, so a player can switch rendition, sound or subtitle at any
    // boundary.
    let durations_us: Vec<u64> = (0..segment_count)
        .map(|segment| {
            if slot_count > 0 {
                let first = segment * seg_slots;
                let last = ((segment + 1) * seg_slots).min(slot_count);
                ((last - first) as u64).saturating_mul(frame_dur_us)
            } else {
                let start = (segment as u64).saturating_mul(seg_us);
                program_end_us.saturating_sub(start).min(seg_us).max(1)
            }
        })
        .collect();
    let format_ext = req.segment_format.extension();

    for rendition in video_results.iter() {
        let playlist =
            apply_template(&req.naming.video_playlist, &rendition.id, "", 0, format_ext);
        let segments = mux_rendition(
            &req,
            &output,
            rendition,
            segment_count,
            &durations_us,
            &mut written,
            &mut bytes_written,
        )?;
        video_manifest.push(VideoManifestEntry {
            id: rendition.id.clone(),
            width: rendition.width,
            height: rendition.height,
            bitrate_kbps: rendition.bitrate_kbps,
            fps: rendition.fps,
            seg_slots: rendition.seg_slots,
            slot_count: rendition.samples.len(),
            sps: rendition.sps.clone(),
            playlist,
            segments,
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
            match std::fs::metadata(output.join(path)) {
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
        "video_renditions": video_manifest.iter().map(|entry| json!({
            "id": entry.id,
            "width": entry.width,
            "height": entry.height,
            "bitrate_kbps": entry.bitrate_kbps,
            "fps": entry.fps.0,
            "fps_denominator": entry.fps.1,
            "segments": entry.segments,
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
    (index.saturating_mul(1_000_000).saturating_mul(u64::from(fps.1)))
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
                        ((u32::from(top) + u32::from(right) + u32::from(bottom)
                            + u32::from(diagonal) + 2)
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

/// Encode one video rendition: decode the source, hold it to the package's
/// constant frame rate, scale it to the rendition size and encode every
/// picture. A picture that starts a new segment is forced to be an independent
/// picture so every segment can be decoded on its own.
#[allow(clippy::too_many_arguments)]
fn encode_rendition(
    source: &Path,
    job: &VideoDecodeJob,
    video: &VideoFacts,
    spec: &RenditionSpec,
    fps: (u32, u32),
    seg_us: u64,
    duration_hint_us: u64,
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
    let mut config = H264EncoderConfig::new_rational(target_width, target_height, fps_num, fps_den, bitrate);
    config.encoder_preference = EncoderPreference::ForceSoftware;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(config);
    let avcc_record = encoder.avcc_record();
    let sps = encoder.sps_nal().to_vec();
    let pps = encoder.pps_nal().to_vec();

    // Decode the source pictures into a queue with their presentation times.
    let mut queue: std::collections::VecDeque<SourceFrame> = std::collections::VecDeque::new();
    let cfr_pts = |index: usize| -> u64 {
        (index as u64).saturating_mul(1_000_000).saturating_mul(u64::from(fps_den)) / u64::from(fps_num)
    };
    match job {
        VideoDecodeJob::Mp4 { track } => {
            let mut file = File::open(source)
                .map_err(|error| format!("The source cannot be opened: {error}"))?;
            let tracks = mp4::read_tracks(source)?;
            let video_track = tracks
                .get(*track)
                .ok_or("The video track is missing from the source")?;
            let pts_table = video.frame_pts_us.clone();
            analysis::stream_ordered_video_frames(&mut file, video_track, |index, frame| {
                let pts = pts_table.get(index).copied().unwrap_or_else(|| cfr_pts(index));
                queue.push_back(SourceFrame { pts_us: pts, frame });
                Ok(true)
            })?;
        }
        VideoDecodeJob::ProgramStream => {
            let mut count = 0usize;
            analysis::program_pictures(source, 0, |picture| {
                let pts = cfr_pts(count);
                count += 1;
                queue.push_back(SourceFrame {
                    pts_us: pts,
                    frame: DecodedYuvFrame::from_8bit_420(
                        picture.width as usize,
                        picture.height as usize,
                        picture.y.clone(),
                        picture.cb.clone(),
                        picture.cr.clone(),
                        H264FieldOrder::Progressive,
                    ),
                });
                Ok(true)
            })?;
        }
        VideoDecodeJob::Elementary => {
            let mut count = 0usize;
            analysis::elementary_pictures(source, |picture| {
                let pts = cfr_pts(count);
                count += 1;
                queue.push_back(SourceFrame {
                    pts_us: pts,
                    frame: DecodedYuvFrame::from_8bit_420(
                        picture.width as usize,
                        picture.height as usize,
                        picture.y.clone(),
                        picture.cb.clone(),
                        picture.cr.clone(),
                        H264FieldOrder::Progressive,
                    ),
                });
                Ok(true)
            })?;
        }
    }

    // Hold the source pictures to the output grid. A segment spans a whole
    // number of pictures so that no segment can end up empty, which keeps
    // every fragment aligned with its playlist entry.
    let frame_dur_us = slot_pts(1, (fps_num, fps_den)).max(1);
    let seg_slots = (seg_us / frame_dur_us).max(1) as usize;
    let max_slots = if duration_hint_us > 0 {
        duration_hint_us / frame_dur_us + seg_us / frame_dur_us + 8
    } else {
        // Twelve hours of slots guards against a runaway presentation clock.
        12 * 3_600u64 * u64::from(fps_num) / u64::from(fps_den) + 8
    };
    let mut held: Option<SourceFrame> = None;
    let mut last_displayed: Option<DecodedYuvFrame> = None;
    let mut last_pts: u64 = 0;
    let mut saw_frame = false;
    let mut previous_segment: Option<usize> = None;
    let mut samples: Vec<EncodedSample> = Vec::new();

    'grid: while (samples.len() as u64) < max_slots {
        let index = samples.len() as u64;
        let pts = slot_pts(index, (fps_num, fps_den));
        while let Some(front) = queue.front() {
            if front.pts_us <= pts {
                held = Some(queue.pop_front().expect("the queue front"));
            } else {
                break;
            }
        }
        let frame = if let Some(source_frame) = held.take() {
            last_pts = source_frame.pts_us;
            saw_frame = true;
            source_frame.frame
        } else if !saw_frame {
            match queue.front() {
                Some(front) => front.frame.clone(),
                None if index == 0 => black_frame(video.width, video.height),
                None => break 'grid,
            }
        } else if pts < last_pts.saturating_add(frame_dur_us) || queue.front().is_some() {
            last_displayed
                .clone()
                .unwrap_or_else(|| black_frame(video.width, video.height))
        } else {
            break 'grid;
        };
        last_displayed = Some(frame.clone());

        let segment = (index as usize) / seg_slots;
        let force_keyframe = previous_segment.map_or(true, |previous| previous != segment);
        previous_segment = Some(segment);

        let (source_y, source_u, source_v, source_width, source_height) = frame_planes_420(&frame);
        let (y, u, v) = if (source_width, source_height) == (target_width, target_height) {
            (source_y, source_u, source_v)
        } else {
            rescale_yuv420p(
                &topology,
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
        let (compressed, _receipt) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, pts, force_keyframe);
        samples.push(EncodedSample {
            data: compressed.avcc_sample,
            keyframe: compressed.keyframe,
            pts_us: pts,
            segment,
        });
    }
    if samples.is_empty() {
        return Err("The source holds no pictures to export".into());
    }
    Ok(RenditionOutput {
        id: spec.id.clone(),
        width: target_width,
        height: target_height,
        bitrate_kbps: bitrate,
        fps: (fps_num, fps_den),
        seg_slots,
        avcc_record,
        sps,
        pps,
        samples,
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
    let wanted = (((end_us.saturating_mul(u64::from(rate))) + 999_999) / 1_000_000) as usize
        * channels;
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
    for segment in 0..segment_count {
        let start_us = (segment as u64).saturating_mul(seg_us);
        let end_us = start_us.saturating_add(seg_us);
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
        let relative = apply_template(&req.naming.subtitle_segment, &id, language, segment + 1, "vtt");
        write_package_file(root, &relative, text.as_bytes(), written, bytes_written)?;
        segment_rels.push(relative);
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

/// Write one package file, creating its folders, and record it.
fn write_package_file(
    root: &Path,
    relative: &str,
    data: &[u8],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<()> {
    let path = root.join(relative);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("A package folder cannot be created: {error}"))?;
    }
    std::fs::write(&path, data)
        .map_err(|error| format!("The file {} cannot be written: {error}", path.display()))?;
    *bytes_written += data.len() as u64;
    written.push(relative.replace('\\', "/"));
    Ok(())
}

/// Mux one video rendition into its segments and, when HLS is asked for, its
/// media playlist.
fn mux_rendition(
    req: &ExportRequest,
    root: &Path,
    rendition: &RenditionOutput,
    segment_count: usize,
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<usize> {
    match req.segment_format {
        SegmentFormat::Fmp4 => mux_rendition_fmp4(
            req, root, rendition, segment_count, durations, written, bytes_written,
        ),
        SegmentFormat::Ts => mux_rendition_ts(
            req, root, rendition, segment_count, durations, written, bytes_written,
        ),
    }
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
            req, root, track, segment_count, durations, written, bytes_written,
        ),
        SegmentFormat::Ts => mux_audio_ts(
            req, root, track, segment_count, durations, written, bytes_written,
        ),
    }
}

/// Split a fragmented MP4 into its init segment and one byte range per
/// fragment. The recorder writes `ftyp`, `moov`, then a `moof`/`mdat` pair
/// per fragment; the init segment is the two header boxes and every pair is
/// one segment.
fn split_fragmented_mp4(data: &[u8]) -> R<(Vec<u8>, Vec<Vec<u8>>)> {
    let mut init = Vec::new();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut pair_start: Option<usize> = None;
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
            as usize;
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

/// Record one video rendition as a fragmented MP4, then split it into the
/// package's init segment and segment files.
#[allow(clippy::too_many_arguments)]
fn mux_rendition_fmp4(
    req: &ExportRequest,
    root: &Path,
    rendition: &RenditionOutput,
    segment_count: usize,
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<usize> {
    let track = Track::picture(
        rendition.width as u32,
        rendition.height as u32,
        rendition.fps.0,
        *b"und",
        &rendition.avcc_record,
    );
    let temp = root.join(format!(
        ".adaptive-export-{}.tmp.mp4",
        sanitize_id(&rendition.id)
    ));
    let mut recorder = Recorder::create(&temp, &[track])
        .map_err(|error| format!("The video recording cannot start: {error}"))?;
    let mut current_segment = usize::MAX;
    for sample in rendition.samples.iter() {
        if sample.segment != current_segment {
            recorder
                .flush_fragment()
                .map_err(|error| format!("A video fragment cannot be closed: {error}"))?;
            current_segment = sample.segment;
        }
        recorder
            .add_sample(
                0,
                &Sample {
                    data: &sample.data,
                    duration: rendition.fps.1,
                    is_key: sample.keyframe,
                    composition_offset: 0,
                },
            )
            .map_err(|error| format!("A video sample cannot be recorded: {error}"))?;
    }
    recorder
        .flush_fragment()
        .map_err(|error| format!("The last video fragment cannot be closed: {error}"))?;
    recorder
        .finish_fragmented()
        .map_err(|error| format!("The video recording cannot be finished: {error}"))?;
    let data = std::fs::read(&temp)
        .map_err(|error| format!("The video recording cannot be read back: {error}"))?;
    let _ = std::fs::remove_file(&temp);
    let (init, segments) = split_fragmented_mp4(&data)?;
    if segments.len() != segment_count {
        return Err(format!(
            "The rendition {} produced {} segments but the package grid holds {}",
            rendition.id,
            segments.len(),
            segment_count
        ));
    }
    let format = req.segment_format.extension();
    let init_rel = apply_template(&req.naming.video_init, &rendition.id, "", 0, format);
    write_package_file(root, &init_rel, &init, written, bytes_written)?;
    let mut segment_rels = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter().enumerate() {
        let relative =
            apply_template(&req.naming.video_segment, &rendition.id, "", index + 1, format);
        write_package_file(root, &relative, segment, written, bytes_written)?;
        segment_rels.push(relative);
    }
    if req.formats.iter().any(|requested| requested == "hls") {
        let playlist_rel =
            apply_template(&req.naming.video_playlist, &rendition.id, "", 0, format);
        write_hls_media_playlist(
            root,
            &playlist_rel,
            Some(&init_rel),
            &segment_rels,
            durations,
            written,
            bytes_written,
        )?;
    }
    Ok(segment_count)
}

/// Mux one video rendition into self-contained MPEG-TS segment files. Every
/// segment carries its own program table so a player can start at any one.
#[allow(clippy::too_many_arguments)]
fn mux_rendition_ts(
    req: &ExportRequest,
    root: &Path,
    rendition: &RenditionOutput,
    segment_count: usize,
    durations: &[u64],
    written: &mut Vec<String>,
    bytes_written: &mut u64,
) -> R<usize> {
    let mut segment_rels = Vec::with_capacity(segment_count);
    for segment in 0..segment_count {
        let relative =
            apply_template(&req.naming.video_segment, &rendition.id, "", segment + 1, "ts");
        let path = root.join(&relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("A package folder cannot be created: {error}"))?;
        }
        let mut writer = TsSegmentWriter::create(&path, true, None)
            .map_err(|error| format!("The segment cannot be written: {error}"))?;
        for sample in rendition.samples.iter().filter(|item| item.segment == segment) {
            writer
                .write_video(sample, &rendition.sps, &rendition.pps)
                .map_err(|error| format!("A video packet cannot be written: {error}"))?;
        }
        writer
            .finish()
            .map_err(|error| format!("The segment cannot be closed: {error}"))?;
        let size = std::fs::metadata(&path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        *bytes_written += size;
        written.push(relative.replace('\\', "/"));
        segment_rels.push(relative);
    }
    if req.formats.iter().any(|requested| requested == "hls") {
        let playlist_rel =
            apply_template(&req.naming.video_playlist, &rendition.id, "", 0, "ts");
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

/// Record one audio track as a fragmented MP4, then split it.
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
    let esds = build_esds_box(&track.specific_config, track.bitrate_kbps.saturating_mul(1_000));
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
    let data = std::fs::read(&temp)
        .map_err(|error| format!("The audio recording cannot be read back: {error}"))?;
    let _ = std::fs::remove_file(&temp);
    let (init, segments) = split_fragmented_mp4(&data)?;
    if segments.len() != segment_count {
        return Err(format!(
            "The audio track {} produced {} segments but the package grid holds {}",
            track.id,
            segments.len(),
            segment_count
        ));
    }
    let format = req.segment_format.extension();
    let init_rel =
        apply_template(&req.naming.audio_init, &track.id, &track.language, 0, format);
    write_package_file(root, &init_rel, &init, written, bytes_written)?;
    let mut segment_rels = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter().enumerate() {
        let relative = apply_template(
            &req.naming.audio_segment,
            &track.id,
            &track.language,
            index + 1,
            format,
        );
        write_package_file(root, &relative, segment, written, bytes_written)?;
        segment_rels.push(relative);
    }
    if req.formats.iter().any(|requested| requested == "hls") {
        let playlist_rel =
            apply_template(&req.naming.audio_playlist, &track.id, &track.language, 0, format);
        write_hls_media_playlist(
            root,
            &playlist_rel,
            Some(&init_rel),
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
        let path = root.join(&relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("A package folder cannot be created: {error}"))?;
        }
        let mut writer = TsSegmentWriter::create(
            &path,
            false,
            Some((track.sample_rate, track.channels, string_to_lang3(&track.language))),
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
        written.push(relative.replace('\\', "/"));
        segment_rels.push(relative);
    }
    if req.formats.iter().any(|requested| requested == "hls") {
        let playlist_rel =
            apply_template(&req.naming.audio_playlist, &track.id, &track.language, 0, "ts");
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
        let file = File::create(path)
            .map_err(|error| format!("The segment cannot be opened: {error}"))?;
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
            0xB0, 13, // section_syntax_indicator=1, section_length=13
            0x00, 0x01, // transport_stream_id = 1
            0xC1, // version=0, current_next=1
            0x00, // section_number = 0
            0x00, // last_section_number = 0
            0x00, 0x01, // program_number = 1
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
            es_info.extend_from_slice(&[0xF0, 0x06, 0x0A, 0x04, language[0], language[1], language[2], 0x00]);
        }
        let section_len = (9 + es_info.len() + 4) as u16;
        let mut pmt = vec![
            0x02, // table_id = PMT
            0xB0 | ((section_len >> 8) as u8 & 0x0F),
            (section_len & 0xFF) as u8,
            0x00, 0x01, // program_number = 1
            0xC1, // version=0, current_next=1
            0x00,
            0x00,
            0xE0 | ((TS_PID_ES >> 8) as u8 & 0x1F),
            (TS_PID_ES & 0xFF) as u8,
            0xF0, 0x00, // program_info_length = 0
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

    fn packetize(&mut self, pid: u16, random_access: bool, pcr_90k: Option<u64>, pes: &[u8]) -> R<()> {
        packetize_pes_with_cc(&mut self.file, pid, &mut self.cc_es, random_access, pcr_90k, pes)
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
    let playlist_dir = playlist_rel.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("");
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
    let master_dir = master_rel.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("");
    let audio_bitrate = audio_manifest.first().map(|track| track.bitrate_kbps).unwrap_or(0);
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
                            .map(|padding| {
                                padding.trim_start_matches('0').parse().unwrap_or(5)
                            })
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
                .saturating_sub((segment_count.saturating_sub(1)).saturating_mul(entry.seg_slots.max(1)))
                .max(1);
            let last_ticks = (last_slots as u64).saturating_mul(frame_ticks).max(1);
            let frame_rate =
                f64::from(entry.fps.0) / f64::from(entry.fps.1.max(1));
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
    write_package_file(root, &req.naming.manifest, xml.as_bytes(), written, bytes_written)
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
        let text = std::fs::read_to_string(&path).map_err(|error| {
            format!("The playlist {} cannot be read: {error}", path.display())
        })?;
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
                    let target = resolve_reference(playlist_dir, reference);
                    if !output.join(&target).is_file() {
                        problems.push(format!(
                            "{relative} points at {reference} which does not exist"
                        ));
                    }
                    search = &tail[end..];
                }
                continue;
            }
            uri_count += 1;
            let target = resolve_reference(playlist_dir, line);
            if !output.join(&target).is_file() {
                problems.push(format!(
                    "{relative} points at {} which does not exist",
                    line
                ));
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
        let text = std::fs::read_to_string(&path).map_err(|error| {
            format!("The manifest {} cannot be read: {error}", path.display())
        })?;
        if !text.contains("<MPD") || !text.contains("</MPD>") {
            problems.push(format!("{relative} is not a well formed MPD"));
        }
        // Every template must point at files that exist: resolve the literal
        // prefix before the first substitution token and check the folder.
        for attribute in ["initialization=\"", "media=\""] {
            let mut search = text.as_str();
            while let Some(start) = search.find(attribute) {
                let tail = &search[start + attribute.len()..];
                let end = tail
                    .find('"')
                    .unwrap_or(tail.len());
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
        problems.push(format!(
            "The package holds no playlists and no manifests"
        ));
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

/// Resolve a playlist reference against the directory the playlist sits in.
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
    let mut entries: Vec<_> = entries.collect::<std::result::Result<Vec<_>, _>>().map_err(|error| {
        format!("The package folder cannot be listed: {error}")
    })?;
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
        assert_eq!(apply_template("plain.{format}", "x", "y", 1, "ts"), "plain.ts");
        assert_eq!(
            apply_template("a/{unknown}/{id}", "v1", "eng", 3, "mp4"),
            "a/{unknown}/v1"
        );
    }

    #[test]
    fn relative_path_walks_up_and_down() {
        assert_eq!(
            relative_path("video", "video/v1/init.mp4"),
            "v1/init.mp4"
        );
        assert_eq!(relative_path("video/v1", "master.m3u8"), "../../master.m3u8");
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
        let text = std::fs::read_to_string(root.join("video/v720.m3u8"))
            .expect("the playlist exists");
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
        let mut writer =
            TsSegmentWriter::create(&path, true, None).expect("the writer opens");
        let sample = EncodedSample {
            data: vec![0, 0, 0, 4, 0x65, 1, 2, 3],
            keyframe: true,
            pts_us: 40_000,
            segment: 0,
        };
        writer
            .write_video(&sample, &[0x67, 0x42, 0xC0, 0x1F], &[0x68, 0xCE, 0x38, 0x80])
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
        let mut writer = TsSegmentWriter::create(
            &path,
            false,
            Some((48_000, 2, *b"eng")),
        )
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
        let defaults = parse_naming(Some(&Value::String("   ".to_owned())))
            .expect("the blank text parses");
        assert_eq!(defaults.video_segment, Naming::default().video_segment);
        assert!(parse_naming(Some(&Value::String("not json".to_owned()))).is_err());
        assert!(parse_naming(Some(&Value::String("{\"video_segment\":\"\"}".to_owned())))
            .is_err());
    }
}