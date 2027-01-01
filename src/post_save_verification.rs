//! Post-save verification: a saved rip, recording, or conversion is checked
//! against the source it came from and the requirements the job carried.
//!
//! The checks compare the chapter count, the runtime, the presence of the
//! selected audio and subtitle tracks, the audio and video stream timing, the
//! identified audio languages, and — to the extent the existing decoders
//! allow — the perceptual picture quality of the output against the source.
//! Every result is persisted as one JSON record in the review queue, where it
//! can be listed, re-verified, and marked reviewed. Verification only ever
//! reads the source and the saved media; neither is deleted or modified.
//!
//! Every check and tolerance is configurable at runtime: the request fields
//! below are merged over the `post_save_verification.*` settings-registry
//! descriptors, which the GUI, the CLI, and the RPC surface all write.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use disc_library::audio_codecs::normalize_language_code;
use disc_library::media_pipeline::source::SourceKind;

type R<T> = Result<T, String>;

/// The operation name as it appears in the operations registry.
pub(crate) const OPERATION: &str = "post_save_verification";

/// The settings-registry key prefix the runtime knobs live under.
pub(crate) const SETTINGS_PREFIX: &str = "post_save_verification.";

/// Facts from the capture loop before the container is finalized. A recording
/// has no source file against which to measure picture similarity.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct CaptureExpectation {
    pub frames: u64,
    pub duration_ms: u64,
    pub audio_tracks: usize,
}

pub(crate) enum Reference<'a> {
    Media(&'a Path),
    Capture(CaptureExpectation),
}

/// The actions the operation dispatches on.
const ACTIONS: [&str; 4] = ["verify", "list", "review", "reverify"];

/// Every field the request table accepts, across all actions. The request is
/// validated against this set so a typo is refused instead of silently
/// ignored, while the settings merge is free to add any knob to any action.
const ALL_FIELDS: [&str; 31] = [
    "input",
    "action",
    "source",
    "output",
    "id",
    "job",
    "expected_chapters",
    "expected_runtime_ms",
    "audio_languages",
    "subtitle_languages",
    "expected_audio_tracks",
    "expected_subtitle_tracks",
    "status",
    "note",
    "check_chapters",
    "check_runtime",
    "check_tracks",
    "check_timing",
    "check_languages",
    "check_quality",
    "runtime_tolerance_ms",
    "chapter_tolerance",
    "timing_tolerance_ms",
    "quality_samples",
    "psnr_floor_db",
    "ssim_floor",
    "identify_languages",
    "measure_quality",
    "auto_verify",
    "workers",
    "queue_dir",
];

/// The fields that may be persisted as saved operation defaults. The
/// request-only fields (paths, action, id, expectations, review state) are
/// refused here exactly as the engine refuses them for every operation.
const SAVED_DEFAULT_FIELDS: [&str; 17] = [
    "check_chapters",
    "check_runtime",
    "check_tracks",
    "check_timing",
    "check_languages",
    "check_quality",
    "runtime_tolerance_ms",
    "chapter_tolerance",
    "timing_tolerance_ms",
    "quality_samples",
    "psnr_floor_db",
    "ssim_floor",
    "identify_languages",
    "measure_quality",
    "auto_verify",
    "workers",
    "queue_dir",
];

/// The resolved checks and tolerances one verification runs with.
#[derive(Clone, Debug)]
struct Checks {
    runtime_tolerance_ms: u64,
    chapter_tolerance: u64,
    timing_tolerance_ms: u64,
    quality_samples: usize,
    psnr_floor_db: f64,
    ssim_floor: f64,
    identify_languages: bool,
    measure_quality: bool,
    auto_verify: bool,
    workers: usize,
    queue_dir: String,
    check_chapters: bool,
    check_runtime: bool,
    check_tracks: bool,
    check_timing: bool,
    check_languages: bool,
    check_quality: bool,
}

impl Default for Checks {
    fn default() -> Self {
        Self {
            runtime_tolerance_ms: 500,
            chapter_tolerance: 0,
            timing_tolerance_ms: 50,
            quality_samples: 6,
            psnr_floor_db: 30.0,
            ssim_floor: 0.75,
            identify_languages: true,
            measure_quality: true,
            auto_verify: true,
            workers: 0,
            queue_dir: String::new(),
            check_chapters: true,
            check_runtime: true,
            check_tracks: true,
            check_timing: true,
            check_languages: true,
            check_quality: true,
        }
    }
}

impl Checks {
    /// Read every knob from the merged request fields, falling back to the
    /// built-in default for each key the request does not name.
    fn from_fields(fields: &Map<String, Value>) -> R<Checks> {
        let defaults = Checks::default();
        let as_usize = |key: &str, value: u64| -> R<usize> {
            usize::try_from(value)
                .map_err(|_| format!("{key} exceeds the platform address range"))
        };
        Ok(Checks {
            runtime_tolerance_ms: opt_u64(fields, "runtime_tolerance_ms")?
                .unwrap_or(defaults.runtime_tolerance_ms),
            chapter_tolerance: opt_u64(fields, "chapter_tolerance")?
                .unwrap_or(defaults.chapter_tolerance),
            timing_tolerance_ms: opt_u64(fields, "timing_tolerance_ms")?
                .unwrap_or(defaults.timing_tolerance_ms),
            quality_samples: {
                let value =
                    opt_u64(fields, "quality_samples")?.unwrap_or(defaults.quality_samples as u64);
                if value < 1 {
                    return Err("quality_samples must be at least 1".into());
                }
                as_usize("quality_samples", value)?
            },
            psnr_floor_db: finite("psnr_floor_db", opt_f64(fields, "psnr_floor_db")?)?
                .unwrap_or(defaults.psnr_floor_db),
            ssim_floor: finite("ssim_floor", opt_f64(fields, "ssim_floor")?)?
                .unwrap_or(defaults.ssim_floor),
            identify_languages: opt_bool(fields, "identify_languages")?
                .unwrap_or(defaults.identify_languages),
            measure_quality: opt_bool(fields, "measure_quality")?.unwrap_or(defaults.measure_quality),
            auto_verify: opt_bool(fields, "auto_verify")?.unwrap_or(defaults.auto_verify),
            workers: as_usize(
                "workers",
                opt_u64(fields, "workers")?.unwrap_or(defaults.workers as u64),
            )?,
            queue_dir: opt_text(fields, "queue_dir")?.unwrap_or(defaults.queue_dir.clone()),
            check_chapters: opt_bool(fields, "check_chapters")?.unwrap_or(defaults.check_chapters),
            check_runtime: opt_bool(fields, "check_runtime")?.unwrap_or(defaults.check_runtime),
            check_tracks: opt_bool(fields, "check_tracks")?.unwrap_or(defaults.check_tracks),
            check_timing: opt_bool(fields, "check_timing")?.unwrap_or(defaults.check_timing),
            check_languages: opt_bool(fields, "check_languages")?
                .unwrap_or(defaults.check_languages),
            check_quality: opt_bool(fields, "check_quality")?.unwrap_or(defaults.check_quality),
        })
    }

    /// The resolved settings as a JSON object, recorded with every verdict.
    fn json(&self) -> Value {
        json!({
            "runtime_tolerance_ms": self.runtime_tolerance_ms,
            "chapter_tolerance": self.chapter_tolerance,
            "timing_tolerance_ms": self.timing_tolerance_ms,
            "quality_samples": self.quality_samples,
            "psnr_floor_db": self.psnr_floor_db,
            "ssim_floor": self.ssim_floor,
            "identify_languages": self.identify_languages,
            "measure_quality": self.measure_quality,
            "auto_verify": self.auto_verify,
            "workers": self.workers,
            "check_chapters": self.check_chapters,
            "check_runtime": self.check_runtime,
            "check_tracks": self.check_tracks,
            "check_timing": self.check_timing,
            "check_languages": self.check_languages,
            "check_quality": self.check_quality,
        })
    }
}

fn type_name_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn opt_u64(fields: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a whole number")),
        Some(other) => Err(format!("{key} must be a number, found {}", type_name_of(other))),
    }
}

fn opt_f64(fields: &Map<String, Value>, key: &str) -> R<Option<f64>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => Ok(number.as_f64()),
        Some(other) => Err(format!("{key} must be a number, found {}", type_name_of(other))),
    }
}

fn finite(key: &str, value: Option<f64>) -> R<Option<f64>> {
    match value {
        None => Ok(None),
        Some(value) if value.is_finite() => Ok(Some(value)),
        Some(_) => Err(format!("{key} must be a finite number")),
    }
}

fn opt_bool(fields: &Map<String, Value>, key: &str) -> R<Option<bool>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(other) => Err(format!("{key} must be a boolean, found {}", type_name_of(other))),
    }
}

fn opt_text(fields: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(other) => Err(format!("{key} must be text, found {}", type_name_of(other))),
    }
}

/// One stream of a probed medium.
#[derive(Clone, Debug)]
struct StreamInfo {
    kind: &'static str,
    language: Option<String>,
    codec: String,
    duration_ms: Option<u64>,
    start_ms: Option<u64>,
}

/// One chapter of a probed medium.
#[derive(Clone, Debug)]
struct ChapterInfo {
    start_ms: u64,
    end_ms: u64,
    label: String,
}

/// What the prober could read from one file. A dimension the prober cannot
/// read stays `None` or empty, and the checks report it as unmeasured rather
/// than guessing.
#[derive(Clone, Debug)]
struct MediaProbe {
    container: String,
    readable: bool,
    note: Option<String>,
    duration_ms: Option<u64>,
    video_frames: Option<u64>,
    chapters: Vec<ChapterInfo>,
    streams: Vec<StreamInfo>,
}

impl MediaProbe {
    fn unreadable(note: String) -> Self {
        Self {
            container: String::new(),
            readable: false,
            note: Some(note),
            duration_ms: None,
            video_frames: None,
            chapters: Vec::new(),
            streams: Vec::new(),
        }
    }

    fn json(&self) -> Value {
        json!({
            "container": self.container,
            "readable": self.readable,
            "note": self.note,
            "duration_ms": self.duration_ms,
            "video_frames": self.video_frames,
            "chapters": self.chapters.iter().map(|chapter| json!({
                "start_ms": chapter.start_ms,
                "end_ms": chapter.end_ms,
                "label": chapter.label,
            })).collect::<Vec<_>>(),
            "streams": self.streams.iter().map(|stream| json!({
                "kind": stream.kind,
                "language": stream.language,
                "codec": stream.codec,
                "duration_ms": stream.duration_ms,
                "start_ms": stream.start_ms,
            })).collect::<Vec<_>>(),
        })
    }

    fn streams_of(&self, kind: &str) -> Vec<&StreamInfo> {
        self.streams
            .iter()
            .filter(|stream| stream.kind == kind)
            .collect()
    }

    fn languages_of(&self, kind: &str) -> Vec<String> {
        let mut seen: Vec<String> = Vec::new();
        for stream in self.streams_of(kind) {
            if let Some(language) = &stream.language {
                if !seen.iter().any(|existing| existing == language) {
                    seen.push(language.clone());
                }
            }
        }
        seen
    }
}

fn language_of(bytes: &[u8; 3]) -> Option<String> {
    let text = String::from_utf8_lossy(bytes).trim().to_ascii_lowercase();
    if text.is_empty() || text == "und" {
        None
    } else {
        Some(text)
    }
}

fn handler_kind(handler: &[u8]) -> Option<&'static str> {
    match handler {
        b"vide" => Some("video"),
        b"soun" => Some("audio"),
        b"subt" | b"text" | b"tx3g" => Some("subtitle"),
        _ => None,
    }
}

fn probe_mp4(path: &Path) -> MediaProbe {
    let mut probe = MediaProbe {
        container: "mp4".into(),
        readable: true,
        note: None,
        duration_ms: None,
        video_frames: None,
        chapters: Vec::new(),
        streams: Vec::new(),
    };
    let tracks = match disc_library::media_pipeline::mp4::read_tracks(path) {
        Ok(tracks) => tracks,
        Err(error) => {
            probe.readable = false;
            probe.note = Some(error);
            return probe;
        }
    };
    let mut last_end = 0u64;
    for track in &tracks {
        let Some(kind) = handler_kind(&track.handler) else {
            continue;
        };
        if kind == "video" && probe.video_frames.is_none() {
            probe.video_frames = Some(track.sizes.len() as u64);
        }
        let duration_ms = if track.timescale > 0 {
            Some(track.duration_ticks.saturating_mul(1000) / u64::from(track.timescale))
        } else {
            None
        };
        let start_ms = track.start_delay_ms.saturating_add(if track.movie_timescale > 0 {
            track.edit_delay_ticks.saturating_mul(1000) / u64::from(track.movie_timescale)
        } else {
            0
        });
        last_end = last_end.max(start_ms.saturating_add(duration_ms.unwrap_or(0)));
        probe.streams.push(StreamInfo {
            kind,
            language: language_of(&track.language),
            codec: track.codec.clone(),
            duration_ms,
            start_ms: Some(start_ms),
        });
    }
    probe.duration_ms = (last_end > 0).then_some(last_end);
    if let Ok(chapters) = disc_library::media_pipeline::mp4::read_chapters(path) {
        probe.chapters = chapters
            .iter()
            .filter(|chapter| chapter.kind == disc_library::media_pipeline::types::MarkerKind::Chapter)
            .map(|chapter| ChapterInfo {
                start_ms: chapter.start_ms,
                end_ms: chapter.end_ms,
                label: chapter.label.clone(),
            })
            .collect();
    }
    probe
}

fn probe_mkv(path: &Path) -> MediaProbe {
    let mut probe = MediaProbe {
        container: "matroska".into(),
        readable: true,
        note: None,
        duration_ms: None,
        video_frames: None,
        chapters: Vec::new(),
        streams: Vec::new(),
    };
    let meta = match disc_library::media_pipeline::mkv::read_mkv_metadata(path) {
        Ok(meta) => meta,
        Err(error) => {
            probe.readable = false;
            probe.note = Some(error);
            return probe;
        }
    };
    probe.duration_ms = (meta.duration_ms > 0).then_some(meta.duration_ms);
    for track in &meta.tracks {
        let kind = match track.track_type {
            1 => "video",
            2 => "audio",
            17 => "subtitle",
            _ => continue,
        };
        probe.streams.push(StreamInfo {
            kind,
            language: language_of(&track.language),
            codec: track.codec_id.clone(),
            // The track's declared default duration is the honest per-stream
            // figure the header carries; the clusters are not scanned.
            duration_ms: (track.default_duration_ns > 0)
                .then(|| track.default_duration_ns / 1_000_000),
            start_ms: None,
        });
    }
    probe.chapters = meta
        .chapters
        .iter()
        .filter(|chapter| chapter.kind == disc_library::media_pipeline::types::MarkerKind::Chapter)
        .map(|chapter| ChapterInfo {
            start_ms: chapter.start_ms,
            end_ms: chapter.end_ms,
            label: chapter.label.clone(),
        })
        .collect();
    probe
}

fn probe_generic(path: &Path, kind: SourceKind) -> MediaProbe {
    let container = match kind {
        SourceKind::Mp4 => "mp4",
        SourceKind::Matroska => "matroska",
        SourceKind::Avi => "avi",
        SourceKind::Asf => "asf",
        SourceKind::ProgramStream => "program_stream",
        SourceKind::TransportStream => "transport_stream",
        SourceKind::Mpeg2Elementary => "mpeg2_elementary",
        SourceKind::Ac3Elementary => "ac3_elementary",
        SourceKind::Wav => "wav",
        SourceKind::Legacy(_) => "legacy",
    };
    let mut probe = MediaProbe {
        container: container.into(),
        readable: true,
        note: None,
        duration_ms: None,
        video_frames: None,
        chapters: Vec::new(),
        streams: Vec::new(),
    };
    match disc_library::media_pipeline::source::probe(path) {
        Ok(info) => {
            probe.duration_ms = (info.ticks > 0).then(|| info.ticks / 10_000);
            if info.video != 0 {
                probe.streams.push(StreamInfo {
                    kind: "video",
                    language: None,
                    codec: disc_library::media_pipeline::source::codec_name(info.video).into(),
                    duration_ms: probe.duration_ms,
                    start_ms: Some(0),
                });
            }
            if info.audio != 0 {
                probe.streams.push(StreamInfo {
                    kind: "audio",
                    language: None,
                    codec: disc_library::media_pipeline::source::codec_name(info.audio).into(),
                    duration_ms: probe.duration_ms,
                    start_ms: Some(0),
                });
            }
        }
        Err(error) => {
            probe.readable = false;
            probe.note = Some(error);
        }
    }
    probe
}

fn probe_wav(path: &Path) -> MediaProbe {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) => return MediaProbe::unreadable(format!("Cannot open WAV: {error}")),
    };
    let file_len = match file.metadata() {
        Ok(meta) => meta.len(),
        Err(error) => return MediaProbe::unreadable(format!("Cannot stat WAV: {error}")),
    };
    let mut header = [0u8; 12];
    if file.read_exact(&mut header).is_err()
        || &header[0..4] != b"RIFF"
        || &header[8..12] != b"WAVE"
    {
        return MediaProbe::unreadable("Invalid RIFF WAVE header".into());
    }
    let mut format: Option<(u32, u16, u16, u16, u16)> = None;
    loop {
        let mut chunk = [0u8; 8];
        if file.read_exact(&mut chunk).is_err() {
            return MediaProbe::unreadable("WAV file has no data chunk".into());
        }
        let len = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        let start = match file.stream_position() {
            Ok(pos) => pos,
            Err(error) => return MediaProbe::unreadable(format!("Cannot seek WAV: {error}")),
        };
        match &chunk[..4] {
            b"fmt " if len >= 16 => {
                let mut fmt = [0u8; 26];
                let n = (len as usize).min(fmt.len());
                if file.read_exact(&mut fmt[..n]).is_err() {
                    return MediaProbe::unreadable("Truncated WAV fmt chunk".into());
                }
                let word = |at: usize| u16::from_le_bytes([fmt[at], fmt[at + 1]]);
                let tag = if word(0) == 0xfffe && n >= 26 {
                    word(24)
                } else {
                    word(0)
                };
                let channels = word(2);
                let rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
                let block_align = word(12);
                let bits = word(14);
                format = Some((rate, channels, bits, block_align, tag));
            }
            b"data" => {
                let Some((rate, channels, bits, block_align, tag)) = format else {
                    return MediaProbe::unreadable("WAV file has incomplete fmt chunk".into());
                };
                let frame_bytes = if block_align > 0 {
                    u64::from(block_align)
                } else {
                    u64::from(channels).saturating_mul(u64::from(bits / 8))
                };
                if rate == 0 || channels == 0 || frame_bytes == 0 || u64::from(len) % frame_bytes != 0
                {
                    return MediaProbe::unreadable("Incomplete WAV format or sample frame".into());
                }
                if start.saturating_add(u64::from(len)) > file_len {
                    return MediaProbe::unreadable("Truncated WAV sample data".into());
                }
                let frames = u64::from(len) / frame_bytes;
                let duration_ms = (frames > 0)
                    .then(|| (u128::from(frames) * 1000 / u128::from(rate)) as u64);
                let codec = match (tag, bits) {
                    (1, 8) => "pcm_u8",
                    (1, 16) => "pcm_s16le",
                    (1, 24) => "pcm_s24le",
                    (1, 32) => "pcm_s32le",
                    (3, 32) => "pcm_f32le",
                    (3, 64) => "pcm_f64le",
                    _ => "pcm",
                };
                return MediaProbe {
                    container: "wav".into(),
                    readable: true,
                    note: None,
                    duration_ms,
                    video_frames: None,
                    chapters: Vec::new(),
                    streams: vec![StreamInfo {
                        kind: "audio",
                        language: None,
                        codec: codec.into(),
                        duration_ms,
                        start_ms: Some(0),
                    }],
                };
            }
            _ => {}
        }
        let next = start
            .saturating_add(u64::from(len))
            .saturating_add(u64::from(len & 1));
        if next > file_len || file.seek(SeekFrom::Start(next)).is_err() {
            return MediaProbe::unreadable("Truncated WAV chunk".into());
        }
    }
}

fn probe_flac(path: &Path) -> MediaProbe {
    use std::io::{BufReader, Read};
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) => return MediaProbe::unreadable(format!("Cannot open FLAC: {error}")),
    };
    let mut reader = BufReader::new(file);
    let header = match disc_library::audio_codecs::flac::read_flac_header(&mut reader) {
        Ok(header) => header,
        Err(error) => return MediaProbe::unreadable(error),
    };
    if header.info.total_samples > 0 {
        let mut sync = [0u8; 2];
        if reader.read_exact(&mut sync).is_err()
            || sync[0] != 0xFF
            || (sync[1] & 0xFC) != 0xF8
        {
            return MediaProbe::unreadable(
                "Truncated or invalid FLAC audio frame data after metadata".into(),
            );
        }
    }
    let duration_ms = (header.info.total_samples > 0 && header.info.sample_rate > 0).then(|| {
        (u128::from(header.info.total_samples) * 1000 / u128::from(header.info.sample_rate)) as u64
    });
    MediaProbe {
        container: "flac".into(),
        readable: true,
        note: None,
        duration_ms,
        video_frames: None,
        chapters: Vec::new(),
        streams: vec![StreamInfo {
            kind: "audio",
            language: language_of(&header.language),
            codec: "flac".into(),
            duration_ms,
            start_ms: Some(0),
        }],
    }
}

fn probe_media(path: &Path) -> MediaProbe {
    use std::io::Read;
    if !path.is_file() {
        return MediaProbe::unreadable(format!("{} is not a file", path.display()));
    }
    if let Ok(mut file) = std::fs::File::open(path) {
        let mut head = [0u8; 12];
        if let Ok(n) = file.read(&mut head) {
            if n >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE" {
                return probe_wav(path);
            }
            if n >= 4 && &head[0..4] == b"fLaC" {
                return probe_flac(path);
            }
        }
    }
    let kind = match disc_library::media_pipeline::source::detect(path) {
        Ok(kind) => kind,
        Err(error) => return MediaProbe::unreadable(error),
    };
    match kind {
        SourceKind::Mp4 => probe_mp4(path),
        SourceKind::Matroska => probe_mkv(path),
        _ => probe_generic(path, kind),
    }
}

/// One check outcome as it is persisted and rendered.
fn outcome(
    name: &str,
    status: &str,
    expected: Value,
    measured: Value,
    tolerance: Value,
    issue: Option<String>,
    fix: Option<String>,
    detail: Value,
) -> Value {
    let (issue, fix) = if status == "unmeasured" {
        let reason = detail["reason"].as_str().unwrap_or("measurement unavailable");
        (
            Some(format!("{name} could not be measured: {reason}")),
            Some(format!("check the media and the {name} expectation, then verify again")),
        )
    } else {
        (issue, fix)
    };
    json!({
        "name": name,
        "status": status,
        "expected": expected,
        "measured": measured,
        "tolerance": tolerance,
        "issue": issue,
        "fix": fix,
        "detail": detail,
    })
}

fn disabled_outcome(name: &str) -> Value {
    outcome(name, "disabled", Value::Null, Value::Null, Value::Null, None, None, json!({}))
}

fn split_languages(text: &str) -> Vec<String> {
    text.split([',', ';', '|', '\n'])
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(|token| {
            let code = normalize_language_code(token);
            String::from_utf8_lossy(&code).into_owned()
        })
        .collect()
}

fn expected_languages(request: &Map<String, Value>, key: &str, probe: &MediaProbe, kind: &str) -> Vec<String> {
    match request.get(key).and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => split_languages(text),
        _ => probe.languages_of(kind),
    }
}

fn check_chapters(request: &Map<String, Value>, src: &MediaProbe, out: &MediaProbe, checks: &Checks) -> Value {
    if !checks.check_chapters {
        return disabled_outcome("chapters");
    }
    let expected = match opt_u64(request, "expected_chapters") {
        Ok(Some(value)) => Some(value),
        _ => (!src.chapters.is_empty()).then_some(src.chapters.len() as u64),
    };
    let Some(expected) = expected else {
        return outcome(
            "chapters",
            "unmeasured",
            Value::Null,
            json!(out.chapters.len()),
            json!(checks.chapter_tolerance),
            None,
            None,
            json!({"reason": "the source carries no chapter table and the request names no expected count"}),
        );
    };
    let measured = out.chapters.len() as u64;
    let difference = measured.abs_diff(expected);
    if difference <= checks.chapter_tolerance {
        return outcome(
            "chapters",
            "passed",
            json!(expected),
            json!(measured),
            json!(checks.chapter_tolerance),
            None,
            None,
            json!({"labels": out.chapters.iter().map(|c| &c.label).collect::<Vec<_>>()}),
        );
    }
    outcome(
        "chapters",
        "failed",
        json!(expected),
        json!(measured),
        json!(checks.chapter_tolerance),
        Some(format!(
            "the output carries {measured} chapters but {expected} were expected (difference {difference})"
        )),
        Some(format!(
            "re-run the job with chapter passthrough enabled, or re-export the output with the source chapter map so all {expected} chapters survive"
        )),
        json!({"source_chapters": src.chapters.len(), "difference": difference}),
    )
}

fn check_runtime(request: &Map<String, Value>, src: &MediaProbe, out: &MediaProbe, checks: &Checks) -> Value {
    let expected = match opt_u64(request, "expected_runtime_ms") {
        Ok(Some(value)) => Some(value),
        _ => src.duration_ms,
    };
    runtime_outcome(expected, out.duration_ms, checks)
}

fn runtime_outcome(expected: Option<u64>, measured: Option<u64>, checks: &Checks) -> Value {
    if !checks.check_runtime {
        return disabled_outcome("runtime");
    }
    let Some(expected) = expected else {
        return outcome(
            "runtime",
            "unmeasured",
            Value::Null,
            measured.map_or(Value::Null, |value| json!(value)),
            json!(checks.runtime_tolerance_ms),
            None,
            None,
            json!({"reason": "the source runtime is not measurable and the request names no expected runtime"}),
        );
    };
    let Some(measured) = measured else {
        return outcome(
            "runtime",
            "unmeasured",
            json!(expected),
            Value::Null,
            json!(checks.runtime_tolerance_ms),
            None,
            None,
            json!({"reason": "the output runtime is not measurable"}),
        );
    };
    let difference = measured.abs_diff(expected);
    if difference <= checks.runtime_tolerance_ms {
        return outcome(
            "runtime",
            "passed",
            json!(expected),
            json!(measured),
            json!(checks.runtime_tolerance_ms),
            None,
            None,
            json!({}),
        );
    }
    let direction = if measured < expected { "short" } else { "long" };
    outcome(
        "runtime",
        "failed",
        json!(expected),
        json!(measured),
        json!(checks.runtime_tolerance_ms),
        Some(format!(
            "the output runtime is {difference} ms {direction} of the {expected} ms expectation"
        )),
        Some(format!(
            "re-run the job without a trim range, or check the encoder duration handling; the output is {difference} ms {direction}"
        )),
        json!({"difference_ms": difference, "direction": direction}),
    )
}

fn check_tracks(request: &Map<String, Value>, src: &MediaProbe, out: &MediaProbe, checks: &Checks) -> Value {
    if !checks.check_tracks {
        return disabled_outcome("tracks");
    }
    let audio_expected = expected_languages(request, "audio_languages", src, "audio");
    let subtitle_expected = expected_languages(request, "subtitle_languages", src, "subtitle");
    let audio_measured: Vec<String> = out
        .streams_of("audio")
        .iter()
        .filter_map(|stream| stream.language.clone())
        .collect();
    let subtitle_measured: Vec<String> = out
        .streams_of("subtitle")
        .iter()
        .filter_map(|stream| stream.language.clone())
        .collect();
    let mut issues: Vec<String> = Vec::new();
    let mut expected: Vec<Value> = Vec::new();
    for language in &audio_expected {
        expected.push(json!({"kind": "audio", "language": language}));
        if !audio_measured.iter().any(|found| found == language) {
            issues.push(format!("audio track \"{language}\" is missing from the output"));
        }
    }
    for language in &subtitle_expected {
        expected.push(json!({"kind": "subtitle", "language": language}));
        if !subtitle_measured.iter().any(|found| found == language) {
            issues.push(format!("subtitle track \"{language}\" is missing from the output"));
        }
    }
    if let Ok(Some(count)) = opt_u64(request, "expected_audio_tracks") {
        expected.push(json!({"kind": "audio", "minimum": count}));
        if (out.streams_of("audio").len() as u64) < count {
            issues.push(format!(
                "the output carries {} audio tracks but {count} were expected",
                out.streams_of("audio").len()
            ));
        }
    }
    if let Ok(Some(count)) = opt_u64(request, "expected_subtitle_tracks") {
        expected.push(json!({"kind": "subtitle", "minimum": count}));
        if (out.streams_of("subtitle").len() as u64) < count {
            issues.push(format!(
                "the output carries {} subtitle tracks but {count} were expected",
                out.streams_of("subtitle").len()
            ));
        }
    }
    if expected.is_empty() {
        return outcome(
            "tracks",
            "unmeasured",
            Value::Null,
            json!({"audio": audio_measured, "subtitles": subtitle_measured}),
            Value::Null,
            None,
            None,
            json!({"reason": "no audio or subtitle languages were expected"}),
        );
    }
    if issues.is_empty() {
        return outcome(
            "tracks",
            "passed",
            json!(expected),
            json!({"audio": audio_measured, "subtitles": subtitle_measured}),
            Value::Null,
            None,
            None,
            json!({}),
        );
    }
    outcome(
        "tracks",
        "failed",
        json!(expected),
        json!({"audio": audio_measured, "subtitles": subtitle_measured}),
        Value::Null,
        Some(issues.join("; ")),
        Some(
            "re-run the job with the missing tracks selected in output.audio_track_languages, or from the source title's track list"
                .into(),
        ),
        json!({"missing": issues}),
    )
}

fn check_timing(src: &MediaProbe, out: &MediaProbe, checks: &Checks) -> Value {
    if !checks.check_timing {
        return disabled_outcome("timing");
    }
    let mut issues: Vec<Value> = Vec::new();
    let mut compared = Vec::new();
    let mut used: Vec<usize> = Vec::new();
    for stream in out.streams.iter().filter(|s| matches!(s.kind, "video" | "audio")) {
        let unique = out.streams_of(stream.kind).len() == 1 && src.streams_of(stream.kind).len() == 1;
        let match_index = src
            .streams
            .iter()
            .enumerate()
            .find(|(index, other)| {
                if used.contains(index) || other.kind != stream.kind {
                    return false;
                }
                match (&stream.language, &other.language) {
                    (Some(a), Some(b)) => a == b,
                    _ => unique,
                }
            })
            .map(|(index, _)| index);
        let Some(match_index) = match_index else {
            continue;
        };
        used.push(match_index);
        let other = &src.streams[match_index];
        if stream.start_ms.zip(other.start_ms).is_none()
            && stream.duration_ms.zip(other.duration_ms).is_none()
        {
            continue;
        }
        let mut row = json!({
            "kind": stream.kind,
            "language": stream.language,
            "output_start_ms": stream.start_ms,
            "source_start_ms": other.start_ms,
            "output_duration_ms": stream.duration_ms,
            "source_duration_ms": other.duration_ms,
        });
        let mut failed = false;
        if let (Some(a), Some(b)) = (stream.start_ms, other.start_ms) {
            let difference = a.abs_diff(b);
            row["start_difference_ms"] = json!(difference);
            if difference > checks.timing_tolerance_ms {
                failed = true;
                issues.push(json!({
                    "kind": stream.kind,
                    "language": stream.language,
                    "issue": format!("the {} stream starts {difference} ms away from the source", stream.kind),
                    "fix": "check the encoder delay and edit-list handling; the stream offset exceeds the timing tolerance",
                }));
            }
        }
        if let (Some(a), Some(b)) = (stream.duration_ms, other.duration_ms) {
            let difference = a.abs_diff(b);
            row["duration_difference_ms"] = json!(difference);
            if difference > checks.runtime_tolerance_ms {
                failed = true;
                issues.push(json!({
                    "kind": stream.kind,
                    "language": stream.language,
                    "issue": format!("the {} stream duration differs from the source by {difference} ms", stream.kind),
                    "fix": "re-run the conversion over the full title; the stream duration exceeds the runtime tolerance",
                }));
            }
        }
        row["failed"] = json!(failed);
        compared.push(row);
    }
    if compared.is_empty() {
        return outcome(
            "timing",
            "unmeasured",
            Value::Null,
            Value::Null,
            json!({"start_ms": checks.timing_tolerance_ms, "duration_ms": checks.runtime_tolerance_ms}),
            None,
            None,
            json!({"reason": "no audio or video stream could be paired between source and output"}),
        );
    }
    if issues.is_empty() {
        return outcome(
            "timing",
            "passed",
            Value::Null,
            json!(compared),
            json!({"start_ms": checks.timing_tolerance_ms, "duration_ms": checks.runtime_tolerance_ms}),
            None,
            None,
            json!({"pairs_compared": compared.len()}),
        );
    }
    outcome(
        "timing",
        "failed",
        Value::Null,
        json!(compared),
        json!({"start_ms": checks.timing_tolerance_ms, "duration_ms": checks.runtime_tolerance_ms}),
        Some(
            issues
                .iter()
                .filter_map(|issue| issue["issue"].as_str())
                .collect::<Vec<_>>()
                .join("; "),
        ),
        Some(
            issues
                .iter()
                .filter_map(|issue| issue["fix"].as_str())
                .collect::<Vec<_>>()
                .join("; "),
        ),
        json!({"pairs_compared": compared.len()}),
    )
}

fn check_languages(request: &Map<String, Value>, src: &MediaProbe, out: &MediaProbe, checks: &Checks) -> Value {
    if !checks.check_languages || !checks.identify_languages {
        return disabled_outcome("languages");
    }
    let mut expected: Vec<String> = Vec::new();
    let mut expected_by_kind: Vec<(&'static str, String)> = Vec::new();
    let mut unresolvable: Vec<String> = Vec::new();
    for (key, kind) in [("audio_languages", "audio"), ("subtitle_languages", "subtitle")] {
        if let Some(text) = request
            .get(key)
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
        {
            for token in text
                .split([',', ';', '|', '\n'])
                .map(str::trim)
                .filter(|token| !token.is_empty())
            {
                let code = normalize_language_code(token);
                let normalized = String::from_utf8_lossy(&code).into_owned();
                if normalized == "und" {
                    unresolvable.push(token.to_owned());
                } else {
                    if !expected.contains(&normalized) {
                        expected.push(normalized.clone());
                    }
                    if !expected_by_kind
                        .iter()
                        .any(|(existing_kind, existing_lang)| {
                            *existing_kind == kind && existing_lang == &normalized
                        })
                    {
                        expected_by_kind.push((kind, normalized));
                    }
                }
            }
        } else {
            for language in src.languages_of(kind) {
                if !expected.contains(&language) {
                    expected.push(language.clone());
                }
                if !expected_by_kind
                    .iter()
                    .any(|(existing_kind, existing_lang)| {
                        *existing_kind == kind && existing_lang == &language
                    })
                {
                    expected_by_kind.push((kind, language));
                }
            }
        }
    }
    let identified: Vec<Value> = out
        .streams
        .iter()
        .filter(|stream| matches!(stream.kind, "audio" | "subtitle"))
        .map(|stream| {
            json!({
                "kind": stream.kind,
                "language": stream.language,
                "codec": stream.codec,
            })
        })
        .collect();
    let mut issues: Vec<String> = Vec::new();
    let mut missing: Vec<Value> = Vec::new();
    for token in &unresolvable {
        issues.push(format!("language tag \"{token}\" could not be identified"));
    }
    if !expected.is_empty() {
        for stream in out.streams_of("audio").into_iter().chain(out.streams_of("subtitle")) {
            if stream.language.is_none() {
                issues.push(format!(
                    "the output {} track is carried without an identified language",
                    stream.kind
                ));
            }
        }
    }
    for (kind, language) in &expected_by_kind {
        let measured = out.languages_of(kind);
        if !measured.iter().any(|found| found == language) {
            missing.push(json!({"kind": kind, "language": language}));
            issues.push(format!(
                "expected {kind} language \"{language}\" is missing from the output"
            ));
        }
    }
    if expected.is_empty() && unresolvable.is_empty() {
        return outcome(
            "languages",
            "unmeasured",
            Value::Null,
            json!(identified),
            Value::Null,
            None,
            None,
            json!({"reason": "no audio or subtitle languages were expected"}),
        );
    }
    if issues.is_empty() {
        return outcome(
            "languages",
            "passed",
            json!(expected),
            json!(identified),
            Value::Null,
            None,
            None,
            json!({}),
        );
    }
    outcome(
        "languages",
        "failed",
        json!(expected),
        json!(identified),
        Value::Null,
        Some(issues.join("; ")),
        Some(
            "include the expected audio and subtitle tracks and set their track languages on the output (output.audio_track_languages or the source track names) so every expected language is present and identified"
                .into(),
        ),
        json!({"unresolvable": unresolvable, "missing": missing}),
    )
}

fn check_quality(
    source: &Path,
    output: &Path,
    checks: &Checks,
) -> R<(Value, Option<Value>)> {
    if !checks.check_quality || !checks.measure_quality {
        return Ok((disabled_outcome("quality"), None));
    }
    let report = match crate::comparison::quality_report(source, output, checks.quality_samples, checks.workers)
    {
        Ok(report) => report,
        Err(error) => {
            return Ok((
                outcome(
                    "quality",
                    "unmeasured",
                    json!({"psnr_floor_db": checks.psnr_floor_db, "ssim_floor": checks.ssim_floor}),
                    Value::Null,
                    Value::Null,
                    None,
                    None,
                    json!({"reason": error}),
                ),
                None,
            ));
        }
    };
    let psnr = report["mean_psnr_db"].as_f64();
    let ssim = report["mean_ssim"].as_f64();
    let compared = report["frames_compared"].as_u64().unwrap_or(0);
    let identical = compared > 0 && report["finite_psnr_frames"].as_u64() == Some(0);
    let sample_error = report["samples_detail"]
        .as_array()
        .and_then(|samples| samples.iter().find_map(|sample| sample["error"].as_str()));
    let Some(ssim) = ssim.filter(|_| {
        compared > 0 && (psnr.is_some() || identical) && sample_error.is_none()
    }) else {
        return Ok((
            outcome(
                "quality",
                "unmeasured",
                json!({"psnr_floor_db": checks.psnr_floor_db, "ssim_floor": checks.ssim_floor}),
                Value::Null,
                Value::Null,
                None,
                None,
                json!({"reason": sample_error.unwrap_or("incomplete picture quality measurements")}),
            ),
            Some(report),
        ));
    };
    let mut issues: Vec<String> = Vec::new();
    if let Some(psnr) = psnr {
        if psnr < checks.psnr_floor_db {
            issues.push(format!(
                "mean PSNR {psnr:.2} dB is below the {:.2} dB floor",
                checks.psnr_floor_db
            ));
        }
    }
    if !identical && ssim < checks.ssim_floor {
        issues.push(format!(
            "mean SSIM {ssim:.3} is below the {:.3} floor",
            checks.ssim_floor
        ));
    }
    let detail = json!({
        "frames_compared": compared,
        "identical": identical,
        "dimensions_matched": report["dimensions_matched"],
        "resampled_input": report["resampled_input"],
        "threads": report["threads"],
        "engine": report["engine"],
        "timing_aligned": report["timing_aligned"],
    });
    let quality = report.clone();
    if issues.is_empty() {
        return Ok((
            outcome(
                "quality",
                "passed",
                json!({"psnr_floor_db": checks.psnr_floor_db, "ssim_floor": checks.ssim_floor}),
                json!({"mean_psnr_db": psnr, "mean_ssim": ssim}),
                Value::Null,
                None,
                None,
                detail,
            ),
            Some(quality),
        ));
    }
    Ok((
        outcome(
            "quality",
            "failed",
            json!({"psnr_floor_db": checks.psnr_floor_db, "ssim_floor": checks.ssim_floor}),
            json!({"mean_psnr_db": psnr, "mean_ssim": ssim}),
            Value::Null,
            Some(issues.join("; ")),
            Some(
                "re-run the job at a higher bitrate or quality preset; the encoded pictures fall below the perceptual floors"
                    .into(),
            ),
            detail,
        ),
        Some(quality),
    ))
}

fn ms_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn sanitize_id(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    let mut previous_was_separator = false;
    for character in raw.trim().chars() {
        if character.is_ascii_alphanumeric() || character == '.' || character == '_' || character == '-'
        {
            cleaned.push(character);
            previous_was_separator = false;
        } else if !previous_was_separator && !cleaned.is_empty() {
            cleaned.push('-');
            previous_was_separator = true;
        }
    }
    while cleaned.ends_with('-') {
        cleaned.pop();
    }
    if cleaned.is_empty() {
        return "verification".into();
    }
    cleaned
}

fn new_id(output: &Path, root: &Path) -> String {
    let stem = output
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("output");
    let base = sanitize_id(stem);
    let mut id = format!("{base}-{}", ms_now());
    let mut suffix = 2;
    while root.join(format!("{id}.json")).exists() {
        id = format!("{base}-{}-{suffix}", ms_now());
        suffix += 1;
    }
    id
}

fn resolve_queue_dir(checks: &Checks) -> R<PathBuf> {
    let trimmed = checks.queue_dir.trim();
    if trimmed.is_empty() {
        return Ok(crate::queue::home().join("verification"));
    }
    Ok(PathBuf::from(trimmed))
}

fn record_path(root: &Path, id: &str) -> PathBuf {
    root.join(format!("{id}.json"))
}

fn save_record(root: &Path, record: &Value) -> R<()> {
    std::fs::create_dir_all(root)
        .map_err(|e| format!("Cannot create the review queue directory: {e}"))?;
    let id = record["id"]
        .as_str()
        .ok_or("The verification record carries no id")?;
    let final_path = record_path(root, id);
    let temporary = root.join(format!("{id}.{}.tmp", std::process::id()));
    let text = serde_json::to_string_pretty(record).map_err(|e| e.to_string())?;
    std::fs::write(&temporary, text).map_err(|e| format!("Cannot write the record: {e}"))?;
    std::fs::rename(&temporary, &final_path)
        .map_err(|e| format!("Cannot move the record into place: {e}"))?;
    Ok(())
}

fn load_record(root: &Path, id: &str) -> R<Value> {
    let path = record_path(root, id);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("Cannot read verification record {}: {e}", path.display()))?;
    let record: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Verification record {} is corrupt: {e}", path.display()))?;
    if record["id"].as_str() != Some(id) {
        return Err(format!("Verification record {} carries a different id", path.display()));
    }
    Ok(record)
}

fn list_records(root: &Path) -> R<Vec<Value>> {
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("Cannot read the review queue directory: {e}")),
    };
    let mut records: Vec<Value> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(record) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        if record["id"].is_string() {
            records.push(record);
        }
    }
    records.sort_by(|a, b| {
        b["updated_at_ms"]
            .as_u64()
            .unwrap_or(0)
            .cmp(&a["updated_at_ms"].as_u64().unwrap_or(0))
    });
    Ok(records)
}

pub(crate) fn findings(record: &Value) -> impl Iterator<Item = &Value> {
    record["checks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|check| matches!(check["status"].as_str(), Some("failed" | "unmeasured")))
}

fn summarize(record: &Value) -> Value {
    let open_issues: Vec<&Value> = findings(record).collect();
    json!({
        "id": record["id"],
        "job": record["job"],
        "source": record["source"],
        "output": record["output"],
        "status": record["status"],
        "reviewed": record["reviewed"],
        "created_at_ms": record["created_at_ms"],
        "updated_at_ms": record["updated_at_ms"],
        "open_issues": open_issues.len(),
        "first_issue": open_issues.first().and_then(|check| check["issue"].as_str()),
        "first_fix": open_issues.first().and_then(|check| check["fix"].as_str()),
    })
}

fn required_path(request: &Map<String, Value>, key: &str) -> R<PathBuf> {
    let text = request
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("The {key} path is required"))?;
    Ok(PathBuf::from(text))
}

fn required_id(request: &Map<String, Value>) -> R<String> {
    let text = request
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The id of the verification record is required")?;
    Ok(sanitize_id(text))
}

fn job_of(request: &Map<String, Value>, output: &Path) -> String {
    request
        .get("job")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(String::from)
        .unwrap_or_else(|| {
            output
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("post-save")
                .to_owned()
        })
}

fn probe_failure(role: &str, probe: &MediaProbe) -> Value {
    let reason = probe.note.as_deref().unwrap_or("unreadable media");
    outcome(
        "probe",
        "failed",
        Value::Null,
        Value::Null,
        Value::Null,
        Some(format!("the {role} cannot be read: {reason}")),
        Some(format!("check that the {role} file exists and is not truncated, then verify again")),
        json!({"input": role}),
    )
}

/// A capture can verify its submitted pictures, elapsed time and track plan.
/// Source-relative checks such as PSNR require a separate reference recording.
fn capture_outcomes(
    expected: CaptureExpectation,
    output: &Path,
    out: &mut MediaProbe,
    checks: &Checks,
) -> Vec<Value> {
    let mut reason = "the container does not expose a video sample count".to_owned();
    if out.streams_of("video").is_empty() {
        out.video_frames = Some(0);
    } else if out.container == "matroska" {
        let yolo = disc_library::memory_budget::effective_config().mode.is_yolo();
        match disc_library::media_pipeline::mkv::index_mkv_video_streaming_budgeted(output, yolo) {
            Ok(Some(index)) => out.video_frames = Some(index.track().packets.len() as u64),
            Ok(None) => reason = "no video stream could be indexed".into(),
            Err(error) => reason = error,
        }
    }
    let frames = match out.video_frames {
        Some(count) if count == expected.frames && count > 0 => outcome(
            "frames", "passed", json!(expected.frames), json!(count), json!(0),
            None, None, json!({}),
        ),
        Some(count) => outcome(
            "frames", "failed", json!(expected.frames), json!(count), json!(0),
            Some(format!("the recording contains {count} video frames for {} submitted", expected.frames)),
            Some("check the capture encoder and the finalized recording for dropped frames".into()),
            json!({}),
        ),
        None => outcome(
            "frames", "unmeasured", json!(expected.frames), Value::Null, json!(0),
            None, None, json!({"reason": reason}),
        ),
    };
    let audio = out.streams_of("audio").len();
    let tracks = if !checks.check_tracks {
        disabled_outcome("tracks")
    } else {
        let mismatch = audio != expected.audio_tracks;
        outcome(
            "tracks", if mismatch { "failed" } else { "passed" },
            json!({"audio": expected.audio_tracks}), json!({"audio": audio}), Value::Null,
            mismatch.then(|| format!("the recording contains {audio} audio tracks for {} configured", expected.audio_tracks)),
            mismatch.then(|| "check the recording audio sources and track routing".into()),
            json!({}),
        )
    };
    let runtime = runtime_outcome(Some(expected.duration_ms), out.duration_ms, checks);
    vec![frames, runtime, tracks]
}

/// Run one verification and persist its record. Shared by `verify` and
/// `reverify`; `id` and `created_at_ms` carry the existing identity on a
/// re-run.
fn run_verification(
    request: &Map<String, Value>,
    reference: Reference<'_>,
    output: &Path,
    job: &str,
    id: String,
    created_at_ms: u64,
) -> R<Value> {
    let checks = Checks::from_fields(request)?;
    let root = resolve_queue_dir(&checks)?;
    let mut out = probe_media(output);
    let mut outcomes = Vec::new();
    let mut quality = None;
    let mut source = None;
    let mut source_probe = None;
    let mut capture = None;
    if !out.readable {
        outcomes.push(probe_failure("output", &out));
    }
    match reference {
        Reference::Media(path) => {
            let src = probe_media(path);
            source = Some(path.display().to_string());
            source_probe = Some(src.json());
            if !src.readable {
                outcomes.push(probe_failure("source", &src));
            } else if out.readable && crate::comparison::same_file_target(path, output) {
                outcomes.push(outcome(
                    "probe", "failed", Value::Null, Value::Null, Value::Null,
                    Some("the source and output refer to the same file".into()),
                    Some("select an independent source for comparison".into()),
                    json!({"input": "source"}),
                ));
            } else if out.readable {
                let (pictures, report) = check_quality(path, output, &checks)?;
                quality = report;
                outcomes = vec![
                    check_chapters(request, &src, &out, &checks),
                    check_runtime(request, &src, &out, &checks),
                    check_tracks(request, &src, &out, &checks),
                    check_timing(&src, &out, &checks),
                    check_languages(request, &src, &out, &checks),
                    pictures,
                ];
            }
        }
        Reference::Capture(expected) => {
            capture = Some(expected);
            if out.readable {
                outcomes = capture_outcomes(expected, output, &mut out, &checks);
            }
        }
    }
    if outcomes.iter().all(|check| check["status"] == "disabled") {
        outcomes.push(outcome(
            "verification", "unmeasured", Value::Null, Value::Null, Value::Null,
            None, None, json!({"reason": "all checks are disabled"}),
        ));
    }
    let status = if outcomes.iter().any(|check| check["name"] == "probe") {
        "error"
    } else if outcomes.iter().all(|check| matches!(check["status"].as_str(), Some("passed" | "disabled"))) {
        "passed"
    } else {
        "issues"
    };
    let record = json!({
        "schema": 1,
        "id": id,
        "created_at_ms": created_at_ms,
        "updated_at_ms": ms_now(),
        "job": job,
        "source": source,
        "capture": capture,
        "output": output.display().to_string(),
        "status": status,
        "reviewed": false,
        "review_note": Value::Null,
        "checks": outcomes,
        "quality": quality,
        "probe": {"source": source_probe, "output": out.json()},
        "settings": checks.json(),
    });
    save_record(&root, &record)?;
    Ok(record)
}

fn verify_operation(request: &Map<String, Value>) -> R<Value> {
    let checks = Checks::from_fields(request)?;
    let source = required_path(request, "source")?;
    let output = required_path(request, "output")?;
    let root = resolve_queue_dir(&checks)?;
    let id = match request.get("id").and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => sanitize_id(text),
        _ => new_id(&output, &root),
    };
    run_verification(request, Reference::Media(&source), &output, &job_of(request, &output), id, ms_now())
}

fn reverify_operation(request: &Map<String, Value>) -> R<Value> {
    let checks = Checks::from_fields(request)?;
    let root = resolve_queue_dir(&checks)?;
    let id = required_id(request)?;
    let previous = load_record(&root, &id)?;
    let reference = match request.get("source").and_then(Value::as_str).map(str::trim) {
        Some(path) if !path.is_empty() => Reference::Media(Path::new(path)),
        _ if !previous["capture"].is_null() => Reference::Capture(
            serde_json::from_value(previous["capture"].clone())
                .map_err(|e| format!("Cannot read the capture expectations: {e}"))?,
        ),
        _ => Reference::Media(Path::new(
            previous["source"].as_str().ok_or("The stored record carries no source path")?,
        )),
    };
    let output = match request.get("output").and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => PathBuf::from(text.trim()),
        _ => PathBuf::from(
            previous["output"]
                .as_str()
                .ok_or("The stored record carries no output path")?,
        ),
    };
    let job = match request.get("job").and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => text.trim().to_owned(),
        _ => previous["job"].as_str().unwrap_or("post-save").to_owned(),
    };
    let created_at_ms = previous["created_at_ms"].as_u64().unwrap_or_else(ms_now);
    run_verification(request, reference, &output, &job, id, created_at_ms)
}

fn review_operation(request: &Map<String, Value>) -> R<Value> {
    let checks = Checks::from_fields(request)?;
    let root = resolve_queue_dir(&checks)?;
    let id = required_id(request)?;
    let mut record = load_record(&root, &id)?;
    let status = request
        .get("status")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("reviewed");
    match status {
        "reviewed" => record["reviewed"] = json!(true),
        "open" => record["reviewed"] = json!(false),
        other => return Err(format!("Unknown review status \"{other}\"; use reviewed or open")),
    }
    if let Some(note) = request.get("note").and_then(Value::as_str) {
        record["review_note"] = json!(note);
    }
    record["updated_at_ms"] = json!(ms_now());
    save_record(&root, &record)?;
    Ok(record)
}

fn list_operation(request: &Map<String, Value>) -> R<Value> {
    let checks = Checks::from_fields(request)?;
    let root = resolve_queue_dir(&checks)?;
    let records = list_records(&root)?;
    let open = records
        .iter()
        .filter(|record| {
            matches!(record["status"].as_str(), Some("issues" | "error"))
                && record["reviewed"] != json!(true)
        })
        .count();
    Ok(json!({
        "operation": OPERATION,
        "queue": root.display().to_string(),
        "count": records.len(),
        "open": open,
        "records": records.iter().map(summarize).collect::<Vec<_>>(),
    }))
}

/// Validate the request shape: every key is known, and each action carries
/// the fields it needs. The settings merge may add any knob to any action, so
/// the unknown-key check runs against the union of all fields.
fn validate_request(request: &Map<String, Value>) -> R<()> {
    for key in request.keys() {
        if !ALL_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown post_save_verification field {key:?}; the accepted fields are {}",
                ALL_FIELDS.join(", ")
            ));
        }
    }
    let action = request
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("verify");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Unknown post_save_verification action \"{action}\"; use {}",
            ACTIONS.join(", ")
        ));
    }
    match action {
        "verify" => {
            required_path(request, "source")?;
            required_path(request, "output")?;
        }
        "reverify" => {
            let has_id = request.get("id").and_then(Value::as_str).is_some_and(|t| !t.trim().is_empty());
            let has_paths = request.get("source").and_then(Value::as_str).is_some_and(|t| !t.trim().is_empty())
                && request.get("output").and_then(Value::as_str).is_some_and(|t| !t.trim().is_empty());
            if !has_id && !has_paths {
                return Err("Re-verification needs the record id, or both source and output paths".into());
            }
        }
        "review" => {
            required_id(request)?;
        }
        _ => {}
    }
    Ok(())
}

/// The operation entry point: dispatch on `action` over the merged request
/// fields.
pub(crate) fn operation(input: &Value) -> R<Value> {
    let request = match input.get("input") {
        Some(Value::Object(inner))
            if input.as_object().is_some_and(|object| object.len() == 1) =>
        {
            inner.clone()
        }
        _ => input
            .as_object()
            .ok_or("The verification request must be an object")?
            .clone(),
    };
    validate_request(&request)?;
    let action = request
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("verify");
    match action {
        "verify" => verify_operation(&request),
        "list" => list_operation(&request),
        "review" => review_operation(&request),
        "reverify" => reverify_operation(&request),
        other => Err(format!("Unknown post_save_verification action \"{other}\"")),
    }
}

/// The request table this operation accepts, as the RPC and GUI schema.
pub(crate) fn properties() -> Value {
    let mut fields: Map<String, Value> = Map::new();
    fields.insert(
        "input".into(),
        json!({"type": ["object", "string"], "description": "The verification request object"}),
    );
    fields.insert(
        "action".into(),
        json!({"type": "string", "enum": ACTIONS, "description": "The verification action to run"}),
    );
    for (key, description) in [
        ("source", "The source media the output was produced from"),
        ("output", "The saved media to verify"),
        ("id", "The review-queue record id"),
        ("job", "The job or queue entry the save belongs to"),
        ("audio_languages", "Comma-separated audio languages the job selected"),
        ("subtitle_languages", "Comma-separated subtitle languages the job selected"),
        ("status", "The review state to set: reviewed or open"),
        ("note", "The review note to store"),
        ("queue_dir", "The review-queue folder; empty uses the data directory"),
    ] {
        fields.insert(key.into(), json!({"type": "string", "description": description}));
    }
    for (key, description) in [
        ("expected_chapters", "The chapter count the output must carry"),
        ("expected_runtime_ms", "The runtime in milliseconds the output must carry"),
        ("expected_audio_tracks", "The minimum number of audio tracks"),
        ("expected_subtitle_tracks", "The minimum number of subtitle tracks"),
        ("runtime_tolerance_ms", "The runtime difference the check allows"),
        ("chapter_tolerance", "The chapter count difference the check allows"),
        ("timing_tolerance_ms", "The stream start difference the check allows"),
        ("quality_samples", "The number of frame pairs the quality check samples"),
        ("psnr_floor_db", "The minimum mean PSNR in decibels"),
        ("ssim_floor", "The minimum mean SSIM"),
        ("workers", "Worker threads for the quality decode; zero is automatic"),
    ] {
        let numeric = matches!(key, "psnr_floor_db" | "ssim_floor");
        let mut schema = json!({"type": if numeric { "number" } else { "integer" }, "minimum": 0, "description": description});
        if key == "psnr_floor_db" {
            if let Some(obj) = schema.as_object_mut() {
                obj.remove("minimum");
            }
        } else if key == "ssim_floor" {
            schema["minimum"] = json!(0);
            schema["maximum"] = json!(1);
        }
        if key == "quality_samples" {
            schema["minimum"] = json!(1);
        }
        fields.insert(key.into(), schema);
    }
    for (key, description) in [
        ("check_chapters", "Run the chapter count check"),
        ("check_runtime", "Run the runtime check"),
        ("check_tracks", "Run the track presence check"),
        ("check_timing", "Run the stream timing check"),
        ("check_languages", "Run the language identification check"),
        ("check_quality", "Run the perceptual quality check"),
        ("identify_languages", "Use the existing audio-language identification"),
        ("measure_quality", "Measure perceptual picture quality"),
        ("auto_verify", "Verify automatically after every save"),
    ] {
        fields.insert(key.into(), json!({"type": "boolean", "description": description}));
    }
    Value::Object(fields)
}

/// Validate a saved operation-defaults document: only the runtime knobs may
/// be persisted, never the request-only fields.
pub(crate) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "{key:?} belongs to the verification request, not the saved defaults; \
                 the saved defaults accept {}",
                SAVED_DEFAULT_FIELDS.join(", ")
            ));
        }
    }
    Checks::from_fields(values)?;
    Ok(())
}

/// The save has already succeeded. Verification findings go to the review
/// queue and never undo publication.
pub(crate) fn verify_after_save(output: &Path, reference: Reference<'_>, job: &str) -> Option<Value> {
    if !output.is_file() {
        return None;
    }
    let merged = crate::engine_cli::operation_input(OPERATION, "{}", false).ok()?;
    let fields = merged.as_object()?;
    let checks = Checks::from_fields(fields).ok()?;
    if !checks.auto_verify {
        return None;
    }
    let root = resolve_queue_dir(&checks).ok()?;
    run_verification(fields, reference, output, job, new_id(output, &root), ms_now()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use disc_library::media_pipeline::compute::ComputeTopology;
    use disc_library::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
    use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    use disc_library::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy};

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "post-save-verification-{}-{tag}-{}",
            std::process::id(),
            ms_now()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    fn fixture(path: &Path, chapters: usize, audio: bool) {
        fixture_with_audio_language(path, chapters, audio.then_some(*b"eng"));
    }

    fn fixture_with_audio_language(path: &Path, chapters: usize, audio_language: Option<[u8; 3]>) {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut config = H264EncoderConfig::new(64, 48, 30, 1500);
        config.use_cabac = false;
        let mut encoder = RealH264Encoder::with_config(config);
        let spans: Vec<MarkerSpan> = (0..chapters)
            .map(|index| MarkerSpan {
                start_ms: (index as u64) * 40,
                end_ms: (index as u64 + 1) * 40,
                kind: MarkerKind::Chapter,
                label: format!("Chapter {}", index + 1),
            })
            .collect();
        let mut writer = Mp4Writer::create(path, 64, 48, 30, &MediaTags::default(), &spans)
            .expect("the fixture writer starts");
        writer
            .set_picture_rate(30000, 1000)
            .expect("the picture rate is set");
        writer.set_video_config(encoder.avcc_record());
        for index in 0..8 {
            let y = vec![if index < 4 { 50 } else { 208 }; 64 * 48];
            let uv = vec![128; 32 * 24];
            let (frame, _) = encoder.encode_yuv420p(&topology, &y, &uv, &uv, index * 33367, true);
            writer
                .write_video_sample(&frame.avcc_sample, frame.keyframe)
                .expect("the video sample is written");
        }
        writer.set_video_durations(&[1001; 8]).expect("the durations are set");
        if let Some(lang) = audio_language {
            let track = writer.add_audio(AudioTrackSpec::ac3("Mix", lang, 48000, 2));
            let frame = disc_library::media_pipeline::ac3::build_silent_frame(48000, 2, 192)
                .expect("the silent frame builds");
            writer.set_audio_frame_samples(track, 1536);
            for _ in 0..4 {
                writer.write_audio_sample(track, &frame).expect("the audio sample is written");
            }
        }
        writer.finish().expect("the fixture is finalized");
    }

    fn write_pcm16_wav(path: &Path, sample_rate: u32, channels: u16, frames: usize) {
        let block_align = channels * 2;
        let data_bytes = (frames * usize::from(block_align)) as u32;
        let byte_rate = sample_rate * u32::from(block_align);
        let riff_size = 36u32 + data_bytes;
        let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for frame in 0..frames {
            let sample = ((frame as f64 * 0.05).sin() * 12_000.0).round() as i16;
            for _ in 0..channels {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
        std::fs::write(path, bytes).expect("the WAV fixture writes");
    }

    fn verify_request(source: &Path, output: &Path, queue: &Path) -> Value {
        json!({
            "action": "verify",
            "source": source,
            "output": output,
            "job": "unit-test",
            "queue_dir": queue,
        })
    }

    #[test]
    fn checks_carry_defaults_and_accept_overrides() {
        let defaults = Checks::from_fields(&Map::new()).expect("the defaults load");
        assert_eq!(defaults.runtime_tolerance_ms, 500);
        assert_eq!(defaults.chapter_tolerance, 0);
        assert_eq!(defaults.timing_tolerance_ms, 50);
        assert_eq!(defaults.quality_samples, 6);
        assert!((defaults.psnr_floor_db - 30.0).abs() < f64::EPSILON);
        assert!((defaults.ssim_floor - 0.75).abs() < f64::EPSILON);
        assert!(defaults.identify_languages && defaults.measure_quality && defaults.auto_verify);
        assert!(defaults.check_chapters && defaults.check_quality);

        let mut fields = Map::new();
        fields.insert("runtime_tolerance_ms".into(), json!(1200));
        fields.insert("chapter_tolerance".into(), json!(2));
        fields.insert("check_quality".into(), json!(false));
        fields.insert("workers".into(), json!(4));
        let checks = Checks::from_fields(&fields).expect("the overrides load");
        assert_eq!(checks.runtime_tolerance_ms, 1200);
        assert_eq!(checks.chapter_tolerance, 2);
        assert!(!checks.check_quality);
        assert_eq!(checks.workers, 4);

        let mut bad = Map::new();
        bad.insert("runtime_tolerance_ms".into(), json!("fast"));
        assert!(Checks::from_fields(&bad).is_err());
        let mut zero_samples = Map::new();
        zero_samples.insert("quality_samples".into(), json!(0));
        assert!(Checks::from_fields(&zero_samples).is_err());
    }

    #[test]
    fn saved_defaults_accept_knobs_and_refuse_request_fields() {
        let mut knobs = Map::new();
        knobs.insert("runtime_tolerance_ms".into(), json!(900));
        knobs.insert("auto_verify".into(), json!(false));
        validate_defaults(&knobs).expect("the knobs are accepted");

        for key in ["source", "output", "action", "id", "job", "expected_chapters", "status", "note"] {
            let mut request_field = Map::new();
            request_field.insert(key.into(), json!("x"));
            assert!(
                validate_defaults(&request_field).is_err(),
                "{key} must not be persistable as a saved default"
            );
        }
    }

    #[test]
    fn the_probe_reads_mp4_structure() {
        let dir = scratch("probe");
        let path = dir.join("source.mp4");
        fixture(&path, 3, true);
        let probe = probe_media(&path);
        assert!(probe.readable, "{:?}", probe.note);
        assert_eq!(probe.container, "mp4");
        assert!(probe.duration_ms.unwrap_or(0) > 0);
        assert_eq!(probe.chapters.len(), 3);
        assert!(probe.streams_of("video").len() == 1);
        assert!(probe.streams_of("audio").len() == 1);
        assert_eq!(probe.streams_of("audio")[0].language.as_deref(), Some("eng"));
        let missing = probe_media(&dir.join("absent.mp4"));
        assert!(!missing.readable);
    }

    #[test]
    fn verification_passes_an_identical_copy_and_fails_a_chapter_loss() {
        let dir = scratch("verify");
        let queue = dir.join("queue");
        let source = dir.join("source.mp4");
        fixture(&source, 3, true);

        let copy = dir.join("copy.mp4");
        std::fs::copy(&source, &copy).expect("the copy is made");
        let record = operation(&verify_request(&source, &copy, &queue)).expect("the verification runs");
        assert_eq!(record["status"], "passed", "{record}");
        assert_eq!(record["reviewed"], false);
        for check in record["checks"].as_array().unwrap() {
            assert_ne!(check["status"], "failed", "{check}");
        }
        // An identical copy decodes to identical pictures, so the quality
        // check must be measured and pass rather than quietly skip.
        let quality = record["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "quality")
            .expect("the quality check runs");
        assert_eq!(quality["status"], "passed", "{quality}");
        assert_eq!(quality["detail"]["frames_compared"], 6, "{quality}");
        assert!(record["quality"].is_object(), "the quality report is persisted");
        assert!(record_path(&queue, record["id"].as_str().unwrap()).is_file());

        let lossy = dir.join("lossy.mp4");
        fixture(&lossy, 1, true);
        let record = operation(&verify_request(&source, &lossy, &queue)).expect("the verification runs");
        assert_eq!(record["status"], "issues", "{record}");
        let chapters = record["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "chapters")
            .expect("the chapter check runs");
        assert_eq!(chapters["status"], "failed");
        assert!(chapters["issue"].as_str().is_some());
        assert!(chapters["fix"].as_str().is_some());
        let runtime = record["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "runtime")
            .expect("the runtime check runs");
        assert_eq!(runtime["status"], "passed");
    }

    #[test]
    fn review_list_and_reverify_walk_the_queue() {
        let dir = scratch("queue");
        let queue = dir.join("queue");
        let source = dir.join("source.mp4");
        fixture(&source, 2, true);
        let lossy = dir.join("lossy.mp4");
        fixture(&lossy, 1, true);

        let record = operation(&verify_request(&source, &lossy, &queue)).expect("the verification runs");
        let id = record["id"].as_str().expect("the record carries an id").to_owned();

        let listing = operation(&json!({"action": "list", "queue_dir": queue})).expect("the list runs");
        assert_eq!(listing["count"], 1);
        assert_eq!(listing["open"], 1);
        assert_eq!(listing["records"][0]["id"], id);

        let reviewed = operation(&json!({
            "action": "review", "id": id, "status": "reviewed", "note": "accepted the chapter loss", "queue_dir": queue,
        }))
        .expect("the review runs");
        assert_eq!(reviewed["reviewed"], true);
        assert_eq!(reviewed["review_note"], "accepted the chapter loss");

        let listing = operation(&json!({"action": "list", "queue_dir": queue})).expect("the list runs");
        assert_eq!(listing["open"], 0);

        let reverified = operation(&json!({"action": "reverify", "id": id, "queue_dir": queue}))
            .expect("the re-verification runs");
        assert_eq!(reverified["id"], id);
        assert_eq!(reverified["reviewed"], false);
        assert_eq!(reverified["status"], "issues");
    }

    #[test]
    fn the_tracks_check_reports_a_missing_language() {
        let dir = scratch("tracks");
        let queue = dir.join("queue");
        let source = dir.join("source.mp4");
        fixture(&source, 1, true);
        let bare = dir.join("bare.mp4");
        fixture(&bare, 1, false);

        let record = operation(&verify_request(&source, &bare, &queue)).expect("the verification runs");
        assert_eq!(record["status"], "issues");
        let tracks = record["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "tracks")
            .expect("the tracks check runs");
        assert_eq!(tracks["status"], "failed");
        assert!(tracks["issue"]
            .as_str()
            .unwrap_or_default()
            .contains("eng"));
    }

    #[test]
    fn the_request_validation_refuses_unknown_fields_and_missing_paths() {
        let mut request = Map::new();
        request.insert("action".into(), json!("verify"));
        request.insert("source".into(), json!("/nowhere/source.mp4"));
        assert!(validate_request(&request).is_err(), "output is required");
        request.insert("output".into(), json!("/nowhere/output.mp4"));
        request.insert("typo_field".into(), json!(1));
        assert!(validate_request(&request).is_err(), "unknown fields are refused");
        request.remove("typo_field");
        request.insert("action".into(), json!("review"));
        assert!(validate_request(&request).is_err(), "review needs an id");
    }

    #[test]
    fn the_property_table_declares_every_field() {
        let properties = properties();
        let fields = properties.as_object().expect("the properties are an object");
        for key in ALL_FIELDS {
            assert!(fields.contains_key(key), "{key} is missing from the property table");
        }
        for key in SAVED_DEFAULT_FIELDS {
            assert!(fields.contains_key(key), "{key} is missing from the property table");
        }
    }

    #[test]
    fn verification_defaults_merge_saved_settings_and_explicit_values() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("verification-settings");
        std::fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"post_save_verification.auto_verify":false,"post_save_verification.quality_samples":9}}"#,
        ).unwrap();
        let merged = crate::engine_cli::operation_input(OPERATION, r#"{"quality_samples":4}"#, false)
            .expect("settings merge");
        assert_eq!(merged["auto_verify"], false);
        assert_eq!(merged["quality_samples"], 4);
        let saved = crate::engine_cli::operation_input(OPERATION, "{}", false).unwrap();
        assert_eq!(saved["quality_samples"], 9);
        let output = data.path.join("recording.mp4");
        fixture(&output, 1, true);
        let capture = CaptureExpectation { frames: 8, duration_ms: 266, audio_tracks: 1 };
        assert!(verify_after_save(&output, Reference::Capture(capture), "recording").is_none());
        assert!(!data.path.join("verification").exists());
    }

    #[test]
    fn verify_after_save_requires_a_readable_independent_source() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("auto-verify");
        let queue = data.path.join("verification");
        let source = data.path.join("source.mp4");
        fixture(&source, 2, true);
        let copy = data.path.join("copy.mp4");
        std::fs::copy(&source, &copy).expect("the copy is made");

        // The queue and conversion call sites save, then verify: the record
        // lands in the default review queue under the data directory.
        let report =
            verify_after_save(&copy, Reference::Media(&source), "the job").expect("the save verifies");
        assert_eq!(report["status"], "passed", "{report}");
        assert_eq!(report["job"], "the job");
        let id = report["id"].as_str().expect("the record carries an id");
        assert!(queue.join(format!("{id}.json")).is_file(), "the record persists");

        let missing = data.path.join("absent.mp4");
        let error = verify_after_save(&copy, Reference::Media(&missing), "the job").unwrap();
        assert_eq!(error["status"], "error", "{error}");
        assert_eq!(error["checks"][0]["detail"]["input"], "source");
        assert_eq!(error["probe"]["output"]["readable"], true);
        assert!(error["quality"].is_null());
        assert!(verify_after_save(&missing, Reference::Media(&source), "job").is_none());

        // Older capture records can contain the output path in both fields.
        let same = operation(&verify_request(&copy, &copy, &queue)).unwrap();
        assert_eq!(same["status"], "error", "{same}");
        let retry = operation(&json!({"action":"reverify", "id":same["id"], "queue_dir":queue})).unwrap();
        assert_eq!(retry["status"], "error");
        assert!(retry["quality"].is_null());
    }

    #[test]
    fn required_unmeasured_checks_and_an_empty_selection_cannot_pass() {
        let dir = scratch("unmeasured");
        let source = dir.join("source.mp4");
        let copy = dir.join("copy.mp4");
        fixture(&source, 0, true);
        std::fs::copy(&source, &copy).unwrap();
        let mut request = verify_request(&source, &copy, &dir.join("queue"));
        let record = operation(&request).unwrap();
        assert_eq!(record["status"], "issues", "{record}");
        assert_eq!(record["checks"][0]["status"], "unmeasured");
        assert_eq!(findings(&record).count(), 1);
        request["expected_chapters"] = json!(0);
        assert_eq!(operation(&request).unwrap()["status"], "passed");
        for name in ["chapters", "runtime", "tracks", "timing", "languages", "quality"] {
            request[format!("check_{name}")] = json!(false);
        }
        let empty = operation(&request).unwrap();
        assert_eq!(empty["status"], "issues", "{empty}");
        assert_eq!(findings(&empty).count(), 1);
    }

    #[test]
    fn capture_verification_measures_the_recording_against_the_session_on_every_run() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("recording-verification");
        let recording = data.path.join("recording.mp4");
        fixture(&recording, 0, true);
        let bytes = std::fs::read(&recording).unwrap();
        let expected = CaptureExpectation { frames: 8, duration_ms: 266, audio_tracks: 1 };
        let record = verify_after_save(&recording, Reference::Capture(expected), "capture").unwrap();
        assert_eq!(record["status"], "passed", "{record}");
        assert!(record["source"].is_null());
        assert!(record["probe"]["source"].is_null());
        assert!(record["quality"].is_null());
        assert_eq!(record["probe"]["output"]["video_frames"], 8);
        assert_eq!(record["capture"]["duration_ms"], 266);
        assert_eq!(std::fs::read(&recording).unwrap(), bytes);

        let wrong = CaptureExpectation { frames: 9, duration_ms: 2100, audio_tracks: 2 };
        let mismatch = verify_after_save(&recording, Reference::Capture(wrong), "capture").unwrap();
        assert_eq!(mismatch["status"], "issues", "{mismatch}");
        assert_eq!(findings(&mismatch).count(), 3);
        assert_eq!(mismatch["checks"][0]["expected"], 9);
        assert_eq!(mismatch["checks"][0]["measured"], 8);

        let retry = json!({"action":"reverify", "id": record["id"]});
        fixture(&recording, 0, false);
        let lost_audio = operation(&retry).unwrap();
        assert_eq!(lost_audio["status"], "issues", "{lost_audio}");
        assert_eq!(findings(&lost_audio).next().unwrap()["name"], "tracks");
        std::fs::write(&recording, &bytes[..128]).unwrap();
        let truncated = operation(&retry).unwrap();
        assert_eq!(truncated["status"], "error", "{truncated}");
        assert_eq!(truncated["capture"], record["capture"]);
        std::fs::write(&recording, bytes).unwrap();
        let restored = operation(&retry).unwrap();
        assert_eq!(restored["status"], "passed", "{restored}");
        assert_eq!(restored["capture"], record["capture"]);
        assert!(restored["quality"].is_null());
    }

    #[test]
    fn tolerances_quality_samples_and_workers_have_no_fixed_ceilings() {
        let mut large = Map::new();
        large.insert("runtime_tolerance_ms".into(), json!(10_000_000));
        large.insert("chapter_tolerance".into(), json!(5_000));
        large.insert("timing_tolerance_ms".into(), json!(300_000));
        large.insert("quality_samples".into(), json!(1_000));
        large.insert("workers".into(), json!(4_096));

        let checks = Checks::from_fields(&large).expect("values above old ceilings are accepted");
        assert_eq!(checks.runtime_tolerance_ms, 10_000_000);
        assert_eq!(checks.chapter_tolerance, 5_000);
        assert_eq!(checks.timing_tolerance_ms, 300_000);
        assert_eq!(checks.quality_samples, 1_000);
        assert_eq!(checks.workers, 4_096);
        validate_defaults(&large).expect("saved defaults accept uncapped knobs");

        let props = properties();
        for key in [
            "runtime_tolerance_ms",
            "chapter_tolerance",
            "timing_tolerance_ms",
            "quality_samples",
            "workers",
        ] {
            assert!(
                props[key].get("maximum").is_none(),
                "{key} schema must not advertise an artificial maximum: {}",
                props[key]
            );
        }
        assert_eq!(props["quality_samples"]["minimum"], json!(1));

        let dir = scratch("uncapped");
        let queue = dir.join("queue");
        let source = dir.join("source.mp4");
        fixture(&source, 3, true);
        let copy = dir.join("copy.mp4");
        std::fs::copy(&source, &copy).expect("the copy is made");

        let record = operation(&json!({
            "action": "verify",
            "source": source,
            "output": copy,
            "queue_dir": queue,
            "runtime_tolerance_ms": 10_000_000,
            "chapter_tolerance": 5_000,
            "timing_tolerance_ms": 300_000,
            "quality_samples": 1_000,
            "workers": 4_096,
        }))
        .expect("verification accepts uncapped tolerances, quality samples, and workers");
        assert_eq!(record["status"], "passed", "{record}");
        assert_eq!(record["settings"]["runtime_tolerance_ms"], json!(10_000_000));
        assert_eq!(record["settings"]["chapter_tolerance"], json!(5_000));
        assert_eq!(record["settings"]["timing_tolerance_ms"], json!(300_000));
        assert_eq!(record["settings"]["quality_samples"], json!(1_000));
        assert_eq!(record["settings"]["workers"], json!(4_096));
    }

    #[test]
    fn probe_reads_wav_and_flac_and_rejects_truncated_audio() {
        let dir = scratch("wav-flac-probe");
        let wav = dir.join("source.wav");
        write_pcm16_wav(&wav, 48_000, 2, 9_600);
        let wav_probe = probe_media(&wav);
        assert!(wav_probe.readable, "{:?}", wav_probe.note);
        assert_eq!(wav_probe.container, "wav");
        assert_eq!(wav_probe.duration_ms, Some(200));
        assert_eq!(wav_probe.streams_of("audio").len(), 1);
        assert_eq!(wav_probe.streams_of("audio")[0].codec, "pcm_s16le");

        let mut track = disc_library::audio_codecs::PcmTrack::new(
            48_000,
            2,
            vec![0.125; 9_600 * 2],
        );
        track.language = *b"eng";
        let flac_bytes = disc_library::audio_codecs::flac::encode_flac(&track)
            .expect("the FLAC fixture encodes");
        let flac = dir.join("output.flac");
        std::fs::write(&flac, &flac_bytes).expect("the FLAC fixture writes");
        let flac_probe = probe_media(&flac);
        assert!(flac_probe.readable, "{:?}", flac_probe.note);
        assert_eq!(flac_probe.container, "flac");
        assert_eq!(flac_probe.duration_ms, Some(200));
        assert_eq!(flac_probe.streams_of("audio").len(), 1);
        assert_eq!(flac_probe.streams_of("audio")[0].language.as_deref(), Some("eng"));

        let queue = dir.join("queue");
        let record = operation(&json!({
            "action": "verify",
            "source": wav,
            "output": flac,
            "queue_dir": queue,
            "audio_languages": "eng",
            "check_chapters": false,
            "check_quality": false,
        }))
        .expect("WAV-to-FLAC verification runs");
        assert_eq!(record["status"], "passed", "{record}");

        let trunc_wav = dir.join("truncated.wav");
        let wav_raw = std::fs::read(&wav).unwrap();
        std::fs::write(&trunc_wav, &wav_raw[..wav_raw.len() / 2]).unwrap();
        assert!(!probe_media(&trunc_wav).readable);

        let trunc_flac = dir.join("truncated.flac");
        std::fs::write(&trunc_flac, &flac_bytes[..42]).unwrap();
        assert!(!probe_media(&trunc_flac).readable);
    }

    #[test]
    fn language_check_fails_when_expected_language_is_missing_or_mismatched() {
        let dir = scratch("language-check");
        let queue = dir.join("queue");
        let source = dir.join("source_eng.mp4");
        fixture_with_audio_language(&source, 1, Some(*b"eng"));

        // Output has no audio stream at all: isolated language check must fail.
        let no_audio = dir.join("no_audio.mp4");
        fixture_with_audio_language(&no_audio, 1, None);
        let record = operation(&json!({
            "action": "verify",
            "source": source,
            "output": no_audio,
            "queue_dir": queue,
            "audio_languages": "eng",
            "check_languages": true,
            "check_tracks": false,
            "check_chapters": false,
            "check_quality": false,
        }))
        .expect("isolated language check runs");
        assert_eq!(record["status"], "issues", "{record}");
        let languages = record["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "languages")
            .expect("the languages check runs");
        assert_eq!(languages["status"], "failed", "{languages}");
        assert!(
            languages["issue"].as_str().unwrap_or_default().contains("eng"),
            "{languages}"
        );
        assert_eq!(
            languages["detail"]["missing"],
            json!([{"kind": "audio", "language": "eng"}]),
            "{languages}"
        );

        // Output carries French audio when English was expected: must fail.
        let french = dir.join("french_audio.mp4");
        fixture_with_audio_language(&french, 1, Some(*b"fra"));
        let mismatch = operation(&json!({
            "action": "verify",
            "source": source,
            "output": french,
            "queue_dir": queue,
            "audio_languages": "eng",
            "check_languages": true,
            "check_tracks": false,
            "check_chapters": false,
            "check_quality": false,
        }))
        .expect("mismatched language check runs");
        assert_eq!(mismatch["status"], "issues", "{mismatch}");
        let languages = mismatch["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "languages")
            .expect("the languages check runs");
        assert_eq!(languages["status"], "failed", "{languages}");
        assert_eq!(
            languages["detail"]["missing"],
            json!([{"kind": "audio", "language": "eng"}]),
            "{languages}"
        );

        // Output carries untagged audio when English was expected: must fail.
        let untagged = dir.join("untagged_audio.mp4");
        fixture_with_audio_language(&untagged, 1, Some(*b"und"));
        let untagged_rec = operation(&json!({
            "action": "verify",
            "source": source,
            "output": untagged,
            "queue_dir": queue,
            "audio_languages": "eng",
            "check_languages": true,
            "check_tracks": false,
            "check_chapters": false,
            "check_quality": false,
        }))
        .expect("untagged language check runs");
        assert_eq!(untagged_rec["status"], "issues", "{untagged_rec}");
        let languages = untagged_rec["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "languages")
            .expect("the languages check runs");
        assert_eq!(languages["status"], "failed", "{languages}");

        // Output carries matching English audio: isolated language check passes.
        let matching = dir.join("matching_eng.mp4");
        fixture_with_audio_language(&matching, 1, Some(*b"eng"));
        let ok = operation(&json!({
            "action": "verify",
            "source": source,
            "output": matching,
            "queue_dir": queue,
            "audio_languages": "eng",
            "check_languages": true,
            "check_tracks": false,
            "check_chapters": false,
            "check_quality": false,
        }))
        .expect("matching language check runs");
        assert_eq!(ok["status"], "passed", "{ok}");
        let languages = ok["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|check| check["name"] == "languages")
            .expect("the languages check runs");
        assert_eq!(languages["status"], "passed", "{languages}");
    }

    #[test]
    fn verification_ids_keep_the_full_stem_without_a_length_cap() {
        assert_eq!(sanitize_id(&"a".repeat(300)), "a".repeat(300));
        let mixed = format!("{} tail", "b".repeat(200));
        assert_eq!(sanitize_id(&mixed), format!("{}-tail", "b".repeat(200)));

        let dir = scratch("long-id");
        let queue = dir.join("queue");
        let source = dir.join("source.mp4");
        fixture(&source, 1, true);
        let long_stem = format!("episode-{}", "x".repeat(120));
        let output = dir.join(format!("{long_stem}.mp4"));
        std::fs::copy(&source, &output).expect("the copy is made");

        let record = operation(&verify_request(&source, &output, &queue))
            .expect("the verification runs");
        let id = record["id"].as_str().expect("the record carries an id");
        assert!(id.starts_with(&long_stem), "the generated id keeps the full stem: {id}");
        assert!(queue.join(format!("{id}.json")).is_file(), "the record persists under the full id");

        let mut explicit = verify_request(&source, &output, &queue);
        explicit["id"] = json!(format!("{long_stem}-named"));
        let named = operation(&explicit).expect("the named verification runs");
        assert_eq!(named["id"], json!(format!("{long_stem}-named")));
        let reverified = operation(&json!({
            "action": "reverify",
            "id": named["id"],
            "queue_dir": queue,
        }))
        .expect("the re-verification runs");
        assert_eq!(reverified["id"], named["id"]);
    }
}
