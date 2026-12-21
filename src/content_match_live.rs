//! Live ingestion and operation surface for content matching.
//!
//! The pure engine in `content_match.rs` works on decoded pictures and sound.
//! This module is the binary's `content_match` module: it re-exports that
//! engine and adds the real media-file decoders (Disc Library's own MP4,
//! WAV, ADTS, AC-3, MPEG and Matroska readers), stored-record files, and the
//! `operation` entry the CLI and the RPC server share. It never spawns a
//! child process.

pub use disc_library::content_match::*;

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The request fields `operation` owns besides every match setting.
const REQUEST_FIELDS: &[&str] = &["action", "source", "other", "sources", "output", "record_id"];

struct LoadedRecording {
    recording: Recording,
    record_id: String,
    name: String,
    kind: &'static str,
    opening_scene_hash: Option<u64>,
}

impl LoadedRecording {
    fn summary(&self, index: Option<usize>) -> Value {
        let mut summary = json!({
            "name": self.name,
            "record_id": self.record_id,
            "kind": self.kind,
            "frame_count": self.recording.frame_count,
            "scene_hash_count": self.recording.scene_hashes.len(),
            "audio_frame_count": self.recording.audio_frames.len(),
            "chapter_hint_count": self.recording.chapter_hints.len(),
        });
        if let Some(hash) = self.opening_scene_hash {
            summary["opening_scene_hash"] = json!(hash);
        }
        if let Some(index) = index {
            summary["index"] = json!(index);
        }
        summary
    }
}

fn settings_summary(settings: &MatchSettings) -> Value {
    let mut summary = Map::new();
    for &(name, _) in MATCH_SETTING_FIELDS {
        if let Some(value) = settings.setting_value(name) {
            summary.insert(name.to_owned(), json!(value));
        }
    }
    Value::Object(summary)
}

/// Refuses saved operation defaults that carry a request-specific field or a
/// setting outside the matcher's own spans.
pub fn validate_settings_defaults(map: &Map<String, Value>) -> Result<(), String> {
    for key in map.keys() {
        if matches!(key.as_str(), "source" | "other" | "sources" | "output" | "record_id" | "action") {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
    }
    let mut settings = MatchSettings::default();
    for (name, value) in map {
        if !settings.apply_field(name, value)? {
            return Err(format!("content_match: unknown field {name:?}"));
        }
    }
    settings
        .validate()
        .map_err(|error| format!("content_match: {error}"))
}

/// `content_match` operation entry shared by the CLI and the `--serve` RPC
/// server. Actions: `fingerprint`, `compare`, `group_copies`, `group_series`.
pub fn operation(input: &Value) -> Result<Value, String> {
    let map = input
        .as_object()
        .ok_or_else(|| "content_match: expected a JSON object".to_owned())?;

    let mut settings = MatchSettings::default();
    for (name, value) in map {
        if REQUEST_FIELDS.contains(&name.as_str()) {
            continue;
        }
        if !settings.apply_field(name, value)? {
            return Err(format!("content_match: unknown field {name:?}"));
        }
    }
    settings
        .validate()
        .map_err(|error| format!("content_match: {error}"))?;

    let action = required_string(map, "action")?;
    let source = optional_string(map, "source")?;
    let other = optional_string(map, "other")?;
    let record_id = optional_string(map, "record_id")?;
    let sources = optional_sources(map)?;
    let output = optional_output(map)?;

    let mut result = match action.as_str() {
        "fingerprint" => {
            let source = source.ok_or_else(|| {
                "content_match fingerprint: a source media file is required".to_owned()
            })?;
            if other.is_some() || sources.is_some() {
                return Err(
                    "content_match fingerprint: use source for the one media file; other and sources are not used"
                        .to_owned(),
                );
            }
            fingerprint_action(Path::new(&source), record_id.as_deref(), output.as_deref(), &settings)
        }
        "compare" => {
            if record_id.is_some() {
                return Err(
                    "content_match compare: record_id belongs to fingerprint output".to_owned(),
                );
            }
            let (first, second) = pair_inputs(source, other, sources)?;
            compare_action(
                Path::new(&first),
                Path::new(&second),
                output.as_deref(),
                &settings,
            )
        }
        "group_copies" | "group_series" => {
            if source.is_some() || other.is_some() || record_id.is_some() {
                return Err(format!(
                    "content_match {action}: provide the files in the sources list only"
                ));
            }
            let sources = sources.ok_or_else(|| {
                format!("content_match {action}: a non-empty sources list is required")
            })?;
            let paths: Vec<PathBuf> = sources.iter().map(PathBuf::from).collect();
            group_action(&action, &paths, output.as_deref(), &settings)
        }
        other => Err(format!(
            "content_match: unknown action {other:?}; expected fingerprint, compare, group_copies or group_series"
        )),
    }?;
    result["settings"] = settings_summary(&settings);
    Ok(result)
}

fn required_string(map: &Map<String, Value>, key: &str) -> Result<String, String> {
    match map.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(text.clone()),
        Some(_) => Err(format!("content_match: {key} must be a non-empty string")),
        None => Err(format!("content_match: {key} is required")),
    }
}

fn optional_string(map: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(text.clone())),
        Some(_) => Err(format!("content_match: {key} must be a non-empty string")),
    }
}

fn optional_output(map: &Map<String, Value>) -> Result<Option<PathBuf>, String> {
    let Some(text) = optional_string(map, "output")? else {
        return Ok(None);
    };
    let path = PathBuf::from(&text);
    let json_extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    if !json_extension {
        return Err(format!(
            "content_match: output must name a .json file, got {text:?}"
        ));
    }
    Ok(Some(path))
}

fn optional_sources(map: &Map<String, Value>) -> Result<Option<Vec<String>>, String> {
    let Some(value) = map.get("sources") else {
        return Ok(None);
    };
    let entries = value
        .as_array()
        .ok_or_else(|| "content_match: sources must be a list of media or stored-record paths".to_owned())?;
    if entries.is_empty() {
        return Err("content_match: sources must not be empty".to_owned());
    }
    let mut sources = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let text = match entry {
            Value::String(text) if !text.trim().is_empty() => text.clone(),
            Value::Object(row) => {
                if row.len() != 1 {
                    return Err(format!(
                        "content_match: sources[{index}] must name one path"
                    ));
                }
                row.get("path")
                    .or_else(|| row.get("source"))
                    .and_then(Value::as_str)
                    .filter(|text| !text.trim().is_empty())
                    .ok_or_else(|| {
                        format!("content_match: sources[{index}] must name one path")
                    })?
                    .to_owned()
            }
            _ => {
                return Err(format!(
                    "content_match: sources[{index}] must be a non-empty path string"
                ))
            }
        };
        sources.push(text);
    }
    Ok(Some(sources))
}

fn pair_inputs(
    source: Option<String>,
    other: Option<String>,
    sources: Option<Vec<String>>,
) -> Result<(String, String), String> {
    match (source, other, sources) {
        (Some(first), Some(second), None) => Ok((first, second)),
        (None, None, Some(list)) if list.len() == 2 => Ok((list[0].clone(), list[1].clone())),
        (Some(_), None, None) => Err(
            "content_match compare: an other media file or stored record is required".to_owned(),
        ),
        (_, _, Some(list)) if list.len() != 2 => Err(format!(
            "content_match compare: sources must hold exactly two files, got {}",
            list.len()
        )),
        _ => Err(
            "content_match compare: use source and other, or a sources list of exactly two files"
                .to_owned(),
        ),
    }
}

fn fingerprint_action(
    source: &Path,
    record_id: Option<&str>,
    output: Option<&Path>,
    settings: &MatchSettings,
) -> Result<Value, String> {
    let is_json = source
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    if is_json {
        return Err(format!(
            "content_match fingerprint: {} is a stored record, not a media file",
            source.display()
        ));
    }
    let loaded = load_media(source, settings)?;
    let key = match record_id {
        Some(id) => id.to_owned(),
        None => default_record_id(source),
    };
    let stored = StoredRecord::new(&key, &loaded.recording);

    if let Some(output) = output {
        refuse_input_overwrite(output, &[source])?;
        let mut text = stored.to_json();
        text.push('\n');
        write_file(output, &text)?;
    }

    let mut result: Value = serde_json::from_str(&stored.to_json())
        .map_err(|error| format!("content_match fingerprint: {error}"))?;
    result["action"] = json!("fingerprint");
    result["record_id"] = json!(key);
    result["scene_hash_count"] = json!(loaded.recording.scene_hashes.len());
    result["audio_frame_count"] = json!(loaded.recording.audio_frames.len());
    result["chapter_hint_count"] = json!(loaded.recording.chapter_hints.len());
    if let Some(hash) = loaded.opening_scene_hash {
        result["opening_scene_hash"] = json!(hash);
    }
    if let Some(output) = output {
        result["output"] = json!(output.to_string_lossy());
    }
    Ok(result)
}

fn compare_action(
    first: &Path,
    second: &Path,
    output: Option<&Path>,
    settings: &MatchSettings,
) -> Result<Value, String> {
    let a = load_recording(first, settings)?;
    let b = load_recording(second, settings)?;
    let visual = visual_similarity(&a.recording, &b.recording, settings);
    let audio = audio_similarity(&a.recording, &b.recording, settings);
    let opening = opening_audio_similarity(&a.recording, &b.recording, settings);
    let hints = chapter_hint_similarity(&a.recording, &b.recording, settings);
    let same = same_recording(&a.recording, &b.recording, settings);
    let mut result = json!({
        "action": "compare",
        "visual_similarity": visual,
        "audio_similarity": audio,
        "opening_audio_similarity": opening,
        "chapter_hint_similarity": hints,
        "same_recording": same,
        "source": a.summary(None),
        "other": b.summary(None),
        "scene_format": SCENE_HASH_FORMAT,
        "audio_format": SPECTRAL_PEAK_FORMAT,
    });
    if let Some(output) = output {
        refuse_input_overwrite(output, &[first, second])?;
        let mut text = result.to_string();
        text.push('\n');
        write_file(output, &text)?;
        result["output"] = json!(output.to_string_lossy());
    }
    Ok(result)
}

fn group_action(
    action: &str,
    sources: &[PathBuf],
    output: Option<&Path>,
    settings: &MatchSettings,
) -> Result<Value, String> {
    let mut loaded = Vec::with_capacity(sources.len());
    for source in sources {
        loaded.push(load_recording(source, settings)?);
    }
    let recordings: Vec<Recording> = loaded.iter().map(|entry| entry.recording.clone()).collect();
    let grouping: Grouping = if action == "group_copies" {
        copy_grouping(&recordings, settings)
    } else {
        series_grouping(&recordings, settings)
    };
    let groups: Vec<Value> = grouping
        .groups
        .iter()
        .map(|group| {
            json!({
                "members": group.members,
                "copies": group.copies(),
                "recordings": group.members.iter().map(|&member| loaded[member].summary(Some(member))).collect::<Vec<Value>>(),
            })
        })
        .collect();
    let source_summaries: Vec<Value> = loaded
        .iter()
        .enumerate()
        .map(|(index, entry)| entry.summary(Some(index)))
        .collect();
    let mut result = json!({
        "action": action,
        "scene_format": SCENE_HASH_FORMAT,
        "audio_format": SPECTRAL_PEAK_FORMAT,
        "source_count": loaded.len(),
        "group_count": groups.len(),
        "groups": groups,
        "singles": grouping.singles,
        "sources": source_summaries,
    });
    if let Some(output) = output {
        let inputs: Vec<&Path> = sources.iter().map(PathBuf::as_path).collect();
        refuse_input_overwrite(output, &inputs)?;
        let mut text = result.to_string();
        text.push('\n');
        write_file(output, &text)?;
        result["output"] = json!(output.to_string_lossy());
    }
    Ok(result)
}

/// Decodes one real media file into the matcher's frames and mono sound.
fn load_media(path: &Path, settings: &MatchSettings) -> Result<LoadedRecording, String> {
    ensure_readable_file(path)?;
    let clip = crate::footage::read(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let mut frames = Vec::with_capacity(clip.frames.len());
    if !clip.frames.is_empty() {
        if clip.width == 0 || clip.height == 0 {
            return Err(format!(
                "{}: the pictures have no dimensions",
                path.display()
            ));
        }
        let width = u32::try_from(clip.width)
            .map_err(|_| format!("{}: the picture width is out of range", path.display()))?;
        let height = u32::try_from(clip.height)
            .map_err(|_| format!("{}: the picture height is out of range", path.display()))?;
        let colour_bytes = clip
            .width
            .checked_mul(clip.height)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| format!("{}: the picture size overflows", path.display()))?;
        for (index, rgb) in clip.frames.iter().enumerate() {
            if rgb.len() != colour_bytes {
                return Err(format!(
                    "{}: picture {index} holds {} bytes, expected {colour_bytes}",
                    path.display(),
                    rgb.len()
                ));
            }
            let (luma, _, _) = crate::media_pipeline::color::rgb24_to_yuv420p(
                rgb,
                clip.width,
                clip.height,
            )
            .map_err(|error| format!("{}: picture {index}: {error}", path.display()))?;
            frames.push(Frame {
                luma,
                width,
                height,
            });
        }
    }
    let sound = clip
        .audio
        .iter()
        .find(|track| !track.samples.is_empty())
        .map(mono_sound)
        .unwrap_or(Sound {
            samples: Vec::new(),
            sample_rate: 0,
        });
    if frames.is_empty() && sound.samples.is_empty() {
        return Err(format!(
            "{}: the media carries no decodable pictures or sound",
            path.display()
        ));
    }
    let recording = build_recording(&frames, &sound, settings);
    if frames.is_empty() && recording.audio_frames.is_empty() {
        return Err(format!(
            "{}: the sound is shorter than one spectral analysis window",
            path.display()
        ));
    }
    if !frames.is_empty() && recording.scene_hashes.is_empty() {
        return Err(format!(
            "{}: the pictures produced no scene hash",
            path.display()
        ));
    }
    let opening_scene_hash = frames.first().map(|frame| scene_hash(frame, settings));
    Ok(LoadedRecording {
        recording,
        record_id: default_record_id(path),
        name: file_label(path),
        kind: "media",
        opening_scene_hash,
    })
}

fn mono_sound(track: &crate::audio_mastering::Soundtrack) -> Sound {
    let channels = track.channels.max(1);
    let mut samples = Vec::with_capacity(track.samples.len() / channels);
    for block in track.samples.chunks(channels) {
        let mut mean = 0.0f32;
        for sample in block {
            mean += *sample;
        }
        samples.push(mean / channels as f32);
    }
    Sound {
        samples,
        sample_rate: track.sample_rate.max(1),
    }
}

fn load_recording(path: &Path, settings: &MatchSettings) -> Result<LoadedRecording, String> {
    ensure_readable_file(path)?;
    let is_json = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
    if !is_json {
        return load_media(path, settings);
    }
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("{}: the stored record is not valid UTF-8", path.display()))?;
    let stored = StoredRecord::from_json(&text)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let opening_scene_hash = stored.recording.scene_hashes.first().copied();
    Ok(LoadedRecording {
        recording: stored.recording,
        record_id: stored.record_id,
        name: file_label(path),
        kind: "stored_record",
        opening_scene_hash,
    })
}

fn ensure_readable_file(path: &Path) -> Result<(), String> {
    let metadata = std::fs::metadata(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("{}: not a regular file", path.display()));
    }
    if metadata.len() == 0 {
        return Err(format!("{}: the file is empty", path.display()));
    }
    Ok(())
}

fn default_record_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.trim().is_empty())
        .unwrap_or("recording")
        .to_owned()
}

fn file_label(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

fn refuse_input_overwrite(output: &Path, inputs: &[&Path]) -> Result<(), String> {
    for input in inputs {
        if output == *input {
            return Err(format!(
                "content_match: output {} would overwrite an input file",
                output.display()
            ));
        }
        if let (Ok(output_path), Ok(input_path)) = (
            std::fs::canonicalize(output),
            std::fs::canonicalize(input),
        ) {
            if output_path == input_path {
                return Err(format!(
                    "content_match: output {} would overwrite an input file",
                    output.display()
                ));
            }
        }
    }
    Ok(())
}

fn write_file(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|error| format!("{}: {error}", path.display()))
}
