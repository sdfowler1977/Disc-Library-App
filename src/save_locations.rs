//! Separate save locations for audio-only and video conversion outputs.
//!
//! The operator can direct audio-only conversion outputs and video conversion
//! outputs to different folders while a job runs, without restarting the
//! application.
//!
//! The routing contract:
//! - `save_locations.audio_dir` and `save_locations.video_dir` are
//!   runtime-configurable through the settings registry, the command line,
//!   the provided RPC, and the native operations UI. An empty value (the
//!   built-in default) means "not configured".
//! - While neither location is configured the existing output location stays
//!   the default, so every historical conversion behaves exactly as before.
//! - A job's own explicit output override always wins: an output whose file
//!   path the job named itself is never redirected.
//! - Otherwise an audio-only output is routed to the configured audio save
//!   location and a video output to the configured video save location.
//! - A routed destination that already exists is never silently replaced: a
//!   free name is chosen (`" (2)"`, `" (3)"`, ...) and the plan reports it.
//! - The CLI, the provided RPC, and the native UI all preview the resulting
//!   destination through [`preview`] before a job runs, and the conversion
//!   receipt reports the destination the completed output actually received.

use crate::disc::R;
use crate::file_convert::TargetFormat;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The operation name that configures and previews the save locations.
pub const OPERATION: &str = "save_locations";
/// The registry key holding the audio-only save location ("" = unset).
pub const AUDIO_DIR_KEY: &str = "save_locations.audio_dir";
/// The registry key holding the video save location ("" = unset).
pub const VIDEO_DIR_KEY: &str = "save_locations.video_dir";

/// The actions the [`OPERATION`] accepts.
pub const ACTIONS: [&str; 3] = ["status", "configure", "preview"];

/// Whether a conversion output is an audio-only output or a video output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Audio,
    Video,
}

impl OutputKind {
    /// The stable wire label of this kind.
    pub fn label(self) -> &'static str {
        match self {
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }

    /// Classify a file extension. Audio-only covers every audio codec the
    /// conversion engine produces plus the non-video `.srt`/`.ssa`/`.ass`
    /// sidecars, which follow the audio save location like the engine's own
    /// `TargetFormat::is_audio_only` classification does.
    pub fn of_extension(extension: &str) -> Option<OutputKind> {
        match extension
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "wav" | "wave" | "flac" | "m4a" | "m4b" | "m4p" | "aac" | "ac3" | "eac3" | "mp3"
            | "mp2" | "mpa" | "ogg" | "oga" | "opus" | "wma" | "aiff" | "aif" | "aifc" | "mka"
            | "amr" | "caf" | "srt" | "ssa" | "ass" => Some(Self::Audio),
            "mp4" | "m4v" | "mov" | "mkv" | "mts" | "m2ts" | "ts" | "vob" | "evo" | "m2v"
            | "m2p" | "mpg" | "mpeg" | "avi" | "wmv" | "flv" | "f4v" | "webm" | "ogv" | "3gp"
            | "3g2" | "mxf" | "dv" | "divx" | "rm" | "rmvb" => Some(Self::Video),
            _ => None,
        }
    }

    /// Classify a conversion target format.
    pub fn of_target_format(format: TargetFormat) -> OutputKind {
        if format.is_audio_only() {
            Self::Audio
        } else {
            Self::Video
        }
    }

    /// Classify an output path by its file extension.
    pub fn of_path(path: &Path) -> Option<OutputKind> {
        let extension = path.extension()?.to_str()?;
        OutputKind::of_extension(extension)
    }
}

/// The configured audio and video save locations. `None` means the operator
/// has not configured that location, so the existing output location stays
/// the default for that kind of output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SaveLocations {
    pub audio_dir: Option<PathBuf>,
    pub video_dir: Option<PathBuf>,
}

impl SaveLocations {
    /// Read both locations from the persisted settings registry. An empty or
    /// blank value is "not configured"; a relative value is kept exactly as
    /// the operator wrote it and resolved against the working directory.
    pub fn from_settings(settings: &crate::settings_registry::SettingsRegistry) -> R<Self> {
        let read = |key: &str| -> R<Option<PathBuf>> {
            let value = settings.get(key).map_err(|e| e.to_string())?;
            let text = value
                .as_text()
                .ok_or_else(|| format!("{key} does not hold text"))?;
            let trimmed = text.trim();
            Ok(if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            })
        };
        Ok(Self {
            audio_dir: read(AUDIO_DIR_KEY)?,
            video_dir: read(VIDEO_DIR_KEY)?,
        })
    }

    /// Load the saved locations from the live settings document.
    pub fn load() -> R<Self> {
        Self::from_settings(&crate::engine_cli::runtime_settings()?)
    }

    /// Whether either location is configured.
    pub fn configured(&self) -> bool {
        self.audio_dir.is_some() || self.video_dir.is_some()
    }

    /// The configured audio location as JSON (`null` when unset).
    pub fn audio_directory_json(&self) -> Value {
        match &self.audio_dir {
            Some(dir) => json!(dir.display().to_string()),
            None => Value::Null,
        }
    }

    /// The configured video location as JSON (`null` when unset).
    pub fn video_directory_json(&self) -> Value {
        match &self.video_dir {
            Some(dir) => json!(dir.display().to_string()),
            None => Value::Null,
        }
    }

    /// The plain explanation shown by the status preview and the UI.
    pub fn explanation(&self) -> String {
        let audio = match &self.audio_dir {
            Some(dir) => format!("audio-only outputs are saved to {}", dir.display()),
            None => "audio-only outputs use the existing output location".to_owned(),
        };
        let video = match &self.video_dir {
            Some(dir) => format!("video outputs are saved to {}", dir.display()),
            None => "video outputs use the existing output location".to_owned(),
        };
        format!("{audio}; {video}")
    }
}

/// Which rule decided a destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DestinationRule {
    /// The job's own explicit output override was preserved.
    ExplicitOutput,
    /// The configured audio save location received the audio-only output.
    AudioSaveLocation,
    /// The configured video save location received the video output.
    VideoSaveLocation,
    /// Nothing was configured: the existing output location is the default.
    DefaultOutputLocation,
}

impl DestinationRule {
    /// The stable wire label of this rule.
    pub fn label(self) -> &'static str {
        match self {
            Self::ExplicitOutput => "explicit_output",
            Self::AudioSaveLocation => "audio_save_location",
            Self::VideoSaveLocation => "video_save_location",
            Self::DefaultOutputLocation => "default_output_location",
        }
    }
}

/// The planned destination of one conversion output, with the rule that
/// decided it and whether a collision forced a free name.
#[derive(Debug, Clone)]
pub struct DestinationPlan {
    /// The final destination the completed output will be saved to.
    pub destination: PathBuf,
    /// The path before routing and collision renaming.
    pub requested: PathBuf,
    /// The classified kind of the output.
    pub kind: OutputKind,
    /// The rule that decided the destination.
    pub rule: DestinationRule,
    /// True when the destination already existed and a free name was chosen.
    pub renamed: bool,
    /// The human-readable explanation of the routing decision.
    pub explanation: String,
}

impl DestinationPlan {
    /// The receipt JSON reported by the CLI, the RPC, and the UI.
    pub fn to_json(&self) -> Value {
        json!({
            "destination": self.destination.display().to_string(),
            "requested": self.requested.display().to_string(),
            "kind": self.kind.label(),
            "rule": self.rule.label(),
            "renamed": self.renamed,
            "explanation": self.explanation,
        })
    }
}

/// Route one conversion output to the configured save location.
///
/// `explicit` marks an output whose file path the job named itself: that
/// override is preserved exactly and never redirected. Otherwise the output
/// is classified and routed to the configured audio or video save location;
/// when that location is not configured, the existing output location stays
/// the default. A routed destination that already exists is never silently
/// replaced: [`unique_destination`] chooses a free name and the plan reports
/// `renamed`.
pub fn route(output: &Path, explicit: bool, config: &SaveLocations) -> R<DestinationPlan> {
    let requested = output.to_path_buf();
    let kind = OutputKind::of_path(output).ok_or_else(|| {
        format!(
            "Save locations cannot classify {:?} as an audio-only or video output",
            output
        )
    })?;
    if explicit {
        let explanation = format!(
            "The job named its output explicitly, so {} stays at {}",
            kind.label(),
            requested.display()
        );
        return Ok(DestinationPlan {
            destination: requested.clone(),
            requested,
            kind,
            rule: DestinationRule::ExplicitOutput,
            renamed: false,
            explanation,
        });
    }
    let directory = match kind {
        OutputKind::Audio => config.audio_dir.as_ref(),
        OutputKind::Video => config.video_dir.as_ref(),
    };
    let Some(directory) = directory else {
        let explanation = format!(
            "No separate {} save location is configured, so the existing output location stays the default at {}",
            kind.label(),
            requested.display()
        );
        return Ok(DestinationPlan {
            destination: requested.clone(),
            requested,
            kind,
            rule: DestinationRule::DefaultOutputLocation,
            renamed: false,
            explanation,
        });
    };
    let name = output
        .file_name()
        .ok_or_else(|| format!("Output {:?} has no file name", output))?;
    let candidate = directory.join(name);
    let (destination, renamed) = unique_destination(&candidate);
    let rule = match kind {
        OutputKind::Audio => DestinationRule::AudioSaveLocation,
        OutputKind::Video => DestinationRule::VideoSaveLocation,
    };
    let explanation = if renamed {
        format!(
            "{} already exists in the {} save location, so the output is saved as {} instead of being silently overwritten",
            name.to_string_lossy(),
            kind.label(),
            destination.display()
        )
    } else {
        format!(
            "The {} output is saved to the configured {} save location at {}",
            kind.label(),
            kind.label(),
            destination.display()
        )
    };
    Ok(DestinationPlan {
        destination,
        requested,
        kind,
        rule,
        renamed,
        explanation,
    })
}

/// True when something occupies `path`. A missing path is free; any other
/// error counts as occupied so a routed output never silently replaces a
/// file that cannot be inspected. A dangling symlink exists in the
/// directory, so it counts as occupied too.
fn occupied(path: &Path) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(_) => true,
        Err(err) => err.kind() != std::io::ErrorKind::NotFound,
    }
}

/// Choose a free path when a routed destination already exists, so a
/// completed output never silently replaces the file that is there. The
/// first collision becomes `" (2)"`, the next `" (3)"`, and so on, matching
/// the side-by-side naming the import queue already uses.
pub fn unique_destination(destination: &Path) -> (PathBuf, bool) {
    if !occupied(destination) {
        return (destination.to_path_buf(), false);
    }
    let stem = destination
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_owned());
    let suffix = destination
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_default();
    for index in 2u64.. {
        let candidate = destination.with_file_name(format!("{stem} ({index}){suffix}"));
        if !occupied(&candidate) {
            return (candidate, true);
        }
    }
    unreachable!("a 64-bit collision counter cannot exhaust the file system")
}

/// Reserve the planned destination so a batch never routes two outputs onto
/// the same path before either is written. A candidate is free only when
/// neither the file system nor an earlier reservation in this batch occupies
/// it; otherwise the next `" (n)"` name is chosen.
pub fn reserve_in_use(destination: &Path, in_use: &mut Vec<PathBuf>) -> PathBuf {
    let free =
        |candidate: &Path| !occupied(candidate) && !in_use.iter().any(|used| used == candidate);
    if free(destination) {
        in_use.push(destination.to_path_buf());
        return destination.to_path_buf();
    }
    let stem = destination
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_owned());
    let suffix = destination
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_default();
    for index in 2u64.. {
        let candidate = destination.with_file_name(format!("{stem} ({index}){suffix}"));
        if free(&candidate) {
            in_use.push(candidate.clone());
            return candidate;
        }
    }
    unreachable!("a 64-bit collision counter cannot exhaust the file system")
}

/// Format a human-readable receipt for a completed batch conversion using the
/// actual destinations the completed outputs received, never an unrouted
/// requested folder.
pub fn format_batch_receipt(report: &crate::file_convert::BatchConvertReport) -> String {
    if report.outputs.is_empty() {
        return format!(
            "Batch finished: {} converted, {} failed (no outputs written)",
            report.converted, report.failed
        );
    }
    let renamed_count = report
        .routes
        .iter()
        .filter(|route| route["renamed"].as_bool() == Some(true))
        .count();
    let renamed_note = if renamed_count > 0 {
        format!(" ({renamed_count} renamed)")
    } else {
        String::new()
    };
    if report.outputs.len() == 1 {
        return format!(
            "Batch finished: {} converted, {} failed -> {}{}",
            report.converted,
            report.failed,
            report.outputs[0].display(),
            renamed_note
        );
    }
    let mut folders: Vec<String> = Vec::new();
    for path in &report.outputs {
        let folder = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(path.as_path())
            .display()
            .to_string();
        if !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    format!(
        "Batch finished: {} converted, {} failed -> {}{}",
        report.converted,
        report.failed,
        folders.join(", "),
        renamed_note
    )
}

/// The fields one [`OPERATION`] action reads. Each action's list is closed so
/// a misspelled field cannot silently change a different part of the request.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "status" => Ok(&["action"]),
        "configure" => Ok(&["action", "audio_dir", "video_dir"]),
        "preview" => Ok(&["action", "name", "format", "kind", "output", "output_dir"]),
        other => Err(format!(
            "Unknown save_locations action {other:?}. Use status, configure, or preview"
        )),
    }
}

/// Validate one directory value the way the registry's output-folder rule
/// does: an empty value clears the location, and a non-empty value may not
/// contain a parent-directory walk (with `/` or `\`) or a NUL byte.
pub fn validate_directory(field: &str, value: &Value) -> R<String> {
    let text = value
        .as_str()
        .ok_or_else(|| format!("The {field} save location must be text"))?;
    if text.contains('\0') {
        return Err(format!(
            "The {field} save location may not contain a NUL byte"
        ));
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if Path::new(trimmed)
        .components()
        .any(|component| component == std::path::Component::ParentDir)
        || trimmed.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Err(format!(
            "The {field} save location may not contain a parent-directory walk"
        ));
    }
    Ok(trimmed.to_owned())
}

fn indefinite_article(word: &str) -> &'static str {
    match word.as_bytes().first().map(u8::to_ascii_lowercase) {
        Some(b'a' | b'e' | b'i' | b'o' | b'u') => "an",
        _ => "a",
    }
}

/// The `status` report: the configured locations and the effective routing.
pub fn status(config: &SaveLocations) -> Value {
    json!({
        "operation": OPERATION,
        "action": "status",
        "actions": ACTIONS,
        "audio_directory": config.audio_directory_json(),
        "video_directory": config.video_directory_json(),
        "audio_configured": config.audio_dir.is_some(),
        "video_configured": config.video_dir.is_some(),
        "default_output_location": if config.configured() {
            "the existing output location remains the default for unconfigured kinds"
        } else {
            "the existing output location is the default for every conversion output"
        },
        "explanation": config.explanation(),
    })
}

/// Build the destination preview for the `preview` action.
///
/// The request names one output by `name` (with or without an extension),
/// optionally fixing its `format` or `kind`, and optionally naming the job's
/// explicit `output` override or the existing `output_dir` the flow would
/// use. The returned plan is the destination the completed output would
/// receive, with the rule and explanation behind it.
pub fn preview(request: &Value) -> R<Value> {
    let name = request
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The preview needs the output name")?;
    let config = SaveLocations::load()?;
    let name = Path::new(name);
    let mut output = name.to_path_buf();
    let mut declared = None;
    if let Some(format) = request.get("format").and_then(Value::as_str) {
        let target = TargetFormat::from_ext(format)?;
        if let Some(existing) = output.extension() {
            if !existing.eq_ignore_ascii_case(&format.trim().trim_start_matches('.')) {
                return Err(format!(
                    "The preview names {:?} with the format {format:?}, which does not match",
                    name
                ));
            }
        } else {
            output.set_extension(target.extension());
        }
        declared = Some(OutputKind::of_target_format(target));
    }
    let kind = declared
        .or_else(|| OutputKind::of_path(&output))
        .ok_or_else(|| {
            format!(
                "Save locations cannot classify {:?} as an audio-only or video output",
                output
            )
        })?;
    if let Some(wanted) = request.get("kind").and_then(Value::as_str) {
        let wanted = wanted.trim().to_ascii_lowercase();
        if !wanted.is_empty() && wanted != kind.label() {
            let actual = kind.label();
            return Err(format!(
                "The preview names {} {wanted} output, but {:?} is {} {actual} output",
                indefinite_article(&wanted),
                output,
                indefinite_article(actual),
            ));
        }
    }
    let explicit = request.get("output").and_then(Value::as_str).is_some();
    let output = if let Some(output) = request.get("output").and_then(Value::as_str) {
        let output = output.trim();
        if output.is_empty() {
            return Err("The preview output override may not be empty".to_owned());
        }
        PathBuf::from(output)
    } else {
        let base = request
            .get("output_dir")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        base.join(&output)
    };
    let plan = route(&output, explicit, &config)?;
    let mut value = plan.to_json();
    value["operation"] = json!(OPERATION);
    value["action"] = json!("preview");
    value["audio_directory"] = config.audio_directory_json();
    value["video_directory"] = config.video_directory_json();
    value["default_output_location"] = match request.get("output_dir").and_then(Value::as_str) {
        Some(dir) => json!(dir.trim()),
        None => json!("the existing output location"),
    };
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_audio_and_video_outputs() {
        assert_eq!(OutputKind::of_extension("flac"), Some(OutputKind::Audio));
        assert_eq!(OutputKind::of_extension(".WAV"), Some(OutputKind::Audio));
        assert_eq!(OutputKind::of_extension("srt"), Some(OutputKind::Audio));
        assert_eq!(OutputKind::of_extension("mp4"), Some(OutputKind::Video));
        assert_eq!(OutputKind::of_extension("MKV"), Some(OutputKind::Video));
        assert_eq!(OutputKind::of_extension("xyz"), None);
        assert_eq!(
            OutputKind::of_target_format(TargetFormat::Flac),
            OutputKind::Audio
        );
        assert_eq!(
            OutputKind::of_target_format(TargetFormat::Mp4),
            OutputKind::Video
        );
    }

    #[test]
    fn unique_destination_never_replaces_an_existing_file() {
        let dir = std::env::temp_dir().join(format!(
            "disc-save-locations-unique-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let first = dir.join("song.flac");
        std::fs::write(&first, b"original").unwrap();
        let (second, renamed) = unique_destination(&first);
        assert!(renamed);
        assert_eq!(second, dir.join("song (2).flac"));
        std::fs::write(&second, b"second").unwrap();
        let (third, renamed) = unique_destination(&first);
        assert!(renamed);
        assert_eq!(third, dir.join("song (3).flac"));
        let free = dir.join("other.flac");
        let (again, renamed) = unique_destination(&free);
        assert!(!renamed);
        assert_eq!(again, free);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn explicit_output_override_is_preserved() {
        let config = SaveLocations {
            audio_dir: Some(PathBuf::from("/music")),
            video_dir: Some(PathBuf::from("/tv")),
        };
        let plan = route(Path::new("/custom/song.flac"), true, &config).unwrap();
        assert_eq!(plan.rule, DestinationRule::ExplicitOutput);
        assert_eq!(plan.destination, PathBuf::from("/custom/song.flac"));
        assert!(!plan.renamed);
    }

    #[test]
    fn unconfigured_locations_keep_the_existing_output_location() {
        let config = SaveLocations::default();
        let plan = route(Path::new("/library/out.mp4"), false, &config).unwrap();
        assert_eq!(plan.rule, DestinationRule::DefaultOutputLocation);
        assert_eq!(plan.destination, PathBuf::from("/library/out.mp4"));
        assert!(!plan.renamed);
    }

    #[test]
    fn directory_validation_matches_the_registry_rule() {
        assert_eq!(validate_directory("audio_dir", &json!("")).unwrap(), "");
        assert_eq!(
            validate_directory("audio_dir", &json!("  /music  ")).unwrap(),
            "/music"
        );
        for refused in [
            "/tv/../etc",
            "a/../b",
            r"a\..\b",
            r"..\x",
            r"x\..",
            "..",
            "a\0b",
        ] {
            assert!(
                validate_directory("video_dir", &json!(refused)).is_err(),
                "{refused:?} must be refused"
            );
        }
        assert!(validate_directory("video_dir", &json!("a/..b/c")).is_ok());
        assert!(validate_directory("video_dir", &json!(r"a\..b\c")).is_ok());
        assert!(validate_directory("video_dir", &json!(5)).is_err());
    }

    #[test]
    fn kind_mismatch_uses_correct_articles_in_both_directions() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("save-locations-articles");
        let audio_wanted = preview(&json!({
            "name": "x.mp4",
            "format": "mp4",
            "kind": "audio",
        }))
        .unwrap_err();
        assert_eq!(
            audio_wanted,
            "The preview names an audio output, but \"x.mp4\" is a video output"
        );
        let video_wanted = preview(&json!({
            "name": "Track 01.flac",
            "format": "flac",
            "kind": "video",
        }))
        .unwrap_err();
        assert_eq!(
            video_wanted,
            "The preview names a video output, but \"Track 01.flac\" is an audio output"
        );
    }

    #[test]
    fn batch_receipt_reports_routed_destinations_and_empty_runs() {
        let mut report = crate::file_convert::BatchConvertReport {
            converted: 2,
            failed: 0,
            outputs: vec![
                PathBuf::from("/saved/audio/Music.wav"),
                PathBuf::from("/saved/audio/Song.wav"),
            ],
            routes: vec![json!({"renamed": false}), json!({"renamed": true})],
            ..Default::default()
        };
        let receipt = format_batch_receipt(&report);
        assert!(
            receipt.contains("/saved/audio") && receipt.contains("(1 renamed)"),
            "unexpected multi-file receipt: {receipt}"
        );

        report.converted = 1;
        report.failed = 2;
        report.outputs = vec![PathBuf::from("/saved/video/Movie (2).mkv")];
        report.routes = vec![json!({"renamed": true})];
        let single = format_batch_receipt(&report);
        assert!(
            single.contains("/saved/video/Movie (2).mkv") && single.contains("(1 renamed)"),
            "unexpected single-file receipt: {single}"
        );

        report.converted = 0;
        report.failed = 2;
        report.outputs.clear();
        report.routes.clear();
        let empty = format_batch_receipt(&report);
        assert_eq!(
            empty,
            "Batch finished: 0 converted, 2 failed (no outputs written)"
        );
    }

    #[test]
    fn per_action_field_lists_are_closed() {
        assert!(allowed_fields_for_action("status")
            .unwrap()
            .contains(&"action"));
        assert!(allowed_fields_for_action("preview")
            .unwrap()
            .contains(&"output_dir"));
        assert!(allowed_fields_for_action("configure")
            .unwrap()
            .contains(&"audio_dir"));
        assert!(allowed_fields_for_action("bogus").is_err());
        assert!(!allowed_fields_for_action("status")
            .unwrap()
            .contains(&"audio_dir"));
    }
}
