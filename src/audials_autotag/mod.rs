//! The Audials-grade media wishlist, auto-chapter splitter and cover-art
//! pipeline for captured streams and audio conversions.
//!
//! A radio capture knows the artist and the title of every song it played,
//! but that knowledge only reaches the disk when the capture is split and
//! tagged at the moment it is recorded. This operation is the other half of
//! that job: it takes a capture that has already been recorded - a folder of
//! song files, or one long stream - and turns it into a library.
//!
//! The pipeline does four things, one per action:
//!
//! - `analyze` reports the song boundaries a capture holds and where they
//!   sit, without writing anything.
//! - `split` cuts one long capture into individual tracks at those
//!   boundaries, with the silence between the songs kept the way the
//!   detector found it.
//! - `wishlist` matches the songs against the wishlist the radio hub keeps
//!   and saves the ones that match as separate tagged tracks.
//! - `enrich` and `embed_cover` fill the tags a file is missing and write a
//!   picture into it.
//!
//! Every boundary comes from the audio itself or from the metadata the
//! capture recorded: the silence detector, the fade detector and the
//! capture manifest. Nothing here reaches the network, and nothing here
//! runs an external program.

pub mod manifest;
pub mod picture;
mod pipeline;

use std::path::{Component, Path, PathBuf};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::audio_track_splitter::stream::R;

/// The name this operation refuses under.
const CONTEXT: &str = "audials_autotag";

/// The actions the operation runs.
pub const ACTIONS: &[&str] = &[
    "status",
    "analyze",
    "split",
    "wishlist",
    "enrich",
    "embed_cover",
];

/// The fields that may be persisted as saved defaults for this operation.
///
/// Paths are not on this list: a persisted preference must never redirect a
/// run to another file, so every path is named by the request.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "silence_threshold_db",
    "min_silence_seconds",
    "detect_fades",
    "padding_ms",
    "output_format",
    "name_template",
    "write_tags",
    "embed_cover",
    "match_genre",
    "min_track_seconds",
];

/// The request the operation runs.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutotagRequest {
    /// The action to run. It defaults to `status`.
    #[serde(default)]
    pub action: Option<String>,
    /// The captured stream file, or the folder that holds a capture.
    #[serde(default)]
    pub source: Option<String>,
    /// The folder the tracks are written to.
    #[serde(default)]
    pub output_dir: Option<String>,
    /// The path one file is written to; the file itself when it is absent.
    #[serde(default)]
    pub output: Option<String>,
    /// The capture manifest that names the songs the capture holds.
    #[serde(default)]
    pub metadata: Option<String>,
    /// The picture to write into the tracks.
    #[serde(default)]
    pub cover: Option<String>,
    /// The container the tracks carry: `source` keeps the source's own.
    #[serde(default)]
    pub output_format: Option<String>,
    /// The silence threshold in decibels relative to full scale.
    #[serde(default)]
    pub silence_threshold_db: Option<f64>,
    /// The silence that has to last for a cut, in seconds.
    #[serde(default)]
    pub min_silence_seconds: Option<f64>,
    /// Whether fade floors count as cuts.
    #[serde(default)]
    pub detect_fades: Option<bool>,
    /// The silence kept on each side of a cut, in milliseconds.
    #[serde(default)]
    pub padding_ms: Option<u64>,
    /// The shortest track that is written, in seconds.
    #[serde(default)]
    pub min_track_seconds: Option<f64>,
    /// Whether the tracks carry playback tags.
    #[serde(default)]
    pub write_tags: Option<bool>,
    /// Whether the picture is written into the tracks.
    #[serde(default)]
    pub embed_cover: Option<bool>,
    /// The output file name template; `{index}`, `{title}`, `{artist}` and
    /// `{album}` are the placeholders it carries.
    #[serde(default)]
    pub name_template: Option<String>,
    /// The album the written tracks belong to.
    #[serde(default)]
    pub album: Option<String>,
    /// The artist the written tracks carry when the capture names none.
    #[serde(default)]
    pub artist: Option<String>,
    /// The genre the written tracks carry when the capture names none.
    #[serde(default)]
    pub genre: Option<String>,
    /// Whether the wishlist genre rule is matched as well.
    #[serde(default)]
    pub match_genre: Option<bool>,
    /// The folder the radio wishlist is kept in.
    #[serde(default)]
    pub wishlist_dir: Option<String>,
}

/// Run one wishlist, splitter and cover-art operation.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: AutotagRequest = serde_json::from_value(input.clone())
        .map_err(|error| format!("{CONTEXT}: {error}"))?;
    validate_values(&request)?;
    let action = request.action.as_deref().unwrap_or("status");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "{CONTEXT}: unknown action {action:?}; expected {}",
            ACTIONS.join(", ")
        ));
    }
    match action {
        "status" => pipeline::status(&request),
        "analyze" => pipeline::analyze(&request),
        "split" => pipeline::split(&request),
        "wishlist" => pipeline::wishlist(&request),
        "enrich" => pipeline::enrich(&request),
        "embed_cover" => pipeline::embed_cover(&request),
        other => Err(format!("{CONTEXT}: unknown action {other:?}")),
    }
}

/// Validate one saved operation document against this operation's saved
/// defaults allowlist and value bounds.
///
/// Any key outside [`SAVED_DEFAULT_FIELDS`], any null value, or any value
/// that fails a type, range or template check is refused here before it can
/// be written to `studio.json` or redirect a later run.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "{CONTEXT}: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!("{CONTEXT}: saved default `{key}` cannot be null"));
        }
    }
    let request: AutotagRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|error| format!("{CONTEXT}: {error}"))?;
    validate_values(&request)
}

/// Validate one dotted `audials_autotag.<field>` setting value using the
/// exact same [`validate_defaults`] rules enforced on whole-JSON saved
/// defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// Check every value the request carries, so a bad value is refused before
/// any file is written.
pub fn validate_values(request: &AutotagRequest) -> R<()> {
    if let Some(threshold) = request.silence_threshold_db {
        if !threshold.is_finite() || threshold < -120.0 || threshold > 0.0 {
            return Err(format!(
                "{CONTEXT}: silence_threshold_db must be a level between -120 and 0, got {threshold}"
            ));
        }
    }
    if let Some(min_silence) = request.min_silence_seconds {
        if !min_silence.is_finite() || min_silence <= 0.0 || min_silence > 30.0 {
            return Err(format!(
                "{CONTEXT}: min_silence_seconds must be above zero and at most 30, got {min_silence}"
            ));
        }
    }
    if let Some(padding) = request.padding_ms {
        if padding > 20_000 {
            return Err(format!(
                "{CONTEXT}: padding_ms must be at most 20000, got {padding}"
            ));
        }
    }
    if let Some(min_track) = request.min_track_seconds {
        if !min_track.is_finite() || min_track < 0.0 || min_track > 600.0 {
            return Err(format!(
                "{CONTEXT}: min_track_seconds must be between 0 and 600, got {min_track}"
            ));
        }
    }
    if let Some(format) = request.output_format.as_deref() {
        crate::audio_track_splitter::stream::OutputFormat::from_option(format)
            .map_err(|error| format!("{CONTEXT}: {error}"))?;
    }
    if let Some(template) = request.name_template.as_deref() {
        crate::audio_track_splitter::render_name(CONTEXT, template, 1, "title", "artist", "album")?;
    }
    Ok(())
}

/// Refuse any path carrying a parent-directory component before it can
/// escape the folder the caller asked for.
pub(crate) fn reject_parent_dir(path: &Path) -> R<()> {
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(format!(
            "{CONTEXT}: refusing the path {} because it contains '..'",
            path.display()
        ));
    }
    Ok(())
}

/// Resolve one path to an absolute form without requiring the leaf to exist.
pub(crate) fn resolved_path(path: &Path) -> R<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| format!("{CONTEXT}: cannot read the working folder: {error}"))?
            .join(path)
    };
    Ok(absolute)
}

/// The status the operation reports when it is asked what it can do.
pub(crate) fn status_report() -> Value {
    json!({
        "actions": ACTIONS,
        "formats": {
            "readable": crate::audio_track_splitter::stream::READABLE_FORMATS,
            "writable": crate::audio_track_splitter::stream::WRITABLE_FORMATS,
        },
        "cover_formats": ["mp3", "mp2", "flac", "ogg", "opus", "m4a", "alac", "aiff"],
        "cover_types": [crate::cover_art::JPEG_MIME, crate::cover_art::PNG_MIME],
        "saved_default_fields": SAVED_DEFAULT_FIELDS,
        "network": false,
    })
}
