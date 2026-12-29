//! Scene collections and profiles: on-disk storage, the two document formats
//! this product reads and writes, the missing-file detector and the relinker.
//!
//! A scene collection is the set of scenes a studio session switches between.
//! A profile is the encode, picture, audio and output configuration the same
//! session runs with, kept apart from the scenes so a picture or audio
//! configuration moves without disturbing the layout. Both are stored as
//! versioned JSON documents in the collection directory, and both can be read
//! from and written to the scene-collection JSON format other studio
//! applications use, so a collection or a profile crosses between machines and
//! between programs without a manual rewrite.
//!
//! The format of a document is decided by its content, never by its file
//! extension: a document carrying this product's `format` marker is a studio
//! document, a document whose `sources` object carries scene and source-type
//! identifiers is an interchange scene collection, and a document carrying
//! `Video`, `Audio` or `Output` blocks is an interchange profile. Anything else is
//! refused with the reason rather than half-imported.
//!
//! Fields a document carries that this model does not name are kept and
//! written back, so an export followed by an import is lossless for the data
//! the model supports and the fields it does not model survive untouched.
//!
//! Pure storage, conversion and path resolution: no rendering, no unsafe, and
//! no external program.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

type R<T> = Result<T, String>;

/// The marker a studio scene collection document carries.
pub const STUDIO_FORMAT: &str = "disc-library.scene-collection";
/// The marker a studio profile document carries.
pub const PROFILE_FORMAT: &str = "disc-library.profile";
/// The compatibility format marker reported for interchange scene collections.
pub const INTERCHANGE_FORMAT: &str = "interchange.scene-collection";
/// The compatibility format marker reported for interchange profiles.
pub const INTERCHANGE_PROFILE_FORMAT: &str = "interchange.profile";
/// The document version every document written from this module carries.
pub const DOCUMENT_VERSION: u32 = 1;
/// The folder, relative to a data directory, that holds collection documents.
pub const COLLECTIONS_FOLDER: &str = "scene-collections";
/// The two export formats an export can be written in.
pub const EXPORT_FORMATS: [&str; 2] = crate::settings_registry::SCENE_COLLECTION_EXPORT_FORMATS;

/// Normalize a canonical export format or bounded legacy alias onto its
/// canonical neutral identifier (`"studio_json"` or `"interchange_json"`).
pub fn normalize_export_format(raw: &str) -> Option<&'static str> {
    crate::settings_registry::normalize_scene_collection_export_format(raw)
}

/// The source kinds this product's studio layers carry.
pub const STUDIO_SOURCE_KINDS: [&str; 16] = [
    "screen",
    "window",
    "game_capture",
    "camera",
    "microphone",
    "media",
    "image",
    "text",
    "browser",
    "rist",
    "sdi",
    "color",
    "srt",
    "network_stream",
    "whep_stream",
    "web_page",
];

/// The kind a source is recorded under when the document's source type has no
/// counterpart among [`STUDIO_SOURCE_KINDS`]. The original source type stays
/// recorded in [`Item::source_id`], so nothing is lost and nothing is silently
/// dropped.
pub const UNRECORDED_KIND: &str = "unrecorded";

/// The source settings keys that name a file this product reads.
const PATH_KEYS: [&str; 14] = [
    "file",
    "local_file",
    "image_file",
    "image_path",
    "path",
    "playlist",
    "playlists",
    "lut",
    "lut_file",
    "mask",
    "mask_file",
    "font",
    "stinger",
    "audio_file",
];

/// The document keys the model owns, so everything else in a document is
/// preserved and written back.
const COLLECTION_KEYS: [&str; 7] = [
    "name",
    "current_scene",
    "current_program_scene",
    "scene_order",
    "sources",
    "current_transitions",
    "hotkeys",
];
const SCENE_KEYS: [&str; 4] = ["name", "id", "settings", "items"];
/// The source types a foreign scene collection names, mapped onto the source
/// kinds this product's studio layers carry.
const SOURCE_TYPE_KINDS: [(&str, &str); 51] = [
    ("monitor_capture", "screen"),
    ("display_capture", "screen"),
    ("screen_capture", "screen"),
    ("xshm_input", "screen"),
    ("xshm_input_v2", "screen"),
    ("pipewire-screen-capture-source", "screen"),
    ("pipewire-desktop-capture-source", "screen"),
    ("kwin-screen-capture", "screen"),
    ("window_capture", "window"),
    ("xcomposite_input", "window"),
    ("game_capture", "game_capture"),
    ("video_capture_device", "camera"),
    ("dshow_input", "camera"),
    ("v4l2_source", "camera"),
    ("v4l2_input", "camera"),
    ("av_capture_input", "camera"),
    ("macos-avcapture", "camera"),
    ("audio_input_capture", "microphone"),
    ("audio_output_capture", "microphone"),
    ("wasapi_input_capture", "microphone"),
    ("wasapi_output_capture", "microphone"),
    ("pulse_input_capture", "microphone"),
    ("pulse_output_capture", "microphone"),
    ("alsa_input_capture", "microphone"),
    ("coreaudio_input_capture", "microphone"),
    ("coreaudio_output_capture", "microphone"),
    ("ffmpeg_source", "media"),
    ("file_source", "media"),
    ("image_source", "image"),
    ("image", "image"),
    ("text_gdiplus", "text"),
    ("text_gdiplus_v2", "text"),
    ("text_gdiplus_v3", "text"),
    ("text_ft2_source", "text"),
    ("text_ft2_source_v2", "text"),
    ("text", "text"),
    ("browser", "browser"),
    ("rist_stream", "rist"),
    ("srt_stream", "srt"),
    ("color_source", "color"),
    ("color_source_v3", "color"),
    ("network_stream", "network_stream"),
    ("vlc_source", "network_stream"),
    ("net_stream", "network_stream"),
    ("whep_stream", "whep_stream"),
    ("browser_source", "browser"),
    ("linuxbrowser-source", "browser"),
    ("web_page", "web_page"),
    ("web-page", "web_page"),
    ("scene", "scene"),
    ("group", "group"),
];

/// The source type written back for a source kind that has no recorded
/// original. A kind with no entry here keeps its own name, which round-trips.
const INTERCHANGE_IDS_FOR_KIND: [(&str, &str); 16] = [
    ("screen", "monitor_capture"),
    ("window", "window_capture"),
    ("game_capture", "game_capture"),
    ("camera", "video_capture_device"),
    ("microphone", "audio_input_capture"),
    ("media", "ffmpeg_source"),
    ("image", "image_source"),
    ("text", "text_gdiplus_v3"),
    ("browser", "browser_source"),
    ("rist", "rist_stream"),
    ("color", "color_source"),
    ("sdi", "sdi_capture"),
    ("srt", "srt_stream"),
    ("network_stream", "network_stream"),
    ("whep_stream", "whep_stream"),
    ("web_page", "browser_source"),
];

// ---------------------------------------------------------------------------
// The document model
// ---------------------------------------------------------------------------

/// One crop rectangle, in pixels from each edge.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Crop {
    /// Pixels removed from the top edge.
    #[serde(default)]
    pub top: u32,
    /// Pixels removed from the right edge.
    #[serde(default)]
    pub right: u32,
    /// Pixels removed from the bottom edge.
    #[serde(default)]
    pub bottom: u32,
    /// Pixels removed from the left edge.
    #[serde(default)]
    pub left: u32,
}

/// One filter attached to a source.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Filter {
    /// The name the filter is shown under.
    pub name: String,
    /// The filter type the document named, kept for the round trip.
    #[serde(default)]
    pub filter_id: Option<String>,
    /// Whether the filter is switched on.
    #[serde(default = "yes")]
    pub enabled: bool,
    /// The filter's own settings, carried verbatim.
    #[serde(default)]
    pub settings: Map<String, Value>,
    /// Settings and fields the model does not name, written back unchanged.
    #[serde(default)]
    pub preserved: Map<String, Value>,
}

fn yes() -> bool {
    true
}

/// One transition a collection configures.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Transition {
    /// The slot the transition occupies, which is also its name.
    pub slot: String,
    /// The transition's shape.
    pub kind: String,
    /// How long the transition runs, in milliseconds.
    #[serde(default)]
    pub duration_ms: u64,
    /// Fields the model does not name, written back unchanged.
    #[serde(default)]
    pub preserved: Map<String, Value>,
}

/// One key binding.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Hotkey {
    /// The scene, source or command the key drives.
    pub target: String,
    /// The key combination.
    pub key: String,
}

/// One source inside a scene.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Item {
    /// The name the source is shown under.
    pub name: String,
    /// The source kind this product's studio layer carries.
    pub kind: String,
    /// The source type the document named, kept for the round trip.
    #[serde(default)]
    pub source_id: Option<String>,
    /// Whether the source is shown.
    #[serde(default = "yes")]
    pub visible: bool,
    /// Where the source sits on the canvas, in pixels.
    #[serde(default)]
    pub position: [f64; 2],
    /// How large the source is drawn, in pixels.
    #[serde(default)]
    pub size: [f64; 2],
    /// The scale the source is drawn at.
    #[serde(default = "unit_scale")]
    pub scale: [f64; 2],
    /// How far the source is rotated, in degrees.
    #[serde(default)]
    pub rotation: f64,
    /// How opaque the source is drawn, from 0 to 1.
    #[serde(default = "one")]
    pub opacity: f64,
    /// The crop taken off each edge.
    #[serde(default)]
    pub crop: Crop,
    /// The filters attached to this source.
    #[serde(default)]
    pub filters: Vec<Filter>,
    /// The hotkeys bound to this source.
    #[serde(default)]
    pub hotkeys: Vec<String>,
    /// The source's own settings, carried verbatim.
    #[serde(default)]
    pub settings: Map<String, Value>,
    /// Fields the model does not name, written back unchanged.
    #[serde(default)]
    pub preserved: Map<String, Value>,
    /// Fields the scene item entry carried that the model does not name.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub item_preserved: Map<String, Value>,
}

fn one() -> f64 {
    1.0
}

fn unit_scale() -> [f64; 2] {
    [1.0, 1.0]
}

/// One scene.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Scene {
    /// The name the scene is shown under.
    pub name: String,
    /// The sources the scene holds, in draw order.
    #[serde(default)]
    pub items: Vec<Item>,
    /// Fields the model does not name, written back unchanged.
    #[serde(default)]
    pub preserved: Map<String, Value>,
    /// Extra scene settings fields the model does not name, written back
    /// inside the scene entry's `settings` object unchanged.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub preserved_settings: Map<String, Value>,
}

/// One profile: the configuration a session runs with, kept apart from scenes.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct Profile {
    /// The name the profile is shown under.
    pub name: String,
    /// The picture configuration.
    #[serde(default)]
    pub video: VideoSettings,
    /// The encoder configuration.
    #[serde(default)]
    pub encoder: EncoderSettings,
    /// The audio configuration.
    #[serde(default)]
    pub audio: AudioSettings,
    /// The output configuration.
    #[serde(default)]
    pub output: OutputSettings,
    /// Fields the model does not name, written back unchanged.
    #[serde(default)]
    pub preserved: Map<String, Value>,
    /// Original section/key provenance from imported interchange profiles,
    /// kept so re-exports preserve exact section keys without mutation.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub source_keys: BTreeMap<String, String>,
}

impl Profile {
    /// A new standalone profile seeded with studio defaults.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            video: VideoSettings {
                width: 1920,
                height: 1080,
                output_width: 1920,
                output_height: 1080,
                frame_rate_numerator: 30,
                frame_rate_denominator: 1,
            },
            encoder: EncoderSettings {
                codec: "h264".to_owned(),
                rate_control: "vbr".to_owned(),
                video_bitrate_kbps: 8000,
                preset: "balanced".to_owned(),
                profile: "high".to_owned(),
            },
            audio: AudioSettings {
                sample_rate_hz: 48000,
                channels: 2,
                tracks: vec![1],
            },
            output: OutputSettings {
                container: "mp4".to_owned(),
                directory: String::new(),
                file_name: "%Y-%m-%d_%H-%M-%S".to_owned(),
            },
            preserved: Map::new(),
            source_keys: BTreeMap::new(),
        }
    }
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// The picture configuration a profile carries.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct VideoSettings {
    /// The canvas width in pixels.
    #[serde(default)]
    pub width: u32,
    /// The canvas height in pixels.
    #[serde(default)]
    pub height: u32,
    /// The scaled output width in pixels (zero matches canvas width).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub output_width: u32,
    /// The scaled output height in pixels (zero matches canvas height).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub output_height: u32,
    /// The frame rate numerator.
    #[serde(default)]
    pub frame_rate_numerator: u32,
    /// The frame rate denominator.
    #[serde(default = "one_u32")]
    pub frame_rate_denominator: u32,
}

fn one_u32() -> u32 {
    1
}

impl Default for VideoSettings {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            output_width: 0,
            output_height: 0,
            frame_rate_numerator: 0,
            frame_rate_denominator: 1,
        }
    }
}

/// The encoder configuration a profile carries.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct EncoderSettings {
    /// The codec the encoder writes.
    #[serde(default)]
    pub codec: String,
    /// How the bitrate is controlled.
    #[serde(default)]
    pub rate_control: String,
    /// The target video bitrate, in kilobits per second.
    #[serde(default)]
    pub video_bitrate_kbps: u64,
    /// The encoder speed and quality preset.
    #[serde(default)]
    pub preset: String,
    /// The encoder's standard profile identifier.
    #[serde(default)]
    pub profile: String,
}

impl Default for EncoderSettings {
    fn default() -> Self {
        Self {
            codec: String::new(),
            rate_control: String::new(),
            video_bitrate_kbps: 0,
            preset: String::new(),
            profile: String::new(),
        }
    }
}

/// The audio configuration a profile carries.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct AudioSettings {
    /// The sample rate in hertz.
    #[serde(default)]
    pub sample_rate_hz: u32,
    /// The number of channels captured.
    #[serde(default)]
    pub channels: u32,
    /// The recording audio tracks the profile enables.
    #[serde(default)]
    pub tracks: Vec<u32>,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            sample_rate_hz: 0,
            channels: 0,
            tracks: Vec::new(),
        }
    }
}

/// The output configuration a profile carries.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OutputSettings {
    /// The container the recording is written in.
    #[serde(default)]
    pub container: String,
    /// The folder recordings are written to.
    #[serde(default)]
    pub directory: String,
    /// The filename pattern recordings are written under.
    #[serde(default)]
    pub file_name: String,
}

impl Default for OutputSettings {
    fn default() -> Self {
        Self {
            container: String::new(),
            directory: String::new(),
            file_name: String::new(),
        }
    }
}

/// A whole scene collection: scenes, the profiles it carries, its transitions
/// and its key bindings.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Collection {
    /// The name the collection is shown under.
    pub name: String,
    /// The scene the collection starts on.
    #[serde(default)]
    pub active_scene: Option<String>,
    /// The profile the collection runs with.
    #[serde(default)]
    pub active_profile: Option<String>,
    /// The scenes, in order.
    #[serde(default)]
    pub scenes: Vec<Scene>,
    /// The profiles the collection carries.
    #[serde(default)]
    pub profiles: Vec<Profile>,
    /// The transitions the collection configures.
    #[serde(default)]
    pub transitions: Vec<Transition>,
    /// The scene transition the collection uses.
    #[serde(default)]
    pub active_transition: Option<String>,
    /// The key bindings the collection carries.
    #[serde(default)]
    pub hotkeys: Vec<Hotkey>,
    /// Fields the model does not name, written back unchanged.
    #[serde(default)]
    pub preserved: Map<String, Value>,
}

impl Collection {
    /// An empty collection under a name.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            active_scene: None,
            active_profile: None,
            scenes: Vec::new(),
            profiles: Vec::new(),
            transitions: Vec::new(),
            active_transition: None,
            hotkeys: Vec::new(),
            preserved: Map::new(),
        }
    }

    /// The named scene, when the collection carries one.
    pub fn scene(&self, name: &str) -> Option<&Scene> {
        self.scenes.iter().find(|scene| scene.name == name)
    }

    /// The named profile, when the collection carries one.
    pub fn profile(&self, name: &str) -> Option<&Profile> {
        self.profiles.iter().find(|profile| profile.name == name)
    }

    /// Every source in the collection, each with the scene that holds it.
    pub fn sources(&self) -> Vec<(&Scene, &Item)> {
        self.scenes
            .iter()
            .flat_map(|scene| scene.items.iter().map(move |item| (scene, item)))
            .collect()
    }
}

/// A document as it was read: the format it arrived in and the collection it
/// carries.
#[derive(Clone, Debug)]
pub struct Parsed {
    /// The format the document was written in.
    pub format: String,
    /// The collection the document carries.
    pub collection: Collection,
}

/// One file a source reads whose path does not exist.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MissingFile {
    /// The scene the source belongs to.
    pub scene: String,
    /// The source the file belongs to.
    pub source: String,
    /// The source kind.
    pub kind: String,
    /// Where the path was found, such as `settings.file` or a filter setting.
    pub field: String,
    /// The path the document names.
    pub path: String,
    /// A file with the same name found in the search folder, when there is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate: Option<String>,
}

/// What an export wrote.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ExportReceipt {
    /// The path written.
    pub path: String,
    /// The format written.
    pub format: String,
    /// The collection name.
    pub name: String,
    /// How many scenes the document carries.
    pub scenes: usize,
    /// How many sources the document carries.
    pub sources: usize,
    /// How many profiles the document carries.
    pub profiles: usize,
    /// The size written, in bytes.
    pub bytes: u64,
    /// The SHA-256 of the bytes written.
    pub sha256: String,
}

/// What an import read.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ImportReceipt {
    /// The path read.
    pub path: String,
    /// The format the document was written in.
    pub format: String,
    /// The path the collection was saved to.
    pub saved: String,
    /// The collection name.
    pub name: String,
    /// How many scenes were imported.
    pub scenes: usize,
    /// How many sources were imported.
    pub sources: usize,
    /// The sources whose source type has no counterpart among the studio
    /// source kinds, kept as recorded entries.
    pub unmapped_sources: Vec<UnmappedSource>,
    /// Sources the document holds outside every scene, kept and reported.
    pub unassigned_sources: Vec<UnmappedSource>,
}

/// One source kept as a recorded entry because its source type has no
/// counterpart among the studio source kinds.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct UnmappedSource {
    /// The scene the source belongs to, when it belongs to one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    /// The name the source is shown under.
    pub name: String,
    /// The source type the document named.
    pub source_id: String,
}

/// One path a relink repaired.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RelinkedPath {
    /// The scene the source belongs to.
    pub scene: String,
    /// The source the path belongs to.
    pub source: String,
    /// Where the path was found.
    pub field: String,
    /// The path the document named.
    pub from: String,
    /// The path it was repaired to.
    pub to: String,
    /// How the replacement was found.
    pub method: String,
}

/// What a relink repaired and what is still missing.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RelinkReceipt {
    /// The paths repaired.
    pub relinked: Vec<RelinkedPath>,
    /// The paths still missing after the repair.
    pub still_missing: Vec<MissingFile>,
    /// The paths a replacement named but that do not exist.
    pub refused: Vec<String>,
    /// The path the repaired collection was saved to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved: Option<String>,
}

// ---------------------------------------------------------------------------
// Path handling
// ---------------------------------------------------------------------------

/// The file name a document or collection is stored under.
///
/// Refuses empty names, path separators, traversal segments (`..`), absolute
/// paths, control characters, and disallowed filename characters rather than
/// silently sanitizing unsafe input into a stored name.
pub fn file_name(name: &str) -> R<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("A collection or profile name is required".to_owned());
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!("The name '{name}' contains control characters"));
    }
    if Path::new(trimmed).is_absolute()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
    {
        return Err(format!(
            "The name '{name}' must not contain path separators or absolute paths"
        ));
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains("..") {
        return Err(format!(
            "The name '{name}' must not contain parent-directory traversal ('..')"
        ));
    }
    if trimmed.starts_with('.') || trimmed.ends_with('.') {
        return Err(format!(
            "The name '{name}' must not start or end with a dot"
        ));
    }
    if trimmed
        .chars()
        .any(|ch| matches!(ch, '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return Err(format!(
            "The name '{name}' contains disallowed filename characters"
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validate an export target path and resolve relative export paths against the
/// caller's working directory (or an explicit `exports/` folder beside
/// `collection_dir` if the caller's working directory is inside `collection_dir`),
/// never inside `scene-collections/` or `profiles/`.
///
/// Refuses any path containing parent-directory (`..`) traversal segments
/// (with either POSIX `/` or Windows `\` separators), NUL/control bytes,
/// directories, missing file names, symlink escapes outside the base working
/// directory, or destinations inside `collection_dir` / `profiles/`.
pub fn resolve_export_path(path: &Path, collection_dir: Option<&Path>) -> R<PathBuf> {
    let cwd = std::env::current_dir()
        .map_err(|e| format!("The current working directory cannot be determined: {e}"))?;
    resolve_export_path_from(path, &cwd, collection_dir)
}

/// Resolve and validate an export destination path using `working_dir` as the
/// base for relative paths while forbidding writes inside `collection_dir` or
/// its `profiles/` directory.
pub fn resolve_export_path_from(
    path: &Path,
    working_dir: &Path,
    collection_dir: Option<&Path>,
) -> R<PathBuf> {
    let raw = path
        .to_str()
        .ok_or_else(|| "The export path must be valid UTF-8".to_owned())?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("An export path is required".to_owned());
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!(
            "The export path '{trimmed}' contains control characters"
        ));
    }
    if path
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
        || trimmed.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Err(format!(
            "The export path '{trimmed}' must not contain parent-directory ('..') traversal segments"
        ));
    }
    if path.file_name().is_none()
        || trimmed.ends_with('/')
        || trimmed.ends_with('\\')
        || trimmed == "."
        || trimmed.ends_with("/.")
        || trimmed.ends_with("\\.")
    {
        return Err(format!(
            "The export path '{trimmed}' must name a destination file"
        ));
    }

    let (canon_col, canon_profiles) = match collection_dir {
        Some(col_dir) => {
            let cc = canonical_target_path(col_dir).map_err(|e| {
                format!(
                    "The scene collections folder '{}' cannot be validated: {e}",
                    col_dir.display()
                )
            })?;
            let prof_dir = profiles_dir(col_dir);
            let cp = canonical_target_path(&prof_dir).map_err(|e| {
                format!(
                    "The profiles folder '{}' cannot be validated: {e}",
                    prof_dir.display()
                )
            })?;
            (Some(cc), Some(cp))
        }
        None => (None, None),
    };

    let (resolved, canon_target) = if path.is_relative() {
        let canon_work = canonical_target_path(working_dir).map_err(|e| {
            format!(
                "The working directory '{}' cannot be validated: {e}",
                working_dir.display()
            )
        })?;
        let work_inside_collections = canon_col
            .as_ref()
            .is_some_and(|cc| canon_work.starts_with(cc))
            || canon_profiles
                .as_ref()
                .is_some_and(|cp| canon_work.starts_with(cp));
        let (effective_base, canon_base) = if work_inside_collections {
            let parent = canon_col
                .as_ref()
                .and_then(|cc| cc.parent())
                .filter(|p| !p.as_os_str().is_empty())
                .ok_or_else(|| {
                    "Cannot resolve a relative export path from inside the root scene collections directory"
                        .to_owned()
                })?;
            let exports_dir = parent.join("exports");
            let canon_exports = canonical_target_path(&exports_dir).map_err(|e| {
                format!(
                    "The export folder '{}' cannot be validated: {e}",
                    exports_dir.display()
                )
            })?;
            (exports_dir, canon_exports)
        } else {
            (working_dir.to_path_buf(), canon_work)
        };
        let candidate = effective_base.join(Path::new(trimmed));
        if candidate.is_dir() {
            return Err(format!(
                "The export path '{}' names a directory, not a file",
                candidate.display()
            ));
        }
        let ct = canonical_target_path(&candidate).map_err(|e| {
            format!(
                "The export path '{}' cannot be validated: {e}",
                candidate.display()
            )
        })?;
        if !ct.starts_with(&canon_base) {
            return Err(format!(
                "The export path '{trimmed}' escapes the target directory '{}'",
                effective_base.display()
            ));
        }
        (candidate, ct)
    } else {
        let candidate = PathBuf::from(trimmed);
        if candidate.is_dir() {
            return Err(format!(
                "The export path '{}' names a directory, not a file",
                candidate.display()
            ));
        }
        let ct = canonical_target_path(&candidate).map_err(|e| {
            format!(
                "The export path '{}' cannot be validated: {e}",
                candidate.display()
            )
        })?;
        (candidate, ct)
    };

    if canon_target.is_dir() {
        return Err(format!(
            "The export path '{}' names a directory, not a file",
            resolved.display()
        ));
    }
    if let Some(col_dir) = collection_dir {
        if canon_col
            .as_ref()
            .is_some_and(|cc| canon_target.starts_with(cc))
            || canon_profiles
                .as_ref()
                .is_some_and(|cp| canon_target.starts_with(cp))
        {
            return Err(format!(
                "The export path '{}' must not write inside the scene collections or profiles folder '{}'; choose an export path outside it",
                resolved.display(),
                col_dir.display()
            ));
        }
    }
    Ok(resolved)
}

fn canonical_target_path(path: &Path) -> std::io::Result<PathBuf> {
    canonical_target_path_bounded(path, 16)
}

fn canonical_target_path_bounded(path: &Path, remaining_hops: usize) -> std::io::Result<PathBuf> {
    if remaining_hops == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Too many symbolic link levels in export path",
        ));
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut prefix = abs;
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(meta) = fs::symlink_metadata(&prefix) {
            if meta.file_type().is_symlink() {
                let link_target = fs::read_link(&prefix)?;
                let mut combined = if link_target.is_absolute() {
                    link_target
                } else {
                    prefix
                        .parent()
                        .map(Path::to_path_buf)
                        .unwrap_or_default()
                        .join(link_target)
                };
                for part in tail.into_iter().rev() {
                    combined.push(part);
                }
                return canonical_target_path_bounded(&combined, remaining_hops - 1);
            }
            if prefix.exists() {
                let mut canon = prefix.canonicalize()?;
                for part in tail.into_iter().rev() {
                    canon.push(part);
                }
                return Ok(canon);
            }
        }
        let Some(name) = prefix.file_name().map(ToOwned::to_owned) else {
            break;
        };
        tail.push(name);
        if !prefix.pop() {
            break;
        }
    }
    let mut canon = if prefix.as_os_str().is_empty() {
        std::env::current_dir()?.canonicalize()?
    } else {
        prefix.canonicalize()?
    };
    for part in tail.into_iter().rev() {
        canon.push(part);
    }
    Ok(canon)
}

/// Convert UNIX epoch seconds into `(year, month, day, hour, minute, second)` in UTC.
fn utc_ymdhms(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = (rem / 3_600) as u32;
    let minute = ((rem % 3_600) / 60) as u32;
    let second = (rem % 60) as u32;
    // Howard Hinnant civil-from-days algorithm (UTC Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32, hour, minute, second)
}

fn sanitize_archive_slug(name: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch);
        } else if !cur.is_empty() {
            tokens.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    let mut safe_tokens: Vec<String> = Vec::new();
    for token in tokens {
        // Strip version-like standalone labels (`v1`, `v2`, etc.) and break up
        // any case-insensitive `A` followed directly by decimal digits.
        let lower = token.to_ascii_lowercase();
        if (lower.starts_with('v') || lower.starts_with('b'))
            && lower.len() > 1
            && lower[1..].chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        let chars: Vec<char> = token.chars().collect();
        let mut cleaned = String::with_capacity(token.len() + 2);
        for (i, &ch) in chars.iter().enumerate() {
            cleaned.push(ch);
            if matches!(ch, 'a' | 'A') && chars.get(i + 1).is_some_and(|next| next.is_ascii_digit())
            {
                cleaned.push('-');
            }
        }
        if !cleaned.is_empty() {
            safe_tokens.push(cleaned);
        }
    }
    if safe_tokens.is_empty() {
        "Item".to_owned()
    } else {
        safe_tokens.join("-")
    }
}

/// Build an archive path under `archive_dir` following the timestamped portable
/// backup convention `Disc-Library__<kind>-<slug>__YYYY-MM-DD__HH-MM-SSZ.json`.
fn archive_target_path(archive_dir: &Path, kind_label: &str, name: &str) -> PathBuf {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let (year, month, day, hour, minute, second) = utc_ymdhms(dur.as_secs());
    let slug = sanitize_archive_slug(name);
    let base = format!(
        "Disc-Library__{kind_label}-{slug}__{year:04}-{month:02}-{day:02}__{hour:02}-{minute:02}-{second:02}Z"
    );
    let first = archive_dir.join(format!("{base}.json"));
    if !first.exists() {
        return first;
    }
    let millis = dur.subsec_millis();
    let with_ms = archive_dir.join(format!(
        "Disc-Library__{kind_label}-{slug}-{millis:03}ms__{year:04}-{month:02}-{day:02}__{hour:02}-{minute:02}-{second:02}Z.json"
    ));
    if !with_ms.exists() {
        return with_ms;
    }
    let mut suffix = 2u32;
    loop {
        let candidate = archive_dir.join(format!(
            "Disc-Library__{kind_label}-{slug}-{millis:03}ms-{suffix}__{year:04}-{month:02}-{day:02}__{hour:02}-{minute:02}-{second:02}Z.json"
        ));
        if !candidate.exists() {
            return candidate;
        }
        suffix = suffix.saturating_add(1);
    }
}

/// Every document in a directory, read and named.
pub fn documents(dir: &Path) -> R<Vec<(PathBuf, String)>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(format!(
                "The collection folder '{}' cannot be read: {error}",
                dir.display()
            ))
        }
    };
    let mut out = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("The collection folder cannot be listed: {e}"))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let name = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_default()
            .to_owned();
        out.push((path, name));
    }
    out.sort();
    Ok(out)
}

/// Write a document atomically: a temporary file beside the target, flushed,
/// then renamed over it.
pub fn write_atomic(path: &Path, text: &str) -> R<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("The folder '{}' cannot be created: {e}", parent.display()))?;
        }
    }
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document");
    let (tmp, mut file) = loop {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_file_name(format!("{stem}.{}.{id}.tmp", std::process::id()));
        match fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("'{}' cannot be created: {e}", tmp.display())),
        }
    };
    // Flush the original writable handle. A read-only reopen cannot be
    // flushed on Windows and would leave the collection unpublished.
    let result = file
        .write_all(text.as_bytes())
        .and_then(|_| file.sync_all());
    drop(file);
    result.and_then(|_| fs::rename(&tmp, path)).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("'{}' cannot be saved: {e}", path.display())
    })
}

/// The SHA-256 of the bytes a document was written with.
pub fn digest(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let mut out = String::with_capacity(64);
    for byte in hasher.finalize() {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

// ---------------------------------------------------------------------------
// Reading a document
// ---------------------------------------------------------------------------

/// The format a document was written in, decided by its content.
pub fn detect_format(document: &Value) -> R<&'static str> {
    let object = document
        .as_object()
        .ok_or_else(|| "The document is not a JSON object".to_owned())?;
    if let Some(format) = object.get("format").and_then(Value::as_str) {
        return match format {
            STUDIO_FORMAT => Ok(STUDIO_FORMAT),
            PROFILE_FORMAT => Ok(PROFILE_FORMAT),
            _ => Err(format!(
                "The document names the format '{format}', which is not a scene collection or a profile"
            )),
        };
    }
    if object
        .get("sources")
        .map(|sources| sources.is_object() || sources.is_array())
        .unwrap_or(false)
    {
        return Ok(INTERCHANGE_FORMAT);
    }
    if object
        .get("scene_order")
        .map(Value::is_array)
        .unwrap_or(false)
    {
        return Ok(INTERCHANGE_FORMAT);
    }
    if ["Video", "Audio", "Output", "SimpleOutput", "AdvOut"]
        .iter()
        .any(|key| object.get(*key).map(Value::is_object).unwrap_or(false))
    {
        return Ok(INTERCHANGE_PROFILE_FORMAT);
    }
    Err(
        "The document carries neither a scene collection nor a profile: it names no format, no \
         sources and no picture, audio or output block"
            .to_owned(),
    )
}

/// Parse an INI profile document (such as an interchange studio `basic.ini`)
/// into a structured JSON object of `[Section] -> { Key: Value }` maps.
fn parse_ini_profile(bytes: &[u8]) -> R<Value> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| format!("The profile document is not valid UTF-8: {e}"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut sections: Map<String, Value> = Map::new();
    let mut current_section: Option<String> = None;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            if !line.ends_with(']') {
                return Err(format!(
                    "Malformed INI section header at line {}: '{line}'",
                    line_idx + 1
                ));
            }
            let section_name = line[1..line.len() - 1].trim();
            if section_name.is_empty() {
                return Err(format!("Empty INI section header at line {}", line_idx + 1));
            }
            sections
                .entry(section_name.to_owned())
                .or_insert_with(|| Value::Object(Map::new()));
            current_section = Some(section_name.to_owned());
            continue;
        }
        let Some(section_name) = current_section.as_deref() else {
            return Err(format!(
                "The document is neither valid JSON nor a valid INI profile (line {} precedes any [Section])",
                line_idx + 1
            ));
        };
        let Some((raw_key, raw_value)) = line.split_once('=') else {
            return Err(format!(
                "Malformed INI line {} (expected Key=Value): '{line}'",
                line_idx + 1
            ));
        };
        let key = raw_key.trim();
        if key.is_empty() {
            return Err(format!("Empty INI key at line {}", line_idx + 1));
        }
        let value = raw_value.trim();
        if let Some(section_map) = sections
            .get_mut(section_name)
            .and_then(Value::as_object_mut)
        {
            section_map.insert(key.to_owned(), Value::String(value.to_owned()));
        }
    }

    let has_profile_section = ["Video", "Audio", "Output", "SimpleOutput", "AdvOut"]
        .iter()
        .any(|name| sections.contains_key(*name));
    if !has_profile_section {
        return Err(
            "The INI document carries no profile sections ([Video], [Audio], [Output], [SimpleOutput], or [AdvOut])"
                .to_owned(),
        );
    }
    Ok(Value::Object(sections))
}

fn looks_like_json_object(bytes: &[u8]) -> bool {
    let trimmed = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    trimmed
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|b| b == b'{')
}

/// Read a document and convert it into a collection, deciding the format from
/// its content.
pub fn parse_collection(bytes: &[u8]) -> R<Parsed> {
    let document: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("The document is not valid JSON: {e}"))?;
    let format = detect_format(&document)?;
    match format {
        STUDIO_FORMAT => {
            let collection: Collection = serde_json::from_value(document)
                .map_err(|e| format!("The studio scene collection cannot be read: {e}"))?;
            Ok(Parsed {
                format: STUDIO_FORMAT.to_owned(),
                collection,
            })
        }
        PROFILE_FORMAT => Err(
            "The document is a profile, not a scene collection; read it as a profile".to_owned(),
        ),
        INTERCHANGE_FORMAT => Ok(Parsed {
            format: INTERCHANGE_FORMAT.to_owned(),
            collection: from_interchange_scene(&document)?,
        }),
        _ => unreachable!("the profile format is refused above"),
    }
}

/// Read a document as a profile, deciding the format from its content.
///
/// Supports studio JSON profiles, interchange JSON profiles, and interchange
/// INI (`basic.ini`) profiles.
pub fn parse_profile(bytes: &[u8]) -> R<Profile> {
    if !looks_like_json_object(bytes) {
        let ini_doc = parse_ini_profile(bytes)?;
        return Ok(from_interchange_profile(&ini_doc));
    }
    let document: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("The document is not valid JSON: {e}"))?;
    let format = detect_format(&document)?;
    match format {
        PROFILE_FORMAT => {
            let profile: Profile = serde_json::from_value(document)
                .map_err(|e| format!("The studio profile cannot be read: {e}"))?;
            if profile.name.trim().is_empty() {
                return Err("The studio profile names no profile".to_owned());
            }
            Ok(profile)
        }
        INTERCHANGE_PROFILE_FORMAT => Ok(from_interchange_profile(&document)),
        _ => Err(format!(
            "The document is a scene collection in the '{format}' format, not a profile"
        )),
    }
}

/// Read a document of either kind and say what it is.
pub fn read_document(bytes: &[u8]) -> R<Document> {
    if !looks_like_json_object(bytes) {
        let ini_doc = parse_ini_profile(bytes)?;
        return Ok(Document::Profile(from_interchange_profile(&ini_doc)));
    }
    let document: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("The document is not valid JSON: {e}"))?;
    let format = detect_format(&document)?;
    match format {
        STUDIO_FORMAT => {
            let collection: Collection = serde_json::from_value(document)
                .map_err(|e| format!("The studio scene collection cannot be read: {e}"))?;
            Ok(Document::Collection(Parsed {
                format: STUDIO_FORMAT.to_owned(),
                collection,
            }))
        }
        PROFILE_FORMAT => Ok(Document::Profile(parse_profile(bytes)?)),
        INTERCHANGE_FORMAT => Ok(Document::Collection(Parsed {
            format: INTERCHANGE_FORMAT.to_owned(),
            collection: from_interchange_scene(&document)?,
        })),
        _ => Ok(Document::Profile(from_interchange_profile(&document))),
    }
}

/// Either kind of document.
#[derive(Clone, Debug)]
pub enum Document {
    /// A scene collection.
    Collection(Parsed),
    /// A profile.
    Profile(Profile),
}

// ---------------------------------------------------------------------------
// The interchange scene collection format
// ---------------------------------------------------------------------------

/// Convert an interchange scene collection document into a collection.
fn from_interchange_scene(document: &Value) -> R<Collection> {
    let object = document
        .as_object()
        .ok_or_else(|| "The scene collection is not a JSON object".to_owned())?;
    let sources_value = object
        .get("sources")
        .ok_or_else(|| "The scene collection names no sources".to_owned())?;
    let mut entries: Vec<(String, Value)> = Vec::new();
    if let Some(array) = sources_value.as_array() {
        for entry in array {
            let Some(entry_object) = entry.as_object() else {
                return Err("A source entry in the scene collection is not an object".to_owned());
            };
            let name = entry_object
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty())
                .ok_or_else(|| {
                    "A source entry in the scene collection carries no name".to_owned()
                })?;
            entries.push((name.to_owned(), entry.clone()));
        }
    } else if let Some(map) = sources_value.as_object() {
        for (key, entry) in map {
            if !entry.is_object() {
                return Err(format!(
                    "The source entry '{key}' in the scene collection is not an object"
                ));
            }
            let mut entry = entry.clone();
            if let Some(entry_object) = entry.as_object_mut() {
                entry_object
                    .entry("name".to_owned())
                    .or_insert_with(|| json!(key));
            }
            entries.push((key.clone(), entry));
        }
    } else {
        return Err("The scene collection sources are neither an object nor a list".to_owned());
    }

    let entry_for = |name: &str| -> Option<&Value> {
        entries
            .iter()
            .find(|(entry_name, _)| entry_name == name)
            .map(|(_, entry)| entry)
    };
    let is_scene = |entry: &Value| -> bool {
        matches!(entry.get("id").and_then(Value::as_str), Some("scene"))
            || matches!(
                entry.get("versioned_id").and_then(Value::as_str),
                Some("scene")
            )
    };

    let name = object
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| "Untitled".to_owned());

    let mut order: Vec<String> = Vec::new();
    if let Some(scene_order) = object.get("scene_order") {
        let scene_order = scene_order
            .as_array()
            .ok_or_else(|| "The scene collection's scene_order is not a list".to_owned())?;
        for entry in scene_order {
            let entry_name = entry
                .as_str()
                .or_else(|| entry.get("name").and_then(Value::as_str))
                .ok_or_else(|| "A scene_order entry names no scene".to_owned())?;
            if !order.iter().any(|existing| existing == entry_name) {
                order.push(entry_name.to_owned());
            }
        }
    }
    for (entry_name, entry) in &entries {
        if is_scene(entry) && !order.iter().any(|existing| existing == entry_name) {
            order.push(entry_name.clone());
        }
    }
    if order.is_empty() {
        return Err("The scene collection carries no scenes".to_owned());
    }

    let mut collection = Collection::new(&name);
    collection.active_scene = object
        .get("current_program_scene")
        .and_then(Value::as_str)
        .or_else(|| object.get("current_scene").and_then(Value::as_str))
        .filter(|active| order.iter().any(|scene| scene == active))
        .map(ToOwned::to_owned);
    if collection.active_scene.is_none() {
        collection.active_scene = order.first().cloned();
    }

    // A scene may reference a source by name; every reference is resolved once
    // so a source shared by two scenes is converted once.
    let mut referenced: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for scene_name in &order {
        let Some(entry) = entry_for(scene_name) else {
            return Err(format!(
                "The scene collection names the scene '{scene_name}' without describing it"
            ));
        };
        if entry.get("id").and_then(Value::as_str).is_some() && !is_scene(entry) {
            return Err(format!(
                "The scene_order names '{scene_name}', which is not a scene entry"
            ));
        }
        let preserved_settings = entry
            .get("settings")
            .and_then(Value::as_object)
            .map(|settings| {
                let mut kept = settings.clone();
                kept.remove("items");
                kept
            })
            .unwrap_or_default();
        let mut scene = Scene {
            name: scene_name.clone(),
            items: Vec::new(),
            preserved: without(entry, &SCENE_KEYS),
            preserved_settings,
        };
        let items_value = entry.get("items").or_else(|| {
            entry
                .get("settings")
                .and_then(|settings| settings.get("items"))
        });
        if let Some(items_value) = items_value {
            let items = items_value.as_array().ok_or_else(|| {
                format!("The scene '{scene_name}' has an items field that is not a list")
            })?;
            for raw_item in items {
                let item_name = raw_item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        format!("The scene '{scene_name}' names an item without a name")
                    })?;
                referenced
                    .entry(item_name.to_owned())
                    .or_default()
                    .push(scene_name.clone());
                let mut converted = match entry_for(item_name) {
                    Some(source) => from_interchange_item(item_name, source)?,
                    None => Item {
                        name: item_name.to_owned(),
                        kind: UNRECORDED_KIND.to_owned(),
                        source_id: None,
                        visible: true,
                        position: [0.0, 0.0],
                        size: [0.0, 0.0],
                        scale: [1.0, 1.0],
                        rotation: 0.0,
                        opacity: 1.0,
                        crop: Crop::default(),
                        filters: Vec::new(),
                        hotkeys: Vec::new(),
                        settings: Map::new(),
                        preserved: Map::new(),
                        item_preserved: Map::new(),
                    },
                };
                overlay_interchange_item(&mut converted, raw_item);
                scene.items.push(converted);
            }
        }
        collection.scenes.push(scene);
    }

    // Sources referenced inside a `group` source's `settings.items` are part
    // of that group rather than unassigned; preserve their source definitions
    // so both studio loading and lossless export have them available.
    let mut group_referenced: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    let mut pending_groups: Vec<String> = referenced.keys().cloned().collect();
    let mut visited_groups: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    while let Some(source_name) = pending_groups.pop() {
        if !visited_groups.insert(source_name.clone()) {
            continue;
        }
        let Some(entry) = entry_for(&source_name) else {
            continue;
        };
        let is_group = matches!(entry.get("id").and_then(Value::as_str), Some("group"))
            || matches!(
                entry.get("versioned_id").and_then(Value::as_str),
                Some("group")
            );
        if !is_group {
            continue;
        }
        if let Some(items) = entry
            .get("settings")
            .and_then(|s| s.get("items"))
            .and_then(Value::as_array)
        {
            for child in items {
                if let Some(child_name) = child.get("name").and_then(Value::as_str) {
                    if !referenced.contains_key(child_name) {
                        group_referenced.insert(child_name.to_owned());
                    }
                    pending_groups.push(child_name.to_owned());
                }
            }
        }
    }
    for (key, entry) in &entries {
        if is_scene(entry) || referenced.contains_key(key) {
            continue;
        }
        if group_referenced.contains(key) {
            let converted = from_interchange_item(key, entry)?;
            let mut raw = entry.clone();
            if let Some(object) = raw.as_object_mut() {
                object.insert("name".to_owned(), json!(converted.name));
            }
            collection
                .preserved
                .entry("group_sources".to_owned())
                .or_insert_with(|| Value::Array(Vec::new()));
            if let Some(array) = collection
                .preserved
                .get_mut("group_sources")
                .and_then(Value::as_array_mut)
            {
                array.push(raw);
            }
            continue;
        }
        // Sources the document holds outside every scene and group are kept
        // and reported, never dropped.
        let converted = from_interchange_item(key, entry)?;
        let mut raw = entry.clone();
        if let Some(object) = raw.as_object_mut() {
            object.insert("name".to_owned(), json!(converted.name));
        }
        collection
            .preserved
            .entry("unassigned_sources".to_owned())
            .or_insert_with(|| Value::Array(Vec::new()));
        if let Some(array) = collection
            .preserved
            .get_mut("unassigned_sources")
            .and_then(Value::as_array_mut)
        {
            array.push(raw);
        }
    }

    read_transitions(object, &mut collection);
    read_hotkeys(object, &mut collection);
    for (key, value) in without(document, &COLLECTION_KEYS) {
        collection.preserved.insert(key, value);
    }
    Ok(collection)
}

/// The source fields the model owns; everything else is preserved.
const SOURCE_KEYS: [&str; 17] = [
    "name",
    "id",
    "visible",
    "position",
    "pos",
    "rotation",
    "rot",
    "scale",
    "width",
    "height",
    "crop_top",
    "crop_right",
    "crop_bottom",
    "crop_left",
    "opacity",
    "settings",
    "filters",
];

/// The scene-item fields the model owns; everything else is preserved.
const INTERCHANGE_ITEM_KEYS: [&str; 15] = [
    "name",
    "visible",
    "position",
    "pos",
    "rotation",
    "rot",
    "scale",
    "width",
    "height",
    "crop_top",
    "crop_right",
    "crop_bottom",
    "crop_left",
    "opacity",
    "items",
];

/// Convert one interchange source entry into a source.
fn from_interchange_item(name: &str, entry: &Value) -> R<Item> {
    let source_id = entry
        .get("id")
        .and_then(Value::as_str)
        .or_else(|| entry.get("versioned_id").and_then(Value::as_str))
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(ToOwned::to_owned);
    let mut item = Item {
        name: entry
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .unwrap_or(name)
            .to_owned(),
        kind: match source_id.as_deref() {
            Some(id) => SOURCE_TYPE_KINDS
                .iter()
                .find(|(candidate, _)| *candidate == id)
                .map(|(_, kind)| (*kind).to_owned())
                .unwrap_or_else(|| UNRECORDED_KIND.to_owned()),
            None => UNRECORDED_KIND.to_owned(),
        },
        source_id,
        visible: entry
            .get("visible")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        position: [0.0, 0.0],
        size: [0.0, 0.0],
        scale: [1.0, 1.0],
        rotation: 0.0,
        opacity: 1.0,
        crop: Crop::default(),
        filters: Vec::new(),
        hotkeys: Vec::new(),
        settings: Map::new(),
        preserved: without(entry, &SOURCE_KEYS),
        item_preserved: Map::new(),
    };
    if let Some(position) = entry.get("position").or_else(|| entry.get("pos")) {
        if let Some(position) = position.as_object() {
            item.position = [number(position.get("x")), number(position.get("y"))];
        }
    }
    item.size = [number(entry.get("width")), number(entry.get("height"))];
    item.rotation = number(entry.get("rotation").or_else(|| entry.get("rot")));
    item.opacity = entry.get("opacity").and_then(Value::as_f64).unwrap_or(1.0);
    item.crop = Crop {
        top: pixels(entry.get("crop_top")),
        right: pixels(entry.get("crop_right")),
        bottom: pixels(entry.get("crop_bottom")),
        left: pixels(entry.get("crop_left")),
    };
    if let Some(settings) = entry.get("settings").and_then(Value::as_object) {
        item.settings = settings.clone();
    }
    if let Some(filters) = entry.get("filters").and_then(Value::as_array) {
        for filter in filters {
            if !filter.is_object() {
                continue;
            }
            let converted = Filter {
                name: filter
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                filter_id: filter
                    .get("id")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                enabled: filter
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                settings: filter
                    .get("settings")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
                preserved: without(filter, &["name", "id", "enabled", "settings"]),
            };
            item.filters.push(converted);
        }
    }
    if let Some(hotkeys) = entry.get("hotkeys") {
        item.hotkeys = hotkey_strings(hotkeys);
    }
    Ok(item)
}

/// Apply the per-scene transform, visibility and extra fields an item entry
/// carries.
fn overlay_interchange_item(item: &mut Item, raw: &Value) {
    let Some(object) = raw.as_object() else {
        return;
    };
    if let Some(visible) = object.get("visible").and_then(Value::as_bool) {
        item.visible = visible;
    }
    let has_transform = [
        "position",
        "pos",
        "rotation",
        "rot",
        "scale",
        "width",
        "height",
        "crop_top",
        "crop_right",
        "crop_bottom",
        "crop_left",
        "opacity",
    ]
    .iter()
    .any(|key| object.contains_key(*key));
    if has_transform {
        if let Some(position) = object.get("position").or_else(|| object.get("pos")) {
            if let Some(position) = position.as_object() {
                item.position = [number(position.get("x")), number(position.get("y"))];
            } else if let Some(values) = position.as_array() {
                if values.len() >= 2 {
                    item.position = [number(values.first()), number(values.get(1))];
                }
            }
        }
        if let Some(rotation) = object.get("rotation").or_else(|| object.get("rot")) {
            item.rotation = number(Some(rotation));
        }
        let width = object.get("width").and_then(value_f64);
        let height = object.get("height").and_then(value_f64);
        if let Some(scale) = object.get("scale").and_then(parse_scale) {
            item.scale = [scale.0, scale.1];
        }
        if width.is_some() || height.is_some() {
            let base_width = width.unwrap_or(item.size[0]);
            let base_height = height.unwrap_or(item.size[1]);
            item.size = [base_width * item.scale[0], base_height * item.scale[1]];
        }
        if ["crop_top", "crop_right", "crop_bottom", "crop_left"]
            .iter()
            .any(|key| object.contains_key(*key))
        {
            item.crop = Crop {
                top: pixels(object.get("crop_top")),
                right: pixels(object.get("crop_right")),
                bottom: pixels(object.get("crop_bottom")),
                left: pixels(object.get("crop_left")),
            };
        }
        if let Some(opacity) = object.get("opacity").and_then(Value::as_f64) {
            item.opacity = opacity;
        }
    }
    item.item_preserved = without(raw, &INTERCHANGE_ITEM_KEYS);
}

/// Resolve one raw item entry from a `group` source's `settings.items` array
/// into an [`Item`], looking up its source definition in `group_sources`,
/// `unassigned_sources`, or the collection's existing scenes.
pub fn resolve_group_item(collection: &Collection, raw_item: &Value) -> R<Option<Item>> {
    let Some(item_name) = raw_item
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.trim().is_empty())
    else {
        return Ok(None);
    };
    let mut item = None;
    for bucket in ["group_sources", "unassigned_sources"] {
        if let Some(entries) = collection.preserved.get(bucket).and_then(Value::as_array) {
            if let Some(found) = entries
                .iter()
                .find(|entry| entry.get("name").and_then(Value::as_str) == Some(item_name))
            {
                item = Some(from_interchange_item(item_name, found)?);
                break;
            }
        }
    }
    if item.is_none() {
        if let Some((_, existing)) = collection
            .sources()
            .into_iter()
            .find(|(_, src)| src.name == item_name)
        {
            item = Some(existing.clone());
        }
    }
    let mut resolved = item.unwrap_or_else(|| Item {
        name: item_name.to_owned(),
        kind: UNRECORDED_KIND.to_owned(),
        source_id: None,
        visible: true,
        position: [0.0, 0.0],
        size: [0.0, 0.0],
        scale: [1.0, 1.0],
        rotation: 0.0,
        opacity: 1.0,
        crop: Crop::default(),
        filters: Vec::new(),
        hotkeys: Vec::new(),
        settings: Map::new(),
        preserved: Map::new(),
        item_preserved: Map::new(),
    });
    overlay_interchange_item(&mut resolved, raw_item);
    Ok(Some(resolved))
}

fn parse_scale(value: &Value) -> Option<(f64, f64)> {
    if let Some(object) = value.as_object() {
        return Some((number(object.get("x")), number(object.get("y"))));
    }
    if let Some(values) = value.as_array() {
        if let Some(first) = values.first().and_then(Value::as_f64) {
            let second = values.get(1).and_then(Value::as_f64).unwrap_or(first);
            return Some((first, second));
        }
    }
    None
}

fn number(value: Option<&Value>) -> f64 {
    value.and_then(value_f64).unwrap_or(0.0)
}

fn value_f64(value: &Value) -> Option<f64> {
    if let Some(number) = value.as_f64() {
        return Some(number);
    }
    value
        .as_str()
        .and_then(|text| text.trim().parse::<f64>().ok())
}

fn value_u32(value: Option<&Value>) -> Option<u32> {
    let value = value?;
    if let Some(number) = value.as_u64() {
        return u32::try_from(number).ok();
    }
    if let Some(number) = value.as_i64() {
        return u32::try_from(number).ok();
    }
    if let Some(number) = value.as_f64() {
        if number >= 0.0 && number.fract() == 0.0 {
            return Some(number as u32);
        }
    }
    value
        .as_str()
        .and_then(|text| text.trim().parse::<u32>().ok())
}

fn value_u64(value: Option<&Value>) -> Option<u64> {
    let value = value?;
    if let Some(number) = value.as_u64() {
        return Some(number);
    }
    if let Some(number) = value.as_i64() {
        return u64::try_from(number).ok();
    }
    value
        .as_str()
        .and_then(|text| text.trim().parse::<u64>().ok())
}

fn pixels(value: Option<&Value>) -> u32 {
    value_u32(value).unwrap_or(0)
}

fn hotkey_strings(value: &Value) -> Vec<String> {
    let mut out = Vec::new();
    collect_hotkey_keys(value, &mut out);
    out
}

fn collect_hotkey_keys(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => {
            if !text.trim().is_empty() {
                out.push(text.clone());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_hotkey_keys(item, out);
            }
        }
        Value::Object(entry) => {
            if let Some(key) = entry.get("key").and_then(Value::as_str) {
                if !key.trim().is_empty() {
                    out.push(key.to_owned());
                }
            }
        }
        _ => {}
    }
}

/// Read the transitions a foreign document configures.
fn read_transitions(object: &Map<String, Value>, collection: &mut Collection) {
    let Some(current) = object.get("current_transitions").and_then(Value::as_object) else {
        return;
    };
    for (slot, value) in current {
        if slot == "current_scene_transition" {
            if let Some(name) = value.as_str() {
                collection.active_transition = Some(name.to_owned());
            }
            continue;
        }
        let Some(entry) = value.as_object() else {
            continue;
        };
        let Some(kind) = entry.get("name").and_then(Value::as_str) else {
            continue;
        };
        collection.transitions.push(Transition {
            slot: slot.clone(),
            kind: kind.to_owned(),
            duration_ms: value_u64(entry.get("duration")).unwrap_or(0),
            preserved: without(&Value::Object(entry.clone()), &["name", "duration"]),
        });
    }
}

/// Read the key bindings a foreign document carries.
fn read_hotkeys(object: &Map<String, Value>, collection: &mut Collection) {
    let Some(hotkeys) = object.get("hotkeys") else {
        return;
    };
    match hotkeys {
        Value::Object(entries) => {
            for (target, value) in entries {
                for key in hotkey_strings(value) {
                    collection.hotkeys.push(Hotkey {
                        target: target.clone(),
                        key,
                    });
                }
            }
        }
        Value::Array(entries) => {
            for entry in entries {
                let Some(entry) = entry.as_object() else {
                    continue;
                };
                let target = ["target", "name", "source", "scene"]
                    .iter()
                    .filter_map(|field| entry.get(*field).and_then(Value::as_str))
                    .next();
                let Some(target) = target else {
                    continue;
                };
                let keys = entry.get("key").map(hotkey_strings).unwrap_or_default();
                for key in keys {
                    collection.hotkeys.push(Hotkey {
                        target: target.to_owned(),
                        key,
                    });
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// The foreign profile format
// ---------------------------------------------------------------------------

/// Convert an interchange profile document (JSON or parsed INI) into a profile,
/// mapping interchange keys (`BaseCX`/`BaseCY`, `OutputCX`/`OutputCY`, `FPSType`,
/// `FPSCommon`, `ChannelSetup`, `SimpleOutput.FilePath`,
/// `Output.FilenameFormatting`, etc.) while keeping exact original section/key
/// provenance in `source_keys` and never inventing unstated fields.
fn from_interchange_profile(document: &Value) -> Profile {
    let object = document.as_object().cloned().unwrap_or_default();
    let mut source_keys: BTreeMap<String, String> = BTreeMap::new();
    let mut consumed: std::collections::BTreeSet<(String, String)> =
        std::collections::BTreeSet::new();

    let mut name = object
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .map(ToOwned::to_owned);
    if name.is_none() {
        if let Some(general) = object.get("General").and_then(Value::as_object) {
            if let Some(general_name) = general
                .get("Name")
                .and_then(Value::as_str)
                .filter(|n| !n.trim().is_empty())
            {
                name = Some(general_name.to_owned());
                source_keys.insert("name".to_owned(), "General.Name".to_owned());
                consumed.insert(("General".to_owned(), "Name".to_owned()));
            }
        }
    }

    let mut profile = Profile {
        name: name.unwrap_or_else(|| "Unnamed".to_owned()),
        ..Default::default()
    };

    if let Some(video) = object.get("Video").and_then(Value::as_object) {
        for (key, dst_field) in [
            ("BaseCX", "video.width"),
            ("BaseResolutionX", "video.width"),
        ] {
            if profile.video.width == 0 {
                if let Some(w) = value_u32(video.get(key)) {
                    profile.video.width = w;
                    source_keys.insert(dst_field.to_owned(), format!("Video.{key}"));
                    consumed.insert(("Video".to_owned(), key.to_owned()));
                }
            }
        }
        for (key, dst_field) in [
            ("BaseCY", "video.height"),
            ("BaseResolutionY", "video.height"),
        ] {
            if profile.video.height == 0 {
                if let Some(h) = value_u32(video.get(key)) {
                    profile.video.height = h;
                    source_keys.insert(dst_field.to_owned(), format!("Video.{key}"));
                    consumed.insert(("Video".to_owned(), key.to_owned()));
                }
            }
        }
        for (key, dst_field) in [
            ("OutputCX", "video.output_width"),
            ("OutputResolutionX", "video.output_width"),
        ] {
            if profile.video.output_width == 0 {
                if let Some(w) = value_u32(video.get(key)) {
                    profile.video.output_width = w;
                    source_keys.insert(dst_field.to_owned(), format!("Video.{key}"));
                    consumed.insert(("Video".to_owned(), key.to_owned()));
                }
            }
        }
        for (key, dst_field) in [
            ("OutputCY", "video.output_height"),
            ("OutputResolutionY", "video.output_height"),
        ] {
            if profile.video.output_height == 0 {
                if let Some(h) = value_u32(video.get(key)) {
                    profile.video.output_height = h;
                    source_keys.insert(dst_field.to_owned(), format!("Video.{key}"));
                    consumed.insert(("Video".to_owned(), key.to_owned()));
                }
            }
        }
        let (numerator, denominator, fps_source) = parse_profile_frame_rate(video);
        profile.video.frame_rate_numerator = numerator;
        profile.video.frame_rate_denominator = denominator.max(1);
        if let Some(fps_key) = fps_source {
            source_keys.insert("video.fps".to_owned(), format!("Video.{fps_key}"));
            match fps_key {
                "FPSNum" => {
                    consumed.insert(("Video".to_owned(), "FPSNum".to_owned()));
                    if video.contains_key("FPSDen") {
                        consumed.insert(("Video".to_owned(), "FPSDen".to_owned()));
                    }
                }
                other => {
                    consumed.insert(("Video".to_owned(), other.to_owned()));
                }
            }
        }
    }

    if let Some(audio) = object.get("Audio").and_then(Value::as_object) {
        if let Some(sr) = value_u32(audio.get("SampleRate")) {
            profile.audio.sample_rate_hz = sr;
            source_keys.insert(
                "audio.sample_rate_hz".to_owned(),
                "Audio.SampleRate".to_owned(),
            );
            consumed.insert(("Audio".to_owned(), "SampleRate".to_owned()));
        }
        if let Some(setup) = audio.get("ChannelSetup").and_then(parse_channel_setup) {
            profile.audio.channels = setup;
            source_keys.insert("audio.channels".to_owned(), "Audio.ChannelSetup".to_owned());
            consumed.insert(("Audio".to_owned(), "ChannelSetup".to_owned()));
        } else if let Some(count) = value_u32(audio.get("ChannelCount")) {
            profile.audio.channels = count;
            source_keys.insert("audio.channels".to_owned(), "Audio.ChannelCount".to_owned());
            consumed.insert(("Audio".to_owned(), "ChannelCount".to_owned()));
        }
        profile.audio.tracks = parse_profile_tracks(audio);
        for key in audio.keys() {
            if is_track_key(key) || key == "Tracks" {
                consumed.insert(("Audio".to_owned(), key.clone()));
            }
        }
    }

    if profile.audio.tracks.is_empty() {
        if let Some(adv) = object.get("AdvOut").and_then(Value::as_object) {
            if let Some(mask) = value_u32(adv.get("RecTracks")) {
                let mut tracks = Vec::new();
                for bit in 0..6u32 {
                    if (mask & (1u32 << bit)) != 0 {
                        tracks.push(bit + 1);
                    }
                }
                profile.audio.tracks = tracks;
            }
        }
    }

    for block in ["SimpleOutput", "Output", "AdvOut"] {
        let Some(entries) = object.get(block).and_then(Value::as_object) else {
            continue;
        };
        if profile.encoder.video_bitrate_kbps == 0 {
            if let Some(bitrate) = value_u64(entries.get("VBitrate")) {
                if bitrate > 0 {
                    profile.encoder.video_bitrate_kbps = bitrate;
                    source_keys.insert(
                        "encoder.video_bitrate_kbps".to_owned(),
                        format!("{block}.VBitrate"),
                    );
                    consumed.insert((block.to_owned(), "VBitrate".to_owned()));
                }
            }
        }
        if profile.encoder.codec.is_empty() {
            for key in ["StreamEncoder", "RecEncoder", "EncoderId", "Encoder"] {
                if let Some(codec) = entries
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    profile.encoder.codec = codec.to_owned();
                    source_keys.insert("encoder.codec".to_owned(), format!("{block}.{key}"));
                    consumed.insert((block.to_owned(), key.to_owned()));
                    break;
                }
            }
        }
        if profile.encoder.rate_control.is_empty() {
            for key in ["RateControlMode", "RateControl"] {
                if let Some(mode) = entries
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    profile.encoder.rate_control = mode.to_owned();
                    source_keys.insert("encoder.rate_control".to_owned(), format!("{block}.{key}"));
                    consumed.insert((block.to_owned(), key.to_owned()));
                    break;
                }
            }
        }
        if profile.encoder.preset.is_empty() {
            for key in ["Preset", "Preset2"] {
                if let Some(preset) = entries
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    profile.encoder.preset = preset.to_owned();
                    source_keys.insert("encoder.preset".to_owned(), format!("{block}.{key}"));
                    consumed.insert((block.to_owned(), key.to_owned()));
                    break;
                }
            }
        }
        if profile.encoder.profile.is_empty() {
            if let Some(selected) = entries
                .get("Profile")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                profile.encoder.profile = selected.to_owned();
                source_keys.insert("encoder.profile".to_owned(), format!("{block}.Profile"));
                consumed.insert((block.to_owned(), "Profile".to_owned()));
            }
        }
        if profile.output.file_name.is_empty() {
            for key in ["FilenameFormatting", "RecFileName"] {
                if let Some(pattern) = entries
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    profile.output.file_name = pattern.to_owned();
                    source_keys.insert("output.file_name".to_owned(), format!("{block}.{key}"));
                    consumed.insert((block.to_owned(), key.to_owned()));
                    break;
                }
            }
        }
        if profile.output.directory.is_empty() {
            for key in ["FilePath", "RecFilePath"] {
                if let Some(directory) = entries
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    profile.output.directory = directory.to_owned();
                    source_keys.insert("output.directory".to_owned(), format!("{block}.{key}"));
                    consumed.insert((block.to_owned(), key.to_owned()));
                    break;
                }
            }
        }
        if profile.output.container.is_empty() {
            for key in ["RecFormat2", "RecFormat", "RecordingFormat", "Format"] {
                if let Some(container) = entries
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    profile.output.container = container.to_owned();
                    source_keys.insert("output.container".to_owned(), format!("{block}.{key}"));
                    consumed.insert((block.to_owned(), key.to_owned()));
                    break;
                }
            }
        }
    }

    for (key, value) in &object {
        if key == "name" {
            continue;
        }
        if let Some(section) = value.as_object() {
            for (sub_key, sub_val) in section {
                if !consumed.contains(&(key.clone(), sub_key.clone())) {
                    profile
                        .preserved
                        .insert(format!("{key}.{sub_key}"), sub_val.clone());
                }
            }
        } else {
            profile.preserved.insert(key.clone(), value.clone());
        }
    }
    profile.source_keys = source_keys;
    profile
}

fn parse_channel_setup(value: &Value) -> Option<u32> {
    if let Some(n) = value_u32(Some(value)) {
        return (n > 0).then_some(n);
    }
    let text = value.as_str()?.trim().to_ascii_lowercase();
    match text.as_str() {
        "mono" | "1.0" => Some(1),
        "stereo" | "2.0" => Some(2),
        "2.1" | "2_1" | "surround_2_1" => Some(3),
        "4.0" | "4_0" | "surround_4_0" => Some(4),
        "4.1" | "4_1" => Some(5),
        "5.1" | "5_1" | "surround_5_1" => Some(6),
        "7.1" | "7_1" | "surround_7_1" => Some(8),
        _ => None,
    }
}

fn channel_setup_label(channels: u32) -> &'static str {
    match channels {
        1 => "Mono",
        2 => "Stereo",
        3 => "2.1",
        4 => "4.0",
        5 => "4.1",
        6 => "5.1",
        8 => "7.1",
        _ => "Stereo",
    }
}

fn parse_fps_common_value(common: &Value) -> Option<(u32, u32)> {
    if let Some(number) = value_u32(Some(common)) {
        if number > 0 {
            return Some((number, 1));
        }
    }
    let text = common.as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    if let Some((num, den)) = text.split_once('/') {
        let num = num.trim().parse::<u32>().ok()?;
        let den = den.trim().parse::<u32>().ok()?.max(1);
        if num > 0 {
            return Some((num, den));
        }
    }
    match text {
        "23.976" | "23.98" => return Some((24000, 1001)),
        "29.97" => return Some((30000, 1001)),
        "59.94" => return Some((60000, 1001)),
        _ => {}
    }
    if let Ok(fps) = text.parse::<f64>() {
        if fps.is_finite() && fps > 0.0 {
            if (fps - 23.976).abs() < 0.01 {
                return Some((24000, 1001));
            }
            if (fps - 29.97).abs() < 0.01 {
                return Some((30000, 1001));
            }
            if (fps - 59.94).abs() < 0.01 {
                return Some((60000, 1001));
            }
            if (fps - fps.round()).abs() < 1e-6 {
                return Some((fps.round() as u32, 1));
            }
            return Some(((fps * 1000.0).round() as u32, 1000));
        }
    }
    None
}

fn format_fps_common(numerator: u32, denominator: u32) -> Value {
    let denominator = denominator.max(1);
    if denominator == 1 {
        return json!(numerator);
    }
    match (numerator, denominator) {
        (24000, 1001) => json!("23.976"),
        (30000, 1001) => json!("29.97"),
        (60000, 1001) => json!("59.94"),
        _ => json!(format!("{numerator}/{denominator}")),
    }
}

fn parse_profile_frame_rate(video: &Map<String, Value>) -> (u32, u32, Option<&'static str>) {
    let fps_type = value_u32(video.get("FPSType"));
    let try_common = || {
        video
            .get("FPSCommon")
            .and_then(parse_fps_common_value)
            .map(|(n, d)| (n, d, Some("FPSCommon")))
    };
    let try_int = || {
        value_u32(video.get("FPSInt"))
            .filter(|v| *v > 0)
            .map(|n| (n, 1, Some("FPSInt")))
    };
    let try_frac = || {
        value_u32(video.get("FPSNum")).filter(|v| *v > 0).map(|n| {
            let d = value_u32(video.get("FPSDen"))
                .filter(|v| *v > 0)
                .unwrap_or(1);
            (n, d, Some("FPSNum"))
        })
    };
    match fps_type {
        Some(0) => try_common()
            .or_else(try_int)
            .or_else(try_frac)
            .unwrap_or((0, 1, None)),
        Some(1) => try_int()
            .or_else(try_common)
            .or_else(try_frac)
            .unwrap_or((0, 1, None)),
        Some(2) => try_frac()
            .or_else(try_common)
            .or_else(try_int)
            .unwrap_or((0, 1, None)),
        _ => try_frac()
            .or_else(try_common)
            .or_else(try_int)
            .unwrap_or((0, 1, None)),
    }
}

fn is_track_key(key: &str) -> bool {
    key.strip_prefix("Track")
        .is_some_and(|suffix| !suffix.is_empty() && suffix.chars().all(|c| c.is_ascii_digit()))
}

fn parse_profile_tracks(audio: &Map<String, Value>) -> Vec<u32> {
    let mut tracks = Vec::new();
    for (key, value) in audio {
        let Some(suffix) = key.strip_prefix("Track") else {
            continue;
        };
        let Ok(track) = suffix.parse::<u32>() else {
            continue;
        };
        if track > 0 && track_enabled(value) {
            tracks.push(track);
        }
    }
    if let Some(value) = audio.get("Tracks") {
        let mut add = |track: u32| {
            if track > 0 {
                tracks.push(track);
            }
        };
        match value {
            Value::Array(entries) => {
                for entry in entries {
                    if let Some(track) = value_u32(Some(entry)) {
                        add(track);
                    }
                }
            }
            Value::Number(_) => {
                if let Some(track) = value_u32(Some(value)) {
                    add(track);
                }
            }
            Value::String(text) => {
                for part in text.split(|c: char| c == ',' || c.is_whitespace()) {
                    if let Ok(track) = part.trim().parse::<u32>() {
                        add(track);
                    }
                }
            }
            _ => {}
        }
    }
    tracks.sort_unstable();
    tracks.dedup();
    tracks
}

fn track_enabled(value: &Value) -> bool {
    match value {
        Value::Bool(enabled) => *enabled,
        Value::Number(number) => number.as_u64().map(|n| n > 0).unwrap_or(false),
        Value::String(text) => {
            let text = text.trim();
            text.eq_ignore_ascii_case("true")
                || text.eq_ignore_ascii_case("yes")
                || text.eq_ignore_ascii_case("on")
                || text == "1"
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Writing a document
// ---------------------------------------------------------------------------

/// The text of a studio scene collection document.
pub fn to_studio_json(collection: &Collection) -> String {
    let mut document = serde_json::to_value(collection).unwrap_or_else(|_| json!({}));
    if let Some(object) = document.as_object_mut() {
        object.insert("format".to_owned(), json!(STUDIO_FORMAT));
        object.insert("version".to_owned(), json!(DOCUMENT_VERSION));
    }
    format!("{}\n", document)
}

/// The text of a studio profile document.
pub fn to_studio_profile_json(profile: &Profile) -> String {
    let mut document = serde_json::to_value(profile).unwrap_or_else(|_| json!({}));
    if let Some(object) = document.as_object_mut() {
        object.insert("format".to_owned(), json!(PROFILE_FORMAT));
        object.insert("version".to_owned(), json!(DOCUMENT_VERSION));
    }
    format!("{}\n", document)
}

/// An interchange scene collection document built from a collection.
///
/// The document uses the scene-collection layout: a top-level `sources` list
/// carries one entry per scene (with the scene's items in its settings) and
/// one entry per source, while each scene item carries its own transform,
/// visibility, crop and preserved item fields.
pub fn to_interchange_json(collection: &Collection) -> Value {
    let mut sources_out: Vec<Value> = Vec::new();
    let mut emitted_sources: Vec<String> = Vec::new();
    let scene_names: Vec<String> = collection
        .scenes
        .iter()
        .map(|scene| scene.name.clone())
        .collect();

    for scene in &collection.scenes {
        let items: Vec<Value> = scene.items.iter().map(item_to_interchange_item).collect();
        let mut settings = Map::new();
        for (key, value) in &scene.preserved_settings {
            settings.insert(key.clone(), value.clone());
        }
        settings.insert("items".to_owned(), Value::Array(items));
        let mut entry = Map::new();
        entry.insert("name".to_owned(), json!(scene.name));
        entry.insert("id".to_owned(), json!("scene"));
        entry.insert("settings".to_owned(), Value::Object(settings));
        merge(&mut entry, &scene.preserved);
        entry
            .entry("filters".to_owned())
            .or_insert_with(|| Value::Array(Vec::new()));
        entry
            .entry("hotkeys".to_owned())
            .or_insert_with(|| Value::Object(Map::new()));
        sources_out.push(Value::Object(entry));
    }

    for (_scene, item) in collection.sources() {
        if item.kind == "scene" && scene_names.iter().any(|name| name == &item.name) {
            continue;
        }
        if emitted_sources.iter().any(|name| name == &item.name) {
            continue;
        }
        if scene_names.iter().any(|name| name == &item.name) {
            continue;
        }
        emitted_sources.push(item.name.clone());
        sources_out.push(Value::Object(item_to_interchange_source(item)));
    }

    for bucket in ["group_sources", "unassigned_sources"] {
        if let Some(raw) = collection.preserved.get(bucket) {
            if let Some(entries) = raw.as_array() {
                for entry in entries {
                    let name = entry
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if !name.is_empty()
                        && !emitted_sources.iter().any(|existing| existing == name)
                        && !scene_names.iter().any(|scene| scene == name)
                    {
                        emitted_sources.push(name.to_owned());
                        let mut entry = entry.clone();
                        if let Some(object) = entry.as_object_mut() {
                            merge(object, &Map::new());
                        }
                        sources_out.push(entry);
                    }
                }
            }
        }
    }

    let mut document = Map::new();
    document.insert("name".to_owned(), json!(collection.name));
    if let Some(active) = &collection.active_scene {
        document.insert("current_scene".to_owned(), json!(active));
        document.insert("current_program_scene".to_owned(), json!(active));
    }
    document.insert(
        "scene_order".to_owned(),
        Value::Array(
            collection
                .scenes
                .iter()
                .map(|scene| json!({"name": scene.name}))
                .collect(),
        ),
    );
    document.insert("sources".to_owned(), Value::Array(sources_out));

    let mut transitions = Map::new();
    for transition in &collection.transitions {
        let mut entry = Map::new();
        entry.insert("name".to_owned(), json!(transition.kind));
        entry.insert("duration".to_owned(), json!(transition.duration_ms));
        merge(&mut entry, &transition.preserved);
        transitions.insert(transition.slot.clone(), Value::Object(entry));
    }
    if let Some(active) = &collection.active_transition {
        transitions.insert("current_scene_transition".to_owned(), json!(active));
    }
    if !transitions.is_empty() {
        document.insert("current_transitions".to_owned(), Value::Object(transitions));
    }

    if !collection.hotkeys.is_empty() {
        let mut hotkeys = Map::new();
        for hotkey in &collection.hotkeys {
            let entry = hotkeys
                .entry(hotkey.target.clone())
                .or_insert_with(|| Value::Array(Vec::new()));
            if let Some(array) = entry.as_array_mut() {
                array.push(json!({"key": hotkey.key}));
            }
        }
        document.insert("hotkeys".to_owned(), Value::Object(hotkeys));
    }

    let mut preserved = collection.preserved.clone();
    preserved.remove("group_sources");
    preserved.remove("unassigned_sources");
    merge(&mut document, &preserved);
    Value::Object(document)
}

/// One scene item entry built from a source.
fn item_to_interchange_item(item: &Item) -> Value {
    let mut entry = Map::new();
    entry.insert("name".to_owned(), json!(item.name));
    entry.insert("visible".to_owned(), json!(item.visible));
    entry.insert(
        "pos".to_owned(),
        json!({"x": item.position[0], "y": item.position[1]}),
    );
    entry.insert("rot".to_owned(), json!(item.rotation));
    entry.insert(
        "scale".to_owned(),
        json!({"x": item.scale[0], "y": item.scale[1]}),
    );
    if item.size[0] > 0.0 || item.size[1] > 0.0 {
        entry.insert("width".to_owned(), json!(item.size[0]));
        entry.insert("height".to_owned(), json!(item.size[1]));
    }
    entry.insert("crop_top".to_owned(), json!(item.crop.top));
    entry.insert("crop_right".to_owned(), json!(item.crop.right));
    entry.insert("crop_bottom".to_owned(), json!(item.crop.bottom));
    entry.insert("crop_left".to_owned(), json!(item.crop.left));
    entry.insert("opacity".to_owned(), json!(item.opacity));
    merge(&mut entry, &item.item_preserved);
    Value::Object(entry)
}

/// One source entry built from a source.
fn item_to_interchange_source(item: &Item) -> Map<String, Value> {
    let mut entry = Map::new();
    let id = item
        .source_id
        .clone()
        .or_else(|| {
            INTERCHANGE_IDS_FOR_KIND
                .iter()
                .find(|(kind, _)| *kind == item.kind)
                .map(|(_, id)| (*id).to_owned())
        })
        .unwrap_or_else(|| item.kind.clone());
    entry.insert("id".to_owned(), json!(id));
    entry.insert("name".to_owned(), json!(item.name));
    if !item.settings.is_empty() {
        entry.insert("settings".to_owned(), Value::Object(item.settings.clone()));
    }
    if !item.filters.is_empty() {
        entry.insert(
            "filters".to_owned(),
            Value::Array(
                item.filters
                    .iter()
                    .map(|filter| {
                        let mut converted = Map::new();
                        converted.insert("name".to_owned(), json!(filter.name));
                        if let Some(filter_id) = &filter.filter_id {
                            converted.insert("id".to_owned(), json!(filter_id));
                        }
                        converted.insert("enabled".to_owned(), json!(filter.enabled));
                        converted.insert(
                            "settings".to_owned(),
                            Value::Object(filter.settings.clone()),
                        );
                        merge(&mut converted, &filter.preserved);
                        Value::Object(converted)
                    })
                    .collect(),
            ),
        );
    }
    merge(&mut entry, &item.preserved);
    if !entry.contains_key("hotkeys") && !item.hotkeys.is_empty() {
        entry.insert(
            "hotkeys".to_owned(),
            Value::Array(item.hotkeys.iter().map(|key| json!({"key": key})).collect()),
        );
    }
    entry
}

/// An interchange profile document built from a profile, preserving the exact
/// original section/key layout when imported from an interchange profile and
/// never inventing unstated keys such as `RateControl`.
pub fn to_interchange_profile_json(profile: &Profile) -> Value {
    let mut sections: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let mut document = Map::new();

    for (key, value) in &profile.preserved {
        if let Some((block, remainder)) = key.split_once('.') {
            sections
                .entry(block.to_owned())
                .or_default()
                .insert(remainder.to_owned(), value.clone());
        } else {
            document.insert(key.clone(), value.clone());
        }
    }

    let put = |sections: &mut BTreeMap<String, Map<String, Value>>,
               field: &str,
               default_target: &str,
               value: Value| {
        let target = profile
            .source_keys
            .get(field)
            .map(String::as_str)
            .unwrap_or(default_target);
        if let Some((block, key)) = target.split_once('.') {
            sections
                .entry(block.to_owned())
                .or_default()
                .insert(key.to_owned(), value);
        }
    };

    if profile.video.width > 0 || profile.source_keys.contains_key("video.width") {
        put(
            &mut sections,
            "video.width",
            "Video.BaseCX",
            json!(profile.video.width),
        );
    }
    if profile.video.height > 0 || profile.source_keys.contains_key("video.height") {
        put(
            &mut sections,
            "video.height",
            "Video.BaseCY",
            json!(profile.video.height),
        );
    }
    if profile.video.output_width > 0 || profile.source_keys.contains_key("video.output_width") {
        put(
            &mut sections,
            "video.output_width",
            "Video.OutputCX",
            json!(profile.video.output_width),
        );
    }
    if profile.video.output_height > 0 || profile.source_keys.contains_key("video.output_height") {
        put(
            &mut sections,
            "video.output_height",
            "Video.OutputCY",
            json!(profile.video.output_height),
        );
    }
    if profile.video.frame_rate_numerator > 0 {
        let numerator = profile.video.frame_rate_numerator;
        let denominator = profile.video.frame_rate_denominator.max(1);
        let video = sections.entry("Video".to_owned()).or_default();
        match profile.source_keys.get("video.fps").map(String::as_str) {
            Some("Video.FPSCommon") => {
                video.insert(
                    "FPSCommon".to_owned(),
                    format_fps_common(numerator, denominator),
                );
            }
            Some("Video.FPSInt") => {
                video.insert(
                    "FPSInt".to_owned(),
                    json!((numerator + denominator / 2) / denominator),
                );
            }
            Some("Video.FPSNum") => {
                video.insert("FPSNum".to_owned(), json!(numerator));
                video.insert("FPSDen".to_owned(), json!(denominator));
            }
            _ => {
                video.insert("FPSType".to_owned(), json!(0));
                video.insert(
                    "FPSCommon".to_owned(),
                    format_fps_common(numerator, denominator),
                );
            }
        }
    }

    if profile.audio.sample_rate_hz > 0 || profile.source_keys.contains_key("audio.sample_rate_hz")
    {
        put(
            &mut sections,
            "audio.sample_rate_hz",
            "Audio.SampleRate",
            json!(profile.audio.sample_rate_hz),
        );
    }
    if profile.audio.channels > 0 || profile.source_keys.contains_key("audio.channels") {
        let channels_target = profile
            .source_keys
            .get("audio.channels")
            .map(String::as_str)
            .unwrap_or("Audio.ChannelSetup");
        let channels_value = if channels_target.ends_with(".ChannelSetup") {
            json!(channel_setup_label(profile.audio.channels))
        } else {
            json!(profile.audio.channels)
        };
        put(
            &mut sections,
            "audio.channels",
            "Audio.ChannelSetup",
            channels_value,
        );
    }
    let mut tracks = profile.audio.tracks.clone();
    tracks.sort_unstable();
    tracks.dedup();
    if !tracks.is_empty() {
        let audio = sections.entry("Audio".to_owned()).or_default();
        for track in &tracks {
            if *track > 0 {
                audio.insert(format!("Track{track}"), json!(true));
            }
        }
    }

    if !profile.encoder.codec.is_empty() {
        put(
            &mut sections,
            "encoder.codec",
            "SimpleOutput.StreamEncoder",
            json!(profile.encoder.codec),
        );
    }
    if !profile.encoder.rate_control.is_empty() {
        put(
            &mut sections,
            "encoder.rate_control",
            "SimpleOutput.RateControl",
            json!(profile.encoder.rate_control),
        );
    }
    if profile.encoder.video_bitrate_kbps > 0 {
        put(
            &mut sections,
            "encoder.video_bitrate_kbps",
            "SimpleOutput.VBitrate",
            json!(profile.encoder.video_bitrate_kbps),
        );
    }
    if !profile.encoder.preset.is_empty() {
        put(
            &mut sections,
            "encoder.preset",
            "SimpleOutput.Preset",
            json!(profile.encoder.preset),
        );
    }
    if !profile.encoder.profile.is_empty() {
        put(
            &mut sections,
            "encoder.profile",
            "SimpleOutput.Profile",
            json!(profile.encoder.profile),
        );
    }
    if !profile.output.file_name.is_empty() {
        put(
            &mut sections,
            "output.file_name",
            "Output.FilenameFormatting",
            json!(profile.output.file_name),
        );
    }
    if !profile.output.directory.is_empty() {
        put(
            &mut sections,
            "output.directory",
            "SimpleOutput.FilePath",
            json!(profile.output.directory),
        );
    }
    if !profile.output.container.is_empty() {
        put(
            &mut sections,
            "output.container",
            "SimpleOutput.RecFormat",
            json!(profile.output.container),
        );
    }

    if profile.source_keys.get("name").map(String::as_str) == Some("General.Name") {
        sections
            .entry("General".to_owned())
            .or_default()
            .insert("Name".to_owned(), json!(profile.name));
    }
    document.insert("name".to_owned(), json!(profile.name));
    sections.entry("Video".to_owned()).or_default();
    sections.entry("Audio".to_owned()).or_default();
    for (section, map) in sections {
        if !map.is_empty() || matches!(section.as_str(), "Video" | "Audio") {
            document.insert(section, Value::Object(map));
        }
    }
    Value::Object(document)
}

/// Format a profile as an interchange INI document (`basic.ini`), preserving
/// exact section and key names.
pub fn to_interchange_profile_ini(profile: &Profile) -> String {
    let value = to_interchange_profile_json(profile);
    let Some(root) = value.as_object() else {
        return String::new();
    };
    let mut ordered_sections: Vec<String> = Vec::new();
    for preferred in [
        "General",
        "Video",
        "Audio",
        "Output",
        "SimpleOutput",
        "AdvOut",
    ] {
        if root.get(preferred).is_some_and(Value::is_object) {
            ordered_sections.push(preferred.to_owned());
        }
    }
    for (key, val) in root {
        if val.is_object() && !ordered_sections.iter().any(|s| s == key) {
            ordered_sections.push(key.clone());
        }
    }
    let mut out = String::new();
    if !ordered_sections.iter().any(|s| s == "General") {
        out.push_str(&format!("[General]\nName={}\n\n", profile.name));
    }
    for (idx, section) in ordered_sections.iter().enumerate() {
        let Some(map) = root.get(section).and_then(Value::as_object) else {
            continue;
        };
        if map.is_empty() {
            continue;
        }
        if idx > 0 && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(&format!("[{section}]\n"));
        if section == "General" && !map.contains_key("Name") {
            out.push_str(&format!("Name={}\n", profile.name));
        }
        for (k, v) in map {
            let formatted = match v {
                Value::String(s) => s.clone(),
                Value::Bool(b) => b.to_string(),
                Value::Number(n) => n.to_string(),
                other => other.to_string(),
            };
            out.push_str(&format!("{k}={formatted}\n"));
        }
    }
    out
}

/// Copy the preserved fields an object does not already name.
fn merge(target: &mut Map<String, Value>, preserved: &Map<String, Value>) {
    for (key, value) in preserved {
        target.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

/// The keys of an object the named keys do not cover.
fn without(object: &Value, owned: &[&str]) -> Map<String, Value> {
    let mut out = Map::new();
    if let Some(entries) = object.as_object() {
        for (key, value) in entries {
            if !owned.contains(&key.as_str()) {
                out.insert(key.clone(), value.clone());
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The collection directory
// ---------------------------------------------------------------------------

/// Create the collection directory when it is missing.
pub fn ensure_directory(dir: &Path) -> R<()> {
    fs::create_dir_all(dir).map_err(|e| {
        format!(
            "The collection folder '{}' cannot be created: {e}",
            dir.display()
        )
    })
}

/// The path a collection is stored under.
pub fn path_for(dir: &Path, name: &str) -> R<PathBuf> {
    Ok(dir.join(format!("{}.json", file_name(name)?)))
}

/// Read every collection in a directory.
pub fn list(dir: &Path) -> R<Vec<Collection>> {
    let mut out = Vec::new();
    for (path, _) in documents(dir)? {
        out.push(read_collection(&path)?);
    }
    Ok(out)
}

/// Read one collection document.
pub fn read_collection(path: &Path) -> R<Collection> {
    let bytes = fs::read(path).map_err(|e| format!("'{}' cannot be read: {e}", path.display()))?;
    let parsed = parse_collection(&bytes)?;
    Ok(parsed.collection)
}

/// Write a collection to its own document, atomically.
pub fn write_collection(dir: &Path, collection: &Collection) -> R<PathBuf> {
    let path = path_for(dir, &collection.name)?;
    write_atomic(&path, &to_studio_json(collection))?;
    Ok(path)
}

/// Create a new blank scene collection with one default empty scene.
pub fn create(dir: &Path, name: &str) -> R<Collection> {
    let trimmed = name.trim();
    let _ = file_name(trimmed)?;
    let target = path_for(dir, trimmed)?;
    if target.exists() {
        return Err(format!(
            "The collection '{trimmed}' already exists in '{}'; choose another name",
            dir.display()
        ));
    }
    let mut collection = Collection::new(trimmed);
    collection.scenes.push(Scene {
        name: "Scene".to_owned(),
        items: Vec::new(),
        preserved: Map::new(),
        preserved_settings: Map::new(),
    });
    collection.active_scene = Some("Scene".to_owned());
    write_collection(dir, &collection)?;
    Ok(collection)
}

/// Store a collection under a new name, leaving the original in place.
pub fn duplicate(dir: &Path, from: &str, to: &str) -> R<Collection> {
    let mut collection = load(dir, from)?;
    collection.name = to.trim().to_owned();
    let _ = file_name(&collection.name)?;
    let target = path_for(dir, &collection.name)?;
    let source = path_for(dir, from)?;
    if target.exists() && target != source {
        return Err(format!(
            "The collection '{}' already exists in '{}'; choose another name",
            collection.name,
            dir.display()
        ));
    }
    write_collection(dir, &collection)?;
    Ok(collection)
}

/// Rename a collection, keeping its contents.
pub fn rename(dir: &Path, from: &str, to: &str) -> R<PathBuf> {
    let trimmed = to.trim();
    let _ = file_name(trimmed)?;
    let collection = load(dir, from)?;
    let target = path_for(dir, trimmed)?;
    let stale = path_for(dir, from)?;
    if target.exists() && target != stale {
        return Err(format!(
            "The collection '{trimmed}' already exists in '{}'; choose another name",
            dir.display()
        ));
    }
    if collection.name != trimmed {
        let renamed = Collection {
            name: trimmed.to_owned(),
            ..collection.clone()
        };
        write_collection(dir, &renamed)?;
        if stale != target {
            fs::remove_file(&stale)
                .map_err(|e| format!("'{}' cannot be removed: {e}", stale.display()))?;
        }
    }
    Ok(target)
}

/// Read one collection from a directory.
pub fn load(dir: &Path, name: &str) -> R<Collection> {
    let path = path_for(dir, name)?;
    if !path.exists() {
        return Err(format!(
            "The collection '{}' does not exist in '{}'",
            name.trim(),
            dir.display()
        ));
    }
    read_collection(&path)
}

/// Archive a collection document instead of permanently deleting it, refusing
/// to remove the last remaining collection in the folder.
pub fn remove(dir: &Path, name: &str) -> R<PathBuf> {
    let (_original, archived) = remove_checked(dir, name, None)?;
    Ok(archived)
}

/// Archive a collection document, refusing to delete the active collection or
/// the last remaining collection in `dir`. Returns `(original_path, archived_path)`.
pub fn remove_checked(
    dir: &Path,
    name: &str,
    active_collection: Option<&str>,
) -> R<(PathBuf, PathBuf)> {
    let trimmed = name.trim();
    let path = path_for(dir, trimmed)?;
    if !path.exists() {
        return Err(format!(
            "The collection '{trimmed}' does not exist in '{}'",
            dir.display()
        ));
    }
    if active_collection.is_some_and(|active| active.trim() == trimmed) {
        return Err(format!(
            "Cannot delete the active collection '{trimmed}'; switch to another collection first"
        ));
    }
    if documents(dir)?.len() <= 1 {
        return Err(format!(
            "Cannot delete the last remaining collection '{trimmed}'; at least one collection must remain"
        ));
    }
    let archive_dir = dir.join("archive");
    fs::create_dir_all(&archive_dir).map_err(|e| {
        format!(
            "The archive folder '{}' cannot be created: {e}",
            archive_dir.display()
        )
    })?;
    let archived = archive_target_path(&archive_dir, "Scene-Collection", trimmed);
    fs::rename(&path, &archived).map_err(|e| {
        format!(
            "'{}' cannot be archived to '{}': {e}",
            path.display(),
            archived.display()
        )
    })?;
    Ok((path, archived))
}

// ---------------------------------------------------------------------------
// Export and import
// ---------------------------------------------------------------------------

/// Write a collection to a chosen file in one of the two formats, refusing to
/// overwrite an existing file.
pub fn export(collection: &Collection, path: &Path, format: &str) -> R<ExportReceipt> {
    export_with_overwrite(collection, path, format, false)
}

/// Write a collection to a chosen file in one of the two formats, replacing an
/// existing file only when `overwrite` is `true`.
pub fn export_with_overwrite(
    collection: &Collection,
    path: &Path,
    format: &str,
    overwrite: bool,
) -> R<ExportReceipt> {
    let target = resolve_export_path(path, None)?;
    let (text, marker) = match normalize_export_format(format) {
        Some("studio_json") => (to_studio_json(collection), STUDIO_FORMAT.to_owned()),
        Some("interchange_json") => (
            format!("{}\n", to_interchange_json(collection)),
            INTERCHANGE_FORMAT.to_owned(),
        ),
        _ => {
            return Err(format!(
                "The export format '{}' is not one of studio_json or interchange_json",
                format.trim()
            ))
        }
    };
    if (target.exists() || fs::symlink_metadata(&target).is_ok()) && !overwrite {
        return Err(format!(
            "The export file '{}' already exists; choose another path or set overwrite to true",
            target.display()
        ));
    }
    let bytes = text.as_bytes();
    write_atomic(&target, &text)?;
    Ok(ExportReceipt {
        path: target.display().to_string(),
        format: marker,
        name: collection.name.clone(),
        scenes: collection.scenes.len(),
        sources: collection.sources().len(),
        profiles: collection.profiles.len(),
        bytes: bytes.len() as u64,
        sha256: digest(bytes),
    })
}

/// Write a profile to a chosen file in one of the two formats, refusing to
/// overwrite an existing file.
pub fn export_profile(profile: &Profile, path: &Path, format: &str) -> R<ExportReceipt> {
    export_profile_with_overwrite(profile, path, format, false)
}

/// Write a profile to a chosen file in one of the two formats, replacing an
/// existing file only when `overwrite` is `true`.
pub fn export_profile_with_overwrite(
    profile: &Profile,
    path: &Path,
    format: &str,
    overwrite: bool,
) -> R<ExportReceipt> {
    let target = resolve_export_path(path, None)?;
    let (text, marker) = match normalize_export_format(format) {
        Some("studio_json") => (to_studio_profile_json(profile), PROFILE_FORMAT.to_owned()),
        Some("interchange_json") => (
            format!("{}\n", to_interchange_profile_json(profile)),
            INTERCHANGE_PROFILE_FORMAT.to_owned(),
        ),
        _ => {
            return Err(format!(
                "The export format '{}' is not one of studio_json or interchange_json",
                format.trim()
            ))
        }
    };
    if (target.exists() || fs::symlink_metadata(&target).is_ok()) && !overwrite {
        return Err(format!(
            "The export file '{}' already exists; choose another path or set overwrite to true",
            target.display()
        ));
    }
    let bytes = text.as_bytes();
    write_atomic(&target, &text)?;
    Ok(ExportReceipt {
        path: target.display().to_string(),
        format: marker,
        name: profile.name.clone(),
        scenes: 0,
        sources: 0,
        profiles: 1,
        bytes: bytes.len() as u64,
        sha256: digest(bytes),
    })
}

/// Read a document and store it as a collection under a chosen name.
pub fn import(dir: &Path, path: &Path, name: Option<&str>) -> R<ImportReceipt> {
    import_with_overwrite(dir, path, name, false)
}

/// Read a scene collection document and store it under a chosen name.
pub fn import_with_overwrite(
    dir: &Path,
    path: &Path,
    name: Option<&str>,
    overwrite: bool,
) -> R<ImportReceipt> {
    let bytes = fs::read(path).map_err(|e| format!("'{}' cannot be read: {e}", path.display()))?;
    let parsed = parse_collection(&bytes)?;
    let mut collection = parsed.collection;
    let format = parsed.format;
    if let Some(name) = name.map(str::trim).filter(|name| !name.is_empty()) {
        collection.name = name.to_owned();
    }
    if collection.name.trim().is_empty() {
        return Err("The document names no collection and no name was given".to_owned());
    }
    let target = path_for(dir, &collection.name)?;
    if target.exists() && !overwrite {
        return Err(format!(
            "The collection '{}' already exists in '{}'; name the import or remove it first",
            collection.name,
            dir.display()
        ));
    }
    let saved = write_collection(dir, &collection)?;

    let mut unmapped_sources = Vec::new();
    let mut unassigned_sources = Vec::new();
    for (scene, item) in collection.sources() {
        if item.kind == UNRECORDED_KIND {
            unmapped_sources.push(UnmappedSource {
                scene: Some(scene.name.clone()),
                name: item.name.clone(),
                source_id: item.source_id.clone().unwrap_or_default(),
            });
        }
    }
    if let Some(entries) = collection
        .preserved
        .get("unassigned_sources")
        .and_then(Value::as_array)
    {
        for entry in entries {
            unassigned_sources.push(UnmappedSource {
                scene: None,
                name: entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                source_id: entry
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            });
        }
    }
    Ok(ImportReceipt {
        path: path.display().to_string(),
        format,
        saved: saved.display().to_string(),
        name: collection.name.clone(),
        scenes: collection.scenes.len(),
        sources: collection.sources().len(),
        unmapped_sources,
        unassigned_sources,
    })
}

// ---------------------------------------------------------------------------
// Profiles
// ---------------------------------------------------------------------------

/// The subfolder of a collection folder that holds standalone profiles.
pub const PROFILES_FOLDER: &str = "profiles";

/// The folder standalone profiles are stored in.
pub fn profiles_dir(dir: &Path) -> PathBuf {
    dir.join(PROFILES_FOLDER)
}

/// The path a standalone profile is stored under.
pub fn profile_path(dir: &Path, name: &str) -> R<PathBuf> {
    Ok(profiles_dir(dir).join(format!("{}.json", file_name(name)?)))
}

/// Write a standalone profile document, atomically.
pub fn write_profile(dir: &Path, profile: &Profile) -> R<PathBuf> {
    let path = profile_path(dir, &profile.name)?;
    write_atomic(&path, &to_studio_profile_json(profile))?;
    Ok(path)
}

/// The profiles on disk: standalone profile documents first, then profiles
/// embedded in collections.
pub fn list_profiles(dir: &Path) -> R<Vec<Profile>> {
    let mut out: Vec<Profile> = Vec::new();
    let standalone = profiles_dir(dir);
    if standalone.is_dir() {
        for (path, _) in documents(&standalone)? {
            let profile = read_profile(&path)?;
            if !out.iter().any(|existing| existing.name == profile.name) {
                out.push(profile);
            }
        }
    }
    for collection in list(dir)? {
        for profile in collection.profiles {
            if !out.iter().any(|existing| existing.name == profile.name) {
                out.push(profile);
            }
        }
    }
    Ok(out)
}

/// Read a profile document from a file.
pub fn read_profile(path: &Path) -> R<Profile> {
    let bytes = fs::read(path).map_err(|e| format!("'{}' cannot be read: {e}", path.display()))?;
    parse_profile(&bytes)
}

/// Find a profile by name: standalone first, then embedded in a collection.
pub fn find_profile(dir: &Path, name: &str) -> R<Profile> {
    let trimmed = name.trim();
    let path = profile_path(dir, trimmed)?;
    if path.is_file() {
        return read_profile(&path);
    }
    for collection in list(dir)? {
        if let Some(profile) = collection.profile(trimmed) {
            return Ok(profile.clone());
        }
    }
    Err(format!(
        "No profile named '{trimmed}' exists in '{}'",
        dir.display()
    ))
}

/// Create a new standalone profile seeded with studio defaults.
pub fn create_profile(dir: &Path, name: &str) -> R<Profile> {
    let trimmed = name.trim();
    let _ = file_name(trimmed)?;
    let target = profile_path(dir, trimmed)?;
    if target.exists() {
        return Err(format!(
            "The profile '{trimmed}' already exists in '{}'; choose another name",
            dir.display()
        ));
    }
    let profile = Profile::new(trimmed);
    write_profile(dir, &profile)?;
    Ok(profile)
}

/// Duplicate a profile (standalone or embedded) into a new standalone profile.
pub fn duplicate_profile(dir: &Path, from: &str, to: &str) -> R<Profile> {
    let mut profile = find_profile(dir, from)?;
    let trimmed = to.trim();
    let _ = file_name(trimmed)?;
    let target = profile_path(dir, trimmed)?;
    let source = profile_path(dir, from)?;
    if target.exists() && target != source {
        return Err(format!(
            "The profile '{trimmed}' already exists in '{}'; choose another name",
            dir.display()
        ));
    }
    profile.name = trimmed.to_owned();
    write_profile(dir, &profile)?;
    Ok(profile)
}

/// Rename a standalone profile, keeping its settings.
pub fn rename_profile(dir: &Path, from: &str, to: &str) -> R<PathBuf> {
    let from_trimmed = from.trim();
    let to_trimmed = to.trim();
    let _ = file_name(from_trimmed)?;
    let _ = file_name(to_trimmed)?;
    let stale = profile_path(dir, from_trimmed)?;
    if !stale.is_file() {
        return Err(format!(
            "No standalone profile named '{from_trimmed}' exists in '{}'",
            dir.display()
        ));
    }
    let target = profile_path(dir, to_trimmed)?;
    if target.exists() && target != stale {
        return Err(format!(
            "The profile '{to_trimmed}' already exists in '{}'; choose another name",
            dir.display()
        ));
    }
    let mut profile = read_profile(&stale)?;
    if profile.name != to_trimmed {
        profile.name = to_trimmed.to_owned();
        write_profile(dir, &profile)?;
        if stale != target {
            fs::remove_file(&stale)
                .map_err(|e| format!("'{}' cannot be removed: {e}", stale.display()))?;
        }
    }
    Ok(target)
}

/// Archive a standalone profile instead of permanently deleting it, refusing
/// to delete the active profile. Returns `(original_path, archived_path)`.
pub fn remove_profile_checked(
    dir: &Path,
    name: &str,
    active_profile: Option<&str>,
) -> R<(PathBuf, PathBuf)> {
    let trimmed = name.trim();
    let path = profile_path(dir, trimmed)?;
    if !path.is_file() {
        return Err(format!(
            "No standalone profile named '{trimmed}' exists in '{}'",
            dir.display()
        ));
    }
    if active_profile.is_some_and(|active| active.trim() == trimmed) {
        return Err(format!(
            "Cannot delete the active profile '{trimmed}'; apply or switch to another profile first"
        ));
    }
    let archive_dir = profiles_dir(dir).join("archive");
    fs::create_dir_all(&archive_dir).map_err(|e| {
        format!(
            "The profile archive folder '{}' cannot be created: {e}",
            archive_dir.display()
        )
    })?;
    let archived = archive_target_path(&archive_dir, "Profile", trimmed);
    fs::rename(&path, &archived).map_err(|e| {
        format!(
            "'{}' cannot be archived to '{}': {e}",
            path.display(),
            archived.display()
        )
    })?;
    Ok((path, archived))
}

/// Read a profile document and store it as a standalone profile.
pub fn import_profile(dir: &Path, path: &Path, name: Option<&str>, overwrite: bool) -> R<Profile> {
    let mut profile = read_profile(path)?;
    if let Some(name) = name.map(str::trim).filter(|name| !name.is_empty()) {
        profile.name = name.to_owned();
    }
    if profile.name.trim().is_empty() {
        return Err("The profile names no profile".to_owned());
    }
    let target = profile_path(dir, &profile.name)?;
    if target.exists() && !overwrite {
        return Err(format!(
            "The profile '{}' already exists in '{}'; choose another name or overwrite it",
            profile.name,
            dir.display()
        ));
    }
    write_profile(dir, &profile)?;
    Ok(profile)
}

/// Apply a profile to a collection: it becomes the collection's active
/// profile and the collection keeps the profile itself.
pub fn apply_profile(collection: &mut Collection, name: &str) -> R<()> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("A profile name is required".to_owned());
    }
    if collection.profile(trimmed).is_none() {
        return Err(format!(
            "The collection '{}' carries no profile named '{trimmed}'",
            collection.name
        ));
    }
    collection.active_profile = Some(trimmed.to_owned());
    Ok(())
}

/// Attach a profile from disk to a collection and make it the active one.
pub fn attach_profile(dir: &Path, collection: &mut Collection, name: &str) -> R<Profile> {
    let profile = find_profile(dir, name)?;
    if let Some(existing) = collection
        .profiles
        .iter_mut()
        .find(|existing| existing.name == profile.name)
    {
        *existing = profile.clone();
    } else {
        collection.profiles.push(profile.clone());
    }
    collection.active_profile = Some(profile.name.clone());
    Ok(profile)
}

/// Take a profile out of a collection.
pub fn detach_profile(collection: &mut Collection, name: &str) -> R<Profile> {
    let position = collection
        .profiles
        .iter()
        .position(|profile| profile.name == name)
        .ok_or_else(|| format!("The collection carries no profile named '{name}'"))?;
    let profile = collection.profiles.remove(position);
    if collection.active_profile.as_deref() == Some(name) {
        collection.active_profile = collection.profiles.first().map(|p| p.name.clone());
    }
    Ok(profile)
}

// ---------------------------------------------------------------------------
// The missing-file detector and the relinker
// ---------------------------------------------------------------------------

/// Every path a source or one of its filters names.
fn named_paths(item: &Item) -> Vec<(String, String)> {
    let mut out = Vec::new();
    collect_paths("settings", &Value::Object(item.settings.clone()), &mut out);
    for (index, filter) in item.filters.iter().enumerate() {
        collect_paths(
            &format!("filters[{index}].settings"),
            &Value::Object(filter.settings.clone()),
            &mut out,
        );
    }
    out
}

fn collect_paths(field: &str, value: &Value, out: &mut Vec<(String, String)>) {
    match value {
        Value::Object(entries) => {
            for (key, entry) in entries {
                let path = format!("{field}.{key}");
                if PATH_KEYS.contains(&key.as_str()) {
                    match entry {
                        Value::String(text) if !text.is_empty() => {
                            out.push((path, text.clone()));
                        }
                        Value::Array(items) => {
                            for (index, item) in items.iter().enumerate() {
                                let item_path = format!("{path}[{index}]");
                                if let Some(text) = item.as_str().filter(|text| !text.is_empty()) {
                                    out.push((item_path, text.to_owned()));
                                } else if item.is_object() || item.is_array() {
                                    collect_paths(&item_path, item, out);
                                }
                            }
                        }
                        Value::Object(_) => collect_paths(&path, entry, out),
                        _ => {}
                    }
                } else {
                    collect_paths(&path, entry, out);
                }
            }
        }
        Value::Array(entries) => {
            for (index, entry) in entries.iter().enumerate() {
                let path = format!("{field}[{index}]");
                if let Some(text) = entry.as_str().filter(|text| !text.is_empty()) {
                    if field_has_path_key(field) {
                        out.push((path, text.to_owned()));
                    }
                } else {
                    collect_paths(&path, entry, out);
                }
            }
        }
        _ => {}
    }
}

fn field_has_path_key(field: &str) -> bool {
    let name = field
        .rsplit(['.', '['])
        .next()
        .unwrap_or_default()
        .trim_end_matches(']');
    PATH_KEYS.contains(&name)
}

/// Resolve a path the document names against the folder a collection lives in.
pub fn resolve(path: &str, base: &Path) -> PathBuf {
    let candidate = Path::new(path);
    if candidate.is_absolute() {
        return candidate.to_path_buf();
    }
    let joined = base.join(candidate);
    if joined.exists() || !candidate.exists() {
        joined
    } else {
        candidate.to_path_buf()
    }
}

/// Every file a source reads whose path does not exist.
pub fn detect_missing(
    collection: &Collection,
    base: &Path,
    search: Option<&Path>,
) -> Vec<MissingFile> {
    let mut out = Vec::new();
    for (scene, item) in collection.sources() {
        for (field, path) in named_paths(item) {
            if resolve(&path, base).is_file() {
                continue;
            }
            let candidate = search.and_then(|folder| find_by_name(folder, &path));
            out.push(MissingFile {
                scene: scene.name.clone(),
                source: item.name.clone(),
                kind: item.kind.clone(),
                field,
                path,
                candidate,
            });
        }
    }
    out
}

/// A file with the same name as `path` found under `folder`, when there is
/// exactly one.
pub fn find_by_name(folder: &Path, path: &str) -> Option<String> {
    let wanted = Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())?
        .to_owned();
    let mut files = Vec::new();
    walk_files(folder, &mut files);
    let matches: Vec<PathBuf> = files
        .into_iter()
        .filter(|file| {
            file.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name == wanted)
        })
        .collect();
    if matches.len() == 1 {
        return matches.first().map(|file| file.display().to_string());
    }
    if matches.len() > 1 {
        let original: Vec<_> = Path::new(path).components().collect();
        let suffix_matches: Vec<&PathBuf> = matches
            .iter()
            .filter(|file| {
                let candidate: Vec<_> = file.components().collect();
                candidate.len() >= original.len()
                    && candidate[candidate.len() - original.len()..] == original[..]
            })
            .collect();
        if suffix_matches.len() == 1 {
            return suffix_matches
                .first()
                .map(|file| file.display().to_string());
        }
    }
    None
}

fn walk_files(folder: &Path, out: &mut Vec<PathBuf>) {
    let mut visited_dirs: std::collections::BTreeSet<PathBuf> = std::collections::BTreeSet::new();
    let mut stack = vec![folder.to_path_buf()];
    if let Ok(canon) = folder.canonicalize() {
        visited_dirs.insert(canon);
    }
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                if let Ok(canon) = path.canonicalize() {
                    if visited_dirs.insert(canon) {
                        stack.push(path);
                    }
                }
            } else if meta.is_file() {
                out.push(path);
            }
        }
    }
}

/// Replace every missing path with a real file: a replacement named for it
/// when there is one, otherwise the single file of the same name found under
/// the search folder. The repaired collection is written back when a directory
/// is given.
pub fn relink(
    collection: &mut Collection,
    base: &Path,
    search: Option<&Path>,
    replacements: &BTreeMap<String, String>,
    dir: Option<&Path>,
) -> R<RelinkReceipt> {
    struct Repair {
        scene_index: usize,
        item_index: usize,
        scene: String,
        source: String,
        field: String,
        from: String,
        to: String,
        method: String,
    }
    let mut repairs = Vec::new();
    let mut refused = Vec::new();

    for (scene_index, scene) in collection.scenes.iter().enumerate() {
        for (item_index, item) in scene.items.iter().enumerate() {
            for (field, path) in named_paths(item) {
                if resolve(&path, base).is_file() {
                    continue;
                }
                let (replacement, method) = if let Some(target) = replacements.get(&path) {
                    (target.clone(), "named".to_owned())
                } else if let Some(folder) = search {
                    match find_by_name(folder, &path) {
                        Some(found) => (found, "folder search".to_owned()),
                        None => continue,
                    }
                } else {
                    continue;
                };
                if !Path::new(&replacement).is_file() {
                    refused.push(format!("{}: {field} -> {replacement}", item.name));
                    continue;
                }
                repairs.push(Repair {
                    scene_index,
                    item_index,
                    scene: scene.name.clone(),
                    source: item.name.clone(),
                    field,
                    from: path,
                    to: replacement,
                    method,
                });
            }
        }
    }

    let mut relinked = Vec::new();
    for repair in repairs {
        let item = &mut collection.scenes[repair.scene_index].items[repair.item_index];
        if set_path(item, &repair.field, &repair.from, &repair.to) {
            relinked.push(RelinkedPath {
                scene: repair.scene,
                source: repair.source,
                field: repair.field,
                from: repair.from,
                to: repair.to,
                method: repair.method,
            });
        }
    }

    let still_missing = detect_missing(collection, base, search);
    let saved = match dir {
        Some(dir) => Some(write_collection(dir, collection)?.display().to_string()),
        None => None,
    };
    Ok(RelinkReceipt {
        relinked,
        still_missing,
        refused,
        saved,
    })
}

#[derive(Debug)]
enum PathToken {
    Key(String),
    Index(usize),
}

fn tokenize_path(path: &str) -> Option<Vec<PathToken>> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = path.chars().collect();
    let mut index = 0usize;
    let mut expect_segment = true;
    while index < chars.len() {
        let ch = chars[index];
        if ch == '.' {
            if expect_segment {
                return None;
            }
            expect_segment = true;
            index += 1;
        } else if ch == '[' {
            index += 1;
            let start = index;
            while index < chars.len() && chars[index].is_ascii_digit() {
                index += 1;
            }
            if start == index || index >= chars.len() || chars[index] != ']' {
                return None;
            }
            let number: usize = chars[start..index]
                .iter()
                .collect::<String>()
                .parse()
                .ok()?;
            tokens.push(PathToken::Index(number));
            index += 1;
            expect_segment = false;
        } else {
            if !expect_segment {
                return None;
            }
            let start = index;
            while index < chars.len() && chars[index] != '.' && chars[index] != '[' {
                index += 1;
            }
            let key: String = chars[start..index].iter().collect();
            if key.is_empty() {
                return None;
            }
            tokens.push(PathToken::Key(key));
            expect_segment = false;
        }
    }
    if tokens.is_empty() || expect_segment {
        return None;
    }
    Some(tokens)
}

fn string_at_tokens<'a>(value: &'a Value, tokens: &[PathToken]) -> Option<&'a str> {
    match tokens.first()? {
        PathToken::Key(key) => {
            let child = value.as_object()?.get(key)?;
            if tokens.len() == 1 {
                child.as_str()
            } else {
                string_at_tokens(child, &tokens[1..])
            }
        }
        PathToken::Index(index) => {
            let child = value.as_array()?.get(*index)?;
            if tokens.len() == 1 {
                child.as_str()
            } else {
                string_at_tokens(child, &tokens[1..])
            }
        }
    }
}

fn set_at_tokens(value: &mut Value, tokens: &[PathToken], replacement: &str) -> bool {
    let Some(token) = tokens.first() else {
        return false;
    };
    match token {
        PathToken::Key(key) => {
            let Some(object) = value.as_object_mut() else {
                return false;
            };
            if tokens.len() == 1 {
                match object.get_mut(key) {
                    Some(existing) if existing.is_string() => {
                        *existing = json!(replacement);
                        true
                    }
                    Some(_) => false,
                    None => {
                        object.insert(key.clone(), json!(replacement));
                        true
                    }
                }
            } else {
                let Some(child) = object.get_mut(key) else {
                    return false;
                };
                set_at_tokens(child, &tokens[1..], replacement)
            }
        }
        PathToken::Index(index) => {
            let Some(array) = value.as_array_mut() else {
                return false;
            };
            let Some(child) = array.get_mut(*index) else {
                return false;
            };
            if tokens.len() == 1 {
                if child.is_string() {
                    *child = json!(replacement);
                    true
                } else {
                    false
                }
            } else {
                set_at_tokens(child, &tokens[1..], replacement)
            }
        }
    }
}

/// Write a path into one place a source names it.
fn set_path(item: &mut Item, field: &str, expected_from: &str, replacement: &str) -> bool {
    let Some(tokens) = tokenize_path(field) else {
        return false;
    };
    match tokens.first() {
        Some(PathToken::Key(key)) if key == "settings" => {
            let rest = &tokens[1..];
            let mut root = Value::Object(item.settings.clone());
            if string_at_tokens(&root, rest) != Some(expected_from) {
                return false;
            }
            if set_at_tokens(&mut root, rest, replacement) {
                if let Some(map) = root.as_object() {
                    item.settings = map.clone();
                    return true;
                }
            }
            false
        }
        Some(PathToken::Key(key)) if key == "filters" => {
            let (Some(PathToken::Index(filter_index)), Some(PathToken::Key(settings_key))) =
                (tokens.get(1), tokens.get(2))
            else {
                return false;
            };
            if settings_key != "settings" {
                return false;
            }
            let Some(filter) = item.filters.get_mut(*filter_index) else {
                return false;
            };
            let mut root = Value::Object(filter.settings.clone());
            let rest = &tokens[3..];
            if string_at_tokens(&root, rest) != Some(expected_from) {
                return false;
            }
            if set_at_tokens(&mut root, rest, replacement) {
                if let Some(map) = root.as_object() {
                    filter.settings = map.clone();
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// The operation entry point: one strict JSON request for CLI, RPC and GUI
// ---------------------------------------------------------------------------

/// All known scene_collections request fields.
pub const ALL_FIELDS: &[&str] = &[
    "action",
    "directory",
    "collection",
    "name",
    "new_name",
    "profile",
    "path",
    "format",
    "search_folder",
    "overwrite",
    "dry_run",
    "active_collection",
    "active_profile",
    "export_format",
    "relink_search_folder",
    "replacements",
];

fn text_field(map: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("The field '{key}' must be a string")),
    }
}

fn bool_field(map: &Map<String, Value>, key: &str) -> R<bool> {
    match map.get(key) {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("The field '{key}' must be true or false")),
    }
}

/// Normalize an action string to its canonical scene_collections action name.
pub fn normalize_action(value: &str) -> R<&'static str> {
    let action = value.trim().to_ascii_lowercase().replace('-', "_");
    Ok(match action.as_str() {
        "list" => "list",
        "create" | "new" => "create",
        "show" | "read" => "show",
        "export" => "export",
        "import" => "import",
        "duplicate" | "copy" => "duplicate",
        "rename" => "rename",
        "delete" | "remove" => "delete",
        "switch" | "activate" => "switch",
        "detect_missing" | "missing" | "detect" | "missing_files" => "detect_missing",
        "relink" | "relink_missing" => "relink",
        "profiles_list" | "profile_list" | "list_profiles" => "profiles_list",
        "profiles_create" | "profile_create" | "create_profile" => "profiles_create",
        "profiles_duplicate" | "profile_duplicate" | "duplicate_profile" | "profiles_copy" => {
            "profiles_duplicate"
        }
        "profiles_rename" | "profile_rename" | "rename_profile" => "profiles_rename",
        "profiles_delete" | "profile_delete" | "delete_profile" | "profiles_remove" => {
            "profiles_delete"
        }
        "profiles_export" | "profile_export" | "export_profile" => "profiles_export",
        "profiles_import" | "profile_import" | "import_profile" => "profiles_import",
        "profiles_apply" | "profile_apply" | "apply_profile" => "profiles_apply",
        "profiles_switch" | "profile_switch" | "switch_profile" => "profiles_switch",
        other => {
            return Err(format!(
                "The action '{other}' is not one of list, create, show, export, import, duplicate, rename, delete, switch, detect_missing, relink, profiles_list, profiles_create, profiles_duplicate, profiles_rename, profiles_delete, profiles_export, profiles_import, profiles_apply or profiles_switch"
            ))
        }
    })
}

/// Allowed fields for each canonical `scene_collections` action.
pub fn allowed_fields_for_action(action: &str) -> &'static [&'static str] {
    match action {
        "list" => &["action", "directory"],
        "create" => &["action", "directory", "name", "collection"],
        "show" => &["action", "directory", "collection", "active_collection"],
        "export" => &[
            "action",
            "directory",
            "collection",
            "active_collection",
            "profile",
            "path",
            "format",
            "export_format",
            "overwrite",
        ],
        "import" => &["action", "directory", "path", "name", "overwrite"],
        "duplicate" => &[
            "action",
            "directory",
            "collection",
            "active_collection",
            "name",
            "new_name",
        ],
        "rename" => &[
            "action",
            "directory",
            "collection",
            "active_collection",
            "name",
            "new_name",
        ],
        "delete" => &["action", "directory", "collection", "active_collection"],
        "switch" => &["action", "directory", "collection", "active_collection"],
        "detect_missing" => &[
            "action",
            "directory",
            "collection",
            "active_collection",
            "search_folder",
            "relink_search_folder",
        ],
        "relink" => &[
            "action",
            "directory",
            "collection",
            "active_collection",
            "search_folder",
            "relink_search_folder",
            "replacements",
            "dry_run",
        ],
        "profiles_list" => &["action", "directory"],
        "profiles_create" => &["action", "directory", "name", "profile"],
        "profiles_duplicate" => &[
            "action",
            "directory",
            "profile",
            "active_profile",
            "name",
            "new_name",
        ],
        "profiles_rename" => &[
            "action",
            "directory",
            "profile",
            "active_profile",
            "name",
            "new_name",
        ],
        "profiles_delete" => &["action", "directory", "profile", "active_profile"],
        "profiles_export" => &[
            "action",
            "directory",
            "profile",
            "active_profile",
            "path",
            "format",
            "export_format",
            "overwrite",
        ],
        "profiles_import" => &[
            "action",
            "directory",
            "path",
            "name",
            "profile",
            "overwrite",
        ],
        "profiles_switch" => &["action", "directory", "profile", "active_profile"],
        "profiles_apply" => &[
            "action",
            "directory",
            "collection",
            "active_collection",
            "profile",
            "active_profile",
        ],
        _ => &["action"],
    }
}

/// Strictly validate a `scene_collections` request object before merging defaults
/// or executing: rejects unknown fields, `action: null`/blank, invalid/blank
/// `directory`, cross-action extraneous fields, and wrong field types.
pub fn validate_request_object(map: &Map<String, Value>) -> R<&'static str> {
    for key in map.keys() {
        if !ALL_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown scene_collections field '{key}'"));
        }
    }
    let action = match map.get("action") {
        None => "list",
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err("The field 'action' must not be empty".to_owned());
            }
            normalize_action(trimmed)?
        }
        Some(_) => return Err("The field 'action' must be a non-empty string".to_owned()),
    };
    let allowed = allowed_fields_for_action(action);
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "The field '{key}' is not valid for scene_collections action '{action}'"
            ));
        }
    }
    if let Some(dir_val) = map.get("directory") {
        let Some(text) = dir_val.as_str() else {
            return Err("The field 'directory' must be a non-empty string path".to_owned());
        };
        if text.trim().is_empty() {
            return Err("The field 'directory' must not be blank".to_owned());
        }
    }
    if let Some(val) = map.get("overwrite") {
        if !val.is_boolean() {
            return Err("The field 'overwrite' must be true or false".to_owned());
        }
    }
    if let Some(val) = map.get("dry_run") {
        if !val.is_boolean() {
            return Err("The field 'dry_run' must be true or false".to_owned());
        }
    }
    for fmt_key in ["format", "export_format"] {
        if let Some(val) = map.get(fmt_key) {
            let Some(text) = val.as_str() else {
                return Err(format!("The field '{fmt_key}' must be a string"));
            };
            if normalize_export_format(text).is_none() {
                return Err(format!(
                    "The export format '{}' is not one of studio_json or interchange_json",
                    text.trim()
                ));
            }
        }
    }
    if let Some(val) = map.get("replacements") {
        let Some(obj) = val.as_object() else {
            return Err("The field 'replacements' must be an object of path strings".to_owned());
        };
        for target in obj.values() {
            if !target.is_string() {
                return Err("Each replacement target must be a string path".to_owned());
            }
        }
    }
    Ok(action)
}

/// Validate a saved `scene_collections` defaults JSON object (used by both
/// CLI `--settings-set` and MCP `settings_set` so invalid defaults can never
/// poison `studio.json`).
pub fn validate_saved_defaults(map: &Map<String, Value>) -> R<()> {
    const ALLOWED_DEFAULTS: &[&str] = &[
        "directory",
        "collection",
        "active_collection",
        "profile",
        "active_profile",
        "format",
        "export_format",
        "search_folder",
        "relink_search_folder",
        "overwrite",
        "dry_run",
    ];
    for (key, val) in map {
        if matches!(key.as_str(), "path" | "name" | "new_name" | "replacements") {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
        if !ALLOWED_DEFAULTS.contains(&key.as_str()) {
            return Err(format!("Unknown scene_collections field '{key}'"));
        }
        match key.as_str() {
            "directory" => {
                let Some(text) = val.as_str() else {
                    return Err("The field 'directory' must be a non-empty string path".to_owned());
                };
                if text.trim().is_empty() {
                    return Err("The field 'directory' must not be blank".to_owned());
                }
            }
            "overwrite" | "dry_run" => {
                if !val.is_boolean() {
                    return Err(format!("The field '{key}' must be true or false"));
                }
            }
            "format" | "export_format" => {
                let Some(text) = val.as_str() else {
                    return Err(format!("The field '{key}' must be a string"));
                };
                if normalize_export_format(text).is_none() {
                    return Err(format!(
                        "The export format '{}' is not one of studio_json or interchange_json",
                        text.trim()
                    ));
                }
            }
            "collection" | "active_collection" | "profile" | "active_profile" => {
                let Some(text) = val.as_str() else {
                    return Err(format!("The field '{key}' must be a string"));
                };
                if !text.trim().is_empty() {
                    let _ = file_name(text)?;
                }
            }
            "search_folder" | "relink_search_folder" => {
                if !val.is_string() {
                    return Err(format!("The field '{key}' must be a string"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn collection_selector(map: &Map<String, Value>) -> R<String> {
    if let Some(collection) = text_field(map, "collection")?.filter(|text| !text.trim().is_empty())
    {
        return Ok(collection.trim().to_owned());
    }
    if let Some(active) =
        text_field(map, "active_collection")?.filter(|text| !text.trim().is_empty())
    {
        return Ok(active.trim().to_owned());
    }
    Err(
        "A collection name is required: set 'collection' or scene_collections.active_collection"
            .to_owned(),
    )
}

fn profile_selector(map: &Map<String, Value>) -> R<String> {
    if let Some(profile) = text_field(map, "profile")?.filter(|text| !text.trim().is_empty()) {
        return Ok(profile.trim().to_owned());
    }
    if let Some(active) = text_field(map, "active_profile")?.filter(|text| !text.trim().is_empty())
    {
        return Ok(active.trim().to_owned());
    }
    Err("A profile name is required: set 'profile' or scene_collections.active_profile".to_owned())
}

fn output_format(map: &Map<String, Value>) -> R<String> {
    let raw = text_field(map, "format")?
        .filter(|text| !text.trim().is_empty())
        .or(text_field(map, "export_format")?.filter(|text| !text.trim().is_empty()))
        .unwrap_or_else(|| "studio_json".to_owned());
    match normalize_export_format(&raw) {
        Some(canonical) => Ok(canonical.to_owned()),
        None => Err(format!(
            "The export format '{}' is not one of studio_json or interchange_json",
            raw.trim()
        )),
    }
}

fn required_path(map: &Map<String, Value>, key: &str) -> R<PathBuf> {
    let text = text_field(map, key)?
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| format!("The field '{key}' is required for this action"))?;
    Ok(PathBuf::from(text.trim()))
}

fn collection_summary(directory: &Path, collection: &Collection, path: &Path) -> R<Value> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("'{}' cannot be read: {e}", path.display()))?;
    Ok(json!({
        "name": collection.name,
        "path": path.display().to_string(),
        "active_scene": collection.active_scene,
        "active_profile": collection.active_profile,
        "scenes": collection.scenes.len(),
        "sources": collection.sources().len(),
        "profiles": collection.profiles.len(),
        "transitions": collection.transitions.len(),
        "hotkeys": collection.hotkeys.len(),
        "bytes": text.len() as u64,
        "sha256": digest(text.as_bytes()),
        "directory": directory.display().to_string(),
    }))
}

fn profile_summary(profile: &Profile) -> Value {
    json!({
        "name": profile.name,
        "video": profile.video,
        "encoder": profile.encoder,
        "audio": profile.audio,
        "output": profile.output,
        "preserved_fields": profile.preserved.len(),
    })
}

/// Validate and execute one scene collection request.
///
/// The input is a JSON object. Unknown fields and cross-action extraneous
/// fields are refused. The directory is normally supplied by the caller from
/// `scene_collections.directory`; export paths are validated against traversal.
pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or("The scene_collections input must be a JSON object")?;
    let action = validate_request_object(map)?;
    let directory_text = text_field(map, "directory")?
        .filter(|text| !text.trim().is_empty())
        .ok_or("The scene_collections directory is required")?;
    let directory = PathBuf::from(directory_text.trim());
    let overwrite = bool_field(map, "overwrite")?;
    let dry_run = bool_field(map, "dry_run")?;

    match action {
        "list" => {
            let mut collections = Vec::new();
            for (path, _) in documents(&directory)? {
                let collection = read_collection(&path)?;
                collections.push(collection_summary(&directory, &collection, &path)?);
            }
            let profiles: Vec<Value> = list_profiles(&directory)?
                .iter()
                .map(profile_summary)
                .collect();
            Ok(json!({
                "action": "list",
                "directory": directory.display().to_string(),
                "collections": collections,
                "profiles": profiles,
                "count": collections.len(),
                "profile_count": profiles.len(),
            }))
        }
        "create" => {
            let name_opt = text_field(map, "name")?.filter(|t| !t.trim().is_empty());
            let col_opt = text_field(map, "collection")?.filter(|t| !t.trim().is_empty());
            let name = match (name_opt, col_opt) {
                (Some(n), Some(c)) if n.trim() != c.trim() => {
                    return Err("Provide either 'name' or 'collection' (matching) when creating a collection".to_owned());
                }
                (Some(n), _) => n.trim().to_owned(),
                (None, Some(c)) => c.trim().to_owned(),
                (None, None) => {
                    return Err(
                        "A collection name is required: set 'name' or 'collection'".to_owned()
                    );
                }
            };
            let collection = create(&directory, &name)?;
            let path = path_for(&directory, &collection.name)?;
            Ok(json!({
                "action": "create",
                "name": collection.name,
                "path": path.display().to_string(),
                "directory": directory.display().to_string(),
                "active_scene": collection.active_scene,
                "scenes": collection.scenes.len(),
                "sources": collection.sources().len(),
                "profiles": collection.profiles.len(),
            }))
        }
        "show" => {
            let name = collection_selector(map)?;
            let path = path_for(&directory, &name)?;
            let collection = load(&directory, &name)?;
            let mut document = serde_json::to_value(&collection)
                .map_err(|e| format!("The collection cannot be shown: {e}"))?;
            if let Some(object) = document.as_object_mut() {
                object.insert("format".to_owned(), json!(STUDIO_FORMAT));
                object.insert("version".to_owned(), json!(DOCUMENT_VERSION));
            }
            Ok(json!({
                "action": "show",
                "name": collection.name,
                "path": path.display().to_string(),
                "directory": directory.display().to_string(),
                "collection": document,
                "active_scene": collection.active_scene,
                "active_profile": collection.active_profile,
                "scenes": collection.scenes.len(),
                "sources": collection.sources().len(),
                "profiles": collection.profiles.len(),
            }))
        }
        "export" => {
            let format = output_format(map)?;
            let raw_path = required_path(map, "path")?;
            let path = resolve_export_path(&raw_path, Some(&directory))?;
            let profile_name = text_field(map, "profile")?.filter(|text| !text.trim().is_empty());
            let collection_field =
                text_field(map, "collection")?.filter(|text| !text.trim().is_empty());
            if let (Some(profile_name), None) =
                (profile_name.as_deref(), collection_field.as_deref())
            {
                let profile = find_profile(&directory, profile_name)?;
                let receipt = export_profile_with_overwrite(&profile, &path, &format, overwrite)?;
                let mut value = serde_json::to_value(&receipt)
                    .map_err(|e| format!("The export receipt cannot be written: {e}"))?;
                if let Some(object) = value.as_object_mut() {
                    object.insert("action".to_owned(), json!("export"));
                    object.insert("kind".to_owned(), json!("profile"));
                }
                return Ok(value);
            }
            let name = collection_selector(map)?;
            let collection = load(&directory, &name)?;
            let receipt = export_with_overwrite(&collection, &path, &format, overwrite)?;
            let mut value = serde_json::to_value(&receipt)
                .map_err(|e| format!("The export receipt cannot be written: {e}"))?;
            if let Some(object) = value.as_object_mut() {
                object.insert("action".to_owned(), json!("export"));
                object.insert("kind".to_owned(), json!("collection"));
            }
            Ok(value)
        }
        "import" => {
            let path = required_path(map, "path")?;
            let name = text_field(map, "name")?
                .map(|text| text.trim().to_owned())
                .filter(|text| !text.is_empty());
            let receipt = import_with_overwrite(&directory, &path, name.as_deref(), overwrite)?;
            let mut value = serde_json::to_value(&receipt)
                .map_err(|e| format!("The import receipt cannot be written: {e}"))?;
            if let Some(object) = value.as_object_mut() {
                object.insert("action".to_owned(), json!("import"));
            }
            Ok(value)
        }
        "duplicate" => {
            let from = collection_selector(map)?;
            let to = text_field(map, "new_name")?
                .or(text_field(map, "name")?)
                .filter(|text| !text.trim().is_empty())
                .ok_or("A new collection name is required: set 'name' or 'new_name'")?;
            let collection = duplicate(&directory, &from, to.trim())?;
            let path = path_for(&directory, &collection.name)?;
            Ok(json!({
                "action": "duplicate",
                "source": from,
                "name": collection.name,
                "path": path.display().to_string(),
                "scenes": collection.scenes.len(),
                "sources": collection.sources().len(),
                "profiles": collection.profiles.len(),
            }))
        }
        "rename" => {
            let from = collection_selector(map)?;
            let to = text_field(map, "new_name")?
                .or(text_field(map, "name")?)
                .filter(|text| !text.trim().is_empty())
                .ok_or("A new collection name is required: set 'name' or 'new_name'")?;
            let path = rename(&directory, &from, to.trim())?;
            Ok(json!({
                "action": "rename",
                "from": from,
                "name": to.trim(),
                "path": path.display().to_string(),
            }))
        }
        "delete" => {
            let active_collection =
                text_field(map, "active_collection")?.filter(|text| !text.trim().is_empty());
            let name = collection_selector(map)?;
            let (original, archived) =
                remove_checked(&directory, &name, active_collection.as_deref())?;
            Ok(json!({
                "action": "delete",
                "name": name,
                "path": original.display().to_string(),
                "archived": archived.display().to_string(),
                "removed": true,
            }))
        }
        "switch" => {
            let name = collection_selector(map)?;
            let collection = load(&directory, &name)?;
            let path = path_for(&directory, &name)?;
            Ok(json!({
                "action": "switch",
                "name": collection.name,
                "collection": collection.name,
                "path": path.display().to_string(),
                "active_scene": collection.active_scene,
                "active_profile": collection.active_profile,
                "scenes": collection.scenes.len(),
                "sources": collection.sources().len(),
                "profiles": collection.profiles.len(),
            }))
        }
        "detect_missing" => {
            let name = collection_selector(map)?;
            let collection = load(&directory, &name)?;
            let search = text_field(map, "search_folder")?
                .filter(|text| !text.trim().is_empty())
                .or(text_field(map, "relink_search_folder")?.filter(|text| !text.trim().is_empty()))
                .map(PathBuf::from);
            let search_ref = search.as_deref();
            let missing = detect_missing(&collection, &directory, search_ref);
            let missing_value = serde_json::to_value(&missing)
                .map_err(|e| format!("The missing-file report cannot be written: {e}"))?;
            Ok(json!({
                "action": "detect_missing",
                "collection": collection.name,
                "directory": directory.display().to_string(),
                "search_folder": search.as_ref().map(|p| p.display().to_string()),
                "missing": missing_value,
                "count": missing.len(),
                "all_present": missing.is_empty(),
            }))
        }
        "relink" => {
            let name = collection_selector(map)?;
            let mut collection = load(&directory, &name)?;
            let search = text_field(map, "search_folder")?
                .filter(|text| !text.trim().is_empty())
                .or(text_field(map, "relink_search_folder")?.filter(|text| !text.trim().is_empty()))
                .map(PathBuf::from);
            let mut replacements: std::collections::BTreeMap<String, String> =
                std::collections::BTreeMap::new();
            match map.get("replacements") {
                None => {}
                Some(Value::Object(object)) => {
                    for (from, to) in object {
                        let to = to
                            .as_str()
                            .ok_or("Each replacement target must be a string path")?;
                        replacements.insert(from.clone(), to.to_owned());
                    }
                }
                Some(_) => {
                    return Err("The field 'replacements' must be an object of path strings".into())
                }
            }
            let before = detect_missing(&collection, &directory, search.as_deref());
            let receipt = relink(
                &mut collection,
                &directory,
                search.as_deref(),
                &replacements,
                if dry_run { None } else { Some(&directory) },
            )?;
            let mut value = serde_json::to_value(&receipt)
                .map_err(|e| format!("The relink receipt cannot be written: {e}"))?;
            if let Some(object) = value.as_object_mut() {
                object.insert("action".to_owned(), json!("relink"));
                object.insert("collection".to_owned(), json!(collection.name));
                object.insert("name".to_owned(), json!(collection.name));
                object.insert("found_before".to_owned(), json!(before.len()));
                object.insert("dry_run".to_owned(), json!(dry_run));
                object.insert("fixed_count".to_owned(), json!(receipt.relinked.len()));
                object.insert(
                    "remaining_count".to_owned(),
                    json!(receipt.still_missing.len()),
                );
            }
            Ok(value)
        }
        "profiles_list" => {
            let profiles: Vec<Value> = list_profiles(&directory)?
                .iter()
                .map(profile_summary)
                .collect();
            Ok(json!({
                "action": "profiles_list",
                "directory": directory.display().to_string(),
                "profiles": profiles,
                "count": profiles.len(),
            }))
        }
        "profiles_create" => {
            let name_opt = text_field(map, "name")?.filter(|t| !t.trim().is_empty());
            let prof_opt = text_field(map, "profile")?.filter(|t| !t.trim().is_empty());
            let name = match (name_opt, prof_opt) {
                (Some(n), Some(p)) if n.trim() != p.trim() => {
                    return Err(
                        "Provide either 'name' or 'profile' (matching) when creating a profile"
                            .to_owned(),
                    );
                }
                (Some(n), _) => n.trim().to_owned(),
                (None, Some(p)) => p.trim().to_owned(),
                (None, None) => {
                    return Err("A profile name is required: set 'name' or 'profile'".to_owned());
                }
            };
            let profile = create_profile(&directory, &name)?;
            let saved = profile_path(&directory, &profile.name)?;
            Ok(json!({
                "action": "profiles_create",
                "name": profile.name,
                "path": saved.display().to_string(),
                "directory": directory.display().to_string(),
                "profile": profile_summary(&profile),
            }))
        }
        "profiles_duplicate" => {
            let from = profile_selector(map)?;
            let to = text_field(map, "new_name")?
                .or(text_field(map, "name")?)
                .filter(|text| !text.trim().is_empty())
                .ok_or("A new profile name is required: set 'name' or 'new_name'")?;
            let profile = duplicate_profile(&directory, &from, to.trim())?;
            let saved = profile_path(&directory, &profile.name)?;
            Ok(json!({
                "action": "profiles_duplicate",
                "source": from,
                "name": profile.name,
                "path": saved.display().to_string(),
                "profile": profile_summary(&profile),
            }))
        }
        "profiles_rename" => {
            let from = profile_selector(map)?;
            let to = text_field(map, "new_name")?
                .or(text_field(map, "name")?)
                .filter(|text| !text.trim().is_empty())
                .ok_or("A new profile name is required: set 'name' or 'new_name'")?;
            let path = rename_profile(&directory, &from, to.trim())?;
            Ok(json!({
                "action": "profiles_rename",
                "from": from,
                "name": to.trim(),
                "path": path.display().to_string(),
            }))
        }
        "profiles_delete" => {
            let active_profile =
                text_field(map, "active_profile")?.filter(|text| !text.trim().is_empty());
            let name = profile_selector(map)?;
            let (original, archived) =
                remove_profile_checked(&directory, &name, active_profile.as_deref())?;
            Ok(json!({
                "action": "profiles_delete",
                "name": name,
                "path": original.display().to_string(),
                "archived": archived.display().to_string(),
                "removed": true,
            }))
        }
        "profiles_export" => {
            let format = output_format(map)?;
            let raw_path = required_path(map, "path")?;
            let path = resolve_export_path(&raw_path, Some(&directory))?;
            let name = profile_selector(map)?;
            let profile = find_profile(&directory, &name)?;
            let receipt = export_profile_with_overwrite(&profile, &path, &format, overwrite)?;
            let mut value = serde_json::to_value(&receipt)
                .map_err(|e| format!("The profile export receipt cannot be written: {e}"))?;
            if let Some(object) = value.as_object_mut() {
                object.insert("action".to_owned(), json!("profiles_export"));
            }
            Ok(value)
        }
        "profiles_import" => {
            let path = required_path(map, "path")?;
            let name = text_field(map, "name")?
                .or(text_field(map, "profile")?)
                .map(|text| text.trim().to_owned())
                .filter(|text| !text.is_empty());
            let profile = import_profile(&directory, &path, name.as_deref(), overwrite)?;
            let saved = profile_path(&directory, &profile.name)?;
            Ok(json!({
                "action": "profiles_import",
                "name": profile.name,
                "path": path.display().to_string(),
                "saved": saved.display().to_string(),
                "profile": profile_summary(&profile),
            }))
        }
        // A switch is independent of the layout. In particular it must not
        // copy the profile into the previously active collection.
        "profiles_apply" | "profiles_switch" => {
            let profile_name = profile_selector(map)?;
            let collection_name = text_field(map, "collection")?
                .filter(|text| !text.trim().is_empty())
                .or(text_field(map, "active_collection")?.filter(|text| !text.trim().is_empty()));
            if let Some(collection_name) = collection_name {
                let mut collection = load(&directory, &collection_name)?;
                let profile = if collection.profile(&profile_name).is_some() {
                    apply_profile(&mut collection, &profile_name)?;
                    collection
                        .profile(&profile_name)
                        .cloned()
                        .expect("profile was just checked")
                } else {
                    attach_profile(&directory, &mut collection, &profile_name)?
                };
                let path = write_collection(&directory, &collection)?;
                Ok(json!({
                    "action": "profiles_apply",
                    "collection": collection.name,
                    "name": profile_name,
                    "profile": profile.name,
                    "active_profile": collection.active_profile,
                    "path": path.display().to_string(),
                    "video": profile.video,
                    "encoder": profile.encoder,
                    "audio": profile.audio,
                    "output": profile.output,
                    "active_collection": collection.name,
                }))
            } else {
                let profile = find_profile(&directory, &profile_name)?;
                let path = profile_path(&directory, &profile.name)?;
                Ok(json!({
                    "action": action,
                    "collection": Value::Null,
                    "name": profile_name,
                    "profile": profile.name,
                    "active_profile": profile.name,
                    "path": path.display().to_string(),
                    "video": profile.video,
                    "encoder": profile.encoder,
                    "audio": profile.audio,
                    "output": profile.output,
                }))
            }
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sc-unit-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn real_basic_ini_profile_imports_and_roundtrips_without_key_mutation() {
        let basic_ini = "\u{feff}[General]\n\
Name=Broadcast Studio\n\
\n\
[Video]\n\
BaseCX=2560\n\
BaseCY=1440\n\
OutputCX=1920\n\
OutputCY=1080\n\
FPSType=0\n\
FPSCommon=60\n\
FPSNum=30\n\
FPSDen=1\n\
ScaleType=lanczos\n\
\n\
[Audio]\n\
SampleRate=48000\n\
ChannelSetup=5.1\n\
\n\
[Output]\n\
Mode=Simple\n\
FilenameFormatting=%CCYY-%MM-%DD %hh-%mm-%ss\n\
\n\
[SimpleOutput]\n\
FilePath=/recordings/studio\n\
VBitrate=6500\n\
StreamEncoder=obs_x264\n\
RecFormat2=mkv\n\
Preset=veryfast\n";

        let profile = parse_profile(basic_ini.as_bytes()).expect("parse real basic.ini");
        assert_eq!(profile.name, "Broadcast Studio");
        assert_eq!(profile.video.width, 2560);
        assert_eq!(profile.video.height, 1440);
        assert_eq!(profile.video.output_width, 1920);
        assert_eq!(profile.video.output_height, 1080);
        assert_eq!(profile.video.frame_rate_numerator, 60);
        assert_eq!(profile.video.frame_rate_denominator, 1);
        assert_eq!(profile.audio.sample_rate_hz, 48000);
        assert_eq!(profile.audio.channels, 6);
        assert_eq!(profile.encoder.video_bitrate_kbps, 6500);
        assert_eq!(
            profile.encoder.rate_control, "",
            "must never invent RateControl: cbr when absent"
        );
        assert_eq!(profile.encoder.codec, "obs_x264");
        assert_eq!(profile.encoder.preset, "veryfast");
        assert_eq!(profile.output.directory, "/recordings/studio");
        assert_eq!(profile.output.file_name, "%CCYY-%MM-%DD %hh-%mm-%ss");
        assert_eq!(profile.output.container, "mkv");

        let exported = to_interchange_profile_json(&profile);
        assert_eq!(exported["General"]["Name"], "Broadcast Studio");
        assert_eq!(exported["Video"]["BaseCX"], 2560);
        assert_eq!(exported["Video"]["BaseCY"], 1440);
        assert_eq!(exported["Video"]["OutputCX"], 1920);
        assert_eq!(exported["Video"]["OutputCY"], 1080);
        assert_eq!(exported["Video"]["FPSCommon"], 60);
        assert_eq!(exported["Video"]["FPSType"], "0");
        assert_eq!(exported["Video"]["ScaleType"], "lanczos");
        assert!(exported["Video"].get("BaseResolutionX").is_none());
        assert_eq!(exported["Audio"]["ChannelSetup"], "5.1");
        assert!(exported["Audio"].get("ChannelCount").is_none());
        assert_eq!(exported["SimpleOutput"]["FilePath"], "/recordings/studio");
        assert!(
            exported["SimpleOutput"].get("RecFilePath").is_none(),
            "must not mutate FilePath to RecFilePath"
        );
        assert!(
            exported["SimpleOutput"].get("RateControl").is_none(),
            "must not invent RateControl"
        );
        assert_eq!(
            exported["Output"]["FilenameFormatting"],
            "%CCYY-%MM-%DD %hh-%mm-%ss"
        );
        assert!(exported["SimpleOutput"].get("FilenameFormatting").is_none());

        let ini_out = to_interchange_profile_ini(&profile);
        assert!(ini_out.contains("BaseCX=2560"), "{ini_out}");
        assert!(ini_out.contains("FilePath=/recordings/studio"), "{ini_out}");
        assert!(!ini_out.contains("RateControl="), "{ini_out}");
        let reparsed = parse_profile(ini_out.as_bytes()).expect("reparse exported ini");
        assert_eq!(reparsed.video, profile.video);
        assert_eq!(reparsed.audio, profile.audio);
        assert_eq!(reparsed.encoder, profile.encoder);
        assert_eq!(reparsed.output, profile.output);

        assert!(parse_profile(b"not json or ini").is_err());
        assert!(parse_profile(b"[Unrelated]\nFoo=Bar\n").is_err());
    }

    #[test]
    fn interchange_scene_roundtrip_preserves_hotkeys_group_items_xshm_and_clut_image_path() {
        let dir = temp_dir("roundtrip");
        let missing_lut = dir.join("missing-grade.cube");
        let raw = json!({
            "name": "Linux Capture",
            "current_scene": "Main",
            "current_program_scene": "Main",
            "scene_order": [{"name": "Main"}],
            "sources": [
                {
                    "id": "scene",
                    "versioned_id": "scene",
                    "name": "Main",
                    "settings": {
                        "items": [
                            {"name": "X11 Screen", "visible": true, "pos": {"x": 0, "y": 0}},
                            {"name": "X11 Screen Two", "visible": true, "pos": {"x": 10, "y": 20}},
                            {"name": "Overlay Group", "visible": true, "pos": {"x": 50, "y": 60}}
                        ]
                    },
                    "filters": [
                        {"name": "SceneCrop", "id": "crop_filter", "enabled": true, "settings": {"left": 4}}
                    ],
                    "hotkeys": {
                        "OBSBasic.SelectScene": [{"key": "OBS_KEY_F1"}]
                    }
                },
                {
                    "id": "xshm_input",
                    "name": "X11 Screen",
                    "settings": {"screen": 0},
                    "filters": [
                        {
                            "name": "Apply LUT",
                            "id": "clut_filter",
                            "enabled": true,
                            "settings": {"image_path": missing_lut.display().to_string()}
                        }
                    ]
                },
                {
                    "id": "xshm_input_v2",
                    "name": "X11 Screen Two",
                    "settings": {"screen": 1}
                },
                {
                    "id": "group",
                    "name": "Overlay Group",
                    "settings": {
                        "items": [
                            {"name": "Group Backdrop", "visible": true, "pos": {"x": 5, "y": 8}}
                        ]
                    }
                },
                {
                    "id": "color_source",
                    "name": "Group Backdrop",
                    "settings": {"color": 4278190080u64, "width": 640, "height": 360}
                }
            ]
        });

        let parsed = parse_collection(raw.to_string().as_bytes()).expect("parse collection");
        let main = parsed.collection.scene("Main").expect("Main scene");
        assert_eq!(main.items[0].kind, "screen");
        assert_eq!(main.items[1].kind, "screen");
        assert_eq!(main.items[2].kind, "group");
        assert_eq!(
            main.items[2].settings["items"][0]["name"], "Group Backdrop",
            "group settings.items must not be stripped"
        );
        assert!(
            parsed
                .collection
                .preserved
                .get("unassigned_sources")
                .is_none(),
            "group children must not be misclassified as unassigned"
        );

        let missing = detect_missing(&parsed.collection, &dir, None);
        assert_eq!(missing.len(), 1, "{missing:?}");
        assert_eq!(missing[0].field, "filters[0].settings.image_path");
        assert_eq!(missing[0].path, missing_lut.display().to_string());

        let exported = to_interchange_json(&parsed.collection);
        let sources = exported["sources"].as_array().unwrap();
        let exported_main = sources
            .iter()
            .find(|s| s["name"] == "Main" && s["id"] == "scene")
            .unwrap();
        assert_eq!(
            exported_main["hotkeys"]["OBSBasic.SelectScene"][0]["key"],
            "OBS_KEY_F1"
        );
        assert_eq!(exported_main["filters"][0]["name"], "SceneCrop");
        let exported_group = sources
            .iter()
            .find(|s| s["name"] == "Overlay Group")
            .unwrap();
        assert_eq!(
            exported_group["settings"]["items"][0]["name"],
            "Group Backdrop"
        );
        assert!(
            sources
                .iter()
                .any(|s| s["name"] == "Group Backdrop" && s["id"] == "color_source"),
            "group child source must survive interchange export"
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unsafe_names_and_export_path_traversal_are_refused() {
        for bad in [
            "../escape",
            "..\\escape",
            "/tmp/evil",
            "nested/name",
            "nested\\name",
            "C:drive",
            ".hidden",
            "trailing.",
            "..",
            ".",
            "bad*name",
        ] {
            assert!(
                file_name(bad).is_err(),
                "expected file_name({bad:?}) to fail"
            );
        }
        assert_eq!(
            file_name("Broadcast Show 1440p").unwrap(),
            "Broadcast Show 1440p"
        );

        let dir = temp_dir("export-guard");
        let col = create(&dir, "Safe").unwrap();
        for bad_path in [
            "../../evil_export.json",
            "sub/../../evil_export.json",
            "..\\..\\evil_export.json",
            "/tmp/foo/../../evil_export.json",
        ] {
            assert!(
                export(&col, Path::new(bad_path), "studio_json").is_err(),
                "export to {bad_path:?} must fail"
            );
            assert!(
                operation(&json!({
                    "action": "export",
                    "directory": dir.display().to_string(),
                    "collection": "Safe",
                    "path": bad_path,
                    "format": "studio_json"
                }))
                .is_err(),
                "operation export to {bad_path:?} must fail"
            );
        }
        assert!(!Path::new("/tmp/evil_export.json").exists());

        // Safe relative path resolves against the caller's working directory,
        // NEVER inside `directory` (`scene-collections/`) or `profiles/`.
        let rel_folder = format!(
            "bloat/tmp/sc-rel-unit-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let rel_path = format!("{rel_folder}/blank_two_export.json");
        let expected_abs = std::env::current_dir().unwrap().join(&rel_path);
        let ok = operation(&json!({
            "action": "export",
            "directory": dir.display().to_string(),
            "collection": "Safe",
            "path": rel_path,
            "format": "studio_json"
        }))
        .expect("relative export resolves outside scene-collections");
        assert!(expected_abs.is_file(), "expected {expected_abs:?} to exist");
        assert_eq!(ok["path"], expected_abs.display().to_string());
        assert!(
            !dir.join("blank_two_export.json").exists() && !dir.join(&rel_path).exists(),
            "relative export must never write inside scene-collections"
        );
        let listed = operation(&json!({
            "action": "list",
            "directory": dir.display().to_string()
        }))
        .unwrap();
        assert_eq!(listed["count"], 1, "list must not be polluted: {listed}");

        // Direct exports into `directory` or `directory/profiles` are refused.
        for forbidden in [
            dir.join("inside_collections.json"),
            profiles_dir(&dir).join("inside_profiles.json"),
        ] {
            assert!(
                operation(&json!({
                    "action": "export",
                    "directory": dir.display().to_string(),
                    "collection": "Safe",
                    "path": forbidden.display().to_string(),
                    "format": "studio_json"
                }))
                .is_err(),
                "export into {forbidden:?} must be refused"
            );
        }

        // When the caller's working directory itself is inside `directory`,
        // relative export paths fall back to `<parent>/exports/` outside `directory`.
        let sub_root = temp_dir("cwd-inside-root");
        let sub_collections = sub_root.join("scene-collections");
        fs::create_dir_all(&sub_collections).unwrap();
        let fallback = resolve_export_path_from(
            Path::new("blank_two_export.json"),
            &sub_collections,
            Some(&sub_collections),
        )
        .expect("fallback outside scene-collections");
        assert!(!fallback.starts_with(&sub_collections), "{fallback:?}");
        assert!(
            fallback.ends_with("exports/blank_two_export.json"),
            "{fallback:?}"
        );

        #[cfg(unix)]
        {
            let work = sub_root.join("work");
            let outside = sub_root.join("outside");
            fs::create_dir_all(&work).unwrap();
            fs::create_dir_all(&outside).unwrap();
            std::os::unix::fs::symlink(&outside, work.join("escape_dir")).unwrap();
            std::os::unix::fs::symlink(
                outside.join("dangling.json"),
                work.join("dangling_link.json"),
            )
            .unwrap();
            std::os::unix::fs::symlink(&sub_collections, work.join("into_collections")).unwrap();
            for sym_rel in [
                "escape_dir/out.json",
                "dangling_link.json",
                "into_collections/pollute.json",
            ] {
                assert!(
                    resolve_export_path_from(Path::new(sym_rel), &work, Some(&sub_collections))
                        .is_err(),
                    "symlink escape {sym_rel:?} must be refused"
                );
            }
        }

        let _ = fs::remove_dir_all(std::env::current_dir().unwrap().join(&rel_folder));
        let _ = fs::remove_dir_all(&sub_root);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn export_and_profiles_export_refuse_silent_overwrite_until_overwrite_true() {
        let root = temp_dir("export-overwrite");
        let col_dir = root.join("scene-collections");
        let out_dir = root.join("out");
        fs::create_dir_all(&col_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let alpha = create(&col_dir, "Alpha").unwrap();
        let beta = create(&col_dir, "Beta").unwrap();
        let prof_a = create_profile(&col_dir, "Profile Alpha").unwrap();
        let mut prof_b = create_profile(&col_dir, "Profile Beta").unwrap();
        prof_b.video.width = 3840;
        prof_b.video.height = 2160;
        write_profile(&col_dir, &prof_b).unwrap();

        // 1. Direct library `export` and `export_profile` refuse silent overwrite.
        let lib_col_out = out_dir.join("lib_col.json");
        export(&alpha, &lib_col_out, "studio_json").expect("initial collection export");
        let err = export(&beta, &lib_col_out, "studio_json").unwrap_err();
        assert!(err.contains("already exists"), "{err}");
        assert_eq!(read_collection(&lib_col_out).unwrap().name, "Alpha");
        export_with_overwrite(&beta, &lib_col_out, "studio_json", true)
            .expect("explicit overwrite succeeds");
        assert_eq!(read_collection(&lib_col_out).unwrap().name, "Beta");

        let lib_prof_out = out_dir.join("lib_prof.json");
        export_profile(&prof_a, &lib_prof_out, "studio_json").expect("initial profile export");
        let err = export_profile(&prof_b, &lib_prof_out, "studio_json").unwrap_err();
        assert!(err.contains("already exists"), "{err}");
        assert_eq!(read_profile(&lib_prof_out).unwrap().name, "Profile Alpha");
        export_profile_with_overwrite(&prof_b, &lib_prof_out, "studio_json", true)
            .expect("explicit profile overwrite succeeds");
        assert_eq!(read_profile(&lib_prof_out).unwrap().name, "Profile Beta");

        // 2. `operation` JSON entry point for `export` and `profiles_export`.
        let op_col_out = out_dir.join("op_col.json");
        let col_dir_str = col_dir.display().to_string();
        operation(&json!({
            "action": "export",
            "directory": col_dir_str,
            "collection": "Alpha",
            "path": op_col_out.display().to_string(),
            "format": "studio_json"
        }))
        .expect("first operation export");
        let before_bytes = fs::read(&op_col_out).unwrap();
        for refused in [
            json!({
                "action": "export",
                "directory": col_dir_str,
                "collection": "Beta",
                "path": op_col_out.display().to_string(),
                "format": "studio_json"
            }),
            json!({
                "action": "export",
                "directory": col_dir_str,
                "collection": "Beta",
                "path": op_col_out.display().to_string(),
                "format": "studio_json",
                "overwrite": false
            }),
            json!({
                "action": "export",
                "directory": col_dir_str,
                "collection": "Beta",
                "path": op_col_out.display().to_string(),
                "format": "studio_json",
                "overwrite": "yes"
            }),
        ] {
            assert!(
                operation(&refused).is_err(),
                "expected refusal for {refused}"
            );
            assert_eq!(fs::read(&op_col_out).unwrap(), before_bytes);
        }
        operation(&json!({
            "action": "export",
            "directory": col_dir_str,
            "collection": "Beta",
            "path": op_col_out.display().to_string(),
            "format": "studio_json",
            "overwrite": true
        }))
        .expect("operation export with overwrite: true");
        assert_eq!(read_collection(&op_col_out).unwrap().name, "Beta");

        let op_prof_out = out_dir.join("op_prof.json");
        operation(&json!({
            "action": "profiles_export",
            "directory": col_dir_str,
            "profile": "Profile Alpha",
            "path": op_prof_out.display().to_string(),
            "format": "studio_json"
        }))
        .expect("first profiles_export");
        let before_prof = fs::read(&op_prof_out).unwrap();
        for refused in [
            json!({
                "action": "profiles_export",
                "directory": col_dir_str,
                "profile": "Profile Beta",
                "path": op_prof_out.display().to_string(),
                "format": "studio_json"
            }),
            json!({
                "action": "profiles_export",
                "directory": col_dir_str,
                "profile": "Profile Beta",
                "path": op_prof_out.display().to_string(),
                "format": "studio_json",
                "overwrite": false
            }),
            json!({
                "action": "profiles_export",
                "directory": col_dir_str,
                "profile": "Profile Beta",
                "path": op_prof_out.display().to_string(),
                "format": "studio_json",
                "overwrite": 1
            }),
        ] {
            assert!(
                operation(&refused).is_err(),
                "expected refusal for {refused}"
            );
            assert_eq!(fs::read(&op_prof_out).unwrap(), before_prof);
        }
        operation(&json!({
            "action": "profiles_export",
            "directory": col_dir_str,
            "profile": "Profile Beta",
            "path": op_prof_out.display().to_string(),
            "format": "studio_json",
            "overwrite": true
        }))
        .expect("profiles_export with overwrite: true");
        assert_eq!(read_profile(&op_prof_out).unwrap().name, "Profile Beta");

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn delete_refuses_active_and_last_and_archives_non_active_safely() {
        let dir = temp_dir("delete-archive");
        create(&dir, "Primary").unwrap();
        // Last remaining collection refused.
        let last_err = remove_checked(&dir, "Primary", None).unwrap_err();
        assert!(last_err.contains("last remaining"), "{last_err}");
        assert!(dir.join("Primary.json").is_file());

        // Add second collection; deleting the active one is still refused.
        create(&dir, "Backup A1").unwrap();
        let active_err = remove_checked(&dir, "Primary", Some("Primary")).unwrap_err();
        assert!(active_err.contains("active collection"), "{active_err}");
        assert!(dir.join("Primary.json").is_file());

        // Deleting non-active collection moves it to archive with R21/R22-compliant name.
        let (_orig, archived) = remove_checked(&dir, "Backup A1", Some("Primary")).unwrap();
        assert!(!dir.join("Backup A1.json").exists());
        assert!(archived.is_file());
        let fname = archived.file_name().unwrap().to_str().unwrap();
        assert!(
            fname.starts_with("Disc-Library__Scene-Collection-"),
            "{fname}"
        );
        assert!(fname.ends_with("Z.json"), "{fname}");
        assert!(
            !fname.to_ascii_lowercase().contains("a1"),
            "R21 ban violated: {fname}"
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn strict_validation_rejects_null_blank_action_directory_and_cross_action_fields() {
        let dir = temp_dir("strict-val");
        let dir_str = dir.display().to_string();
        for bad_req in [
            json!({"action": null, "directory": dir_str}),
            json!({"action": "", "directory": dir_str}),
            json!({"action": "   ", "directory": dir_str}),
            json!({"action": "list", "directory": null}),
            json!({"action": "list", "directory": ""}),
            json!({"action": "list", "directory": "   "}),
            json!({"action": "list", "directory": 42}),
            json!({"action": "list", "directory": dir_str, "path": "/tmp/x"}),
            json!({"action": "show", "directory": dir_str, "collection": "A", "overwrite": true}),
            json!({"action": "delete", "directory": dir_str, "collection": "A", "new_name": "B"}),
            json!({"action": "profiles_list", "directory": dir_str, "profile": "P"}),
        ] {
            assert!(
                operation(&bad_req).is_err(),
                "expected failure for {bad_req}"
            );
        }
        for bad_def in [
            json!({"bogus": 1}),
            json!({"overwrite": "yes"}),
            json!({"directory": 5}),
            json!({"directory": ""}),
            json!({"format": "xml"}),
            json!({"path": "/tmp/x"}),
        ] {
            let map = bad_def.as_object().unwrap();
            assert!(
                validate_saved_defaults(map).is_err(),
                "expected saved default rejection for {bad_def}"
            );
        }
        assert!(validate_saved_defaults(
            json!({"format": "interchange_json", "overwrite": true})
                .as_object()
                .unwrap()
        )
        .is_ok());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn network_stream_source_is_studio_kind_and_roundtrips() {
        assert!(STUDIO_SOURCE_KINDS.contains(&"network_stream"));
        assert!(STUDIO_SOURCE_KINDS.contains(&"browser"));
        assert!(STUDIO_SOURCE_KINDS.contains(&"web_page"));
        let doc = json!({
            "name": "Live Feeds",
            "current_program_scene": "Main",
            "scene_order": [{"name": "Main"}],
            "sources": [
                {
                    "id": "scene",
                    "name": "Main",
                    "settings": {
                        "items": [
                            {"name": "HLS Feed", "visible": true, "pos": {"x": 0, "y": 0}},
                            {"name": "Alert Overlay", "visible": true, "pos": {"x": 10, "y": 20}}
                        ]
                    }
                },
                {
                    "id": "network_stream",
                    "name": "HLS Feed",
                    "settings": {"url": "https://example.invalid/live/index.m3u8"}
                },
                {
                    "id": "browser_source",
                    "name": "Alert Overlay",
                    "versioned_id": "browser_source",
                    "settings": {"url": "https://example.invalid?overlay=1", "width": 800, "height": 200}
                }
            ]
        });
        let parsed = parse_collection(doc.to_string().as_bytes()).unwrap();
        let item = &parsed.collection.scenes[0].items[0];
        assert_eq!(item.kind, "network_stream");
        assert_eq!(
            item.settings.get("url").and_then(Value::as_str),
            Some("https://example.invalid/live/index.m3u8")
        );
        let browser_item = &parsed.collection.scenes[0].items[1];
        assert_eq!(browser_item.kind, "browser");
        assert_eq!(browser_item.source_id.as_deref(), Some("browser_source"));
        assert_eq!(
            browser_item.settings.get("url").and_then(Value::as_str),
            Some("https://example.invalid?overlay=1")
        );
        let exported = to_interchange_json(&parsed.collection);
        let reparsed = parse_collection(exported.to_string().as_bytes()).unwrap();
        assert_eq!(
            reparsed.collection.scenes[0].items[0].kind,
            "network_stream"
        );
        assert_eq!(reparsed.collection.scenes[0].items[1].kind, "browser");
        assert_eq!(
            reparsed.collection.scenes[0].items[1].source_id.as_deref(),
            Some("browser_source")
        );
    }

    #[cfg(unix)]
    #[test]
    fn find_by_name_terminates_cleanly_on_cyclic_directory_symlink() {
        let root = temp_dir("cyclic-symlink");
        let sub = root.join("nested");
        fs::create_dir_all(&sub).unwrap();
        let target_file = sub.join("clip.mp4");
        fs::write(&target_file, b"media").unwrap();
        std::os::unix::fs::symlink(&root, sub.join("loop_back")).unwrap();

        let found = find_by_name(&root, "/old/path/clip.mp4");
        assert_eq!(found, Some(target_file.display().to_string()));
        assert_eq!(find_by_name(&root, "/old/path/missing.mp4"), None);

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn neutral_format_identifiers_and_legacy_aliases_work_without_leaking_prohibited_tokens() {
        assert_eq!(EXPORT_FORMATS, ["studio_json", "interchange_json"]);
        let root = temp_dir("neutral-formats");
        let col_dir = root.join("scene-collections");
        let col = create(&col_dir, "Studio Show").unwrap();
        let prof = create_profile(&col_dir, "Studio Profile").unwrap();

        let studio_col_out = root.join("studio-col.json");
        let studio_receipt = export(&col, &studio_col_out, "studio_json").unwrap();
        assert_eq!(studio_receipt.format, "disc-library.scene-collection");

        let interchange_col_out = root.join("interchange-col.json");
        let interchange_receipt = export(&col, &interchange_col_out, "interchange_json").unwrap();
        assert_eq!(interchange_receipt.format, "interchange.scene-collection");
        let parsed = parse_collection(&fs::read(&interchange_col_out).unwrap()).unwrap();
        assert_eq!(parsed.format, "interchange.scene-collection");

        let interchange_prof_out = root.join("interchange-prof.json");
        let prof_receipt =
            export_profile(&prof, &interchange_prof_out, "interchange_json").unwrap();
        assert_eq!(prof_receipt.format, "interchange.profile");

        // Bounded legacy aliases remain accepted on input without emitting
        // obsolete tokens in receipts or error messages.
        let legacy_studio_out = root.join("legacy-studio.json");
        let legacy_studio = export(&col, &legacy_studio_out, "native").unwrap();
        assert_eq!(legacy_studio.format, "disc-library.scene-collection");

        let legacy_interchange_out = root.join("legacy-interchange.json");
        let legacy_interchange = export(&col, &legacy_interchange_out, "obs_json").unwrap();
        assert_eq!(legacy_interchange.format, "interchange.scene-collection");

        assert!(validate_saved_defaults(
            json!({"format": "interchange_json", "export_format": "studio_json"})
                .as_object()
                .unwrap()
        )
        .is_ok());
        assert!(validate_saved_defaults(
            json!({"format": "obs_json", "export_format": "native"})
                .as_object()
                .unwrap()
        )
        .is_ok());

        let err = export(&col, &root.join("bad.json"), "xml").unwrap_err();
        assert!(
            err.contains("studio_json")
                && err.contains("interchange_json")
                && !err.contains("obs_json")
                && !err.contains("native"),
            "unexpected error wording: {err}"
        );

        fs::remove_dir_all(&root).unwrap();
    }
}
