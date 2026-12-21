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
//! extension: a document carrying this product's `format` marker is a native
//! document, a document whose `sources` object carries scene and source-type
//! identifiers is a foreign scene collection, and a document carrying
//! `Video`, `Audio` or `Output` blocks is a foreign profile. Anything else is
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

type R<T> = Result<T, String>;

/// The marker a native document carries.
pub const NATIVE_FORMAT: &str = "disc-library.scene-collection";
/// The marker a native profile document carries.
pub const PROFILE_FORMAT: &str = "disc-library.profile";
/// The compatibility format a foreign studio application writes its scene
/// collections in.
pub const OBS_FORMAT: &str = "obs-studio.scene-collection";
/// The compatibility format a foreign studio application writes its profiles
/// in.
pub const OBS_PROFILE_FORMAT: &str = "obs-studio.profile";
/// The document version every document written from this module carries.
pub const DOCUMENT_VERSION: u32 = 1;
/// The folder, relative to a data directory, that holds collection documents.
pub const COLLECTIONS_FOLDER: &str = "scene-collections";
/// The two export formats an export can be written in.
pub const EXPORT_FORMATS: [&str; 2] = ["native", "obs_json"];

/// The source kinds this product's studio layers carry.
pub const STUDIO_SOURCE_KINDS: [&str; 8] = [
    "screen",
    "window",
    "camera",
    "microphone",
    "media",
    "sdi",
    "color",
    "srt",
];

/// The kind a source is recorded under when the document's source type has no
/// counterpart among [`STUDIO_SOURCE_KINDS`]. The original source type stays
/// recorded in [`Item::source_id`], so nothing is lost and nothing is silently
/// dropped.
pub const UNRECORDED_KIND: &str = "unrecorded";

/// The source settings keys that name a file this product reads.
const PATH_KEYS: [&str; 13] = [
    "file",
    "local_file",
    "image_file",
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
const SCENE_KEYS: [&str; 6] = ["name", "id", "settings", "items", "filters", "hotkeys"];
/// The source types a foreign scene collection names, mapped onto the source
/// kinds this product's studio layers carry.
const SOURCE_TYPE_KINDS: [(&str, &str); 29] = [
    ("monitor_capture", "screen"),
    ("display_capture", "screen"),
    ("screen_capture", "screen"),
    ("pipewire-screen-capture-source", "screen"),
    ("kwin-screen-capture", "screen"),
    ("window_capture", "window"),
    ("xcomposite_input", "window"),
    ("game_capture", "window"),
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
    ("image_source", "media"),
    ("color_source", "color"),
    ("color_source_v3", "color"),
    ("scene", "scene"),
];

/// The source type written back for a source kind that has no recorded
/// original. A kind with no entry here keeps its own name, which round-trips.
const OBS_IDS_FOR_KIND: [(&str, &str); 8] = [
    ("screen", "monitor_capture"),
    ("window", "window_capture"),
    ("camera", "video_capture_device"),
    ("microphone", "audio_input_capture"),
    ("media", "ffmpeg_source"),
    ("color", "color_source"),
    ("sdi", "sdi_capture"),
    ("srt", "srt_stream"),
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
pub fn file_name(name: &str) -> R<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("A collection name is required".to_owned());
    }
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        out.push(if matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
            '_'
        } else {
            ch
        });
    }
    let cleaned = out.trim_matches('.').to_owned();
    if cleaned.is_empty() || cleaned == "." {
        return Err(format!("The collection name '{name}' names no file"));
    }
    Ok(cleaned)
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
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("The folder '{}' cannot be created: {e}", parent.display()))?;
        }
    }
    let unique = format!(
        "{}.{}.{}.tmp",
        path.file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("document"),
        std::process::id(),
        COUNTER.with(|counter| {
            let mut value = counter.borrow_mut();
            *value += 1;
            *value
        })
    );
    let tmp = path.with_file_name(unique);
    fs::write(&tmp, text)
        .map_err(|e| format!("'{}' cannot be written: {e}", tmp.display()))?;
    let file = fs::File::open(&tmp).map_err(|e| format!("'{}' cannot be opened: {e}", tmp.display()))?;
    file.sync_all()
        .map_err(|e| format!("'{}' cannot be flushed: {e}", tmp.display()))?;
    drop(file);
    fs::rename(&tmp, path)
        .map_err(|e| format!("'{}' cannot replace '{}': {e}", tmp.display(), path.display()))
}

thread_local! {
    static COUNTER: std::cell::RefCell<u64> = const { std::cell::RefCell::new(0) };
}

/// The SHA-256 of the bytes a document was written with.
pub fn digest(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(bytes);
    hash.finish_hex()
}

/// A SHA-256 accumulator, so a digest needs no external program.
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    filled: usize,
    length: u64,
}

const ROUND_CONSTANTS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0; 64],
            filled: 0,
            length: 0,
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        self.length += bytes.len() as u64;
        let mut offset = 0;
        if self.filled > 0 {
            let take = (64 - self.filled).min(bytes.len());
            self.buffer[self.filled..self.filled + take].copy_from_slice(&bytes[..take]);
            self.filled += take;
            offset = take;
            if self.filled == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.filled = 0;
            }
        }
        while offset + 64 <= bytes.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&bytes[offset..offset + 64]);
            self.compress(&block);
            offset += 64;
        }
        if offset < bytes.len() {
            self.buffer[..bytes.len() - offset].copy_from_slice(&bytes[offset..]);
            self.filled = bytes.len() - offset;
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut schedule = [0u32; 64];
        for index in 0..16 {
            schedule[index] = u32::from_be_bytes([
                block[index * 4],
                block[index * 4 + 1],
                block[index * 4 + 2],
                block[index * 4 + 3],
            ]);
        }
        for index in 16..64 {
            let s0 = schedule[index - 15].rotate_right(7)
                ^ schedule[index - 15].rotate_right(18)
                ^ (schedule[index - 15] >> 3);
            let s1 = schedule[index - 2].rotate_right(17)
                ^ schedule[index - 2].rotate_right(19)
                ^ (schedule[index - 2] >> 10);
            schedule[index] = schedule[index - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[index - 7])
                .wrapping_add(s1);
        }
        let mut h = self.state;
        for index in 0..64 {
            let s1 = h[4].rotate_right(6) ^ h[4].rotate_right(11) ^ h[4].rotate_right(25);
            let ch = (h[4] & h[5]) ^ ((!h[4]) & h[6]);
            let temp1 = h[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(ROUND_CONSTANTS[index])
                .wrapping_add(schedule[index]);
            let s0 = h[0].rotate_right(2) ^ h[0].rotate_right(13) ^ h[0].rotate_right(22);
            let maj = (h[0] & h[1]) ^ (h[0] & h[2]) ^ (h[1] & h[2]);
            let temp2 = s0.wrapping_add(maj);
            h[7] = h[6];
            h[6] = h[5];
            h[5] = h[4];
            h[4] = h[3].wrapping_add(temp1);
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[0];
            h[0] = temp1.wrapping_add(temp2);
        }
        for slot in h.iter_mut().zip(self.state.iter_mut()) {
            *slot.1 = slot.1.wrapping_add(*slot.0);
        }
    }

    fn finish_hex(mut self) -> String {
        let bit_length = self.length.wrapping_mul(8);
        let pad = if self.filled < 56 {
            56 - self.filled
        } else {
            120 - self.filled
        };
        let mut tail = vec![0u8; pad + 8];
        tail[0] = 0x80;
        tail[pad..].copy_from_slice(&bit_length.to_be_bytes());
        self.update(&tail);
        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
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
            NATIVE_FORMAT => Ok(NATIVE_FORMAT),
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
        return Ok(OBS_FORMAT);
    }
    if object
        .get("scene_order")
        .map(Value::is_array)
        .unwrap_or(false)
    {
        return Ok(OBS_FORMAT);
    }
    if ["Video", "Audio", "Output", "SimpleOutput"]
        .iter()
        .any(|key| object.get(*key).map(Value::is_object).unwrap_or(false))
    {
        return Ok(OBS_PROFILE_FORMAT);
    }
    Err(
        "The document carries neither a scene collection nor a profile: it names no format, no \
         sources and no picture, audio or output block"
            .to_owned(),
    )
}

/// Read a document and convert it into a collection, deciding the format from
/// its content.
pub fn parse_collection(bytes: &[u8]) -> R<Parsed> {
    let document: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("The document is not valid JSON: {e}"))?;
    let format = detect_format(&document)?;
    match format {
        NATIVE_FORMAT => {
            let collection: Collection = serde_json::from_value(document)
                .map_err(|e| format!("The native scene collection cannot be read: {e}"))?;
            Ok(Parsed {
                format: NATIVE_FORMAT.to_owned(),
                collection,
            })
        }
        PROFILE_FORMAT => Err(
            "The document is a profile, not a scene collection; read it as a profile".to_owned(),
        ),
        OBS_FORMAT => Ok(Parsed {
            format: OBS_FORMAT.to_owned(),
            collection: from_obs_scene(&document)?,
        }),
        _ => unreachable!("the profile format is refused above"),
    }
}

/// Read a document as a profile, deciding the format from its content.
pub fn parse_profile(bytes: &[u8]) -> R<Profile> {
    let document: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("The document is not valid JSON: {e}"))?;
    let format = detect_format(&document)?;
    match format {
        PROFILE_FORMAT => {
            let profile: Profile = serde_json::from_value(document)
                .map_err(|e| format!("The native profile cannot be read: {e}"))?;
            if profile.name.trim().is_empty() {
                return Err("The native profile names no profile".to_owned());
            }
            Ok(profile)
        }
        OBS_PROFILE_FORMAT => Ok(from_obs_profile(&document)),
        _ => Err(format!(
            "The document is a scene collection in the '{format}' format, not a profile"
        )),
    }
}

/// Read a document of either kind and say what it is.
pub fn read_document(bytes: &[u8]) -> R<Document> {
    let document: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("The document is not valid JSON: {e}"))?;
    let format = detect_format(&document)?;
    match format {
        NATIVE_FORMAT => {
            let collection: Collection = serde_json::from_value(document)
                .map_err(|e| format!("The native scene collection cannot be read: {e}"))?;
            Ok(Document::Collection(Parsed {
                format: NATIVE_FORMAT.to_owned(),
                collection,
            }))
        }
        PROFILE_FORMAT => Ok(Document::Profile(parse_profile(bytes)?)),
        OBS_FORMAT => Ok(Document::Collection(Parsed {
            format: OBS_FORMAT.to_owned(),
            collection: from_obs_scene(&document)?,
        })),
        _ => Ok(Document::Profile(from_obs_profile(&document))),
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
// The foreign scene collection format
// ---------------------------------------------------------------------------

/// Convert a foreign scene collection document into a collection.
fn from_obs_scene(document: &Value) -> R<Collection> {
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
                .ok_or_else(|| "A source entry in the scene collection carries no name".to_owned())?;
            entries.push((name.to_owned(), entry.clone()));
        }
    } else if let Some(map) = sources_value.as_object() {
        for (key, entry) in map {
            if !entry.is_object() {
                return Err(format!("The source entry '{key}' in the scene collection is not an object"));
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
        matches!(
            entry.get("id").and_then(Value::as_str),
            Some("scene")
        ) || matches!(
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
        let items_value = entry
            .get("items")
            .or_else(|| entry.get("settings").and_then(|settings| settings.get("items")));
        if let Some(items_value) = items_value {
            let items = items_value.as_array().ok_or_else(|| {
                format!("The scene '{scene_name}' has an items field that is not a list")
            })?;
            for raw_item in items {
                let item_name = raw_item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("The scene '{scene_name}' names an item without a name"))?;
                referenced
                    .entry(item_name.to_owned())
                    .or_default()
                    .push(scene_name.clone());
                let mut converted = match entry_for(item_name) {
                    Some(source) => from_obs_item(item_name, source)?,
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
                overlay_obs_item(&mut converted, raw_item);
                scene.items.push(converted);
            }
        }
        collection.scenes.push(scene);
    }

    // Sources the document holds outside every scene are kept and reported,
    // never dropped.
    for (key, entry) in &entries {
        if is_scene(entry) {
            continue;
        }
        if referenced.contains_key(key) {
            continue;
        }
        let converted = from_obs_item(key, entry)?;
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
const OBS_ITEM_KEYS: [&str; 15] = [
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

/// Convert one foreign source entry into a source.
fn from_obs_item(name: &str, entry: &Value) -> R<Item> {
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
        visible: entry.get("visible").and_then(Value::as_bool).unwrap_or(true),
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
    item.size = [
        number(entry.get("width")),
        number(entry.get("height")),
    ];
    item.rotation = number(entry.get("rotation").or_else(|| entry.get("rot")));
    item.opacity = entry
        .get("opacity")
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    item.crop = Crop {
        top: pixels(entry.get("crop_top")),
        right: pixels(entry.get("crop_right")),
        bottom: pixels(entry.get("crop_bottom")),
        left: pixels(entry.get("crop_left")),
    };
    if let Some(settings) = entry.get("settings").and_then(Value::as_object) {
        let mut settings = settings.clone();
        settings.remove("items");
        item.settings = settings;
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
                enabled: filter.get("enabled").and_then(Value::as_bool).unwrap_or(true),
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
fn overlay_obs_item(item: &mut Item, raw: &Value) {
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
        if [
            "crop_top",
            "crop_right",
            "crop_bottom",
            "crop_left",
        ]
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
    item.item_preserved = without(raw, &OBS_ITEM_KEYS);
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
    value.as_str().and_then(|text| text.trim().parse::<f64>().ok())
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
                let keys = entry
                    .get("key")
                    .map(hotkey_strings)
                    .unwrap_or_default();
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

/// Convert a foreign profile document into a profile.
fn from_obs_profile(document: &Value) -> Profile {
    let object = document.as_object().cloned().unwrap_or_default();
    let mut profile = Profile {
        name: object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .unwrap_or("Unnamed")
            .to_owned(),
        ..Default::default()
    };
    if let Some(video) = object.get("Video").and_then(Value::as_object) {
        profile.video.width = pixels(video.get("BaseResolutionX"));
        profile.video.height = pixels(video.get("BaseResolutionY"));
        let (numerator, denominator) = parse_profile_frame_rate(video);
        profile.video.frame_rate_numerator = numerator;
        profile.video.frame_rate_denominator = denominator.max(1);
    }
    if let Some(audio) = object.get("Audio").and_then(Value::as_object) {
        profile.audio.sample_rate_hz = pixels(audio.get("SampleRate"));
        profile.audio.channels = pixels(audio.get("ChannelCount"));
        profile.audio.tracks = parse_profile_tracks(audio);
    }

    let known_video = ["BaseResolutionX", "BaseResolutionY", "FPSCommon", "FPSNum", "FPSDen"];
    let known_audio = ["SampleRate", "ChannelCount", "Tracks"];
    let known_output = [
        "VBitrate",
        "EncoderId",
        "Encoder",
        "RateControl",
        "RateControlMode",
        "Preset",
        "Preset2",
        "Profile",
        "FilenameFormatting",
        "RecFilePath",
        "RecFileName",
        "FilePath",
        "RecordingFormat",
        "Format",
    ];

    for (block, known) in [
        ("Video", &known_video[..]),
        ("Audio", &known_audio[..]),
        ("SimpleOutput", &known_output[..]),
        ("Output", &known_output[..]),
    ] {
        let Some(entries) = object.get(block).and_then(Value::as_object) else {
            continue;
        };
        for (key, value) in entries {
            let consumed = known.contains(&key.as_str())
                || (block == "Audio" && is_track_key(key));
            if !consumed {
                profile.preserved.insert(format!("{block}.{key}"), value.clone());
            }
        }
    }

    for block in ["SimpleOutput", "Output"] {
        let Some(entries) = object.get(block).and_then(Value::as_object) else {
            continue;
        };
        if profile.encoder.video_bitrate_kbps == 0 {
            if let Some(bitrate) = value_u64(entries.get("VBitrate")) {
                if bitrate > 0 {
                    profile.encoder.video_bitrate_kbps = bitrate;
                    if profile.encoder.rate_control.is_empty() {
                        profile.encoder.rate_control = "cbr".to_owned();
                    }
                }
            }
        }
        if profile.encoder.codec.is_empty() {
            if let Some(codec) = entries
                .get("EncoderId")
                .or_else(|| entries.get("Encoder"))
                .and_then(Value::as_str)
            {
                profile.encoder.codec = codec.to_owned();
            }
        }
        if profile.encoder.rate_control.is_empty() {
            if let Some(mode) = entries
                .get("RateControlMode")
                .or_else(|| entries.get("RateControl"))
                .and_then(Value::as_str)
            {
                profile.encoder.rate_control = mode.to_owned();
            }
        }
        if profile.encoder.preset.is_empty() {
            if let Some(preset) = entries
                .get("Preset")
                .or_else(|| entries.get("Preset2"))
                .and_then(Value::as_str)
            {
                profile.encoder.preset = preset.to_owned();
            }
        }
        if profile.encoder.profile.is_empty() {
            if let Some(selected) = entries.get("Profile").and_then(Value::as_str) {
                profile.encoder.profile = selected.to_owned();
            }
        }
        if profile.output.file_name.is_empty() {
            if let Some(pattern) = entries
                .get("FilenameFormatting")
                .and_then(Value::as_str)
                .or_else(|| entries.get("RecFileName").and_then(Value::as_str))
            {
                profile.output.file_name = pattern.to_owned();
            }
        }
        if profile.output.directory.is_empty() {
            if let Some(directory) = entries
                .get("RecFilePath")
                .and_then(Value::as_str)
                .or_else(|| entries.get("FilePath").and_then(Value::as_str))
            {
                profile.output.directory = directory.to_owned();
            }
        }
        if profile.output.container.is_empty() {
            if let Some(container) = entries
                .get("RecordingFormat")
                .and_then(Value::as_str)
                .or_else(|| entries.get("Format").and_then(Value::as_str))
            {
                profile.output.container = container.to_owned();
            }
        }
    }

    for (key, value) in &object {
        if matches!(
            key.as_str(),
            "name" | "Video" | "Audio" | "SimpleOutput" | "Output"
        ) {
            continue;
        }
        profile.preserved.insert(key.clone(), value.clone());
    }
    profile
}

fn parse_profile_frame_rate(video: &Map<String, Value>) -> (u32, u32) {
    let numerator = value_u32(video.get("FPSNum"));
    let denominator = value_u32(video.get("FPSDen"));
    if let Some(numerator) = numerator.filter(|value| *value > 0) {
        return (numerator, denominator.filter(|value| *value > 0).unwrap_or(1));
    }
    if let Some(common) = video.get("FPSCommon") {
        if let Some(number) = value_u32(Some(common)) {
            if number > 0 {
                return (number, 1);
            }
        }
        if let Some(text) = common.as_str() {
            if let Some((num, den)) = text.trim().split_once('/') {
                let num = num.trim().parse::<u32>().unwrap_or(0);
                let den = den.trim().parse::<u32>().unwrap_or(1).max(1);
                if num > 0 {
                    return (num, den);
                }
            }
        }
    }
    (0, 1)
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

/// The text of a native scene collection document.
pub fn to_native(collection: &Collection) -> String {
    let mut document = serde_json::to_value(collection).unwrap_or_else(|_| json!({}));
    if let Some(object) = document.as_object_mut() {
        object.insert("format".to_owned(), json!(NATIVE_FORMAT));
        object.insert("version".to_owned(), json!(DOCUMENT_VERSION));
    }
    format!("{}\n", document)
}

/// The text of a native profile document.
pub fn to_native_profile(profile: &Profile) -> String {
    let mut document = serde_json::to_value(profile).unwrap_or_else(|_| json!({}));
    if let Some(object) = document.as_object_mut() {
        object.insert("format".to_owned(), json!(PROFILE_FORMAT));
        object.insert("version".to_owned(), json!(DOCUMENT_VERSION));
    }
    format!("{}\n", document)
}

/// A foreign scene collection document built from a collection.
///
/// The document uses the scene-collection layout: a top-level `sources` list
/// carries one entry per scene (with the scene's items in its settings) and
/// one entry per source, while each scene item carries its own transform,
/// visibility, crop and preserved item fields.
pub fn to_obs(collection: &Collection) -> Value {
    let mut sources_out: Vec<Value> = Vec::new();
    let mut emitted_sources: Vec<String> = Vec::new();
    let scene_names: Vec<String> = collection
        .scenes
        .iter()
        .map(|scene| scene.name.clone())
        .collect();

    for scene in &collection.scenes {
        let items: Vec<Value> = scene
            .items
            .iter()
            .map(item_to_obs_item)
            .collect();
        let mut settings = Map::new();
        for (key, value) in &scene.preserved_settings {
            settings.insert(key.clone(), value.clone());
        }
        settings.insert("items".to_owned(), Value::Array(items));
        let mut entry = Map::new();
        entry.insert("name".to_owned(), json!(scene.name));
        entry.insert("id".to_owned(), json!("scene"));
        entry.insert("settings".to_owned(), Value::Object(settings));
        entry.insert("filters".to_owned(), Value::Array(Vec::new()));
        entry.insert("hotkeys".to_owned(), Value::Object(Map::new()));
        merge(&mut entry, &scene.preserved);
        sources_out.push(Value::Object(entry));
    }

    for (_scene, item) in collection.sources() {
        if item.kind == "scene" && scene_names.iter().any(|name| name == &item.name) {
            continue;
        }
        if emitted_sources
            .iter()
            .any(|name| name == &item.name)
        {
            continue;
        }
        if scene_names
            .iter()
            .any(|name| name == &item.name)
        {
            continue;
        }
        emitted_sources.push(item.name.clone());
        sources_out.push(Value::Object(item_to_obs_source(item)));
    }

    if let Some(raw) = collection.preserved.get("unassigned_sources") {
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
    preserved.remove("unassigned_sources");
    merge(&mut document, &preserved);
    Value::Object(document)
}

/// One scene item entry built from a source.
fn item_to_obs_item(item: &Item) -> Value {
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
fn item_to_obs_source(item: &Item) -> Map<String, Value> {
    let mut entry = Map::new();
    let id = item
        .source_id
        .clone()
        .or_else(|| {
            OBS_IDS_FOR_KIND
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
            Value::Array(
                item.hotkeys
                    .iter()
                    .map(|key| json!({"key": key}))
                    .collect(),
            ),
        );
    }
    entry
}

/// A foreign profile document built from a profile.
pub fn to_obs_profile(profile: &Profile) -> Value {
    let mut video = Map::new();
    let mut audio = Map::new();
    let mut simple = Map::new();
    let mut output = Map::new();
    let mut document = Map::new();

    for (key, value) in &profile.preserved {
        let mut placed = false;
        if let Some((block, remainder)) = key.split_once('.') {
            let target = match block {
                "Video" => Some(&mut video),
                "Audio" => Some(&mut audio),
                "SimpleOutput" => Some(&mut simple),
                "Output" => Some(&mut output),
                _ => None,
            };
            if let Some(target) = target {
                target.insert(remainder.to_owned(), value.clone());
                placed = true;
            }
        }
        if !placed {
            document.insert(key.clone(), value.clone());
        }
    }

    video.insert("BaseResolutionX".to_owned(), json!(profile.video.width));
    video.insert("BaseResolutionY".to_owned(), json!(profile.video.height));
    if profile.video.frame_rate_numerator > 0 {
        let numerator = profile.video.frame_rate_numerator;
        let denominator = profile.video.frame_rate_denominator.max(1);
        video.insert("FPSNum".to_owned(), json!(numerator));
        video.insert("FPSDen".to_owned(), json!(denominator));
        video.insert(
            "FPSCommon".to_owned(),
            if denominator == 1 {
                json!(numerator)
            } else {
                json!(format!("{numerator}/{denominator}"))
            },
        );
    }

    audio.insert("SampleRate".to_owned(), json!(profile.audio.sample_rate_hz));
    audio.insert("ChannelCount".to_owned(), json!(profile.audio.channels));
    let mut tracks = profile.audio.tracks.clone();
    tracks.sort_unstable();
    tracks.dedup();
    for track in &tracks {
        if *track > 0 {
            audio.insert(format!("Track{track}"), json!(true));
        }
    }

    if !profile.encoder.codec.is_empty() {
        simple.insert("EncoderId".to_owned(), json!(profile.encoder.codec));
    }
    if !profile.encoder.rate_control.is_empty() {
        simple.insert("RateControl".to_owned(), json!(profile.encoder.rate_control));
    }
    if profile.encoder.video_bitrate_kbps > 0 {
        simple.insert("VBitrate".to_owned(), json!(profile.encoder.video_bitrate_kbps));
    }
    if !profile.encoder.preset.is_empty() {
        simple.insert("Preset".to_owned(), json!(profile.encoder.preset));
    }
    if !profile.encoder.profile.is_empty() {
        simple.insert("Profile".to_owned(), json!(profile.encoder.profile));
    }
    if !profile.output.file_name.is_empty() {
        simple.insert("FilenameFormatting".to_owned(), json!(profile.output.file_name));
    }
    if !profile.output.directory.is_empty() {
        simple.insert("RecFilePath".to_owned(), json!(profile.output.directory));
    }
    if !profile.output.container.is_empty() {
        simple.insert("RecordingFormat".to_owned(), json!(profile.output.container));
    }

    document.insert("name".to_owned(), json!(profile.name));
    document.insert("Video".to_owned(), Value::Object(video));
    document.insert("Audio".to_owned(), Value::Object(audio));
    if !simple.is_empty() {
        document.insert("SimpleOutput".to_owned(), Value::Object(simple));
    }
    if !output.is_empty() {
        document.insert("Output".to_owned(), Value::Object(output));
    }
    Value::Object(document)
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
    fs::create_dir_all(dir)
        .map_err(|e| format!("The collection folder '{}' cannot be created: {e}", dir.display()))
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
    let bytes = fs::read(path)
        .map_err(|e| format!("'{}' cannot be read: {e}", path.display()))?;
    let parsed = parse_collection(&bytes)?;
    Ok(parsed.collection)
}

/// Write a collection to its own document, atomically.
pub fn write_collection(dir: &Path, collection: &Collection) -> R<PathBuf> {
    let path = path_for(dir, &collection.name)?;
    write_atomic(&path, &to_native(collection))?;
    Ok(path)
}

/// Store a collection under a new name, leaving the original in place.
pub fn duplicate(dir: &Path, from: &str, to: &str) -> R<Collection> {
    let mut collection = load(dir, from)?;
    collection.name = to.trim().to_owned();
    if collection.name.is_empty() {
        return Err("A collection name is required".to_owned());
    }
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
    if trimmed.is_empty() {
        return Err("A collection name is required".to_owned());
    }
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

/// Remove a collection document.
pub fn remove(dir: &Path, name: &str) -> R<PathBuf> {
    let path = path_for(dir, name)?;
    if !path.exists() {
        return Err(format!(
            "The collection '{}' does not exist in '{}'",
            name.trim(),
            dir.display()
        ));
    }
    fs::remove_file(&path)
        .map_err(|e| format!("'{}' cannot be removed: {e}", path.display()))?;
    Ok(path)
}

// ---------------------------------------------------------------------------
// Export and import
// ---------------------------------------------------------------------------

/// Write a collection to a chosen file in one of the two formats.
pub fn export(collection: &Collection, path: &Path, format: &str) -> R<ExportReceipt> {
    let (text, marker) = match format {
        "native" => (to_native(collection), NATIVE_FORMAT.to_owned()),
        "obs_json" => (
            format!("{}\n", to_obs(collection)),
            OBS_FORMAT.to_owned(),
        ),
        other => {
            return Err(format!(
                "The export format '{other}' is not one of native or obs_json"
            ))
        }
    };
    let bytes = text.as_bytes();
    write_atomic(path, &text)?;
    Ok(ExportReceipt {
        path: path.display().to_string(),
        format: marker,
        name: collection.name.clone(),
        scenes: collection.scenes.len(),
        sources: collection.sources().len(),
        profiles: collection.profiles.len(),
        bytes: bytes.len() as u64,
        sha256: digest(bytes),
    })
}

/// Write a profile to a chosen file in one of the two formats.
pub fn export_profile(profile: &Profile, path: &Path, format: &str) -> R<ExportReceipt> {
    let (text, marker) = match format {
        "native" => (to_native_profile(profile), PROFILE_FORMAT.to_owned()),
        "obs_json" => (
            format!("{}\n", to_obs_profile(profile)),
            OBS_PROFILE_FORMAT.to_owned(),
        ),
        other => {
            return Err(format!(
                "The export format '{other}' is not one of native or obs_json"
            ))
        }
    };
    let bytes = text.as_bytes();
    write_atomic(path, &text)?;
    Ok(ExportReceipt {
        path: path.display().to_string(),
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
    let bytes = fs::read(path)
        .map_err(|e| format!("'{}' cannot be read: {e}", path.display()))?;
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
    write_atomic(&path, &to_native_profile(profile))?;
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
    let bytes = fs::read(path)
        .map_err(|e| format!("'{}' cannot be read: {e}", path.display()))?;
    parse_profile(&bytes)
}

/// Find a profile by name: standalone first, then embedded in a collection.
pub fn find_profile(dir: &Path, name: &str) -> R<Profile> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("A profile name is required".to_owned());
    }
    if let Ok(path) = profile_path(dir, trimmed) {
        if path.is_file() {
            return read_profile(&path);
        }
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

/// Read a profile document and store it as a standalone profile.
pub fn import_profile(
    dir: &Path,
    path: &Path,
    name: Option<&str>,
    overwrite: bool,
) -> R<Profile> {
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
pub fn detect_missing(collection: &Collection, base: &Path, search: Option<&Path>) -> Vec<MissingFile> {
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
            return suffix_matches.first().map(|file| file.display().to_string());
        }
    }
    None
}

fn walk_files(folder: &Path, out: &mut Vec<PathBuf>) {
    let mut stack = vec![folder.to_path_buf()];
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
                stack.push(path);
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
            let number: usize = chars[start..index].iter().collect::<String>().parse().ok()?;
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

fn text_field(map: &Map<String, Value>, key: &str) -> R<Option<String>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("The field '{key}' must be a string")),
    }
}

fn bool_field(map: &Map<String, Value>, key: &str) -> R<bool> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(format!("The field '{key}' must be true or false")),
    }
}

fn normalized_action(value: &str) -> R<&'static str> {
    let action = value.trim().to_ascii_lowercase().replace('-', "_");
    Ok(match action.as_str() {
        "list" => "list",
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
        "profiles_export" | "profile_export" | "export_profile" => "profiles_export",
        "profiles_import" | "profile_import" | "import_profile" => "profiles_import",
        "profiles_apply" | "profile_apply" | "apply_profile" => "profiles_apply",
        other => {
            return Err(format!(
                "The action '{other}' is not one of list, show, export, import, duplicate, rename, delete, switch, detect_missing, relink, profiles_list, profiles_export, profiles_import or profiles_apply"
            ))
        }
    })
}

fn collection_selector(map: &Map<String, Value>) -> R<String> {
    if let Some(collection) = text_field(map, "collection")?.filter(|text| !text.trim().is_empty()) {
        return Ok(collection.trim().to_owned());
    }
    if let Some(active) = text_field(map, "active_collection")?.filter(|text| !text.trim().is_empty()) {
        return Ok(active.trim().to_owned());
    }
    Err("A collection name is required: set 'collection' or scene_collections.active_collection".to_owned())
}

fn profile_selector(map: &Map<String, Value>) -> R<String> {
    if let Some(profile) = text_field(map, "profile")?.filter(|text| !text.trim().is_empty()) {
        return Ok(profile.trim().to_owned());
    }
    if let Some(active) = text_field(map, "active_profile")?.filter(|text| !text.trim().is_empty()) {
        return Ok(active.trim().to_owned());
    }
    Err("A profile name is required: set 'profile' or scene_collections.active_profile".to_owned())
}

fn output_format(map: &Map<String, Value>) -> R<String> {
    let raw = text_field(map, "format")?
        .filter(|text| !text.trim().is_empty())
        .or(text_field(map, "export_format")?.filter(|text| !text.trim().is_empty()))
        .unwrap_or_else(|| "native".to_owned());
    match raw.trim() {
        "native" | "obs_json" => Ok(raw.trim().to_owned()),
        other => Err(format!(
            "The export format '{other}' is not one of native or obs_json"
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
/// The input is a JSON object. Unknown fields are refused. The directory is
/// normally supplied by the caller from `scene_collections.directory`; when
/// absolute paths are given in the document those are checked as written.
pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or("The scene_collections input must be a JSON object")?;
    const ALLOWED: &[&str] = &[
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
    for key in map.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(format!("Unknown scene_collections field '{key}'"));
        }
    }
    let action_text = text_field(map, "action")?
        .filter(|text| !text.trim().is_empty())
        .unwrap_or_else(|| "list".to_owned());
    let action = normalized_action(&action_text)?;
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
        "show" => {
            let name = collection_selector(map)?;
            let path = path_for(&directory, &name)?;
            let collection = load(&directory, &name)?;
            let mut document = serde_json::to_value(&collection)
                .map_err(|e| format!("The collection cannot be shown: {e}"))?;
            if let Some(object) = document.as_object_mut() {
                object.insert("format".to_owned(), json!(NATIVE_FORMAT));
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
            let path = required_path(map, "path")?;
            let profile_name = text_field(map, "profile")?.filter(|text| !text.trim().is_empty());
            let collection_field = text_field(map, "collection")?.filter(|text| !text.trim().is_empty());
            if let (Some(profile_name), None) = (profile_name.as_deref(), collection_field.as_deref()) {
                let profile = find_profile(&directory, profile_name)?;
                let receipt = export_profile(&profile, &path, &format)?;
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
            let receipt = export(&collection, &path, &format)?;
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
            let name = collection_selector(map)?;
            let path = remove(&directory, &name)?;
            Ok(json!({
                "action": "delete",
                "name": name,
                "path": path.display().to_string(),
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
                None | Some(Value::Null) => {}
                Some(Value::Object(object)) => {
                    for (from, to) in object {
                        let to = to.as_str().ok_or("Each replacement target must be a string path")?;
                        replacements.insert(from.clone(), to.to_owned());
                    }
                }
                Some(_) => return Err("The field 'replacements' must be an object of path strings".into()),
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
                object.insert(
                    "fixed_count".to_owned(),
                    json!(receipt.relinked.len()),
                );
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
        "profiles_export" => {
            let format = output_format(map)?;
            let path = required_path(map, "path")?;
            let name = profile_selector(map)?;
            let profile = find_profile(&directory, &name)?;
            let receipt = export_profile(&profile, &path, &format)?;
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
        "profiles_apply" => {
            let profile_name = profile_selector(map)?;
            let collection_name = collection_selector(map)?;
            let mut collection = load(&directory, &collection_name)?;
            let profile = if collection.profile(&profile_name).is_some() {
                apply_profile(&mut collection, &profile_name)?;
                collection.profile(&profile_name).cloned().expect("profile was just checked")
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
        }
        _ => unreachable!(),
    }
}
