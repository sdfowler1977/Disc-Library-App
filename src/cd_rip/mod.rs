//! Ripping an audio CD into the library.
//!
//! The operation reads a CD-DA from an optical drive or from a disc image,
//! takes the table of contents and the CD-TEXT from it, and writes the
//! selected tracks into the library as audio files that carry the disc's
//! own metadata.
//!
//! Tracks are written to hidden staging files inside the album directory and
//! published atomically only after extraction and encoding complete cleanly,
//! so failed reads never leave partial files behind.
//!
//! This is intake. Mastering an audio CD, and burning one, belong to the
//! disc mastering engine.

pub mod cdtext;
pub mod media;
pub mod secure;
pub mod toc;
pub mod writer;

use crate::audio_track_splitter::stream::OutputFormat;
use crate::audio_track_splitter::tags::TrackTags;
use media::{CddaMedia, Source};
use secure::{
    ExtractionMode, SecureConfig, SecureTrackReport, DEFAULT_ABORT_ON_UNRECOVERABLE,
    DEFAULT_BLOCK_FRAMES, DEFAULT_EXTRACTION_MODE, DEFAULT_JITTER_CORRECTION, DEFAULT_MAX_REREADS,
    DEFAULT_OVERLAP_FRAMES, DEFAULT_READ_OFFSET_SAMPLES, DEFAULT_TRANSFER_FRAMES,
    DEFAULT_VERIFY_READS, EXTRACTION_MODE_CHOICES,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The result type every entry point of this operation returns.
pub type R<T> = Result<T, String>;

/// The output formats a ripped track can be written in.
pub const OUTPUT_FORMAT_CHOICES: &[&str] = &[
    "wav", "flac", "mp3", "mp2", "ogg", "opus", "m4a", "alac", "aiff",
];

/// Re-exported extraction mode choices for settings and schema wiring.
pub const EXTRACTION_MODES: &[&str] = EXTRACTION_MODE_CHOICES;

/// The container a ripped track is written in when the caller names none.
pub const DEFAULT_OUTPUT_FORMAT: &str = "flac";

/// The file name a ripped track gets when the caller names none.
pub const DEFAULT_NAME_TEMPLATE: &str = "{index} - {title}";

/// Whether the ripped tracks carry their tags when the caller names none.
pub const DEFAULT_WRITE_TAGS: bool = true;

/// Whether a track sheet is written beside the tracks when the caller names
/// none.
pub const DEFAULT_WRITE_TRACK_SHEET: bool = true;

/// Whether a track's pregap is part of the track when the caller names none.
pub const DEFAULT_INCLUDE_PREGAP: bool = false;

/// Whether an existing file is replaced when the caller names none.
pub const DEFAULT_OVERWRITE: bool = false;

/// The bitrate a lossy container is written at when the caller names none.
pub const DEFAULT_BITRATE_KBPS: u32 = 192;

/// The folder the tracks are written under, inside the library.
pub const LIBRARY_CATEGORY: &str = "Music";

/// The name given to a track whose title the disc does not carry.
pub const UNKNOWN_ARTIST: &str = "Unknown Artist";
/// The name given to an album whose title the disc does not carry.
pub const UNKNOWN_ALBUM: &str = "Unknown Album";

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// The fields that may be persisted as saved defaults for `cd_rip`.
///
/// Request-specific fields (`action`, `source`, `output_dir`, `tracks`,
/// `album`, `artist`, `genre`, `year`) belong to individual invocations and
/// are refused by both persistence validation and runtime default loading
/// through this shared allowlist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "output_format",
    "name_template",
    "write_tags",
    "write_track_sheet",
    "include_pregap",
    "overwrite",
    "bitrate_kbps",
    "extraction_mode",
    "verify_reads",
    "max_rereads",
    "jitter_correction",
    "overlap_frames",
    "read_offset_samples",
    "abort_on_unrecoverable",
    "block_frames",
    "transfer_frames",
];

/// The operation input, with every field this operation understands.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RipRequest {
    /// Which action to run: `status`, `drives`, `inspect`, `cdtext` or
    /// `rip`. It defaults to `status`.
    #[serde(default)]
    pub action: Option<String>,
    /// The optical drive or disc image to read.
    #[serde(default)]
    pub source: Option<String>,
    /// The library folder the tracks are written into.
    #[serde(default)]
    pub output_dir: Option<String>,
    /// The track numbers to rip, counting from one. Every track when it is
    /// absent.
    #[serde(default)]
    pub tracks: Option<Vec<u8>>,
    /// The container the tracks are written in.
    #[serde(default)]
    pub output_format: Option<String>,
    /// The file name template the tracks are named by.
    #[serde(default)]
    pub name_template: Option<String>,
    /// Whether the tracks carry their tags.
    #[serde(default)]
    pub write_tags: Option<bool>,
    /// Whether a track sheet is written beside the tracks.
    #[serde(default)]
    pub write_track_sheet: Option<bool>,
    /// Whether a track's pregap is part of the track.
    #[serde(default)]
    pub include_pregap: Option<bool>,
    /// Whether an existing file is replaced.
    #[serde(default)]
    pub overwrite: Option<bool>,
    /// The bitrate a lossy container is written at.
    #[serde(default)]
    pub bitrate_kbps: Option<u32>,
    /// Extraction mode: `burst` or `secure`.
    #[serde(default)]
    pub extraction_mode: Option<String>,
    /// Number of matching read passes required per block in secure mode.
    #[serde(default)]
    pub verify_reads: Option<u32>,
    /// Maximum additional rereads per block on mismatch or read error.
    #[serde(default)]
    pub max_rereads: Option<u32>,
    /// Whether overlap-based sample-accurate jitter correction is active.
    #[serde(default)]
    pub jitter_correction: Option<bool>,
    /// Number of overlapping CD-DA frames read across block boundaries.
    #[serde(default)]
    pub overlap_frames: Option<u32>,
    /// Drive read sample offset compensation in stereo samples.
    #[serde(default)]
    pub read_offset_samples: Option<i32>,
    /// Whether to fail a track when rereads do not reach consensus.
    #[serde(default)]
    pub abort_on_unrecoverable: Option<bool>,
    /// Number of CD-DA frames requested per read block.
    #[serde(default)]
    pub block_frames: Option<u32>,
    /// Maximum CD-DA frames transferred per single OS optical drive I/O call.
    #[serde(default)]
    pub transfer_frames: Option<u32>,
    /// The album title that replaces the one the disc carries.
    #[serde(default)]
    pub album: Option<String>,
    /// The album artist that replaces the one the disc carries.
    #[serde(default)]
    pub artist: Option<String>,
    /// The genre that replaces the one the disc carries.
    #[serde(default)]
    pub genre: Option<String>,
    /// The year that replaces the one the disc carries.
    #[serde(default)]
    pub year: Option<String>,
}

/// The settings a rip runs with, once the request and the saved defaults
/// have been combined.
#[derive(Debug, Clone)]
pub struct RipSettings {
    pub output_format: String,
    pub name_template: String,
    pub write_tags: bool,
    pub write_track_sheet: bool,
    pub include_pregap: bool,
    pub overwrite: bool,
    pub bitrate_kbps: u32,
    pub secure: SecureConfig,
}

/// Run one audio CD rip operation.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: RipRequest =
        serde_json::from_value(input.clone()).map_err(|e| format!("cd_rip: {e}"))?;
    let settings = settings_from(&request)?;
    match request.action.as_deref().unwrap_or("status") {
        "status" => status(&settings),
        "drives" => drives(),
        "inspect" => inspect(&request),
        "cdtext" => cd_text_action(&request),
        "rip" => rip(&request, &settings),
        other => Err(format!(
            "cd_rip: unknown action {other:?}; expected status, drives, inspect, cdtext or rip"
        )),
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
            return Err(format!("cd_rip: unknown field `{key}` in saved defaults"));
        }
        if value.is_null() {
            return Err(format!("cd_rip: saved default `{key}` cannot be null"));
        }
    }
    let request: RipRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|e| format!("cd_rip: {e}"))?;
    settings_from(&request)?;
    Ok(())
}

/// Validate one dotted `cd_rip.<field>` setting value using the exact same
/// [`validate_defaults`] rules enforced on whole-JSON saved defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// The settings a request runs with.
fn settings_from(request: &RipRequest) -> R<RipSettings> {
    let output_format = request
        .output_format
        .as_deref()
        .unwrap_or(DEFAULT_OUTPUT_FORMAT)
        .trim()
        .to_ascii_lowercase();
    if !OUTPUT_FORMAT_CHOICES.contains(&output_format.as_str()) {
        return Err(format!(
            "cd_rip: unsupported output format {output_format:?}; supported formats: {}",
            OUTPUT_FORMAT_CHOICES.join(", ")
        ));
    }
    let name_template = request
        .name_template
        .as_deref()
        .unwrap_or(DEFAULT_NAME_TEMPLATE);
    render_name(name_template, 1, "Track 01", UNKNOWN_ARTIST, UNKNOWN_ALBUM)?;
    let bitrate_kbps = request.bitrate_kbps.unwrap_or(DEFAULT_BITRATE_KBPS);
    if !(16..=2304).contains(&bitrate_kbps) {
        return Err(format!(
            "cd_rip: bitrate_kbps must be between 16 and 2304 kbps, got {bitrate_kbps}"
        ));
    }
    let mode = ExtractionMode::parse(
        request
            .extraction_mode
            .as_deref()
            .unwrap_or(DEFAULT_EXTRACTION_MODE),
    )?;
    let verify_reads = request.verify_reads.unwrap_or(DEFAULT_VERIFY_READS);
    if verify_reads == 0 {
        return Err("cd_rip: verify_reads must be at least 1".to_owned());
    }
    let max_rereads = request.max_rereads.unwrap_or(DEFAULT_MAX_REREADS);
    let jitter_correction = request
        .jitter_correction
        .unwrap_or(DEFAULT_JITTER_CORRECTION);
    let overlap_frames = request.overlap_frames.unwrap_or(DEFAULT_OVERLAP_FRAMES);
    let read_offset_samples = request
        .read_offset_samples
        .unwrap_or(DEFAULT_READ_OFFSET_SAMPLES);
    let abort_on_unrecoverable = request
        .abort_on_unrecoverable
        .unwrap_or(DEFAULT_ABORT_ON_UNRECOVERABLE);
    let block_frames = request.block_frames.unwrap_or(DEFAULT_BLOCK_FRAMES);
    if block_frames == 0 {
        return Err("cd_rip: block_frames must be at least 1".to_owned());
    }
    let transfer_frames = request.transfer_frames.unwrap_or(DEFAULT_TRANSFER_FRAMES);
    if transfer_frames == 0 {
        return Err("cd_rip: transfer_frames must be at least 1".to_owned());
    }
    Ok(RipSettings {
        output_format,
        name_template: name_template.to_owned(),
        write_tags: request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS),
        write_track_sheet: request
            .write_track_sheet
            .unwrap_or(DEFAULT_WRITE_TRACK_SHEET),
        include_pregap: request.include_pregap.unwrap_or(DEFAULT_INCLUDE_PREGAP),
        overwrite: request.overwrite.unwrap_or(DEFAULT_OVERWRITE),
        bitrate_kbps,
        secure: SecureConfig {
            mode,
            verify_reads,
            max_rereads,
            jitter_correction,
            overlap_frames,
            read_offset_samples,
            abort_on_unrecoverable,
            block_frames,
            transfer_frames,
        },
    })
}

/// Report what the operation can do and which settings it would run with.
fn status(settings: &RipSettings) -> R<Value> {
    Ok(json!({
        "action": "status",
        "capabilities": ["status", "drives", "inspect", "cdtext", "rip"],
        "output_formats": OUTPUT_FORMAT_CHOICES,
        "extraction_modes": EXTRACTION_MODE_CHOICES,
        "output_format": settings.output_format,
        "name_template": settings.name_template,
        "write_tags": settings.write_tags,
        "write_track_sheet": settings.write_track_sheet,
        "include_pregap": settings.include_pregap,
        "overwrite": settings.overwrite,
        "bitrate_kbps": settings.bitrate_kbps,
        "extraction_mode": settings.secure.mode.as_str(),
        "verify_reads": settings.secure.verify_reads,
        "max_rereads": settings.secure.max_rereads,
        "jitter_correction": settings.secure.jitter_correction,
        "overlap_frames": settings.secure.overlap_frames,
        "read_offset_samples": settings.secure.read_offset_samples,
        "abort_on_unrecoverable": settings.secure.abort_on_unrecoverable,
        "block_frames": settings.secure.block_frames,
        "transfer_frames": settings.secure.transfer_frames,
        "sample_rate": writer::SAMPLE_RATE,
        "channels": writer::CHANNELS,
        "frame_bytes": media::FRAME_BYTES,
        "library_layout": format!("{LIBRARY_CATEGORY}/<artist>/<album>/<track>"),
    }))
}

/// List the optical drives the platform reports.
fn drives() -> R<Value> {
    let drives: Vec<Value> = disc_os_ffi::cdda::optical_drives()
        .into_iter()
        .map(|drive| json!({ "path": drive.display().to_string() }))
        .collect();
    Ok(json!({ "action": "drives", "drives": drives }))
}

/// The disc metadata collected when opening a source.
struct DiscInfo {
    toc: toc::Toc,
    cd_text: Option<cdtext::CdText>,
    cd_text_error: Option<String>,
    sheet_album: Option<String>,
    sheet_artist: Option<String>,
    sheet_titles: std::collections::BTreeMap<u8, (Option<String>, Option<String>)>,
    sheet_genre: Option<String>,
    sheet_date: Option<String>,
}

/// The disc behind a source, with its table of contents and its CD-TEXT.
struct Disc {
    source: Source,
    info: DiscInfo,
}

/// Open a source and read its table of contents and its CD-TEXT.
fn open_disc(source_path: &str) -> R<Disc> {
    let path = PathBuf::from(source_path);
    let mut source = Source::open(&path)?;
    let toc = source.toc()?;
    let (cd_text, cd_text_error) = match source.cd_text() {
        Ok(text) => (text, None),
        Err(reason) => (None, Some(reason)),
    };
    let (sheet_album, sheet_artist, sheet_titles, sheet_genre, sheet_date) = match &source {
        Source::Image(image) => (
            image.sheet_album().map(str::to_owned),
            image.sheet_artist().map(str::to_owned),
            image.sheet_titles().clone(),
            image.sheet_genre().map(str::to_owned),
            image.sheet_date().map(str::to_owned),
        ),
        Source::Drive(_) => (None, None, std::collections::BTreeMap::new(), None, None),
    };
    Ok(Disc {
        source,
        info: DiscInfo {
            toc,
            cd_text,
            cd_text_error,
            sheet_album,
            sheet_artist,
            sheet_titles,
            sheet_genre,
            sheet_date,
        },
    })
}

/// The metadata one track carries.
#[derive(Debug, Clone, Default)]
struct TrackMeta {
    title: Option<String>,
    performer: Option<String>,
    songwriter: Option<String>,
    composer: Option<String>,
    arranger: Option<String>,
}

/// The metadata of a whole disc.
#[derive(Debug, Clone, Default)]
struct DiscMeta {
    album: Option<String>,
    artist: Option<String>,
    genre: Option<String>,
    year: Option<String>,
}

/// Read the metadata a disc carries.
fn disc_meta(
    info: &DiscInfo,
    request: &RipRequest,
) -> (DiscMeta, std::collections::BTreeMap<u8, TrackMeta>) {
    let mut meta = DiscMeta::default();
    let mut tracks: std::collections::BTreeMap<u8, TrackMeta> = std::collections::BTreeMap::new();
    if let Some(text) = &info.cd_text {
        meta.album = text.album_title.clone();
        meta.artist = text.album_performer.clone();
        meta.genre = text.genre.clone();
        for (number, track) in &text.tracks {
            tracks.insert(
                *number,
                TrackMeta {
                    title: track.title.clone(),
                    performer: track.performer.clone(),
                    songwriter: track.songwriter.clone(),
                    composer: track.composer.clone(),
                    arranger: track.arranger.clone(),
                },
            );
        }
    }
    for (number, (title, performer)) in &info.sheet_titles {
        let entry = tracks.entry(*number).or_default();
        if entry.title.is_none() {
            entry.title = title.clone();
        }
        if entry.performer.is_none() {
            entry.performer = performer.clone();
        }
    }
    if meta.album.is_none() {
        meta.album = info.sheet_album.clone();
    }
    if meta.artist.is_none() {
        meta.artist = info.sheet_artist.clone();
    }
    if meta.genre.is_none() {
        meta.genre = info.sheet_genre.clone();
    }
    if meta.year.is_none() {
        meta.year = info.sheet_date.clone();
    }
    if let Some(album) = request.album.as_ref().filter(|a| !a.trim().is_empty()) {
        meta.album = Some(album.trim().to_owned());
    }
    if let Some(artist) = request.artist.as_ref().filter(|a| !a.trim().is_empty()) {
        meta.artist = Some(artist.trim().to_owned());
        for track in tracks.values_mut() {
            if track.performer.is_none() {
                track.performer = Some(artist.trim().to_owned());
            }
        }
    }
    if let Some(genre) = request.genre.as_ref().filter(|g| !g.trim().is_empty()) {
        meta.genre = Some(genre.trim().to_owned());
    }
    if let Some(year) = request.year.as_ref().filter(|y| !y.trim().is_empty()) {
        meta.year = Some(year.trim().to_owned());
    }
    (meta, tracks)
}

/// The album artist of a disc.
fn album_artist(meta: &DiscMeta, tracks: &std::collections::BTreeMap<u8, TrackMeta>) -> String {
    if let Some(artist) = &meta.artist {
        return artist.clone();
    }
    let mut names: Vec<&str> = Vec::new();
    for track in tracks.values() {
        if let Some(performer) = &track.performer {
            if !names.contains(&performer.as_str()) {
                names.push(performer);
            }
        }
    }
    match names.len() {
        0 => UNKNOWN_ARTIST.to_owned(),
        1 => names[0].to_owned(),
        _ => names.join(", "),
    }
}

/// Report the table of contents and the metadata of a disc.
fn inspect(request: &RipRequest) -> R<Value> {
    let source_path = request
        .source
        .as_deref()
        .ok_or("cd_rip: the inspect action needs a source: an optical drive or a disc image")?;
    let disc = open_disc(source_path)?;
    let (meta, tracks) = disc_meta(&disc.info, request);
    let artist = album_artist(&meta, &tracks);
    let album = meta
        .album
        .clone()
        .unwrap_or_else(|| UNKNOWN_ALBUM.to_owned());
    let track_values: Vec<Value> = disc
        .info
        .toc
        .tracks
        .iter()
        .map(|track| {
            let track_meta = tracks.get(&track.number);
            json!({
                "number": track.number,
                "title": track_meta.and_then(|t| t.title.clone()),
                "performer": track_meta.and_then(|t| t.performer.clone()),
                "start_msf": track.start_msf(),
                "end_msf": track.end_msf(),
                "frames": track.frames(),
                "duration_ms": track.duration_ms(),
                "pregap_frames": track.pregap_frames(),
                "stored_pregap_frames": track.stored_pregap_frames(),
                "synthetic_pregap_frames": track.synthetic_pregap_frames,
            })
        })
        .collect();
    let source_kind = disc.source.describe();
    let cd_text_value = match (&disc.info.cd_text, &disc.info.cd_text_error) {
        (Some(text), _) => json!({
            "present": true,
            "album_title": text.album_title,
            "album_performer": text.album_performer,
            "pack_count": text.packs.len(),
            "convention": match text.convention {
                cdtext::Convention::Mmc => "mmc",
                cdtext::Convention::Product => "product",
            },
            "genre": text.genre,
            "message": text.message,
            "keywords": text.keywords,
        }),
        (None, Some(reason)) => json!({ "present": false, "reason": reason }),
        (None, None) => json!({ "present": false }),
    };
    Ok(json!({
        "action": "inspect",
        "source": source_path,
        "source_kind": source_kind,
        "album": album,
        "artist": artist,
        "genre": meta.genre,
        "total_frames": disc.info.toc.total_frames(),
        "duration_ms": disc.info.toc.duration_ms(),
        "cd_text": cd_text_value,
        "tracks": track_values,
    }))
}

/// Report the CD-TEXT of a disc, pack by pack.
fn cd_text_action(request: &RipRequest) -> R<Value> {
    let source_path = request
        .source
        .as_deref()
        .ok_or("cd_rip: the cdtext action needs a source: an optical drive or a disc image")?;
    let disc = open_disc(source_path)?;
    let (meta, tracks) = disc_meta(&disc.info, request);
    let source_kind = disc.source.describe();
    let cd_text_value = match (&disc.info.cd_text, &disc.info.cd_text_error) {
        (Some(text), _) => {
            let packs: Vec<Value> = text
                .packs
                .iter()
                .map(|pack| {
                    json!({
                        "type": pack.raw_type,
                        "kind": pack_kind_name(pack.kind),
                        "track": pack.track,
                        "sequence": pack.sequence,
                        "character_position": pack.character_position,
                        "checkword_valid": pack.checkword_valid,
                        "text": pack.text,
                    })
                })
                .collect();
            json!({
                "present": true,
                "album_title": text.album_title,
                "album_performer": text.album_performer,
                "genre": text.genre,
                "message": text.message,
                "keywords": text.keywords,
                "character_code": text.character_code,
                "first_track": text.first_track,
                "last_track": text.last_track,
                "pack_count": text.packs.len(),
                "convention": match text.convention {
                    cdtext::Convention::Mmc => "mmc",
                    cdtext::Convention::Product => "product",
                },
                "packs": packs,
            })
        }
        (None, Some(reason)) => json!({ "present": false, "reason": reason }),
        (None, None) => json!({ "present": false }),
    };
    let track_values: Vec<Value> = tracks
        .iter()
        .map(|(number, track)| {
            json!({
                "number": number,
                "title": track.title,
                "performer": track.performer,
                "songwriter": track.songwriter,
                "composer": track.composer,
                "arranger": track.arranger,
            })
        })
        .collect();
    Ok(json!({
        "action": "cdtext",
        "source": source_path,
        "source_kind": source_kind,
        "album": meta.album,
        "artist": meta.artist,
        "genre": meta.genre,
        "cd_text": cd_text_value,
        "tracks": track_values,
    }))
}

/// The name a pack kind is reported by.
fn pack_kind_name(kind: cdtext::PackKind) -> &'static str {
    match kind {
        cdtext::PackKind::PackHeader => "pack_header",
        cdtext::PackKind::AlbumTitle => "album_title",
        cdtext::PackKind::Performer => "performer",
        cdtext::PackKind::Songwriter => "songwriter",
        cdtext::PackKind::Composer => "composer",
        cdtext::PackKind::Arranger => "arranger",
        cdtext::PackKind::Message => "message",
        cdtext::PackKind::Genre => "genre",
        cdtext::PackKind::Keywords => "keywords",
        cdtext::PackKind::ClosedInfo => "closed_info",
        cdtext::PackKind::SizeInfo => "size_info",
        cdtext::PackKind::Other(_) => "other",
    }
}

/// What one ripped track produced (or why it failed).
#[derive(Debug, Clone, Serialize)]
struct RippedTrack {
    number: u8,
    status: String,
    title: String,
    performer: String,
    album: String,
    start_msf: String,
    frames: u64,
    duration_ms: u64,
    output: Option<String>,
    bytes: u64,
    sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    tags: TrackTags,
    #[serde(skip_serializing_if = "Option::is_none")]
    secure: Option<SecureTrackReport>,
}

/// RAII staged output file created exclusively without following symlinks that
/// deletes its temporary staging file on drop unless published to `final_path`.
struct StagedOutput {
    staging_path: PathBuf,
    final_path: PathBuf,
    published: bool,
}

impl StagedOutput {
    /// Create a brand-new exclusive no-follow staging file beside `final_path`
    /// and return both the RAII guard and the open write handle so callers
    /// never reopen the staging path by name.
    fn create(final_path: PathBuf) -> R<(Self, File)> {
        let parent = final_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| {
                format!(
                    "cd_rip: output path {} has no parent directory",
                    final_path.display()
                )
            })?;
        let name = final_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                format!(
                    "cd_rip: output path {} has no file name",
                    final_path.display()
                )
            })?;
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
            let staging_path = parent.join(format!(".{name}.staging-{pid}-{seq}.tmp"));
            match writer::open_exclusive_nofollow(&staging_path) {
                Ok(file) => {
                    return Ok((
                        Self {
                            staging_path,
                            final_path,
                            published: false,
                        },
                        file,
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!(
                        "cd_rip: cannot create staging file for {}: {e}",
                        final_path.display()
                    ));
                }
            }
        }
        Err(format!(
            "cd_rip: exhausted unique staging file names for {}",
            final_path.display()
        ))
    }

    fn staging_path(&self) -> &Path {
        &self.staging_path
    }

    fn publish(mut self, overwrite: bool) -> R<()> {
        refuse_existing(&self.final_path, overwrite)?;
        if !overwrite {
            #[cfg(unix)]
            {
                match fs::hard_link(&self.staging_path, &self.final_path) {
                    Ok(()) => {
                        let _ = fs::remove_file(&self.staging_path);
                        self.published = true;
                        return Ok(());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        return refuse_existing(&self.final_path, false).and_then(|()| {
                            Err(format!(
                                "cd_rip: refusing to overwrite the existing file {}",
                                self.final_path.display()
                            ))
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
                        refuse_existing(&self.final_path, false)?;
                    }
                    Err(e) => {
                        return Err(format!(
                            "cd_rip: cannot publish {} from staging file: {e}",
                            self.final_path.display()
                        ));
                    }
                }
            }
            fs::rename(&self.staging_path, &self.final_path).map_err(|e| {
                format!(
                    "cd_rip: cannot publish {} from staging file: {e}",
                    self.final_path.display()
                )
            })?;
            self.published = true;
            return Ok(());
        }

        // Overwrite path: try direct atomic rename first (succeeds on POSIX),
        // and if the destination already exists as a regular file (e.g. on
        // Windows), swap via a unique hidden backup so an error never loses
        // the pre-existing file and directories/symlinks are never displaced.
        match fs::rename(&self.staging_path, &self.final_path) {
            Ok(()) => {
                self.published = true;
                Ok(())
            }
            Err(first_err) => {
                let meta = match fs::symlink_metadata(&self.final_path) {
                    Ok(meta) => meta,
                    Err(_) => {
                        return Err(format!(
                            "cd_rip: cannot publish {} from staging file: {first_err}",
                            self.final_path.display()
                        ));
                    }
                };
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "cd_rip: refusing to write through the symlink {}",
                        self.final_path.display()
                    ));
                }
                if meta.is_dir() {
                    return Err(format!(
                        "cd_rip: refusing to overwrite the existing directory {}",
                        self.final_path.display()
                    ));
                }
                if !meta.is_file() {
                    return Err(format!(
                        "cd_rip: refusing to overwrite non-regular output path {}",
                        self.final_path.display()
                    ));
                }
                let parent = self
                    .final_path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .ok_or_else(|| {
                        format!(
                            "cd_rip: output path {} has no parent directory",
                            self.final_path.display()
                        )
                    })?;
                let name = self
                    .final_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| {
                        format!(
                            "cd_rip: output path {} has no file name",
                            self.final_path.display()
                        )
                    })?;
                let pid = std::process::id();
                let mut backup_path = None;
                for _ in 0..64 {
                    let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
                    let candidate = parent.join(format!(".{name}.replace-{pid}-{seq}.tmp"));
                    if matches!(
                        fs::symlink_metadata(&candidate),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound
                    ) {
                        backup_path = Some(candidate);
                        break;
                    }
                }
                let backup = backup_path.ok_or_else(|| {
                    format!(
                        "cd_rip: cannot stage replacement backup for {}",
                        self.final_path.display()
                    )
                })?;
                fs::rename(&self.final_path, &backup).map_err(|e| {
                    format!(
                        "cd_rip: cannot stage replacement of {}: {e}",
                        self.final_path.display()
                    )
                })?;
                match fs::rename(&self.staging_path, &self.final_path) {
                    Ok(()) => {
                        let _ = fs::remove_file(&backup);
                        self.published = true;
                        Ok(())
                    }
                    Err(e) => {
                        let _ = fs::rename(&backup, &self.final_path);
                        Err(format!(
                            "cd_rip: cannot publish {} from staging file: {e}",
                            self.final_path.display()
                        ))
                    }
                }
            }
        }
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.staging_path);
        }
    }
}

/// Rip the selected tracks of a disc into the library.
fn rip(request: &RipRequest, settings: &RipSettings) -> R<Value> {
    let source_path = request
        .source
        .as_deref()
        .ok_or("cd_rip: the rip action needs a source: an optical drive or a disc image")?;
    let mut disc = open_disc(source_path)?;
    rip_loaded(
        request,
        settings,
        source_path,
        &mut disc.source,
        &disc.info,
        None,
        sha256_of,
    )
}

/// Rip from any [`CddaMedia`] implementation (used for direct hardware/fault testing).
pub fn rip_with_media<M: CddaMedia>(request: &RipRequest, media: &mut M) -> R<Value> {
    rip_with_media_and_hasher(request, media, sha256_of)
}

/// Rip from any [`CddaMedia`] implementation with cooperative cancellation.
pub fn rip_with_media_cancellable<M: CddaMedia>(
    request: &RipRequest,
    media: &mut M,
    cancel: &AtomicBool,
) -> R<Value> {
    let settings = settings_from(request)?;
    let toc = media.toc()?;
    let (cd_text, cd_text_error) = match media.cd_text() {
        Ok(text) => (text, None),
        Err(reason) => (None, Some(reason)),
    };
    let info = DiscInfo {
        toc,
        cd_text,
        cd_text_error,
        sheet_album: None,
        sheet_artist: None,
        sheet_titles: std::collections::BTreeMap::new(),
        sheet_genre: None,
        sheet_date: None,
    };
    let source_label = request.source.as_deref().unwrap_or("synthetic-media");
    rip_loaded(
        request,
        &settings,
        source_label,
        media,
        &info,
        Some(cancel),
        sha256_of,
    )
}

/// Rip from any [`CddaMedia`] with a caller-supplied descriptive SHA-256 reader.
pub fn rip_with_media_and_hasher<M, H>(request: &RipRequest, media: &mut M, hasher: H) -> R<Value>
where
    M: CddaMedia,
    H: FnMut(&Path) -> R<String>,
{
    let settings = settings_from(request)?;
    let toc = media.toc()?;
    let (cd_text, cd_text_error) = match media.cd_text() {
        Ok(text) => (text, None),
        Err(reason) => (None, Some(reason)),
    };
    let info = DiscInfo {
        toc,
        cd_text,
        cd_text_error,
        sheet_album: None,
        sheet_artist: None,
        sheet_titles: std::collections::BTreeMap::new(),
        sheet_genre: None,
        sheet_date: None,
    };
    let source_label = request.source.as_deref().unwrap_or("synthetic-media");
    rip_loaded(request, &settings, source_label, media, &info, None, hasher)
}

struct PlannedTrack {
    track: toc::Track,
    title: String,
    performer: String,
    output_path: PathBuf,
    read_start: u64,
    read_frames: u64,
    synthetic_pregap_frames: u64,
    total_frames: u64,
    info_tags: InfoTagsFor,
    tags: TrackTags,
}

fn rip_loaded<M, H>(
    request: &RipRequest,
    settings: &RipSettings,
    source_path: &str,
    media: &mut M,
    disc_info: &DiscInfo,
    cancel: Option<&AtomicBool>,
    mut hasher: H,
) -> R<Value>
where
    M: CddaMedia,
    H: FnMut(&Path) -> R<String>,
{
    let output_dir_str = request
        .output_dir
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or(
            "cd_rip: the rip action needs an output_dir: the library folder the tracks go into",
        )?;
    let output_root = Path::new(output_dir_str);
    let output_format =
        OutputFormat::from_option(&settings.output_format).map_err(|e| format!("cd_rip: {e}"))?;

    let (meta, tracks) = disc_meta(disc_info, request);
    let artist = album_artist(&meta, &tracks);
    let album = meta
        .album
        .clone()
        .unwrap_or_else(|| UNKNOWN_ALBUM.to_owned());

    let selected = select_tracks(&disc_info.toc, request.tracks.as_deref())?;
    let album_dir = library_album_dir(output_root, &artist, &album)?;
    let (canon_root, canon_album_dir, created_dirs) =
        ensure_contained_album_dir(output_root, &album_dir)?;

    // Pre-flight validate every output path before writing a single byte so
    // template collisions, containment violations, or overwrite refusals fail
    // cleanly before touching disk.
    let mut planned: Vec<PlannedTrack> = Vec::with_capacity(selected.len());
    let mut seen_paths: BTreeSet<PathBuf> = BTreeSet::new();
    for track in &selected {
        let track_meta = tracks.get(&track.number).cloned().unwrap_or_default();
        let title = track_meta
            .title
            .clone()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| format!("Track {:02}", track.number));
        let performer = track_meta
            .performer
            .clone()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| artist.clone());
        let name = render_name(
            &settings.name_template,
            track.number as usize,
            &title,
            &performer,
            &album,
        )?;
        let file_name = format!("{name}.{}", output_format.extension());
        let output_path =
            resolve_contained_output_file(&canon_root, &canon_album_dir, &album_dir, &file_name)?;
        if !seen_paths.insert(output_path.clone()) {
            cleanup_empty_dirs(&created_dirs);
            return Err(format!(
                "cd_rip: name_template {:?} maps multiple tracks to the same file {}",
                settings.name_template,
                output_path.display()
            ));
        }
        if let Err(err) = refuse_existing(&output_path, settings.overwrite) {
            cleanup_empty_dirs(&created_dirs);
            return Err(err);
        }

        let read_start = if settings.include_pregap {
            track.pregap_start_frame.unwrap_or(track.start_frame)
        } else {
            track.start_frame
        };
        let read_frames = track.end_frame.saturating_sub(read_start) + 1;
        let synthetic_pregap_frames = if settings.include_pregap {
            track.synthetic_pregap_frames
        } else {
            0
        };
        let total_frames = read_frames.saturating_add(synthetic_pregap_frames);

        let info_tags = InfoTagsFor {
            title: title.clone(),
            artist: performer.clone(),
            album: album.clone(),
            track: Some(track.number as u16),
            genre: meta.genre.clone(),
            year: meta.year.clone(),
        };
        let tags = TrackTags {
            title: if settings.write_tags {
                Some(title.clone())
            } else {
                None
            },
            artist: if settings.write_tags {
                Some(performer.clone())
            } else {
                None
            },
            album_artist: if settings.write_tags {
                Some(artist.clone())
            } else {
                None
            },
            album: if settings.write_tags {
                Some(album.clone())
            } else {
                None
            },
            track_number: if settings.write_tags {
                Some(track.number as u16)
            } else {
                None
            },
            track_total: if settings.write_tags {
                Some(selected.len() as u16)
            } else {
                None
            },
            disc_number: if settings.write_tags { Some(1) } else { None },
            genre: if settings.write_tags {
                meta.genre.clone()
            } else {
                None
            },
            year: if settings.write_tags {
                meta.year.as_deref().and_then(|y| y.parse::<u16>().ok())
            } else {
                None
            },
            ..TrackTags::default()
        };

        planned.push(PlannedTrack {
            track: track.clone(),
            title,
            performer,
            output_path,
            read_start,
            read_frames,
            synthetic_pregap_frames,
            total_frames,
            info_tags,
            tags,
        });
    }

    media.set_transfer_frames(settings.secure.transfer_frames)?;
    let disc_end_frame = media.total_frames().or(Some(disc_info.toc.lead_out_frame));
    let mut results: Vec<RippedTrack> = Vec::with_capacity(planned.len());
    let mut written_count: usize = 0;
    let mut failed_count: usize = 0;

    for plan in planned {
        // Scope the writer and its exclusive staging handle inside the closure
        // so all memory leases and file handles close before publish or cleanup.
        let track_outcome = (|| -> R<(u64, SecureTrackReport)> {
            if matches!(output_format, OutputFormat::Wav) {
                let (staged, stage_file) = StagedOutput::create(plan.output_path.clone())?;
                let stage_path = staged.staging_path().to_path_buf();
                let wav_info: writer::InfoTags = plan.info_tags.into();
                let mut writer = writer::TrackWriter::wav_from_file(
                    stage_file,
                    &stage_path,
                    if settings.write_tags {
                        Some(&wav_info)
                    } else {
                        None
                    },
                )?;
                let report = secure::extract_track_cancellable(
                    media,
                    plan.read_start,
                    plan.read_frames,
                    plan.synthetic_pregap_frames,
                    disc_end_frame,
                    &settings.secure,
                    cancel,
                    |pcm| writer.write_samples(pcm),
                )?;
                let bytes = writer.finish_into(None, &stage_path)?;
                staged.publish(settings.overwrite)?;
                Ok((bytes, report))
            } else {
                let expected_samples = plan
                    .total_frames
                    .checked_mul(secure::SAMPLES_PER_FRAME as u64)
                    .and_then(|s| s.checked_mul(writer::CHANNELS as u64))
                    .and_then(|s| usize::try_from(s).ok())
                    .ok_or_else(|| {
                        format!(
                            "cd_rip: track {} sample count ({} frames) overflows host memory",
                            plan.track.number, plan.total_frames
                        )
                    })?;
                let mut writer = writer::TrackWriter::encoded_with_capacity(
                    output_format,
                    plan.tags.clone(),
                    settings.bitrate_kbps,
                    expected_samples,
                )?;
                let report = secure::extract_track_cancellable(
                    media,
                    plan.read_start,
                    plan.read_frames,
                    plan.synthetic_pregap_frames,
                    disc_end_frame,
                    &settings.secure,
                    cancel,
                    |pcm| writer.write_samples(pcm),
                )?;
                let (staged, stage_file) = StagedOutput::create(plan.output_path.clone())?;
                let stage_path = staged.staging_path().to_path_buf();
                let bytes = writer.finish_into(Some(stage_file), &stage_path)?;
                staged.publish(settings.overwrite)?;
                Ok((bytes, report))
            }
        })();

        match track_outcome {
            Ok((bytes, report)) => {
                written_count += 1;
                // Descriptive SHA-256 receipt only: a readback error after the
                // completed track has been published must never turn a completed
                // output into a reported failure.
                let (sha256, sha256_error) = match hasher(&plan.output_path) {
                    Ok(digest) => (Some(digest), None),
                    Err(reason) => (None, Some(reason)),
                };
                results.push(RippedTrack {
                    number: plan.track.number,
                    status: "completed".to_owned(),
                    title: plan.title,
                    performer: plan.performer,
                    album: album.clone(),
                    start_msf: plan.track.start_msf(),
                    frames: plan.total_frames,
                    duration_ms: plan.total_frames * 1000 / toc::FRAMES_PER_SECOND,
                    output: Some(plan.output_path.display().to_string()),
                    bytes,
                    sha256,
                    sha256_error,
                    error: None,
                    tags: plan.tags,
                    secure: Some(report),
                });
            }
            Err(err) => {
                failed_count += 1;
                results.push(RippedTrack {
                    number: plan.track.number,
                    status: "failed".to_owned(),
                    title: plan.title,
                    performer: plan.performer,
                    album: album.clone(),
                    start_msf: plan.track.start_msf(),
                    frames: plan.total_frames,
                    duration_ms: plan.total_frames * 1000 / toc::FRAMES_PER_SECOND,
                    output: None,
                    bytes: 0,
                    sha256: None,
                    sha256_error: None,
                    error: Some(err),
                    tags: plan.tags,
                    secure: None,
                });
            }
        }
    }

    let track_sheet_outcome = if !settings.write_track_sheet {
        if written_count == 0 {
            cleanup_empty_dirs(&created_dirs);
        }
        TrackSheetOutcome::skipped("disabled")
    } else if written_count == 0 {
        cleanup_empty_dirs(&created_dirs);
        TrackSheetOutcome::skipped("skipped")
    } else {
        write_track_sheet(
            &canon_root,
            &canon_album_dir,
            &album_dir,
            &album,
            &artist,
            &meta,
            &results,
            settings.overwrite,
        )
    };

    let overall_status = if failed_count == 0 {
        "completed"
    } else if written_count > 0 {
        "partial"
    } else {
        "failed"
    };
    let total_bytes: u64 = results.iter().map(|t| t.bytes).sum();
    let mut secure_summary = json!({
        "extraction_mode": settings.secure.mode.as_str(),
        "verify_reads": settings.secure.verify_reads,
        "max_rereads": settings.secure.max_rereads,
        "jitter_correction": settings.secure.jitter_correction,
        "overlap_frames": settings.secure.overlap_frames,
        "read_offset_samples": settings.secure.read_offset_samples,
        "abort_on_unrecoverable": settings.secure.abort_on_unrecoverable,
        "block_frames": settings.secure.block_frames,
        "transfer_frames": settings.secure.transfer_frames,
    });
    if let Some(stats) = media.transfer_stats() {
        if let Some(obj) = secure_summary.as_object_mut() {
            obj.insert(
                "effective_transfer_frames".to_owned(),
                json!(stats.effective_transfer_frames),
            );
            obj.insert(
                "adapter_limit_frames".to_owned(),
                json!(stats.adapter_limit_frames),
            );
            obj.insert("transfers_issued".to_owned(), json!(stats.transfers_issued));
            obj.insert(
                "constraint_reductions".to_owned(),
                json!(stats.constraint_reductions),
            );
        }
    }
    Ok(json!({
        "action": "rip",
        "status": overall_status,
        "source": source_path,
        "source_kind": media.describe(),
        "album": album,
        "artist": artist,
        "genre": meta.genre,
        "output_format": output_format.name(),
        "output_dir": album_dir.display().to_string(),
        "cd_text": match (&disc_info.cd_text, &disc_info.cd_text_error) {
            (Some(text), _) => json!({ "present": true, "pack_count": text.packs.len() }),
            (None, Some(reason)) => json!({ "present": false, "reason": reason }),
            (None, None) => json!({ "present": false }),
        },
        "secure_extraction": secure_summary,
        "written": written_count,
        "failed": failed_count,
        "bytes": total_bytes,
        "tracks": results,
        "track_sheet": track_sheet_outcome.path,
        "track_sheet_status": track_sheet_outcome.status,
        "track_sheet_error": track_sheet_outcome.error,
    }))
}

/// The information a WAV file carries.
struct InfoTagsFor {
    title: String,
    artist: String,
    album: String,
    track: Option<u16>,
    genre: Option<String>,
    year: Option<String>,
}

impl From<InfoTagsFor> for writer::InfoTags {
    fn from(value: InfoTagsFor) -> Self {
        writer::InfoTags {
            title: Some(value.title),
            artist: Some(value.artist),
            album: Some(value.album),
            track: value.track,
            genre: value.genre,
            year: value.year,
        }
    }
}

/// The tracks a request selects.
fn select_tracks(toc: &toc::Toc, requested: Option<&[u8]>) -> R<Vec<toc::Track>> {
    let Some(numbers) = requested else {
        return Ok(toc.tracks.clone());
    };
    if numbers.is_empty() {
        return Err("cd_rip: the tracks list is empty; name the tracks to rip".to_owned());
    }
    let mut selected = Vec::with_capacity(numbers.len());
    for number in numbers {
        let track = toc.track(*number).ok_or_else(|| {
            format!(
                "cd_rip: the disc holds no track {number}; it holds {}",
                toc.tracks
                    .iter()
                    .map(|t| t.number.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        if !selected
            .iter()
            .any(|t: &toc::Track| t.number == track.number)
        {
            selected.push(track.clone());
        }
    }
    selected.sort_by_key(|t| t.number);
    Ok(selected)
}

/// The library folder one album's tracks go into.
fn library_album_dir(root: &Path, artist: &str, album: &str) -> R<PathBuf> {
    let raw = root.to_string_lossy();
    if raw.trim().is_empty() || raw.contains('\0') {
        return Err("cd_rip: output_dir must not be empty or contain NUL bytes".to_owned());
    }
    if root
        .components()
        .any(|component| matches!(component, Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(format!(
            "cd_rip: refusing the library folder {} because it contains '..'",
            root.display()
        ));
    }
    let artist = sanitize_path_metadata(artist, UNKNOWN_ARTIST);
    let album = sanitize_path_metadata(album, UNKNOWN_ALBUM);
    Ok(root.join(LIBRARY_CATEGORY).join(artist).join(album))
}

/// Create `root` and `album_dir` safely, refusing any symbolic link along the
/// library sub-path and verifying canonical containment inside `root`.
fn ensure_contained_album_dir(
    root: &Path,
    album_dir: &Path,
) -> R<(PathBuf, PathBuf, Vec<PathBuf>)> {
    let mut created = Vec::new();
    if !root.exists() {
        fs::create_dir_all(root)
            .map_err(|e| format!("Cannot create the output folder {}: {e}", root.display()))?;
    }
    let canon_root = fs::canonicalize(root)
        .map_err(|e| format!("Cannot resolve the output folder {}: {e}", root.display()))?;
    let rel = album_dir.strip_prefix(root).map_err(|_| {
        format!(
            "cd_rip: album directory {} escapes output_dir {}",
            album_dir.display(),
            root.display()
        )
    })?;

    let mut cur = root.to_path_buf();
    for comp in rel.components() {
        let Component::Normal(seg) = comp else {
            cleanup_empty_dirs(&created);
            return Err(format!(
                "cd_rip: refusing unsafe path component in {}",
                album_dir.display()
            ));
        };
        cur.push(seg);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    cleanup_empty_dirs(&created);
                    return Err(format!(
                        "cd_rip: refusing to write through the symlink directory {}",
                        cur.display()
                    ));
                }
                if !meta.is_dir() {
                    cleanup_empty_dirs(&created);
                    return Err(format!(
                        "cd_rip: path {} exists and is not a directory",
                        cur.display()
                    ));
                }
            }
            Err(_) => {
                if let Err(e) = fs::create_dir(&cur) {
                    cleanup_empty_dirs(&created);
                    return Err(format!(
                        "Cannot create the library folder {}: {e}",
                        cur.display()
                    ));
                }
                created.push(cur.clone());
            }
        }
    }

    let canon_album = fs::canonicalize(&cur).map_err(|e| {
        cleanup_empty_dirs(&created);
        format!("Cannot resolve the library folder {}: {e}", cur.display())
    })?;
    if !canon_album.starts_with(&canon_root) || canon_album == canon_root {
        cleanup_empty_dirs(&created);
        return Err(format!(
            "cd_rip: album folder {} resolves outside output_dir {}",
            album_dir.display(),
            root.display()
        ));
    }
    Ok((canon_root, canon_album, created))
}

fn cleanup_empty_dirs(created: &[PathBuf]) {
    for dir in created.iter().rev() {
        let _ = fs::remove_dir(dir);
    }
}

/// Resolve one output file strictly inside `album_dir` and `canon_root`.
fn resolve_contained_output_file(
    canon_root: &Path,
    canon_album_dir: &Path,
    album_dir: &Path,
    file_name: &str,
) -> R<PathBuf> {
    if file_name.is_empty()
        || file_name == "."
        || file_name == ".."
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains('\0')
    {
        return Err(format!(
            "cd_rip: refusing unsafe output file name {file_name:?}"
        ));
    }
    let mut comps = Path::new(file_name).components();
    let single_normal =
        matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none();
    if !single_normal {
        return Err(format!(
            "cd_rip: refusing output file name {file_name:?} because it is not a single file name"
        ));
    }
    let canon_candidate = canon_album_dir.join(file_name);
    if canon_candidate.parent() != Some(canon_album_dir) || !canon_candidate.starts_with(canon_root)
    {
        return Err(format!(
            "cd_rip: output file {file_name:?} escapes output directory"
        ));
    }
    let output_path = album_dir.join(file_name);
    if let Ok(meta) = fs::symlink_metadata(&output_path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "cd_rip: refusing to write through the symlink {}",
                output_path.display()
            ));
        }
        if meta.is_dir() {
            return Err(format!(
                "cd_rip: refusing to overwrite the existing directory {}",
                output_path.display()
            ));
        }
        if !meta.is_file() {
            return Err(format!(
                "cd_rip: refusing to overwrite non-regular output path {}",
                output_path.display()
            ));
        }
    }
    Ok(output_path)
}

/// Whether `name` (or its stem before `.`) is a reserved Windows device name.
fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Sanitize a single disc metadata value (artist, album, or track title) so it
/// can never inject path separators, traversal segments, control characters, or
/// reserved device names.
fn sanitize_metadata_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.trim().chars() {
        match character {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => out.push('-'),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    while out.contains("..") {
        out = out.replace("..", "--");
    }
    let mut cleaned = out.trim().trim_end_matches('.').trim().to_owned();
    if is_windows_reserved_name(&cleaned) {
        cleaned.push('_');
    }
    cleaned
}

/// Sanitize metadata for folder naming, falling back to `fallback` if the raw
/// disc metadata consists solely of unsafe or empty characters (e.g. `".."`).
fn sanitize_path_metadata(value: &str, fallback: &str) -> String {
    let cleaned = sanitize_metadata_segment(value);
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." || cleaned.chars().all(|c| c == '-')
    {
        fallback.to_owned()
    } else {
        cleaned
    }
}

/// Make one path component safe to put on disk.
fn safe_component(value: &str) -> R<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err("cd_rip: a name on the disc is empty".to_owned());
    }
    let mut out = String::with_capacity(trimmed.len());
    for character in trimmed.chars() {
        match character {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => out.push('-'),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    let mut out = out.trim().trim_end_matches('.').trim().to_owned();
    if out.is_empty() || out == "." || out == ".." {
        return Err(format!(
            "cd_rip: refusing the name {value:?} because it cannot be a folder name"
        ));
    }
    if is_windows_reserved_name(&out) {
        out.push('_');
    }
    let mut comps = Path::new(&out).components();
    let single_normal =
        matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none();
    if !single_normal {
        return Err(format!(
            "cd_rip: refusing the name {value:?} because it is not a single path component"
        ));
    }
    Ok(out)
}

/// Validate one literal segment of `name_template` outside `{...}` placeholders.
fn validate_template_literal(segment: &str) -> R<()> {
    for ch in segment.chars() {
        if matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_control() {
            return Err(format!(
                "cd_rip: the name template contains disallowed path character {ch:?}"
            ));
        }
    }
    if segment.contains("..") {
        return Err("cd_rip: the name template must not contain '..'".to_owned());
    }
    Ok(())
}

/// Render a safe single-component file name stem from the template and
/// sanitized track metadata.
fn render_name(template: &str, index: usize, title: &str, artist: &str, album: &str) -> R<String> {
    let safe_title = sanitize_path_metadata(title, &format!("Track {index:02}"));
    let safe_artist = sanitize_path_metadata(artist, UNKNOWN_ARTIST);
    let safe_album = sanitize_path_metadata(album, UNKNOWN_ALBUM);

    let mut out = String::with_capacity(template.len() + safe_title.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let literal = &rest[..open];
        validate_template_literal(literal)?;
        out.push_str(literal);
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else {
            return Err(format!(
                "cd_rip: the name template has an unclosed placeholder at byte {open}"
            ));
        };
        let name = &after[..close];
        match name {
            "index" => out.push_str(&format!("{index:02}")),
            "track" => out.push_str(&index.to_string()),
            "title" => out.push_str(&safe_title),
            "artist" => out.push_str(&safe_artist),
            "album" => out.push_str(&safe_album),
            other => {
                return Err(format!(
                    "cd_rip: the name template placeholder {{{other}}} is unknown; use index, track, title, artist or album"
                ))
            }
        }
        rest = &after[close + 1..];
    }
    validate_template_literal(rest)?;
    out.push_str(rest);
    let trimmed = out.trim();
    if trimmed.is_empty() {
        return Err("cd_rip: the name template renders an empty name".to_owned());
    }
    safe_component(trimmed)
}

/// Refuse to replace symlinks, directories, non-regular paths, or an existing
/// file the caller did not ask to replace.
fn refuse_existing(path: &Path, overwrite: bool) -> R<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "cd_rip: refusing to write through the symlink {}",
                    path.display()
                ));
            }
            if metadata.is_dir() {
                return Err(format!(
                    "cd_rip: refusing to overwrite the existing directory {}",
                    path.display()
                ));
            }
            if !metadata.is_file() {
                return Err(format!(
                    "cd_rip: refusing to overwrite non-regular output path {}",
                    path.display()
                ));
            }
            if !overwrite {
                return Err(format!(
                    "cd_rip: refusing to overwrite the existing file {}",
                    path.display()
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "cd_rip: cannot inspect output path {}: {e}",
            path.display()
        )),
    }
}

/// Outcome of writing or updating the album `track-sheet.json` sidecar.
struct TrackSheetOutcome {
    path: Option<String>,
    status: &'static str,
    error: Option<String>,
}

impl TrackSheetOutcome {
    fn written(path: String) -> Self {
        Self {
            path: Some(path),
            status: "written",
            error: None,
        }
    }

    fn updated(path: String) -> Self {
        Self {
            path: Some(path),
            status: "updated",
            error: None,
        }
    }

    fn refused(reason: String) -> Self {
        Self {
            path: None,
            status: "refused",
            error: Some(reason),
        }
    }

    fn failed(reason: String) -> Self {
        Self {
            path: None,
            status: "failed",
            error: Some(reason),
        }
    }

    fn skipped(status: &'static str) -> Self {
        Self {
            path: None,
            status,
            error: None,
        }
    }
}

/// Check whether an existing track-sheet entry refers to the same track output
/// as an incoming ripped track entry.
fn track_sheet_entries_match(existing: &Value, incoming: &Value) -> bool {
    let ex_out = existing.get("output").and_then(Value::as_str);
    let in_out = incoming.get("output").and_then(Value::as_str);
    match (ex_out, in_out) {
        (Some(a), Some(b)) => a == b,
        _ => {
            let ex_num = existing.get("number").and_then(Value::as_u64);
            let in_num = incoming.get("number").and_then(Value::as_u64);
            ex_num.is_some() && ex_num == in_num
        }
    }
}

/// Merge `ripped` into an existing `track-sheet.json` while preserving earlier
/// entries and honoring `overwrite`.
///
/// Returns:
/// - `Ok(Some(doc))` when the existing file was a valid track sheet for this
///   album and merged without an unpermitted overwrite.
/// - `Ok(None)` when the existing file was not a valid/matching track sheet
///   and `overwrite` is true so a fresh sheet should replace it.
/// - `Err(reason)` when `overwrite` is false and writing would clobber an
///   incompatible file or a conflicting existing entry.
fn merge_existing_track_sheet(
    path: &Path,
    existing_bytes: &[u8],
    album: &str,
    artist: &str,
    meta: &DiscMeta,
    ripped: &[RippedTrack],
    overwrite: bool,
) -> R<Option<Value>> {
    let parsed: Value = match serde_json::from_slice(existing_bytes) {
        Ok(v) => v,
        Err(e) => {
            if overwrite {
                return Ok(None);
            }
            return Err(format!(
                "cd_rip: refusing to overwrite the existing track sheet {} because it is not valid JSON ({e})",
                path.display()
            ));
        }
    };
    let Some(existing_obj) = parsed.as_object() else {
        if overwrite {
            return Ok(None);
        }
        return Err(format!(
            "cd_rip: refusing to overwrite the existing track sheet {} because it is not a track-sheet object",
            path.display()
        ));
    };
    let Some(existing_tracks) = existing_obj.get("tracks").and_then(Value::as_array) else {
        if overwrite {
            return Ok(None);
        }
        return Err(format!(
            "cd_rip: refusing to overwrite the existing track sheet {} because it has no tracks array",
            path.display()
        ));
    };
    if !existing_tracks.iter().all(Value::is_object) {
        if overwrite {
            return Ok(None);
        }
        return Err(format!(
            "cd_rip: refusing to overwrite the existing track sheet {} because its tracks array contains non-object entries",
            path.display()
        ));
    }
    if let Some(existing_album) = existing_obj.get("album").and_then(Value::as_str) {
        if existing_album != album {
            if overwrite {
                return Ok(None);
            }
            return Err(format!(
                "cd_rip: refusing to overwrite the existing track sheet {} belonging to album {:?}",
                path.display(),
                existing_album
            ));
        }
    }

    let mut merged_tracks = existing_tracks.clone();
    let incoming_entries: Vec<Value> = ripped
        .iter()
        .map(|track| {
            serde_json::to_value(track)
                .map_err(|e| format!("Cannot serialize track sheet entry: {e}"))
        })
        .collect::<R<Vec<Value>>>()?;

    for incoming in incoming_entries {
        let incoming_failed = incoming.get("status").and_then(Value::as_str) == Some("failed");
        if let Some(idx) = merged_tracks
            .iter()
            .position(|existing| track_sheet_entries_match(existing, &incoming))
        {
            let existing_failed =
                merged_tracks[idx].get("status").and_then(Value::as_str) == Some("failed");
            if existing_failed {
                merged_tracks[idx] = incoming;
            } else if incoming_failed {
                // Failed staged writes never replaced the existing track file on disk;
                // keep the completed entry in the sheet intact.
            } else if overwrite {
                merged_tracks[idx] = incoming;
            } else {
                let track_label = incoming
                    .get("number")
                    .and_then(Value::as_u64)
                    .map(|n| format!("track {n}"))
                    .unwrap_or_else(|| "track".to_owned());
                return Err(format!(
                    "cd_rip: refusing to overwrite existing entry for {track_label} in {}",
                    path.display()
                ));
            }
        } else {
            merged_tracks.push(incoming);
        }
    }

    merged_tracks.sort_by_key(|entry| {
        entry
            .get("number")
            .and_then(Value::as_u64)
            .unwrap_or(u64::MAX)
    });

    let mut merged_obj = existing_obj.clone();
    if overwrite || !merged_obj.contains_key("album") || merged_obj["album"].is_null() {
        merged_obj.insert("album".to_owned(), json!(album));
    }
    if overwrite || !merged_obj.contains_key("artist") || merged_obj["artist"].is_null() {
        merged_obj.insert("artist".to_owned(), json!(artist));
    }
    if (overwrite && meta.genre.is_some())
        || !merged_obj.contains_key("genre")
        || merged_obj["genre"].is_null()
    {
        merged_obj.insert("genre".to_owned(), json!(meta.genre));
    }
    if (overwrite && meta.year.is_some())
        || !merged_obj.contains_key("year")
        || merged_obj["year"].is_null()
    {
        merged_obj.insert("year".to_owned(), json!(meta.year));
    }
    merged_obj.insert("tracks".to_owned(), Value::Array(merged_tracks));
    Ok(Some(Value::Object(merged_obj)))
}

/// Write or update the track sheet that sits beside the tracks of an album,
/// honoring `overwrite`, preserving earlier entries when adding tracks, and
/// reporting sidecar refusals or I/O errors without hiding completed tracks.
fn write_track_sheet(
    canon_root: &Path,
    canon_album_dir: &Path,
    album_dir: &Path,
    album: &str,
    artist: &str,
    meta: &DiscMeta,
    ripped: &[RippedTrack],
    overwrite: bool,
) -> TrackSheetOutcome {
    let path = match resolve_contained_output_file(
        canon_root,
        canon_album_dir,
        album_dir,
        "track-sheet.json",
    ) {
        Ok(p) => p,
        Err(err) => return TrackSheetOutcome::refused(err),
    };

    let existing_meta = match fs::symlink_metadata(&path) {
        Ok(md) => Some(md),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return TrackSheetOutcome::failed(format!(
                "Cannot inspect the track sheet {}: {e}",
                path.display()
            ));
        }
    };

    let (document, publish_overwrite, status_is_update) = match existing_meta {
        None => (
            json!({
                "album": album,
                "artist": artist,
                "genre": meta.genre,
                "year": meta.year,
                "tracks": ripped,
            }),
            false,
            false,
        ),
        Some(md) => {
            if md.file_type().is_symlink() {
                return TrackSheetOutcome::refused(format!(
                    "cd_rip: refusing to write through the symlink {}",
                    path.display()
                ));
            }
            if md.is_dir() {
                return TrackSheetOutcome::refused(format!(
                    "cd_rip: refusing to overwrite the existing directory {}",
                    path.display()
                ));
            }
            if !md.is_file() {
                return TrackSheetOutcome::refused(format!(
                    "cd_rip: refusing to overwrite non-regular track sheet path {}",
                    path.display()
                ));
            }
            let (existing_bytes, _existing_lease) =
                match media::read_file_budgeted(&path, "cd_rip:track_sheet", "track sheet") {
                    Ok(res) => res,
                    Err(e) => {
                        if overwrite {
                            (Vec::new(), crate::memory_budget::BudgetLease::empty())
                        } else {
                            return TrackSheetOutcome::failed(e);
                        }
                    }
                };
            match merge_existing_track_sheet(
                &path,
                &existing_bytes,
                album,
                artist,
                meta,
                ripped,
                overwrite,
            ) {
                Ok(Some(merged)) => (merged, true, true),
                Ok(None) => (
                    json!({
                        "album": album,
                        "artist": artist,
                        "genre": meta.genre,
                        "year": meta.year,
                        "tracks": ripped,
                    }),
                    true,
                    false,
                ),
                Err(reason) => return TrackSheetOutcome::refused(reason),
            }
        }
    };

    let (staged, mut file) = match StagedOutput::create(path.clone()) {
        Ok(pair) => pair,
        Err(err) => return TrackSheetOutcome::failed(err),
    };
    let bytes = match serde_json::to_vec_pretty(&document) {
        Ok(b) => b,
        Err(e) => {
            return TrackSheetOutcome::failed(format!(
                "cd_rip: cannot render the track sheet: {e}"
            ));
        }
    };
    let write_res = (|| -> R<()> {
        file.write_all(&bytes).map_err(|e| {
            format!(
                "cd_rip: cannot write the track sheet {}: {e}",
                path.display()
            )
        })?;
        file.flush().map_err(|e| {
            format!(
                "cd_rip: cannot flush the track sheet {}: {e}",
                path.display()
            )
        })?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        return TrackSheetOutcome::failed(err);
    }
    if let Err(err) = staged.publish(publish_overwrite) {
        return if err.contains("refusing to overwrite") || err.contains("symlink") {
            TrackSheetOutcome::refused(err)
        } else {
            TrackSheetOutcome::failed(err)
        };
    }
    if status_is_update {
        TrackSheetOutcome::updated(path.display().to_string())
    } else {
        TrackSheetOutcome::written(path.display().to_string())
    }
}

/// Stream the SHA-256 digest of a file using a fixed 64 KiB buffer.
fn sha256_of(path: &Path) -> R<String> {
    use sha2::{Digest, Sha256};
    let mut file =
        File::open(path).map_err(|e| format!("cd_rip: cannot read {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("cd_rip: cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_name_template_renders_the_placeholders_it_carries() {
        let name = render_name("{index} - {title}", 3, "Opening", "The Lantern", "Night").unwrap();
        assert_eq!(name, "03 - Opening");
        let name = render_name(
            "{track}. {artist} - {album}",
            3,
            "Opening",
            "The Lantern",
            "Night",
        )
        .unwrap();
        assert_eq!(name, "3. The Lantern - Night");
    }

    #[test]
    fn an_unknown_placeholder_is_refused() {
        assert!(render_name("{nope}", 1, "t", "a", "b").is_err());
    }

    #[test]
    fn malicious_metadata_and_templates_cannot_escape_output_dir() {
        // Traversal in template is refused outright.
        assert!(render_name("../{index} - {title}", 1, "Song", "Artist", "Album").is_err());
        assert!(render_name("..\\{title}", 1, "Song", "Artist", "Album").is_err());
        assert!(render_name("sub/{title}", 1, "Song", "Artist", "Album").is_err());

        // Traversal in track title/artist/album metadata is sanitized into a single safe component.
        let rendered = render_name(
            "{index} - {title}",
            1,
            "../../../outside\\escape",
            "../EvilArtist",
            "../../EvilAlbum",
        )
        .expect("sanitized metadata renders safely");
        assert!(!rendered.contains('/'));
        assert!(!rendered.contains('\\'));
        assert!(!rendered.contains(".."));

        let root = Path::new("library");
        let album_dir = library_album_dir(root, "../../../evil", "..").unwrap();
        assert!(album_dir.starts_with(root.join(LIBRARY_CATEGORY)));
        assert!(!album_dir
            .components()
            .any(|c| matches!(c, Component::ParentDir)));
    }

    #[test]
    fn a_path_component_is_never_a_path() {
        assert_eq!(safe_component("AC/DC").unwrap(), "AC-DC");
        assert_eq!(safe_component("..").is_err(), true);
        assert_eq!(safe_component("  ").is_err(), true);
        assert_eq!(safe_component("CON").unwrap(), "CON_");
        assert_eq!(safe_component("nul.txt").unwrap(), "nul.txt_");
    }

    #[test]
    fn the_saved_defaults_allowlist_refuses_a_request_field() {
        let mut values = Map::new();
        values.insert("source".to_owned(), json!("/dev/sr0"));
        assert!(validate_defaults(&values).is_err());
    }

    #[test]
    fn the_saved_defaults_allowlist_accepts_the_operations_own_fields() {
        let mut values = Map::new();
        values.insert("output_format".to_owned(), json!("flac"));
        values.insert("write_tags".to_owned(), json!(true));
        values.insert("extraction_mode".to_owned(), json!("secure"));
        values.insert("verify_reads".to_owned(), json!(3));
        values.insert("max_rereads".to_owned(), json!(16));
        values.insert("jitter_correction".to_owned(), json!(true));
        values.insert("overlap_frames".to_owned(), json!(4));
        values.insert("read_offset_samples".to_owned(), json!(6));
        values.insert("abort_on_unrecoverable".to_owned(), json!(false));
        values.insert("block_frames".to_owned(), json!(75));
        validate_defaults(&values).expect("the fields are accepted");
    }

    #[test]
    fn an_unsupported_format_or_mode_is_refused() {
        let mut values = Map::new();
        values.insert("output_format".to_owned(), json!("8-track"));
        assert!(validate_defaults(&values).is_err());

        let mut bad_mode = Map::new();
        bad_mode.insert("extraction_mode".to_owned(), json!("warp"));
        assert!(validate_defaults(&bad_mode).is_err());

        let mut bad_verify = Map::new();
        bad_verify.insert("verify_reads".to_owned(), json!(0));
        assert!(validate_defaults(&bad_verify).is_err());

        let mut bad_block = Map::new();
        bad_block.insert("block_frames".to_owned(), json!(0));
        assert!(validate_defaults(&bad_block).is_err());
    }
}
