//! Ripping an audio CD into the library.
//!
//! The operation reads a CD-DA from an optical drive or from a disc image,
//! takes the table of contents and the CD-TEXT from it, and writes the
//! selected tracks into the library as audio files that carry the disc's
//! own metadata.
//!
//! The audio itself is never held whole: the sectors arrive in blocks and go
//! straight into the file being written. A WAV file takes them as they come;
//! the other containers are rendered by the product's own encoders, which
//! take the whole track.
//!
//! This is intake. Mastering an audio CD, and burning one, belong to the
//! disc mastering engine.

pub mod cdtext;
pub mod media;
pub mod toc;
pub mod writer;

use crate::audio_track_splitter::stream::OutputFormat;
use crate::audio_track_splitter::tags::TrackTags;
use media::{CddaMedia, Source, READ_BLOCK_FRAMES};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The result type every entry point of this operation returns.
pub type R<T> = Result<T, String>;

/// The output formats a ripped track can be written in.
pub const OUTPUT_FORMAT_CHOICES: &[&str] = &[
    "wav", "flac", "mp3", "mp2", "ogg", "opus", "m4a", "alac", "aiff",
];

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
    Ok(RipSettings {
        output_format,
        name_template: name_template.to_owned(),
        write_tags: request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS),
        write_track_sheet: request.write_track_sheet.unwrap_or(DEFAULT_WRITE_TRACK_SHEET),
        include_pregap: request.include_pregap.unwrap_or(DEFAULT_INCLUDE_PREGAP),
        overwrite: request.overwrite.unwrap_or(DEFAULT_OVERWRITE),
        bitrate_kbps,
    })
}

/// Report what the operation can do and which settings it would run with.
fn status(settings: &RipSettings) -> R<Value> {
    Ok(json!({
        "action": "status",
        "capabilities": ["status", "drives", "inspect", "cdtext", "rip"],
        "output_formats": OUTPUT_FORMAT_CHOICES,
        "output_format": settings.output_format,
        "name_template": settings.name_template,
        "write_tags": settings.write_tags,
        "write_track_sheet": settings.write_track_sheet,
        "include_pregap": settings.include_pregap,
        "overwrite": settings.overwrite,
        "bitrate_kbps": settings.bitrate_kbps,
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

/// The disc behind a source, with its table of contents and its CD-TEXT.
struct Disc {
    source: Source,
    toc: toc::Toc,
    cd_text: Option<cdtext::CdText>,
    cd_text_error: Option<String>,
    sheet_titles: std::collections::BTreeMap<u8, (Option<String>, Option<String>)>,
    sheet_genre: Option<String>,
    sheet_date: Option<String>,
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
    let sheet_titles = match &source {
        Source::Image(image) => image.sheet_titles().clone(),
        Source::Drive(_) => std::collections::BTreeMap::new(),
    };
    let (sheet_genre, sheet_date) = match &source {
        Source::Image(image) => (
            image.sheet_genre().map(str::to_owned),
            image.sheet_date().map(str::to_owned),
        ),
        Source::Drive(_) => (None, None),
    };
    Ok(Disc {
        source,
        toc,
        cd_text,
        cd_text_error,
        sheet_titles,
        sheet_genre,
        sheet_date,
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
fn disc_meta(disc: &Disc, request: &RipRequest) -> (DiscMeta, std::collections::BTreeMap<u8, TrackMeta>) {
    let mut meta = DiscMeta::default();
    let mut tracks: std::collections::BTreeMap<u8, TrackMeta> = std::collections::BTreeMap::new();
    if let Some(text) = &disc.cd_text {
        meta.album = text.album_title.clone();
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
    for (number, (title, performer)) in &disc.sheet_titles {
        let entry = tracks.entry(*number).or_default();
        if entry.title.is_none() {
            entry.title = title.clone();
        }
        if entry.performer.is_none() {
            entry.performer = performer.clone();
        }
    }
    // A sheet records the genre and the date of the disc itself, so they
    // stand in when the CD-TEXT carries neither.
    if meta.genre.is_none() {
        meta.genre = disc.sheet_genre.clone();
    }
    if meta.year.is_none() {
        meta.year = disc.sheet_date.clone();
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
    let source_path = request.source.as_deref().ok_or(
        "cd_rip: the inspect action needs a source: an optical drive or a disc image",
    )?;
    let disc = open_disc(source_path)?;
    let (meta, tracks) = disc_meta(&disc, request);
    let artist = album_artist(&meta, &tracks);
    let album = meta.album.clone().unwrap_or_else(|| UNKNOWN_ALBUM.to_owned());
    let track_values: Vec<Value> = disc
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
            })
        })
        .collect();
    let source_kind = disc.source.describe();
    let cd_text_value = match (&disc.cd_text, &disc.cd_text_error) {
        (Some(text), _) => json!({
            "present": true,
            "album_title": text.album_title,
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
        "total_frames": disc.toc.total_frames(),
        "duration_ms": disc.toc.duration_ms(),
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
    let (meta, tracks) = disc_meta(&disc, request);
    let source_kind = disc.source.describe();
    let cd_text_value = match (&disc.cd_text, &disc.cd_text_error) {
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

/// What one ripped track produced.
#[derive(Debug, Clone, Serialize)]
struct RippedTrack {
    number: u8,
    title: String,
    performer: String,
    album: String,
    start_msf: String,
    frames: u64,
    duration_ms: u64,
    output: String,
    bytes: u64,
    sha256: String,
    tags: TrackTags,
}

/// Rip the selected tracks of a disc into the library.
fn rip(request: &RipRequest, settings: &RipSettings) -> R<Value> {
    let source_path = request
        .source
        .as_deref()
        .ok_or("cd_rip: the rip action needs a source: an optical drive or a disc image")?;
    let output_dir = request
        .output_dir
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or("cd_rip: the rip action needs an output_dir: the library folder the tracks go into")?;
    let output_format = OutputFormat::from_option(&settings.output_format)
        .map_err(|e| format!("cd_rip: {e}"))?;

    let mut disc = open_disc(source_path)?;
    let (meta, tracks) = disc_meta(&disc, request);
    let artist = album_artist(&meta, &tracks);
    let album = meta.album.clone().unwrap_or_else(|| UNKNOWN_ALBUM.to_owned());

    let selected = select_tracks(&disc.toc, request.tracks.as_deref())?;
    let album_dir = library_album_dir(Path::new(output_dir), &artist, &album)?;
    fs::create_dir_all(&album_dir)
        .map_err(|e| format!("Cannot create the library folder {}: {e}", album_dir.display()))?;

    let mut ripped: Vec<RippedTrack> = Vec::with_capacity(selected.len());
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
        let output_path = album_dir.join(&file_name);
        refuse_existing(&output_path, settings.overwrite)?;

        let start = if settings.include_pregap {
            track.pregap_start_frame.unwrap_or(track.start_frame)
        } else {
            track.start_frame
        };
        let frames = track.end_frame.saturating_sub(start) + 1;

        let info = InfoTagsFor {
            title: title.clone(),
            artist: performer.clone(),
            album: album.clone(),
            track: Some(track.number as u16),
            genre: meta.genre.clone(),
            year: meta.year.clone(),
        };
        let tags = TrackTags {
            title: if settings.write_tags { Some(title.clone()) } else { None },
            artist: if settings.write_tags {
                Some(performer.clone())
            } else {
                None
            },
            album_artist: if settings.write_tags { Some(artist.clone()) } else { None },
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
            genre: if settings.write_tags { meta.genre.clone() } else { None },
            year: if settings.write_tags {
                meta.year.as_deref().and_then(|y| y.parse::<u16>().ok())
            } else {
                None
            },
            ..TrackTags::default()
        };

        let mut writer = if matches!(output_format, OutputFormat::Wav) {
            writer::TrackWriter::wav(&output_path, Some(&info.into()))?
        } else {
            writer::TrackWriter::encoded(output_format, tags.clone(), settings.bitrate_kbps)
        };

        let mut remaining = frames;
        let mut cursor = start;
        while remaining > 0 {
            let block = remaining.min(READ_BLOCK_FRAMES as u64) as u32;
            let bytes = disc.source.read_frames(cursor, block)?;
            writer.write_samples(&bytes)?;
            cursor += block as u64;
            remaining -= block as u64;
        }
        let bytes = writer.finish(&output_path)?;
        let sha256 = sha256_of(&output_path)?;

        ripped.push(RippedTrack {
            number: track.number,
            title,
            performer,
            album: album.clone(),
            start_msf: track.start_msf(),
            frames,
            duration_ms: track.duration_ms(),
            output: output_path.display().to_string(),
            bytes,
            sha256,
            tags,
        });
    }

    let track_sheet = if settings.write_track_sheet {
        Some(write_track_sheet(&album_dir, &album, &artist, &meta, &ripped)?)
    } else {
        None
    };

    let total_bytes: u64 = ripped.iter().map(|t| t.bytes).sum();
    Ok(json!({
        "action": "rip",
        "source": source_path,
        "source_kind": disc.source.describe(),
        "album": album,
        "artist": artist,
        "genre": meta.genre,
        "output_format": output_format.name(),
        "output_dir": album_dir.display().to_string(),
        "cd_text": match (&disc.cd_text, &disc.cd_text_error) {
            (Some(text), _) => json!({ "present": true, "pack_count": text.packs.len() }),
            (None, Some(reason)) => json!({ "present": false, "reason": reason }),
            (None, None) => json!({ "present": false }),
        },
        "written": ripped.len(),
        "bytes": total_bytes,
        "tracks": ripped,
        "track_sheet": track_sheet,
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
        if !selected.iter().any(|t: &toc::Track| t.number == track.number) {
            selected.push(track.clone());
        }
    }
    selected.sort_by_key(|t| t.number);
    Ok(selected)
}

/// The library folder one album's tracks go into.
fn library_album_dir(root: &Path, artist: &str, album: &str) -> R<PathBuf> {
    if root
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(format!(
            "cd_rip: refusing the library folder {} because it contains '..'",
            root.display()
        ));
    }
    let artist = safe_component(artist)?;
    let album = safe_component(album)?;
    Ok(root.join(LIBRARY_CATEGORY).join(artist).join(album))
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
    let out = out.trim().trim_end_matches('.').trim().to_owned();
    if out.is_empty() || out == "." || out == ".." {
        return Err(format!(
            "cd_rip: refusing the name {value:?} because it cannot be a folder name"
        ));
    }
    Ok(out)
}

/// Render a file name from the template.
fn render_name(
    template: &str,
    index: usize,
    title: &str,
    artist: &str,
    album: &str,
) -> R<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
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
            "title" => out.push_str(title),
            "artist" => out.push_str(artist),
            "album" => out.push_str(album),
            other => {
                return Err(format!(
                    "cd_rip: the name template placeholder {{{other}}} is unknown; use index, track, title, artist or album"
                ))
            }
        }
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    let out = out.trim().to_owned();
    if out.is_empty() {
        return Err("cd_rip: the name template renders an empty name".to_owned());
    }
    Ok(out)
}

/// Refuse to replace a file the caller did not ask to replace.
fn refuse_existing(path: &Path, overwrite: bool) -> R<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "cd_rip: refusing to write through the symlink {}",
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
        Err(_) => Ok(()),
    }
}

/// Write the track sheet that sits beside the tracks of an album.
fn write_track_sheet(
    album_dir: &Path,
    album: &str,
    artist: &str,
    meta: &DiscMeta,
    ripped: &[RippedTrack],
) -> R<String> {
    let path = album_dir.join("track-sheet.json");
    let document = json!({
        "album": album,
        "artist": artist,
        "genre": meta.genre,
        "year": meta.year,
        "tracks": ripped,
    });
    let bytes = serde_json::to_vec_pretty(&document)
        .map_err(|e| format!("Cannot render the track sheet: {e}"))?;
    let mut file = File::create(&path)
        .map_err(|e| format!("Cannot create the track sheet {}: {e}", path.display()))?;
    file.write_all(&bytes)
        .map_err(|e| format!("Cannot write the track sheet {}: {e}", path.display()))?;
    Ok(path.display().to_string())
}

/// The SHA-256 of a file.
fn sha256_of(path: &Path) -> R<String> {
    use sha2::{Digest, Sha256};
    let bytes = fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_name_template_renders_the_placeholders_it_carries() {
        let name = render_name("{index} - {title}", 3, "Opening", "The Lantern", "Night").unwrap();
        assert_eq!(name, "03 - Opening");
        let name = render_name("{track}. {artist} - {album}", 3, "Opening", "The Lantern", "Night").unwrap();
        assert_eq!(name, "3. The Lantern - Night");
    }

    #[test]
    fn an_unknown_placeholder_is_refused() {
        assert!(render_name("{nope}", 1, "t", "a", "b").is_err());
    }

    #[test]
    fn a_path_component_is_never_a_path() {
        assert_eq!(safe_component("AC/DC").unwrap(), "AC-DC");
        assert_eq!(safe_component("..").is_err(), true);
        assert_eq!(safe_component("  ").is_err(), true);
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
        validate_defaults(&values).expect("the fields are accepted");
    }

    #[test]
    fn an_unsupported_format_is_refused() {
        let mut values = Map::new();
        values.insert("output_format".to_owned(), json!("8-track"));
        assert!(validate_defaults(&values).is_err());
    }
}
