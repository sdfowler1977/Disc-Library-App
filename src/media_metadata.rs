//! Broader in-house media metadata extraction: descriptive, technical,
//! chapter, cover-art and stream metadata from every audio, video and image
//! container the product supports, read with the crate's own parsers and the
//! product's own container readers.
//!
//! The module reads the containers the product catalogues — ISO base media
//! files (MP4/M4V/MOV/M4A), Matroska (MKV/MKA/WebM), MPEG audio (MP3/MP2),
//! FLAC, Ogg (Vorbis/Opus/Ogg FLAC), RIFF WAV, AIFF/AIFC, AVI, ASF (WMA/WMV),
//! MPEG transport streams, FLV, AMR and the still-image containers (JPEG,
//! PNG, TIFF, GIF, BMP, WebP) — and reports what each file states about
//! itself: its title, people and album (descriptive), its duration, bitrate,
//! picture size and track codecs (technical), its chapter markers, its
//! embedded cover art and its individual streams.
//!
//! Extraction never rewrites a file: every container is read as it lies, and
//! a container that states nothing simply reports nothing. A field a request
//! does not select is left out of the report, and a file whose container
//! cannot be read carries a scoped error instead of failing the whole run.

use crate::disc::R;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The image extensions the library catalogues alongside the media files.
pub const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "gif", "bmp", "tif", "tiff", "webp"];

/// The container kinds extraction recognizes, by the name the report carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Container {
    /// An ISO base media file: MP4, M4V, MOV, M4A, M4B, 3GP.
    Mp4,
    /// A Matroska file: MKV, MKA, WebM.
    Matroska,
    /// An MPEG audio file: MP3, MP2.
    Mp3,
    /// AAC in an audio data transport stream.
    Aac,
    /// A native FLAC file.
    Flac,
    /// An Ogg container carrying Vorbis.
    OggVorbis,
    /// An Ogg container carrying Opus.
    OggOpus,
    /// An Ogg container carrying FLAC.
    OggFlac,
    /// A RIFF WAVE file.
    Wav,
    /// An AIFF, AIFC or AINC file.
    Aiff,
    /// An IRCAM sound file (`.sf`).
    Ircam,
    /// A RIFF AVI file.
    Avi,
    /// An Advanced Systems Format file: WMA, WMV, ASF.
    Asf,
    /// An MPEG transport stream: TS, M2TS, MTS, MOD, TOD, TRP.
    MpegTs,
    /// A FLV file.
    Flv,
    /// An AMR audio file.
    Amr,
    /// A JPEG image.
    Jpeg,
    /// A PNG image.
    Png,
    /// A TIFF image.
    Tiff,
    /// A GIF image.
    Gif,
    /// A BMP image.
    Bmp,
    /// a WebP image.
    Webp,
    /// A file whose container is not one of the above.
    Unknown,
}

impl Container {
    /// The name the report and the settings carry for this container.
    pub fn name(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Matroska => "matroska",
            Self::Mp3 => "mp3",
            Self::Aac => "aac",
            Self::Flac => "flac",
            Self::OggVorbis => "ogg_vorbis",
            Self::OggOpus => "ogg_opus",
            Self::OggFlac => "ogg_flac",
            Self::Wav => "wav",
            Self::Aiff => "aiff",
            Self::Ircam => "ircam",
            Self::Avi => "avi",
            Self::Asf => "asf",
            Self::MpegTs => "mpegts",
            Self::Flv => "flv",
            Self::Amr => "amr",
            Self::Jpeg => "jpeg",
            Self::Png => "png",
            Self::Tiff => "tiff",
            Self::Gif => "gif",
            Self::Bmp => "bmp",
            Self::Webp => "webp",
            Self::Unknown => "unknown",
        }
    }
}

/// The field groups one extraction reads, by the name the request and the
/// setting carry.
pub const FIELD_GROUPS: &[&str] = &[
    "descriptive",
    "technical",
    "chapters",
    "cover_art",
    "streams",
];

/// Which field groups one extraction reports. A group left out is simply
/// absent from the report; the file itself is never rewritten, so a narrow
/// selection costs reading time only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldSelection {
    /// The title, people, album and the rest of the tags.
    pub descriptive: bool,
    /// The duration, bitrate, picture size and track codecs.
    pub technical: bool,
    /// The chapter markers the container carries.
    pub chapters: bool,
    /// The embedded cover art.
    pub cover_art: bool,
    /// The individual streams of the container.
    pub streams: bool,
}

impl FieldSelection {
    /// A selection that reads every field group.
    pub fn all() -> Self {
        Self {
            descriptive: true,
            technical: true,
            chapters: true,
            cover_art: true,
            streams: true,
        }
    }

    /// Reads one selection from its text form: an empty text or "all" selects
    /// every group; otherwise a comma, semicolon or space separated list of
    /// [`FIELD_GROUPS`] names. An unknown name is an error naming the
    /// accepted ones.
    pub fn parse(text: &str) -> R<Self> {
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
            return Ok(Self::all());
        }
        let mut selection = Self {
            descriptive: false,
            technical: false,
            chapters: false,
            cover_art: false,
            streams: false,
        };
        let mut seen = 0usize;
        for token in trimmed
            .split([',', ';', ' ', '\t'])
            .map(str::trim)
            .filter(|token| !token.is_empty())
        {
            let lowered = token.to_ascii_lowercase();
            let group = FIELD_GROUPS
                .iter()
                .copied()
                .find(|name| name.eq_ignore_ascii_case(&lowered))
                .ok_or_else(|| {
                    format!(
                        "Unknown media metadata field {token:?}; use {}",
                        FIELD_GROUPS.join(", ")
                    )
                })?;
            match group {
                "descriptive" => selection.descriptive = true,
                "technical" => selection.technical = true,
                "chapters" => selection.chapters = true,
                "cover_art" => selection.cover_art = true,
                _ => selection.streams = true,
            }
            seen += 1;
        }
        if seen == 0 {
            return Ok(Self::all());
        }
        Ok(selection)
    }

    /// The selected group names, in [`FIELD_GROUPS`] order.
    pub fn names(&self) -> Vec<&'static str> {
        FIELD_GROUPS
            .iter()
            .copied()
            .filter(|name| match *name {
                "descriptive" => self.descriptive,
                "technical" => self.technical,
                "chapters" => self.chapters,
                "cover_art" => self.cover_art,
                _ => self.streams,
            })
            .collect()
    }
}

/// Read and write the cover-art bytes as text, so a report can carry them in
/// JSON.
mod base64_bytes {
    use base64::{engine::general_purpose::STANDARD as B64, Engine};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&B64.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(deserializer)?;
        B64.decode(text.as_bytes())
            .map_err(serde::de::Error::custom)
    }
}

/// The descriptive metadata one file states about itself: its tags. Every
/// field is what the container carries and nothing the container does not
/// state, so an untagged file reports an empty record rather than a guess.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Descriptive {
    /// The title the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The artist the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artist: Option<String>,
    /// The artist credited on the album.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub album_artist: Option<String>,
    /// The album the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub album: Option<String>,
    /// The position of the track on its album.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_number: Option<u16>,
    /// How many tracks the album holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_total: Option<u16>,
    /// The disc the track sits on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disc_number: Option<u16>,
    /// How many discs the album holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disc_total: Option<u16>,
    /// The year the container states, when it states a whole one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub year: Option<u16>,
    /// The date the container states in full, when it states more than a year.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    /// The genre the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub genre: Option<String>,
    /// The comment the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
    /// The words of the track, when the container carries any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyrics: Option<String>,
    /// The composer the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composer: Option<String>,
    /// The publisher or organization the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub publisher: Option<String>,
    /// The collection or part-of-set the container states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collection: Option<String>,
    /// The language the container states for its audio, when it states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// The people the container names: performers, writers, directors and
    /// the rest, split on the separators taggers use.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub people: Vec<String>,
    /// The actors credited by container tags, preserved separately from
    /// directors and other roles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub actors: Vec<String>,
    /// The directors credited by container tags, preserved separately from
    /// actors and other roles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub directors: Vec<String>,
    /// Every recognized tag the container carries that no field above
    /// projects, so a re-extraction never drops a value the file states.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tags: BTreeMap<String, String>,
}

/// The technical metadata one file carries: how long it runs, how big it is
/// and what its tracks hold.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Technical {
    /// The duration in seconds, when the file states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f64>,
    /// The overall bitrate in bits per second, computed from the file size
    /// and the duration when both are known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bitrate_bps: Option<u64>,
    /// The sample rate of the primary audio stream, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_hz: Option<u32>,
    /// The channel count of the primary audio stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
    /// The bit depth of the primary audio or video stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bit_depth: Option<u32>,
    /// The picture width of the primary video stream, in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// The picture height of the primary video stream, in pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// The codec identifier of the primary video stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_codec: Option<String>,
    /// The codec identifier of the primary audio stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_codec: Option<String>,
    /// The modification time, in nanoseconds since the epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_ns: Option<i64>,
}

/// One chapter marker a container carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chapter {
    /// The start of the chapter, in seconds.
    pub start_seconds: f64,
    /// The end of the chapter, in seconds, when the container states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_seconds: Option<f64>,
    /// The title of the chapter, when the container names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

/// One piece of cover art a file carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoverArt {
    /// The kind of the picture, such as `image/jpeg` or `image/png`.
    pub mime: String,
    /// The picture width in pixels, when the picture states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// The picture height in pixels, when the picture states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// The size of the picture in bytes.
    pub size_bytes: u64,
    /// The bytes of the picture.
    #[serde(with = "base64_bytes")]
    pub data: Vec<u8>,
}

/// One stream of a container: a video, audio or subtitle track.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Stream {
    /// The position of the stream within the container, from zero.
    pub index: usize,
    /// The kind of the stream: video, audio or subtitle.
    pub kind: String,
    /// The codec identifier of the stream.
    pub codec: String,
    /// The three-letter language code of the stream, when it states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// The name the container gives the stream, when it names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The picture width, in pixels, of a video stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// The picture height, in pixels, of a video stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// The sample rate of an audio stream, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_hz: Option<u32>,
    /// The channel count of an audio stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u32>,
    /// The bit depth of an audio or video stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bit_depth: Option<u32>,
    /// The duration of the stream in seconds, when it states one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f64>,
}

/// Everything one file's extraction found: its container, its size and
/// whatever field groups the request selected.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExtractedMetadata {
    /// The file path the extraction read.
    pub path: String,
    /// The container the file carries, by [`Container::name`].
    pub container: String,
    /// The size of the file in bytes.
    pub size_bytes: u64,
    /// The errors one field group ran into, scoped so one unreadable part
    /// never takes the rest of the extraction down with it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
    /// The descriptive metadata, when the request selected it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub descriptive: Option<Descriptive>,
    /// The technical metadata, when the request selected it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub technical: Option<Technical>,
    /// The chapter markers, when the request selected them and the container
    /// carries any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapters: Option<Vec<Chapter>>,
    /// The cover art, when the request selected it and the file carries any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover_art: Option<Vec<CoverArt>>,
    /// The streams, when the request selected them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub streams: Option<Vec<Stream>>,
}

impl ExtractedMetadata {
    /// Whether every selected field group read cleanly.
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// The report row of one extracted file, as the operation carries it.
    pub fn to_json(&self) -> Value {
        json!({
            "path": self.path,
            "container": self.container,
            "size_bytes": self.size_bytes,
            "ok": self.ok(),
            "errors": self.errors,
            "descriptive": self.descriptive,
            "technical": self.technical,
            "chapters": self.chapters,
            "cover_art": self.cover_art,
            "streams": self.streams,
        })
    }
}

/// Recognizes the container of one file from its leading bytes, falling back
/// to the file extension when the magic says nothing.
pub fn detect_container(path: &Path, head: &[u8]) -> Container {
    if head.starts_with(b"ID3") {
        return if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("aac"))
        {
            Container::Aac
        } else {
            Container::Mp3
        };
    }
    if head.starts_with(b"BM") {
        return Container::Bmp;
    }
    if head.starts_with(b"#!AMR") {
        return Container::Amr;
    }
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Container::Png;
    }
    if head.starts_with(&[0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11]) {
        return Container::Asf;
    }
    if head.len() >= 4 {
        match &head[0..4] {
            b"fLaC" => return Container::Flac,
            b"OggS" => return ogg_container(head),

            b"RIFF" => {
                if head.len() >= 12 {
                    return match &head[8..12] {
                        b"WAVE" => Container::Wav,
                        b"WEBP" => Container::Webp,
                        b"AVI " => Container::Avi,
                        _ => Container::Unknown,
                    };
                }
            }
            b"FORM" => {
                if head.len() >= 12 && matches!(&head[8..12], b"AIFF" | b"AIFC") {
                    return Container::Aiff;
                }
            }
            b"GIF8" => return Container::Gif,

            b"\x1a\x45\xdf\xa3" => return Container::Matroska,
            b"MAC " => return Container::Unknown,

            b"FLV\x01" => return Container::Flv,
            _ => {}
        }
        if disc_library::audio_codecs::ircam::looks_like_ircam(head) {
            return Container::Ircam;
        }
        if head.len() >= 8 && &head[4..8] == b"ftyp" {
            return Container::Mp4;
        }
        if head.len() >= 2 && head[0] == 0xff && head[1] == 0xd8 {
            return Container::Jpeg;
        }
        if head.len() >= 8
            && (matches!(&head[0..4], b"II\x2a\x00" | b"MM\x00\x2a")
                || (head[0] == 0x49 && head[1] == 0x49)
                || (head[0] == 0x4d && head[1] == 0x4d))
        {
            return Container::Tiff;
        }
        if head[0] == 0xff && head[1] & 0xf6 == 0xf0 {
            return Container::Aac;
        }
        // An MPEG frame without an ID3 prefix is still MPEG audio.
        if head.len() >= 2 && head[0] == 0xff && (head[1] & 0xe0) == 0xe0 {
            return Container::Mp3;
        }
        // An MPEG transport stream carries 0x47 every 188 bytes.
        if head.len() > 376 && head[0] == 0x47 && head[188] == 0x47 && head[376] == 0x47 {
            return Container::MpegTs;
        }
    }
    match path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .as_deref()
    {
        Some("mp4" | "m4v" | "mov" | "m4a" | "m4b" | "m4r" | "3gp" | "3g2" | "mp4v" | "f4v") => {
            Container::Mp4
        }
        Some("mkv" | "mka" | "webm" | "mk3d") => Container::Matroska,
        Some("mp3" | "mp2" | "mp1" | "m2a") => Container::Mp3,
        Some("flac") => Container::Flac,
        Some("aac") => Container::Aac,
        Some("ogg" | "oga" | "ogv") => Container::OggVorbis,
        Some("opus") => Container::OggOpus,
        Some("wav" | "wave") => Container::Wav,
        Some("aif" | "aiff" | "aifc" | "ainc") => Container::Aiff,
        Some("sf") => Container::Ircam,
        Some("avi") => Container::Avi,
        Some("asf" | "wmv" | "wma") => Container::Asf,
        Some("ts" | "m2ts" | "mts" | "m2t" | "mod" | "tod" | "trp") => Container::MpegTs,
        Some("flv") => Container::Flv,
        Some("amr") => Container::Amr,
        Some("jpg" | "jpeg") => Container::Jpeg,
        Some("png") => Container::Png,
        Some("tif" | "tiff") => Container::Tiff,
        Some("gif") => Container::Gif,
        Some("bmp") => Container::Bmp,
        Some("webp") => Container::Webp,
        _ => Container::Unknown,
    }
}

/// Reads the first `count` bytes of one file for container detection.
fn read_head(path: &Path, count: usize) -> R<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("media_metadata: opening {}: {e}", path.display()))?;
    let mut head = vec![0u8; count];
    let read = file
        .read(&mut head)
        .map_err(|e| format!("media_metadata: reading {}: {e}", path.display()))?;
    head.truncate(read);
    Ok(head)
}

/// The Ogg container kind from its first page's leading packet.
fn ogg_container(head: &[u8]) -> Container {
    // The identification packet starts after the page header (27 bytes) and
    // that page's segment table.
    if head.len() < 28 {
        return Container::OggVorbis;
    }
    let start = 27 + usize::from(head[26]);
    if head.len() >= start + 8 && &head[start..start + 8] == b"OpusHead" {
        return Container::OggOpus;
    }
    if head.len() >= start + 7 && &head[start..start + 7] == b"\x01vorbis" {
        return Container::OggVorbis;
    }
    if head.len() >= start + 5 && &head[start..start + 5] == b"\x7fFLAC" {
        return Container::OggFlac;
    }
    Container::OggVorbis
}

/// Splits one tag value into individual people on the separators containers
/// and taggers use.
fn split_people(value: &str) -> Vec<String> {
    value
        .split([',', ';', '/'])
        .map(str::trim)
        .filter(|person| !person.is_empty())
        .map(|person| person.to_owned())
        .collect()
}

/// The first four-digit year a text carries, if any.
fn year_from_date(text: &str) -> Option<u16> {
    crate::audio_track_splitter::tags::extract_year(text)
}

/// Stores one Vorbis-comment, MKV tag or RIFF INFO field into the
/// descriptive record. The recognized keys project onto the fields above;
/// every other recognized key lands in the record's tag map so a
/// re-extraction never drops a value the file states.
fn apply_tag_key(descriptive: &mut Descriptive, raw_key: &str, value: &str) {
    let key = raw_key.trim().to_ascii_uppercase();
    let value = value.trim();
    if key.is_empty() || value.is_empty() {
        return;
    }
    let mapped = match key.as_str() {
        "TITLE" => "title",
        "SUBTITLE" => "subtitle",
        "ARTIST" => "artist",
        "ALBUMARTIST" | "ALBUM ARTIST" => "album_artist",
        "ALBUM" => "album",
        "DATE" | "YEAR" => "date",
        "TRACKNUMBER" | "TRACK" => "tracknumber",
        "TRACKTOTAL" | "TOTALTRACKS" => "tracktotal",
        "DISCNUMBER" | "DISC" => "discnumber",
        "DISCTOTAL" | "TOTALDISCS" => "disctotal",
        "GENRE" => "genre",
        "COMMENT" | "DESCRIPTION" => "comment",
        "LYRICS" | "UNSYNCEDLYRICS" => "lyrics",
        "COMPOSER" => "composer",
        "ORGANIZATION" | "PUBLISHER" => "publisher",
        "PART_OF_SET" | "PARTOFSET" | "SET" | "GROUPING" | "COLLECTION" => "collection",
        "LANGUAGE" => "language",
        "ACTOR" | "ACTORS" | "CAST" => "actors",
        "DIRECTOR" | "DIRECTORS" => "directors",
        _ => "tags",
    };
    match mapped {
        "title" => {
            descriptive.title.get_or_insert_with(|| value.to_owned());
        }
        "subtitle" => {
            descriptive
                .tags
                .entry("SUBTITLE".to_owned())
                .or_insert_with(|| value.to_owned());
        }
        "artist" => {
            descriptive.artist.get_or_insert_with(|| value.to_owned());
        }
        "album_artist" => {
            descriptive
                .album_artist
                .get_or_insert_with(|| value.to_owned());
        }
        "album" => {
            descriptive.album.get_or_insert_with(|| value.to_owned());
        }
        "date" => {
            let full = descriptive.date.get_or_insert_with(|| value.to_owned());
            if full.len() < value.len() {
                *full = value.to_owned();
            }
            if descriptive.year.is_none() {
                descriptive.year = year_from_date(value);
            }
        }
        "tracknumber" => {
            let (number, total) = value.split_once('/').unwrap_or((value, ""));
            if let Ok(number) = number.trim().parse::<u16>() {
                descriptive.track_number.get_or_insert(number);
                if !total.trim().is_empty() {
                    if let Ok(total) = total.trim().parse::<u16>() {
                        descriptive.track_total.get_or_insert(total);
                    }
                }
            } else {
                descriptive
                    .tags
                    .entry(key.clone())
                    .or_insert_with(|| value.to_owned());
            }
        }
        "tracktotal" => {
            if let Ok(total) = value.parse::<u16>() {
                descriptive.track_total.get_or_insert(total);
            }
        }
        "discnumber" => {
            let (number, total) = value.split_once('/').unwrap_or((value, ""));
            if let Ok(number) = number.trim().parse::<u16>() {
                descriptive.disc_number.get_or_insert(number);
                if !total.trim().is_empty() {
                    if let Ok(total) = total.trim().parse::<u16>() {
                        descriptive.disc_total.get_or_insert(total);
                    }
                }
            } else {
                descriptive
                    .tags
                    .entry(key.clone())
                    .or_insert_with(|| value.to_owned());
            }
        }
        "disctotal" => {
            if let Ok(total) = value.parse::<u16>() {
                descriptive.disc_total.get_or_insert(total);
            }
        }
        "genre" => {
            descriptive.genre.get_or_insert_with(|| value.to_owned());
        }
        "comment" => {
            descriptive.comment.get_or_insert_with(|| value.to_owned());
        }
        "lyrics" => {
            descriptive.lyrics.get_or_insert_with(|| value.to_owned());
        }
        "composer" => {
            descriptive.composer.get_or_insert_with(|| value.to_owned());
        }
        "publisher" => {
            descriptive
                .publisher
                .get_or_insert_with(|| value.to_owned());
        }
        "collection" => {
            descriptive
                .collection
                .get_or_insert_with(|| value.to_owned());
        }
        "language" => {
            descriptive.language.get_or_insert_with(|| value.to_owned());
        }
        "actors" => {
            for person in split_people(value) {
                if !descriptive.actors.contains(&person) {
                    descriptive.actors.push(person.clone());
                }
                if !descriptive.people.contains(&person) {
                    descriptive.people.push(person);
                }
            }
            descriptive
                .tags
                .entry(key)
                .or_insert_with(|| value.to_owned());
        }
        "directors" => {
            for person in split_people(value) {
                if !descriptive.directors.contains(&person) {
                    descriptive.directors.push(person.clone());
                }
                if !descriptive.people.contains(&person) {
                    descriptive.people.push(person);
                }
            }
            descriptive
                .tags
                .entry(key)
                .or_insert_with(|| value.to_owned());
        }
        _ => {
            descriptive
                .tags
                .entry(key)
                .or_insert_with(|| value.to_owned());
        }
    }
}

/// Folds a Vorbis-comment or MKV tag list into the descriptive record.
fn apply_tag_list(descriptive: &mut Descriptive, tags: &[(String, String)]) {
    for (name, value) in tags {
        let normalized = name.replace(['_', ' '], "-").to_ascii_uppercase();
        if normalized == "PERFORMER" || normalized == "PERSON" {
            for person in split_people(value) {
                if !descriptive.people.contains(&person) {
                    descriptive.people.push(person);
                }
            }
            continue;
        }
        apply_tag_key(descriptive, name, value);
    }
}

/// Reads one Vorbis comment block into its fields, preserving order.
fn vorbis_comment_fields(block: &[u8]) -> Vec<(String, String)> {
    let mut fields = Vec::new();
    if block.len() < 8 {
        return fields;
    }
    let vendor_len = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) as usize;
    let mut pos = match 4usize.checked_add(vendor_len) {
        Some(pos) if pos + 4 <= block.len() => pos,
        _ => return fields,
    };
    let count =
        u32::from_le_bytes([block[pos], block[pos + 1], block[pos + 2], block[pos + 3]]) as usize;
    pos += 4;
    for _ in 0..count {
        if pos + 4 > block.len() {
            break;
        }
        let len = u32::from_le_bytes([block[pos], block[pos + 1], block[pos + 2], block[pos + 3]])
            as usize;
        pos += 4;
        let Some(end) = pos.checked_add(len) else {
            break;
        };
        if end > block.len() {
            break;
        }
        let field = String::from_utf8_lossy(&block[pos..end]).into_owned();
        pos = end;
        if let Some((key, value)) = field.split_once('=') {
            fields.push((key.trim().to_owned(), value.trim().to_owned()));
        }
    }
    fields
}

/// Builds one cover-art record from picture bytes, reading the picture's own
/// header for its dimensions when the kind states them.
fn cover_art_from_bytes(mime: &str, data: &[u8]) -> CoverArt {
    let mut width = None;
    let mut height = None;
    if let Ok(art) = disc_library::cover_art::CoverArt::from_bytes(data.to_vec()) {
        let (w, h, _depth) = art.dimensions();
        if w > 0 && h > 0 {
            width = Some(w);
            height = Some(h);
        }
    }
    CoverArt {
        mime: mime.to_owned(),
        width,
        height,
        size_bytes: data.len() as u64,
        data: data.to_vec(),
    }
}

/// Reads one FLAC picture block body into a cover-art record.
fn flac_picture_cover(body: &[u8]) -> Option<CoverArt> {
    let (mime, data) = disc_library::cover_art::parse_flac_picture_block(body).ok()?;
    Some(cover_art_from_bytes(&mime, &data))
}

// ---------------------------------------------------------------------------
// MPEG audio (MP3 / MP2)
// ---------------------------------------------------------------------------

/// The bitrate table of one MPEG audio layer, in kilobits per second.
fn bitrate_table(mpeg1: bool, layer: u8) -> [u32; 16] {
    match (mpeg1, layer) {
        (true, 1) => [
            0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0,
        ],
        (true, _) => [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
        ],
        (false, 3) => [
            0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
        ],
        (false, _) => [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0,
        ],
    }
}

/// The sample rate table of one MPEG version.
fn sample_rate_table(version: u8) -> [u32; 4] {
    match version {
        3 => [44100, 48000, 32000, 0],
        2 => [22050, 24000, 16000, 0],
        _ => [11025, 12000, 8000, 0],
    }
}

/// One parsed MPEG audio frame header.
struct MpegFrame {
    version: u8,
    layer: u8,
    sample_rate: u32,
    bitrate_bps: u32,
    channels: u32,
    length: usize,
    samples_per_frame: u32,
}

/// Parses one MPEG audio frame header at `offset`, or refuses it.
fn parse_mpeg_frame(bytes: &[u8], offset: usize) -> Option<MpegFrame> {
    if offset + 4 > bytes.len() {
        return None;
    }
    let b0 = bytes[offset];
    let b1 = bytes[offset + 1];
    let b2 = bytes[offset + 2];
    let b3 = bytes[offset + 3];
    if b0 != 0xff || (b1 & 0xe0) != 0xe0 {
        return None;
    }
    let version_bits = (b1 >> 3) & 0x03;
    let version = match version_bits {
        0 => 0, // MPEG 2.5
        1 => return None,
        2 => 2, // MPEG 2
        _ => 3, // MPEG 1
    };
    let layer_bits = (b1 >> 1) & 0x03;
    let layer = match layer_bits {
        3 => 1,
        2 => 2,
        1 => 3,
        _ => return None,
    };
    let bitrate_index = usize::from((b2 >> 4) & 0x0f);
    if bitrate_index == 0 || bitrate_index == 15 {
        return None;
    }
    let sample_rate_index = usize::from((b2 >> 2) & 0x03);
    let sample_rate = sample_rate_table(version)[sample_rate_index];
    if sample_rate == 0 {
        return None;
    }
    let padding = (b2 >> 1) & 0x01;
    let mode = (b3 >> 6) & 0x03;
    let channels = if mode == 3 { 1 } else { 2 };
    let bitrate_bps = bitrate_table(version == 3, layer)[bitrate_index] * 1000;
    let samples_per_frame = match (layer, version == 3) {
        (1, _) => 384,
        (2, _) => 1152,
        (3, true) => 1152,
        (3, false) => 576,
        _ => return None,
    };
    let length: usize = match (layer, version == 3) {
        (1, _) => ((12 * bitrate_bps / sample_rate + u32::from(padding)) * 4) as usize,
        (2, _) => (144 * bitrate_bps / sample_rate + u32::from(padding)) as usize,
        (3, true) => (144 * bitrate_bps / sample_rate + u32::from(padding)) as usize,
        (3, false) => (72 * bitrate_bps / sample_rate + u32::from(padding)) as usize,
        _ => return None,
    };
    if length < 4 {
        return None;
    }
    Some(MpegFrame {
        version,
        layer,
        sample_rate,
        bitrate_bps,
        channels,
        length,
        samples_per_frame,
    })
}

/// Walks every MPEG audio frame of one file, summing its duration. The walk
/// stops at the first stretch of bytes that is not a frame, so a trailing
/// tag or a corrupt tail ends it without failing the file. The result carries
/// the primary stream's sample rate, channel count, the walked duration, the
/// walked frame count and the bitrate the first frame declares.
fn mpeg_frame_walk(bytes: &[u8], start: usize) -> Option<(u32, u32, f64, usize, u32)> {
    let mut pos = start;
    let mut first: Option<MpegFrame> = None;
    let mut duration = 0.0f64;
    let mut frames = 0usize;
    while pos + 4 <= bytes.len() {
        match parse_mpeg_frame(bytes, pos) {
            Some(frame) => {
                let length = frame.length;
                if length > bytes.len() - pos {
                    break;
                }
                let samples_per_frame = frame.samples_per_frame;
                let sample_rate = frame.sample_rate;
                if first.is_none() {
                    first = Some(frame);
                }
                duration += f64::from(samples_per_frame) / f64::from(sample_rate);
                frames += 1;
                pos += length;
            }
            None => {
                if frames > 0 {
                    break;
                }
                pos += 1;
            }
        }
    }
    first.map(|frame| {
        (
            frame.sample_rate,
            frame.channels,
            duration,
            frames,
            frame.bitrate_bps,
        )
    })
}

/// The frame offset an Xing, Info or VBRI header names, or scans for.
fn xing_frame_offset(
    frame: &[u8],
    sample_rate: u32,
    version: u8,
    layer: u8,
    channels: u32,
) -> Option<(Vec<u8>, usize)> {
    // The side information of the first frame carries the header; its size
    // depends on the version, the layer and the channel mode.
    let side = match (version, layer, channels) {
        (3, 1, _) => 4,
        (3, 3, 1) => 17,
        (3, _, _) => 32,
        (_, 1, _) => 4,
        (_, 3, 1) => 9,
        (_, 3, _) => 17,
        (_, _, _) => 32,
    };
    let _ = sample_rate;
    let header_len = 4usize;
    let window = frame.get(header_len..header_len + side + 4)?;
    for marker in [b"Xing", b"Info", b"VBRI"] {
        if let Some(at) = window
            .windows(4)
            .position(|four| four == marker)
            .map(|at| at + header_len)
        {
            return Some((marker.to_vec(), at));
        }
    }
    None
}

/// Reads the frame and byte counts an Xing or Info header declares. The
/// header is its four-byte marker followed immediately by the flag word.
fn xing_counts(frame: &[u8], at: usize) -> Option<(Option<u32>, Option<u32>)> {
    if at + 8 > frame.len() {
        return None;
    }
    let flags = u32::from_be_bytes([frame[at + 4], frame[at + 5], frame[at + 6], frame[at + 7]]);
    let mut pos = at + 8;
    let mut frames = None;
    let mut bytes = None;
    if flags & 0x01 != 0 {
        if pos + 4 > frame.len() {
            return None;
        }
        frames = Some(u32::from_be_bytes([
            frame[pos],
            frame[pos + 1],
            frame[pos + 2],
            frame[pos + 3],
        ]));
        pos += 4;
    }
    if flags & 0x02 != 0 {
        if pos + 4 > frame.len() {
            return None;
        }
        bytes = Some(u32::from_be_bytes([
            frame[pos],
            frame[pos + 1],
            frame[pos + 2],
            frame[pos + 3],
        ]));
    }
    Some((frames, bytes))
}

/// Undoes the ID3 unsynchronisation scheme: every `0xFF 0x00` pair loses its
/// inserted null.
fn id3_unsync(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == 0xff && index + 1 < bytes.len() && bytes[index + 1] == 0x00 {
            out.push(0xff);
            index += 2;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    out
}

/// Reads a synchsafe integer.
fn synchsafe(bytes: &[u8]) -> u32 {
    (((bytes[0] as u32) & 0x7f) << 21)
        | (((bytes[1] as u32) & 0x7f) << 14)
        | (((bytes[2] as u32) & 0x7f) << 7)
        | ((bytes[3] as u32) & 0x7f)
}

/// Decodes one ID3 text frame payload under its declared encoding.
fn id3_text(payload: &[u8]) -> Option<String> {
    if payload.is_empty() {
        return None;
    }
    let encoding = payload[0];
    let body = &payload[1..];
    let decoded = match encoding {
        0x00 => body.iter().map(|byte| *byte as char).collect::<String>(),
        0x01 | 0x02 => {
            let (body, little) = if body.len() >= 2
                && ((body[0] == 0xff && body[1] == 0xfe) || (body[0] == 0xfe && body[1] == 0xff))
            {
                (&body[2..], body[0] == 0xff)
            } else {
                (body, encoding == 0x01)
            };
            let units: Vec<u16> = body
                .chunks_exact(2)
                .map(|pair| {
                    if little {
                        u16::from_le_bytes([pair[0], pair[1]])
                    } else {
                        u16::from_be_bytes([pair[0], pair[1]])
                    }
                })
                .collect();
            String::from_utf16_lossy(&units)
        }
        0x03 => String::from_utf8_lossy(body).into_owned(),
        _ => return None,
    };
    let first = decoded.split('\0').next().unwrap_or("").trim();
    (!first.is_empty()).then(|| first.to_owned())
}

/// The ID3v2 frame identifiers this module reads beyond the product's tag
/// record, mapped onto the key each projects to.
fn id3_extra_key(id: &str) -> Option<&'static str> {
    match id {
        "WCOM" => Some("WEBSITE"),
        "WCOP" => Some("WEBSITE"),
        "WOAF" => Some("WEBSITE"),
        "WOAR" => Some("WEBSITE"),
        "WOAS" => Some("WEBSITE"),
        "WORS" => Some("WEBSITE"),
        "WPUB" => Some("WEBSITE"),
        "WCMT" => Some("COMMENT_LINK"),
        _ => None,
    }
}

/// Reads the ID3v2 tag of one file into the descriptive record and the
/// chapters and cover art it carries. Returns the offset the MPEG audio
/// starts at.
fn read_id3v2(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    chapters: &mut Vec<(u32, u32, Option<String>)>,
    cover: &mut Option<CoverArt>,
) -> usize {
    if bytes.len() < 10 || &bytes[0..3] != b"ID3" {
        return 0;
    }
    let major = bytes[3];
    let flags = bytes[5];
    let size = synchsafe(&bytes[6..10]) as usize;
    let end = match 10usize.checked_add(size) {
        Some(end) if end <= bytes.len() => end,
        _ => return 0,
    };
    let mut body = &bytes[10..end];
    if flags & 0x40 != 0 {
        if major == 2 {
            body = body.get(4..).unwrap_or(body);
        } else if major >= 4 {
            if body.len() >= 4 {
                let ext = synchsafe(&body[0..4]) as usize;
                if major == 4 {
                    if ext >= 4 && body.len() >= ext {
                        body = &body[ext..];
                    }
                } else if ext >= 4 && body.len() >= 4 + ext {
                    body = &body[4 + ext..];
                }
            }
        } else if body.len() >= 4 {
            let ext = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
            if ext >= 4 && body.len() >= 4 + ext {
                body = &body[4 + ext..];
            }
        }
    }
    let unsynchronised;
    let body = if major < 4 && (flags & 0x80 != 0) {
        unsynchronised = id3_unsync(body);
        &unsynchronised[..]
    } else {
        body
    };
    let header_len = if major == 2 { 6 } else { 10 };
    let mut pos = 0usize;
    while pos + header_len <= body.len() {
        let (id_len, size_len) = if major == 2 { (3, 3) } else { (4, 4) };
        let id = String::from_utf8_lossy(&body[pos..pos + id_len])
            .trim_end_matches('\0')
            .to_owned();
        if id.is_empty() || id.bytes().all(|byte| byte == 0) {
            break;
        }
        let frame_size = if major >= 4 {
            synchsafe(&body[pos + 4..pos + 8]) as usize
        } else {
            let mut value = 0usize;
            for i in 0..size_len {
                value = (value << 8) | usize::from(body[pos + id_len + i]);
            }
            value
        };
        let payload_start = pos + header_len;
        let Some(payload_end) = payload_start.checked_add(frame_size) else {
            break;
        };
        if payload_end > body.len() {
            break;
        }
        let raw = &body[payload_start..payload_end];
        // The product's frame-flag convention: byte 9 of the frame header
        // carries the unsynchronisation (0x02) and data-length-indicator
        // (0x01) bits for v2.4 frames.
        let frame_flags = if major >= 4 && body.len() >= pos + 10 {
            body[pos + 9]
        } else {
            0
        };
        let frame_unsynchronised;
        let payload = if frame_flags & 0x02 != 0 {
            frame_unsynchronised = id3_unsync(raw);
            &frame_unsynchronised[..]
        } else {
            raw
        };
        let payload = if frame_flags & 0x01 != 0 && payload.len() >= 4 {
            // Data length indicator present.
            &payload[4..]
        } else {
            payload
        };
        match id.as_str() {
            "APIC" | "PIC" => {
                if cover.is_none() {
                    if let Some(art) = apic_cover(&id, payload) {
                        *cover = Some(art);
                    }
                }
            }
            "CHAP" => {
                if let Some(chapter) = chap_chapter(payload, major) {
                    chapters.push(chapter);
                }
            }
            "TXXX" => {
                if payload.len() > 1 {
                    if let Some((key, value)) = txxx_pair(payload) {
                        descriptive.tags.entry(key).or_insert_with(|| value);
                    }
                }
            }
            "TCOM" | "TCM" => {
                if let Some(text) = id3_text(payload) {
                    descriptive.composer.get_or_insert_with(|| text);
                }
            }
            "TCOP" | "TCR" => {
                if let Some(text) = id3_text(payload) {
                    descriptive
                        .tags
                        .entry("COPYRIGHT".to_owned())
                        .or_insert_with(|| text);
                }
            }
            "TENC" | "TEN" => {
                if let Some(text) = id3_text(payload) {
                    descriptive
                        .tags
                        .entry("ENCODED_BY".to_owned())
                        .or_insert_with(|| text);
                }
            }
            "TLEN" | "TLE" => {
                if let Some(text) = id3_text(payload) {
                    descriptive
                        .tags
                        .entry("LENGTH_MS".to_owned())
                        .or_insert(text);
                }
            }
            "TDAT" | "TYE" => {
                if let Some(text) = id3_text(payload) {
                    if descriptive.date.is_none() {
                        descriptive.date = Some(text.clone());
                    }
                    if descriptive.year.is_none() {
                        descriptive.year = year_from_date(&text);
                    }
                }
            }
            _ => {
                if let Some(key) = id3_extra_key(&id) {
                    if let Some(text) = id3_text(payload) {
                        descriptive
                            .tags
                            .entry(key.to_owned())
                            .or_insert_with(|| text);
                    }
                }
            }
        }
        pos = payload_end;
    }
    // The product's own tag record reads the core text frames; fold it in so
    // the two readers cannot disagree.
    if let Some(tags) = crate::audio_track_splitter::tags::parse_id3v2(bytes) {
        fold_track_tags(&tags, descriptive);
    }
    end
}

/// Folds one product tag record into the descriptive record without
/// overwriting a value already read.
fn fold_track_tags(
    tags: &crate::audio_track_splitter::tags::TrackTags,
    descriptive: &mut Descriptive,
) {
    if let Some(value) = tags.title.clone().filter(|v| !v.is_empty()) {
        descriptive.title.get_or_insert(value);
    }
    if let Some(value) = tags.artist.clone().filter(|v| !v.is_empty()) {
        descriptive.artist.get_or_insert(value);
    }
    if let Some(value) = tags.album_artist.clone().filter(|v| !v.is_empty()) {
        descriptive.album_artist.get_or_insert(value);
    }
    if let Some(value) = tags.album.clone().filter(|v| !v.is_empty()) {
        descriptive.album.get_or_insert(value);
    }
    if let Some(value) = tags.genre.clone().filter(|v| !v.is_empty()) {
        descriptive.genre.get_or_insert(value);
    }
    if let Some(value) = tags.comment.clone().filter(|v| !v.is_empty()) {
        descriptive.comment.get_or_insert(value);
    }
    if let Some(value) = tags.lyrics.clone().filter(|v| !v.is_empty()) {
        descriptive.lyrics.get_or_insert(value);
    }
    take_u16(&mut descriptive.track_number, tags.track_number);
    take_u16(&mut descriptive.track_total, tags.track_total);
    take_u16(&mut descriptive.disc_number, tags.disc_number);
    take_u16(&mut descriptive.disc_total, tags.disc_total);
    take_u16(&mut descriptive.year, tags.year);
}

/// Stores `value` into `slot` only when the slot is still empty.
fn take_u16(slot: &mut Option<u16>, value: Option<u16>) {
    if slot.is_none() {
        *slot = value;
    }
}

/// Reads the `number/total` pair a TXXX payload carries.
fn txxx_pair(payload: &[u8]) -> Option<(String, String)> {
    if payload.is_empty() {
        return None;
    }
    let encoding = payload[0];
    let body = &payload[1..];
    let decoded = match encoding {
        0x00 | 0x03 => String::from_utf8_lossy(body).into_owned(),
        0x01 | 0x02 => {
            let units: Vec<u16> = body
                .chunks_exact(2)
                .map(|pair| {
                    if encoding == 0x01 {
                        u16::from_le_bytes([pair[0], pair[1]])
                    } else {
                        u16::from_be_bytes([pair[0], pair[1]])
                    }
                })
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => return None,
    };
    let (key, value) = decoded.split_once('\0')?;
    let key = key.trim().to_owned();
    let value = value.trim().to_owned();
    if key.is_empty() || value.is_empty() {
        return None;
    }
    Some((key, value))
}

/// Reads one APIC (ID3v2.3/2.4) or PIC (ID3v2.2) frame into cover art.
fn apic_cover(id: &str, payload: &[u8]) -> Option<CoverArt> {
    if payload.is_empty() {
        return None;
    }
    let encoding = payload[0];
    let mut pos = 1usize;
    let mime;
    if id == "PIC" {
        // The v2.2 picture frame carries an image format code, not a MIME.
        if pos + 4 > payload.len() {
            return None;
        }
        let _format = &payload[pos..pos + 3];
        pos += 3;
        mime = "image/jpeg".to_owned();
    } else {
        let end = payload[pos..].iter().position(|byte| *byte == 0)?;
        mime = String::from_utf8_lossy(&payload[pos..pos + end])
            .trim()
            .to_owned();
        pos += end + 1;
    }
    if mime.is_empty() {
        return None;
    }
    // The picture type byte, then the description, then the picture.
    if pos >= payload.len() {
        return None;
    }
    pos += 1;
    let wide = encoding == 0x01 || encoding == 0x02;
    let description_end = if wide {
        let mut end = pos;
        while end + 1 < payload.len() && !(payload[end] == 0 && payload[end + 1] == 0) {
            end += 2;
        }
        (end + 2).min(payload.len())
    } else {
        payload[pos..]
            .iter()
            .position(|byte| *byte == 0)
            .map(|at| pos + at + 1)
            .unwrap_or(payload.len())
    };
    pos = description_end;
    if pos >= payload.len() {
        return None;
    }
    let data = &payload[pos..];
    if data.is_empty() {
        return None;
    }
    let mime = if mime.eq_ignore_ascii_case("png") {
        "image/png".to_owned()
    } else {
        mime
    };
    Some(cover_art_from_bytes(&mime, data))
}

/// CHAP stores millisecond timestamps, followed by two independent byte offsets.
/// Embedded TIT2 is the display name. Keep the element ID as a fallback.
fn chap_chapter(payload: &[u8], major: u8) -> Option<(u32, u32, Option<String>)> {
    let end = payload.iter().position(|byte| *byte == 0)?;
    let body = payload.get(end + 1..)?;
    let start = u32::from_be_bytes(body.get(..4)?.try_into().ok()?);
    let stop = u32::from_be_bytes(body.get(4..8)?.try_into().ok()?);
    let mut frames = body.get(16..).unwrap_or_default();
    let mut title = None;
    while frames.len() >= 10 {
        let len = if major >= 4 {
            synchsafe(&frames[4..8])
        } else {
            u32::from_be_bytes(frames[4..8].try_into().ok()?)
        } as usize;
        let Some(data) = frames.get(10..10 + len) else {
            break;
        };
        if &frames[..4] == b"TIT2" {
            title = id3_text(data);
            break;
        }
        frames = &frames[10 + len..];
    }
    let id = String::from_utf8_lossy(&payload[..end]).trim().to_owned();
    Some((
        start,
        stop,
        title.or_else(|| (!id.is_empty()).then_some(id)),
    ))
}

// ---------------------------------------------------------------------------
// Ogg (Vorbis / Opus / Ogg FLAC)
// ---------------------------------------------------------------------------

/// Walks the Ogg pages of one file, collecting the first two complete
/// packets of the first logical stream and the highest granule position.
/// The packet scan stops once two packets are complete, but the page walk
/// continues to the end of the stream so the final page's granule — the
/// total sample count — is seen.
fn ogg_scan(bytes: &[u8]) -> Option<(Vec<Vec<u8>>, u64)> {
    let mut pos = 0usize;
    let mut serial: Option<u32> = None;
    let mut max_granule: u64 = 0;
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut payload: Vec<u8> = Vec::new();

    while pos + 27 <= bytes.len() {
        if &bytes[pos..pos + 4] != b"OggS" {
            break;
        }
        let granule = u64::from_le_bytes([
            bytes[pos + 6],
            bytes[pos + 7],
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
            bytes[pos + 12],
            bytes[pos + 13],
        ]);
        let page_serial = u32::from_le_bytes([
            bytes[pos + 14],
            bytes[pos + 15],
            bytes[pos + 16],
            bytes[pos + 17],
        ]);
        let segment_count = usize::from(bytes[pos + 26]);
        if pos + 27 + segment_count > bytes.len() {
            break;
        }
        let table = &bytes[pos + 27..pos + 27 + segment_count];
        let body_len: usize = table.iter().map(|&s| usize::from(s)).sum();
        let body_start = pos + 27 + segment_count;
        if body_start + body_len > bytes.len() {
            break;
        }
        if serial.is_none() {
            serial = Some(page_serial);
        } else if serial != Some(page_serial) {
            pos = body_start + body_len;
            continue;
        }
        if granule != u64::MAX && granule > max_granule {
            max_granule = granule;
        }
        if packets.len() < 2 {
            let mut cursor = body_start;
            for &segment in table {
                let take = usize::from(segment);
                payload.extend_from_slice(&bytes[cursor..cursor + take]);
                cursor += take;
                if segment < 255 {
                    packets.push(std::mem::take(&mut payload));
                    if packets.len() >= 2 {
                        break;
                    }
                }
            }
        }
        pos = body_start + body_len;
    }
    if packets.len() < 2 {
        return None;
    }
    Some((packets, max_granule))
}

/// Reads one Ogg file's identification and comment headers into the
/// descriptive record, the cover art and the primary stream facts.
fn read_ogg(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    cover: &mut Option<CoverArt>,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
) -> R<()> {
    let (packets, max_granule) = ogg_scan(bytes).ok_or("the Ogg stream carries no header")?;
    let identification = &packets[0];
    let comment = &packets[1];
    let kind: &'static str;
    if identification.starts_with(b"\x01vorbis") && identification.len() >= 16 {
        kind = "vorbis";
        let channels = u32::from(identification[11]);
        let sample_rate = u32::from_le_bytes([
            identification[12],
            identification[13],
            identification[14],
            identification[15],
        ]);
        technical.sample_rate_hz = Some(sample_rate);
        technical.channels = Some(channels.max(1));
        technical.audio_codec = Some("vorbis".to_owned());
        if sample_rate > 0 && max_granule > 0 {
            technical.duration_seconds = Some(max_granule as f64 / f64::from(sample_rate));
        }
    } else if identification.starts_with(b"OpusHead") && identification.len() >= 19 {
        kind = "opus";
        let channels = u32::from(identification[9]);
        let pre_skip = u32::from(identification[10]) | (u32::from(identification[11]) << 8);
        technical.sample_rate_hz = Some(48000);
        technical.channels = Some(channels.max(1));
        technical.audio_codec = Some("opus".to_owned());
        if max_granule > u64::from(pre_skip) {
            technical.duration_seconds = Some((max_granule - u64::from(pre_skip)) as f64 / 48000.0);
        }
    } else if identification.starts_with(b"\x7fFLAC") {
        kind = "flac";
        technical.audio_codec = Some("flac".to_owned());
        // Ogg mapping header, fLaC, block header, then STREAMINFO.
        if identification.get(9..13) != Some(b"fLaC") || identification.len() < 51 {
            return Err("Invalid Ogg FLAC mapping header".into());
        }
        let packed = u64::from_be_bytes(identification[27..35].try_into().unwrap());
        let rate = (packed >> 44) as u32;
        if rate == 0 {
            return Err("Invalid Ogg FLAC sample rate".into());
        }
        technical.sample_rate_hz = Some(rate);
        technical.channels = Some(((packed >> 41) & 7) as u32 + 1);
        technical.bit_depth = Some(((packed >> 36) & 31) as u32 + 1);
        let total = packed & 0xf_ffff_ffff;
        let samples = if total == 0 { max_granule } else { total };
        technical.duration_seconds = (samples > 0).then(|| samples as f64 / f64::from(rate));
    } else {
        return Err("the Ogg identification header is not Vorbis, Opus or FLAC".to_owned());
    }
    let comment_block = if kind == "flac" && comment.len() >= 4 && comment[0] & 0x7f == 4 {
        &comment[4..]
    } else if comment.len() >= 8 && &comment[0..8] == b"OpusTags" {
        &comment[8..]
    } else if comment.len() >= 7 && comment[0] == 0x03 && &comment[1..7] == b"vorbis" {
        &comment[7..]
    } else {
        comment
    };
    for (key, value) in vorbis_comment_fields(comment_block) {
        let upper = key.to_ascii_uppercase();
        if upper == "METADATA_BLOCK_PICTURE" {
            if cover.is_none() {
                use base64::{engine::general_purpose::STANDARD as B64, Engine};
                if let Ok(block) = B64.decode(value.trim().as_bytes()) {
                    *cover = flac_picture_cover(&block);
                }
            }
            continue;
        }
        apply_tag_key(descriptive, &key, &value);
    }
    let language = descriptive
        .language
        .as_deref()
        .map(crate::library_search::normalize_language)
        .filter(|code| code.len() == 3 && code.bytes().all(|c| c.is_ascii_lowercase()));
    streams.push(Stream {
        kind: "audio".to_owned(),
        codec: kind.to_owned(),
        language,
        sample_rate_hz: technical.sample_rate_hz,
        channels: technical.channels,
        bit_depth: technical.bit_depth,
        duration_seconds: technical.duration_seconds,
        ..Stream::default()
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// FLAC
// ---------------------------------------------------------------------------

/// Reads one native FLAC file's metadata blocks.
fn read_flac(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    cover: &mut Option<CoverArt>,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
) -> R<()> {
    if bytes.len() < 8 || &bytes[0..4] != b"fLaC" {
        return Err("not a FLAC file".to_owned());
    }
    technical.audio_codec = Some("flac".to_owned());
    let mut pos = 4usize;
    let mut last = false;
    while pos + 4 <= bytes.len() && !last {
        let header = bytes[pos];
        last = header & 0x80 != 0;
        let kind = header & 0x7f;
        let length = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | usize::from(bytes[pos + 3]);
        pos += 4;
        if pos + length > bytes.len() {
            break;
        }
        let body = &bytes[pos..pos + length];
        match kind {
            0 => {
                // The STREAMINFO block: 34 bytes of stream facts.
                if body.len() >= 18 {
                    let packed = u64::from_be_bytes([
                        body[10], body[11], body[12], body[13], body[14], body[15], body[16],
                        body[17],
                    ]);
                    let sample_rate = ((packed >> 44) & 0xfffff) as u32;
                    let channels = (((packed >> 41) & 0x7) + 1) as u32;
                    let bit_depth = (((packed >> 36) & 0x1f) + 1) as u32;
                    let total = packed & 0xffff_ffff_f;
                    technical.sample_rate_hz = Some(sample_rate);
                    technical.channels = Some(channels);
                    technical.bit_depth = Some(bit_depth);
                    if sample_rate > 0 && total > 0 {
                        technical.duration_seconds = Some(total as f64 / f64::from(sample_rate));
                    }
                }
            }
            4 => {
                for (key, value) in vorbis_comment_fields(body) {
                    let upper = key.to_ascii_uppercase();
                    if upper == "METADATA_BLOCK_PICTURE" {
                        if cover.is_none() {
                            use base64::{engine::general_purpose::STANDARD as B64, Engine};
                            if let Ok(block) = B64.decode(value.trim().as_bytes()) {
                                *cover = flac_picture_cover(&block);
                            }
                        }
                        continue;
                    }
                    apply_tag_key(descriptive, &key, &value);
                }
            }
            6 => {
                if cover.is_none() {
                    *cover = flac_picture_cover(body);
                }
            }
            _ => {}
        }
        pos += length;
    }
    streams.push(Stream {
        index: 0,
        kind: "audio".to_owned(),
        codec: "flac".to_owned(),
        language: descriptive
            .language
            .as_deref()
            .map(|text| crate::library_search::normalize_language(text)),
        name: None,
        width: None,
        height: None,
        sample_rate_hz: technical.sample_rate_hz,
        channels: technical.channels,
        bit_depth: technical.bit_depth,
        duration_seconds: technical.duration_seconds,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// RIFF WAV
// ---------------------------------------------------------------------------

/// The codec identifier one WAV format tag carries.
fn wav_codec(format: u16) -> &'static str {
    match format {
        0x0001 => "pcm",
        0x0003 => "pcm_float",
        0x0006 => "aLaw",
        0x0007 => "uLaw",
        0x0011 => "ima_adpcm",
        0x0002 | 0x0016 => "adpcm",
        0x0055 => "mpeg",
        0x00ff => "aac",
        0x0160 | 0x0161 => "wma",
        0x0162 => "wma_pro",
        0x0163 => "wma_lossless",
        0x2000 => "ac3",
        0x2001 => "dts",
        0xfffe => "extensible",
        _ => "unknown",
    }
}

fn embedded_id3(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    chapters: &mut Vec<Chapter>,
    cover: &mut Vec<CoverArt>,
) {
    let mut marks = Vec::new();
    let mut picture = None;
    read_id3v2(bytes, descriptive, &mut marks, &mut picture);
    cover.extend(picture);
    for (start, stop, title) in marks {
        chapters.push(Chapter {
            start_seconds: f64::from(start) / 1000.0,
            end_seconds: (stop != u32::MAX && stop > start).then(|| f64::from(stop) / 1000.0),
            title,
        });
    }
}

/// Read embedded INFO and ID3 fields from an already buffered recording.
pub(crate) fn wave_tags(bytes: &[u8]) -> R<Descriptive> {
    let mut tags = Descriptive::default();
    read_wav(
        bytes,
        &mut tags,
        &mut Technical::default(),
        &mut Vec::new(),
        &mut Vec::new(),
        &mut Vec::new(),
    )?;
    Ok(tags)
}

/// Reads one RIFF WAVE file.
fn read_wav(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
    chapters: &mut Vec<Chapter>,
    cover: &mut Vec<CoverArt>,
) -> R<()> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF WAVE file".to_owned());
    }
    let mut pos = 12usize;
    let mut data_size: Option<u64> = None;
    let mut byte_rate: Option<u32> = None;
    let mut format: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut channels: Option<u32> = None;
    let mut bit_depth: Option<u32> = None;
    let mut info_tags: Vec<(String, String)> = Vec::new();
    let mut cues = Vec::new();
    let mut labels = BTreeMap::new();
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as u64;
        pos += 8;
        let end = match usize::try_from(size).ok().and_then(|s| pos.checked_add(s)) {
            Some(end) if end <= bytes.len() => end,
            _ => break,
        };
        let body = &bytes[pos..end];
        match id {
            b"fmt " => {
                if body.len() >= 16 {
                    let mut tag = u16::from_le_bytes([body[0], body[1]]);
                    let channels_value = u32::from(u16::from_le_bytes([body[2], body[3]]));
                    let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                    let rate_bytes = u32::from_le_bytes([body[8], body[9], body[10], body[11]]);
                    let bits = u32::from(u16::from_le_bytes([body[14], body[15]]));
                    if tag == 0xfffe && body.len() >= 26 {
                        // An extensible format: the real tag sits in the
                        // sub-format GUID's first words.
                        let sub = u16::from_le_bytes([body[24], body[25]]);
                        if (1..=0x55).contains(&sub) || sub == 0xfffe {
                            tag = sub;
                        }
                    }
                    format = Some(tag);
                    channels = Some(channels_value);
                    sample_rate = Some(rate);
                    byte_rate = Some(rate_bytes);
                    bit_depth = Some(bits);
                }
            }
            b"data" => data_size = Some(size),
            b"cue " if body.len() >= 4 => {
                let count = u32::from_le_bytes(body[..4].try_into().unwrap());
                for cue in body[4..].chunks_exact(24).take(count as usize) {
                    if &cue[8..12] == b"data" {
                        let id = u32::from_le_bytes(cue[..4].try_into().unwrap());
                        let offset = u32::from_le_bytes(cue[20..24].try_into().unwrap());
                        cues.push((id, offset));
                    }
                }
            }
            b"LIST" => {
                if body.starts_with(b"INFO") || body.starts_with(b"adtl") {
                    let mut at = 4usize;
                    while at + 8 <= body.len() {
                        let tag_id = &body[at..at + 4];
                        let tag_size = u32::from_le_bytes([
                            body[at + 4],
                            body[at + 5],
                            body[at + 6],
                            body[at + 7],
                        ]) as usize;
                        at += 8;
                        if at + tag_size > body.len() {
                            break;
                        }
                        let raw = &body[at..at + tag_size];
                        at += tag_size + (tag_size & 1);
                        if body.starts_with(b"adtl") {
                            if tag_id == b"labl" && raw.len() >= 4 {
                                let id = u32::from_le_bytes(raw[..4].try_into().unwrap());
                                labels.insert(
                                    id,
                                    String::from_utf8_lossy(&raw[4..])
                                        .trim_matches('\0')
                                        .trim()
                                        .to_owned(),
                                );
                            }
                            continue;
                        }
                        let text = String::from_utf8_lossy(raw)
                            .trim_matches('\0')
                            .trim()
                            .to_owned();
                        if !text.is_empty() {
                            info_tags.push((String::from_utf8_lossy(tag_id).into_owned(), text));
                        }
                    }
                }
            }
            b"ID3 " | b"id3 " => embedded_id3(body, descriptive, chapters, cover),
            _ => {}
        }
        pos = end + (usize::try_from(size).unwrap_or(0) & 1);
    }
    for (tag_id, value) in &info_tags {
        let key = match tag_id.as_str() {
            "INAM" => "TITLE",
            "IART" => "ARTIST",
            "IPRD" => "ALBUM",
            "IGNR" => "GENRE",
            "ICRD" => "DATE",
            "ICMT" | "ICMS" => "COMMENT",
            "ICOP" => "COPYRIGHT",
            "ISFT" => "ENCODED_BY",
            "ITRK" => "TRACKNUMBER",
            "ICMP" | "ICMR" => "COMPOSER",
            other => other,
        };
        apply_tag_key(descriptive, key, value);
    }
    let rate = sample_rate.unwrap_or(0);
    if rate == 0 || channels.unwrap_or(0) == 0 {
        return Err("Missing WAVE sample rate or channels".into());
    }
    for (id, offset) in cues {
        chapters.push(Chapter {
            start_seconds: f64::from(offset) / f64::from(rate),
            end_seconds: None,
            title: labels.remove(&id),
        });
    }
    let rate_bytes = byte_rate.unwrap_or_else(|| {
        channels
            .map(|ch| ch * rate * bit_depth.unwrap_or(16) / 8)
            .unwrap_or(0)
    });
    technical.sample_rate_hz = sample_rate.filter(|rate| *rate > 0);
    technical.channels = channels;
    technical.bit_depth = bit_depth;
    technical.audio_codec = format.map(wav_codec).map(str::to_owned);
    if let (Some(size), Some(rate_bytes)) = (data_size, Some(rate_bytes).filter(|b| *b > 0)) {
        technical.duration_seconds = Some(size as f64 / rate_bytes as f64);
    }
    streams.push(Stream {
        index: 0,
        kind: "audio".to_owned(),
        codec: technical
            .audio_codec
            .clone()
            .unwrap_or_else(|| "pcm".to_owned()),
        language: None,
        name: None,
        width: None,
        height: None,
        sample_rate_hz: technical.sample_rate_hz,
        channels: technical.channels,
        bit_depth: technical.bit_depth,
        duration_seconds: technical.duration_seconds,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// AIFF
// ---------------------------------------------------------------------------

/// Reads one 80-bit IEEE extended sample rate.
fn extended_rate(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 10 {
        return None;
    }
    let exponent = i16::from_be_bytes([bytes[0], bytes[1]]);
    let mantissa = u64::from_be_bytes([
        bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
    ]);
    if mantissa == 0 {
        return Some(0);
    }
    let shift = i32::from(exponent) - 16383 - 63;
    if shift >= 0 {
        Some(((mantissa << shift.min(31)) >> 0) as u32)
    } else {
        Some((mantissa >> (-shift).min(63) as u32) as u32)
    }
}

/// Reads one AIFF, AIFC or AINC file.
fn read_aiff(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
    chapters: &mut Vec<Chapter>,
    cover: &mut Vec<CoverArt>,
) -> R<()> {
    if bytes.len() < 12 || &bytes[0..4] != b"FORM" {
        return Err("not an AIFF file".to_owned());
    }
    technical.audio_codec = Some("pcm".to_owned());
    let form_size = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let limit = 8usize.saturating_add(form_size).min(bytes.len());
    let mut pos = 12usize;
    while pos + 8 <= limit {
        let id = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        let size = u32::from_be_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = match pos.checked_add(size) {
            Some(end) if end <= bytes.len() => end,
            _ => break,
        };
        let body = &bytes[pos..end];
        match &id {
            b"COMM" => {
                if body.len() >= 18 {
                    let channels = u32::from(u16::from_be_bytes([body[0], body[1]]));
                    let frames = u32::from_be_bytes([body[2], body[3], body[4], body[5]]);
                    let bit_depth = u32::from(u16::from_be_bytes([body[6], body[7]]));
                    let rate = extended_rate(&body[8..18]).unwrap_or(0);
                    technical.channels = Some(channels);
                    technical.bit_depth = Some(bit_depth);
                    technical.sample_rate_hz = Some(rate);
                    if rate > 0 {
                        technical.duration_seconds = Some(f64::from(frames) / f64::from(rate));
                    }
                }
            }
            b"NAME" | b"AUTH" | b"ANNO" | b"COMT" => {
                if let Some((key, value)) = aiff_pascal(&id, body) {
                    apply_tag_key(descriptive, key, &value);
                }
            }
            _ if &id[..3] == b"(c)" => {
                if let Some(value) = aiff_pascal_text(body) {
                    descriptive
                        .tags
                        .entry("COPYRIGHT".to_owned())
                        .or_insert_with(|| value);
                }
            }
            b"ID3 " | b"id3 " => embedded_id3(body, descriptive, chapters, cover),
            _ => {}
        }
        pos = end + (size & 1);
    }
    streams.push(Stream {
        index: 0,
        kind: "audio".to_owned(),
        codec: "pcm".to_owned(),
        language: None,
        name: None,
        width: None,
        height: None,
        sample_rate_hz: technical.sample_rate_hz,
        channels: technical.channels,
        bit_depth: technical.bit_depth,
        duration_seconds: technical.duration_seconds,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// IRCAM (.sf)
// ---------------------------------------------------------------------------

/// The codec identifier and bit depth an IRCAM sample encoding carries,
/// aligned with [`wav_codec`].
fn ircam_codec(encoding: disc_library::audio_codecs::ircam::IrcamEncoding) -> (&'static str, u32) {
    use disc_library::audio_codecs::ircam::IrcamEncoding;
    match encoding {
        IrcamEncoding::Pcm16 => ("pcm", 16),
        IrcamEncoding::Pcm32 => ("pcm", 32),
        IrcamEncoding::Float32 => ("pcm_float", 32),
        IrcamEncoding::Alaw => ("aLaw", 8),
        IrcamEncoding::MuLaw => ("uLaw", 8),
    }
}

/// Reads an IRCAM `.sf` header from its leading bytes and file size.
fn read_ircam(
    head: &[u8],
    file_len: u64,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
) -> R<()> {
    let header = disc_library::audio_codecs::ircam::parse_header(head, file_len)?;
    let (codec, bit_depth) = ircam_codec(header.encoding);
    let duration = (header.sample_rate > 0 && header.frames > 0).then(|| header.duration_seconds());
    technical.sample_rate_hz = Some(header.sample_rate);
    technical.channels = u32::try_from(header.channels).ok();
    technical.bit_depth = Some(bit_depth);
    technical.audio_codec = Some(codec.to_owned());
    technical.duration_seconds = duration;
    streams.push(Stream {
        index: 0,
        kind: "audio".to_owned(),
        codec: codec.to_owned(),
        language: None,
        name: None,
        width: None,
        height: None,
        sample_rate_hz: technical.sample_rate_hz,
        channels: technical.channels,
        bit_depth: technical.bit_depth,
        duration_seconds: technical.duration_seconds,
    });
    Ok(())
}

/// Reads one AIFF pascal chunk into its key and value.
fn aiff_pascal(id: &[u8; 4], body: &[u8]) -> Option<(&'static str, String)> {
    let key = match id {
        b"NAME" => "TITLE",
        b"AUTH" => "ARTIST",
        b"ANNO" => "ANNOTATION",
        _ => "COMMENT",
    };
    aiff_pascal_text(body).map(|value| (key, value))
}

/// Reads one AIFF pascal chunk's text.
fn aiff_pascal_text(body: &[u8]) -> Option<String> {
    if body.is_empty() {
        return None;
    }
    let len = usize::from(body[0]);
    let text = if body.len() == 1 + len || (body.len() == 2 + len && body.last() == Some(&0)) {
        &body[1..1 + len]
    } else {
        body
    };
    let value = String::from_utf8_lossy(text)
        .trim_matches('\0')
        .trim()
        .to_owned();
    (!value.is_empty()).then_some(value)
}

// ---------------------------------------------------------------------------
// AVI
// ---------------------------------------------------------------------------

/// The codec identifier one AVI stream handler or format tag carries.
fn avi_codec(handler: &[u8; 4], format_tag: Option<u16>) -> String {
    let text = String::from_utf8_lossy(handler)
        .trim_matches(|c: char| c == '\0' || c.is_whitespace())
        .to_ascii_lowercase()
        .replace(' ', "");
    if !text.is_empty() && text != "vids" && text != "auds" && text != "midv" && text != "txts" {
        // A raw FourCC such as "avc1", "xvid" or "mp4a" names the codec.
        return text;
    }
    format_tag.map(wav_codec).unwrap_or("unknown").to_owned()
}

/// Reads one RIFF AVI file's stream headers and INFO tags.
fn read_avi(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
) -> R<()> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"AVI " {
        return Err("not a RIFF AVI file".to_owned());
    }
    // Walk the RIFF tree, collecting every stream header and format pair and
    // every INFO tag.
    struct AvfStream {
        kind: String,
        handler: [u8; 4],
        scale: u32,
        rate: u32,
        length: u32,
        width: Option<u32>,
        height: Option<u32>,
        bit_depth: Option<u32>,
        sample_rate: Option<u32>,
        channels: Option<u32>,
        format_tag: Option<u16>,
    }
    let mut found: Vec<AvfStream> = Vec::new();
    let mut info_tags: Vec<(String, String)> = Vec::new();
    fn walk(
        bytes: &[u8],
        at: usize,
        end: usize,
        found: &mut Vec<AvfStream>,
        info: &mut Vec<(String, String)>,
    ) {
        let mut lists = vec![(at, end)];
        while let Some((mut pos, end)) = lists.pop() {
            let mut pending: Option<AvfStream> = None;
            while pos + 8 <= end {
                let id = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
                let size = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]) as usize;
                pos += 8;
                let body_end = match pos.checked_add(size) {
                    Some(body_end) if body_end <= end => body_end,
                    _ => break,
                };
                let body = &bytes[pos..body_end];
                match &id {
                    b"LIST" if body.len() >= 4 => {
                        let list_type = [body[0], body[1], body[2], body[3]];
                        if matches!(&list_type, b"hdrl" | b"strl" | b"odml") {
                            // Resume this list after its child without recursing on input data.
                            lists.push((body_end + (size & 1), end));
                            lists.push((pos + 4, body_end));
                            break;
                        } else if &list_type == b"INFO" {
                            let mut at = 4usize;
                            while at + 8 <= body.len() {
                                let tag_id = [body[at], body[at + 1], body[at + 2], body[at + 3]];
                                let tag_size = u32::from_le_bytes([
                                    body[at + 4],
                                    body[at + 5],
                                    body[at + 6],
                                    body[at + 7],
                                ]) as usize;
                                at += 8;
                                if at + tag_size > body.len() {
                                    break;
                                }
                                let text = String::from_utf8_lossy(&body[at..at + tag_size])
                                    .trim_matches('\0')
                                    .trim()
                                    .to_owned();
                                at += tag_size + (tag_size & 1);
                                if !text.is_empty() {
                                    info.push((
                                        String::from_utf8_lossy(&tag_id).into_owned(),
                                        text,
                                    ));
                                }
                            }
                        }
                    }
                    b"strh" if body.len() >= 48 => {
                        let mut handler = [0u8; 4];
                        handler.copy_from_slice(&body[4..8]);
                        let scale = u32::from_le_bytes([body[20], body[21], body[22], body[23]]);
                        let rate = u32::from_le_bytes([body[24], body[25], body[26], body[27]]);
                        let length = u32::from_le_bytes([body[32], body[33], body[34], body[35]]);
                        let kind = match &body[0..4] {
                            b"vids" => "video",
                            b"auds" => "audio",
                            b"txts" => "subtitle",
                            _ => "other",
                        };
                        pending = Some(AvfStream {
                            kind: kind.to_owned(),
                            handler,
                            scale,
                            rate,
                            length,
                            width: None,
                            height: None,
                            bit_depth: None,
                            sample_rate: None,
                            channels: None,
                            format_tag: None,
                        });
                    }
                    b"strf" if body.len() >= 4 => {
                        let format_tag = u16::from_le_bytes([body[0], body[1]]);
                        let Some(mut stream) = pending.take() else {
                            pos = body_end + (size & 1);
                            continue;
                        };
                        if stream.kind == "video" && body.len() >= 16 {
                            let width = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                            let height = i32::from_le_bytes([body[8], body[9], body[10], body[11]])
                                .unsigned_abs();
                            stream.width = Some(width);
                            stream.height = Some(height);
                            if body.len() >= 16 {
                                stream.bit_depth =
                                    Some(u32::from(u16::from_le_bytes([body[14], body[15]])));
                            }
                        } else if stream.kind == "audio" && body.len() >= 14 {
                            stream.channels =
                                Some(u32::from(u16::from_le_bytes([body[2], body[3]])));
                            stream.sample_rate =
                                Some(u32::from_le_bytes([body[4], body[5], body[6], body[7]]));
                            stream.bit_depth = body
                                .get(14..16)
                                .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])));
                            stream.format_tag = Some(format_tag);
                        } else {
                            stream.format_tag = Some(format_tag);
                        }
                        found.push(stream);
                    }
                    _ => {}
                }
                pos = body_end + (size & 1);
            }
        }
    }
    walk(bytes, 12, bytes.len(), &mut found, &mut info_tags);
    for (tag_id, value) in &info_tags {
        let key = match tag_id.as_str() {
            "INAM" => "TITLE",
            "IART" => "ARTIST",
            "ICRD" => "DATE",
            "IGNR" => "GENRE",
            "ICMT" | "ICMS" => "COMMENT",
            "ICOP" => "COPYRIGHT",
            "ISFT" => "ENCODED_BY",
            other => other,
        };
        apply_tag_key(descriptive, key, value);
    }
    let mut longest: Option<f64> = None;
    for (index, stream) in found.iter().enumerate() {
        let codec = avi_codec(&stream.handler, stream.format_tag);
        let duration = if stream.rate > 0 && stream.length > 0 {
            let seconds =
                f64::from(stream.length) * f64::from(stream.scale) / f64::from(stream.rate);
            longest = Some(
                longest
                    .map(|best: f64| best.max(seconds))
                    .unwrap_or(seconds),
            );
            (seconds > 0.0).then_some(seconds)
        } else {
            None
        };
        if stream.kind == "video" {
            technical.width = stream.width;
            technical.height = stream.height;
            technical.bit_depth = stream.bit_depth;
            technical.video_codec.get_or_insert_with(|| codec.clone());
        } else if stream.kind == "audio" {
            if technical.sample_rate_hz.is_none() {
                technical.sample_rate_hz = stream.sample_rate;
                technical.channels = stream.channels;
                technical.bit_depth = stream.bit_depth;
                technical.audio_codec.get_or_insert_with(|| codec.clone());
            }
        }
        streams.push(Stream {
            index,
            kind: stream.kind.clone(),
            codec,
            language: None,
            name: None,
            width: stream.width,
            height: stream.height,
            sample_rate_hz: stream.sample_rate,
            channels: stream.channels,
            bit_depth: stream.bit_depth,
            duration_seconds: duration,
        });
    }
    technical.duration_seconds = longest;
    Ok(())
}

// ---------------------------------------------------------------------------
// ASF (WMA / WMV)
// ---------------------------------------------------------------------------

const ASF_HEADER: [u8; 16] = [
    0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce, 0x6c,
];
const ASF_FILE_PROPERTIES: [u8; 16] = [
    0xa1, 0xdc, 0xab, 0x8c, 0x47, 0xa9, 0xcf, 0x11, 0x8e, 0xe4, 0x00, 0xc0, 0x0c, 0x20, 0x53, 0x65,
];
const ASF_STREAM_PROPERTIES: [u8; 16] = [
    0x91, 0x07, 0xdc, 0xb7, 0xb7, 0xa9, 0xcf, 0x11, 0x8e, 0xe6, 0x00, 0xc0, 0x0c, 0x20, 0x53, 0x65,
];
const ASF_CONTENT_DESCRIPTION: [u8; 16] = [
    0xd5, 0x29, 0xe2, 0xd6, 0x35, 0xda, 0x11, 0xd1, 0x90, 0x34, 0x00, 0xa0, 0xc9, 0x03, 0x49, 0xbe,
];
const ASF_AUDIO_MEDIA: [u8; 16] = [
    0x40, 0x9e, 0x69, 0xf8, 0x4d, 0x5b, 0xcf, 0x11, 0xa8, 0xfd, 0x00, 0x80, 0x5f, 0x5c, 0x44, 0x2b,
];
const ASF_VIDEO_MEDIA: [u8; 16] = [
    0xc0, 0xef, 0x19, 0xbc, 0x4d, 0x5b, 0xcf, 0x11, 0xa8, 0xfd, 0x00, 0x80, 0x5f, 0x5c, 0x44, 0x2b,
];

/// Reads one Advanced Systems Format file's header: its streams, its
/// duration estimate and its content description.
fn read_asf(
    bytes: &[u8],
    descriptive: &mut Descriptive,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
) -> R<()> {
    if bytes.len() < 30 || bytes[0..16] != ASF_HEADER {
        return Err("not an ASF file".to_owned());
    }
    let header_size = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]) as usize;
    let header_end = header_size.max(30).min(bytes.len());
    let count = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
    let mut pos = 30usize;
    let mut declared_packets: Option<u64> = None;
    let mut max_packet: Option<u32> = None;
    let mut byte_rate_total: u64 = 0;
    for _ in 0..count {
        if pos + 24 > header_end {
            break;
        }
        let id: [u8; 16] = bytes[pos..pos + 16].try_into().unwrap_or([0u8; 16]);
        let size = u64::from_le_bytes([
            bytes[pos + 16],
            bytes[pos + 17],
            bytes[pos + 18],
            bytes[pos + 19],
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]) as usize;
        pos += 24;
        let body_end = match pos.checked_add(size.saturating_sub(24)) {
            Some(body_end) if body_end <= header_end => body_end,
            _ => break,
        };
        let body = &bytes[pos..body_end];
        if id == ASF_FILE_PROPERTIES && body.len() >= 80 {
            declared_packets = Some(u64::from_le_bytes([
                body[32], body[33], body[34], body[35], body[36], body[37], body[38], body[39],
            ]));
            max_packet = Some(u32::from_le_bytes([body[72], body[73], body[74], body[75]]));
            let play_ticks = u64::from_le_bytes(body[40..48].try_into().unwrap());
            let preroll_ms = u64::from_le_bytes(body[56..64].try_into().unwrap());
            let ticks = play_ticks.saturating_sub(preroll_ms.saturating_mul(10_000));
            if ticks > 0 {
                technical.duration_seconds = Some(ticks as f64 / 10_000_000.0);
            }
        } else if id == ASF_STREAM_PROPERTIES && body.len() >= 54 {
            let media = &body[0..16];
            let format_len = u32::from_le_bytes([body[40], body[41], body[42], body[43]]) as usize;
            let format_end = 54usize.saturating_add(format_len).min(body.len());
            let format = &body[54..format_end];
            let kind = if media == ASF_AUDIO_MEDIA {
                "audio"
            } else if media == ASF_VIDEO_MEDIA {
                "video"
            } else {
                "other"
            };
            let mut sample_rate = None;
            let mut channels = None;
            let mut bit_depth = None;
            let mut width = None;
            let mut height = None;
            let mut codec = String::new();
            if kind == "audio" && format.len() >= 16 {
                let tag = u16::from_le_bytes([format[0], format[1]]);
                channels = Some(u32::from(u16::from_le_bytes([format[2], format[3]])));
                sample_rate = Some(u32::from_le_bytes([
                    format[4], format[5], format[6], format[7],
                ]));
                byte_rate_total += u64::from(u32::from_le_bytes(format[8..12].try_into().unwrap()));
                bit_depth = Some(u32::from(u16::from_le_bytes([format[14], format[15]])));
                codec = wav_codec(tag).to_owned();
            } else if kind == "video" && format.len() >= 16 {
                width = Some(u32::from_le_bytes([
                    format[0], format[1], format[2], format[3],
                ]));
                height = Some(u32::from_le_bytes([
                    format[4], format[5], format[6], format[7],
                ]));
                codec = "wmv".to_owned();
            }
            let index = streams.len();
            if kind != "other" {
                if kind == "video" {
                    technical.width = width;
                    technical.height = height;
                    technical.video_codec.get_or_insert_with(|| codec.clone());
                } else if technical.sample_rate_hz.is_none() {
                    technical.sample_rate_hz = sample_rate;
                    technical.channels = channels;
                    technical.bit_depth = bit_depth;
                    technical.audio_codec.get_or_insert_with(|| codec.clone());
                }
                streams.push(Stream {
                    index,
                    kind: kind.to_owned(),
                    codec,
                    language: None,
                    name: None,
                    width,
                    height,
                    sample_rate_hz: sample_rate,
                    channels,
                    bit_depth,
                    duration_seconds: None,
                });
            }
        } else if id
            == [
                0x33, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0, 0xaa, 0, 0x62, 0xce,
                0x6c,
            ]
            && body.len() >= 10
        {
            let mut values = &body[10..];
            for (key, length) in ["TITLE", "ARTIST", "COPYRIGHT", "COMMENT", "RATING"]
                .into_iter()
                .zip(body[..10].chunks_exact(2))
            {
                let len = u16::from_le_bytes([length[0], length[1]]) as usize;
                let Some(data) = values.get(..len) else { break };
                let utf16 = data
                    .chunks_exact(2)
                    .map(|p| u16::from_le_bytes([p[0], p[1]]))
                    .collect::<Vec<_>>();
                apply_tag_key(
                    descriptive,
                    key,
                    String::from_utf16_lossy(&utf16).trim_matches('\0'),
                );
                values = &values[len..];
            }
        } else if id == ASF_CONTENT_DESCRIPTION {
            read_asf_content_description(body, descriptive);
        }
        pos = body_end;
    }
    // Estimate only when no presentation duration was declared.
    if technical.duration_seconds.is_some() {
        return Ok(());
    }
    if let (Some(packets), Some(max_packet)) = (declared_packets, max_packet) {
        if byte_rate_total > 0 && packets > 0 && max_packet > 0 {
            let bytes = packets as f64 * f64::from(max_packet);
            technical.duration_seconds = Some(bytes / byte_rate_total as f64);
        }
    }
    Ok(())
}

/// Reads one ASF content description object's records into the descriptive
/// record. The records name their fields, so the mapping follows the names.
fn read_asf_content_description(body: &[u8], descriptive: &mut Descriptive) {
    if body.len() < 2 {
        return;
    }
    let count = u16::from_le_bytes([body[0], body[1]]) as usize;
    let mut pos = 2usize;
    for _ in 0..count {
        // Each record: field type (1), language index (2), stream number (2),
        // name length (2), value length (2), then the UTF-16LE name and value.
        if pos + 9 > body.len() {
            break;
        }
        let name_len = u16::from_le_bytes([body[pos + 5], body[pos + 6]]) as usize;
        let value_len = u16::from_le_bytes([body[pos + 7], body[pos + 8]]) as usize;
        pos += 9;
        let name_end = match pos.checked_add(name_len) {
            Some(end) if end <= body.len() => end,
            _ => break,
        };
        let value_end = match name_end.checked_add(value_len) {
            Some(end) if end <= body.len() => end,
            _ => break,
        };
        let name = String::from_utf16_lossy(
            body[pos..name_end]
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect::<Vec<u16>>()
                .as_slice(),
        );
        let value = String::from_utf16_lossy(
            body[name_end..value_end]
                .chunks_exact(2)
                .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                .collect::<Vec<u16>>()
                .as_slice(),
        );
        pos = value_end;
        let lowered = name.trim().to_ascii_lowercase();
        let key = match lowered.as_str() {
            "title" => "TITLE",
            "author" | "artist" => "ARTIST",
            "album" => "ALBUM",
            "albumartist" | "album artist" => "ALBUMARTIST",
            "genre" => "GENRE",
            "comment" | "description" => "COMMENT",
            "composer" => "COMPOSER",
            "copyright" => "COPYRIGHT",
            "tracknumber" | "track" => "TRACKNUMBER",
            _ => lowered.as_str(),
        };
        apply_tag_key(descriptive, key, &value);
    }
}

// ---------------------------------------------------------------------------
// MPEG transport stream
// ---------------------------------------------------------------------------

/// Read transport packets through the same streaming demultiplexer as playback.
fn read_mpeg_ts(path: &Path, technical: &mut Technical, streams: &mut Vec<Stream>) -> R<()> {
    use crate::media_pipeline::transport::{Codec, TsDemuxer};
    let mut demux = TsDemuxer::open(path)?;
    let mut seen = std::collections::BTreeSet::new();
    while let Some(chunk) = demux.next_chunk()? {
        if !seen.insert(chunk.pid) {
            continue;
        }
        let (kind, codec) = match chunk.codec {
            Codec::Video => ("video", "mpeg2_video"),
            Codec::H264 => ("video", "h264"),
            Codec::Hevc => ("video", "hevc"),
            Codec::Vc1 => ("video", "vc1"),
            Codec::Aac => ("audio", "aac"),
            Codec::MpegAudio => ("audio", "mpeg_audio"),
            Codec::Ac3 => ("audio", "ac3"),
            Codec::Eac3 => ("audio", "eac3"),
            Codec::Dts => ("audio", "dts"),
            Codec::TrueHd => ("audio", "truehd"),
            Codec::Lpcm => ("audio", "lpcm"),
            Codec::Pgs => ("subtitle", "pgs"),
        };
        if kind == "video" {
            technical.video_codec.get_or_insert(codec.into());
        }
        if kind == "audio" {
            technical.audio_codec.get_or_insert(codec.into());
        }
        streams.push(Stream {
            index: streams.len(),
            kind: kind.into(),
            codec: codec.into(),
            language: chunk
                .language
                .iter()
                .all(u8::is_ascii_alphabetic)
                .then(|| String::from_utf8_lossy(&chunk.language).to_ascii_lowercase()),
            ..Stream::default()
        });
    }
    if streams.is_empty() {
        return Err("No transport streams found".into());
    }
    Ok(())
}

/// Read sample counts from complete ADTS frames, including multiple raw data blocks.
fn read_aac(bytes: &[u8], technical: &mut Technical, streams: &mut Vec<Stream>) -> R<()> {
    const RATES: [u32; 13] = [
        96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
    ];
    let mut data = &bytes[id3_audio_start(bytes)..];
    let mut seconds = 0.0;
    while !data.is_empty() {
        if data.len() < 7 || data[0] != 0xff || data[1] & 0xf6 != 0xf0 {
            return Err("Invalid ADTS header".into());
        }
        let rate = *RATES
            .get(usize::from((data[2] >> 2) & 15))
            .ok_or("Invalid AAC sample rate")?;
        let channels = ((data[2] & 1) << 2) | (data[3] >> 6);
        let length = (usize::from(data[3] & 3) << 11)
            | (usize::from(data[4]) << 3)
            | usize::from(data[5] >> 5);
        if length <= (if data[1] & 1 == 0 { 9 } else { 7 }) || length > data.len() {
            return Err("Invalid ADTS frame length".into());
        }
        technical.sample_rate_hz.get_or_insert(rate);
        if channels != 0 {
            technical.channels.get_or_insert(if channels == 7 {
                8
            } else {
                u32::from(channels)
            });
        }
        seconds += 1024.0 * f64::from(1 + (data[6] & 3)) / f64::from(rate);
        data = &data[length..];
    }
    if seconds == 0.0 {
        return Err("Missing AAC frames".into());
    }
    technical.duration_seconds = Some(seconds);
    technical.audio_codec = Some("aac".into());
    streams.push(Stream {
        kind: "audio".into(),
        codec: "aac".into(),
        sample_rate_hz: technical.sample_rate_hz,
        channels: technical.channels,
        duration_seconds: Some(seconds),
        ..Stream::default()
    });
    Ok(())
}

/// Reuse the product's format surveys for legacy and elementary streams.
fn survey(
    path: &Path,
    container: &mut String,
    technical: &mut Technical,
    streams: &mut Vec<Stream>,
) -> R<()> {
    if let Ok(info) = crate::legacy_intake::probe(path) {
        *container = info.family.name().into();
        technical.duration_seconds = info.duration_ms.map(|ms| ms as f64 / 1000.0);
        if let Some(video) = info.video {
            technical.video_codec = Some(video.codec.name().into());
            technical.width = (video.width > 0).then_some(video.width);
            technical.height = (video.height > 0).then_some(video.height);
            streams.push(Stream {
                kind: "video".into(),
                codec: video.codec.name().into(),
                width: technical.width,
                height: technical.height,
                ..Stream::default()
            });
        }
        for audio in info.audio {
            if technical.audio_codec.is_none() {
                technical.audio_codec = Some(audio.codec.name().into());
                technical.channels = audio.channels;
                technical.sample_rate_hz = audio.sample_rate;
                technical.bit_depth = audio.bits;
            }
            streams.push(Stream {
                index: streams.len(),
                kind: "audio".into(),
                codec: audio.codec.name().into(),
                channels: audio.channels,
                sample_rate_hz: audio.sample_rate,
                bit_depth: audio.bits,
                ..Stream::default()
            });
        }
        return Ok(());
    }
    let info = crate::file_intake::probe(path)?;
    if info.video.is_none() && info.audio.is_none() {
        return Err("media_metadata: unsupported or unreadable media header".into());
    }
    *container = info.container.name().into();
    technical.duration_seconds = info.duration_ms.map(|ms| ms as f64 / 1000.0);
    if let Some(video) = info.video {
        technical.video_codec = Some(video.codec.name().into());
        technical.width = (video.width > 0).then_some(video.width);
        technical.height = (video.height > 0).then_some(video.height);
        streams.push(Stream {
            kind: "video".into(),
            codec: video.codec.name().into(),
            width: technical.width,
            height: technical.height,
            ..Stream::default()
        });
    }
    if let Some(audio) = info.audio {
        technical.audio_codec = Some(audio.codec.name().into());
        technical.channels = audio.channels;
        technical.sample_rate_hz = audio.sample_rate;
        streams.push(Stream {
            index: streams.len(),
            kind: "audio".into(),
            codec: audio.codec.name().into(),
            channels: audio.channels,
            sample_rate_hz: audio.sample_rate,
            ..Stream::default()
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// FLV
// ---------------------------------------------------------------------------

/// Reads one FLV file's tag stream for its codecs, dimensions, per-track
/// metadata, and duration, supporting both legacy FLV v10.1 and Enhanced RTMP
/// v2 (`SoundFormat == 9` and `IsExHeader`) tags.
fn read_flv(bytes: &[u8], technical: &mut Technical, streams: &mut Vec<Stream>) -> R<()> {
    use crate::media_pipeline::flv_audio::{
        format_fourcc, parse_enhanced_audio_tag_scoped, parse_on_metadata, EnhancedAudioTagOutcome,
        FlvAudioTrackMeta, AUDIO_PACKET_SEQUENCE_START, LEGACY_SOUND_RATES_HZ,
        SOUND_FORMAT_EX_HEADER,
    };

    struct FlvVideoInfo {
        codec: String,
        width: Option<u32>,
        height: Option<u32>,
    }

    struct FlvAudioInfo {
        codec: String,
        sample_rate_hz: Option<u32>,
        channels: Option<u32>,
        bit_depth: Option<u32>,
    }

    if bytes.len() < 13 || &bytes[0..3] != b"FLV" {
        return Err("not an FLV file".to_owned());
    }
    let data_offset = u32::from_be_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    if data_offset < 9 || data_offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
        return Err("truncated FLV header".to_owned());
    }
    // Start after the FLV header (`DataOffset`) and `PreviousTagSize0` (4 bytes).
    let mut pos = data_offset + 4;
    let mut last_timestamp: u32 = 0;
    let mut meta_duration: Option<f64> = None;
    let mut meta_width: Option<u32> = None;
    let mut meta_height: Option<u32> = None;
    let mut track_meta: BTreeMap<u8, FlvAudioTrackMeta> = BTreeMap::new();
    let mut video: Option<FlvVideoInfo> = None;
    let mut legacy_audio: Option<FlvAudioInfo> = None;
    let mut enhanced_audio: BTreeMap<u8, FlvAudioInfo> = BTreeMap::new();

    while pos < bytes.len() {
        if pos + 11 > bytes.len() {
            return Err("truncated FLV tag header".to_owned());
        }
        let tag_type = bytes[pos] & 0x1F;
        let data_size = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | usize::from(bytes[pos + 3]);
        let timestamp = (u32::from(bytes[pos + 7]) << 24)
            | (u32::from(bytes[pos + 4]) << 16)
            | (u32::from(bytes[pos + 5]) << 8)
            | u32::from(bytes[pos + 6]);
        let body_start = pos + 11;
        let Some(body_end) = body_start.checked_add(data_size) else {
            return Err("FLV tag size overflow".to_owned());
        };
        if body_end > bytes.len() {
            return Err("truncated FLV tag payload".to_owned());
        }
        let payload = &bytes[body_start..body_end];

        match tag_type {
            9 if !payload.is_empty() => {
                last_timestamp = last_timestamp.max(timestamp);
                let header = payload[0];
                if (header & 0x80) != 0 {
                    // Enhanced RTMP v2 ExVideoTagHeader.
                    let mut v_pkt_type = header & 0x0F;
                    let mut v_pos = 1usize;
                    let mut mod_ex_ok = true;
                    while v_pkt_type == 7 {
                        let Some(&sz_b) = payload.get(v_pos) else {
                            mod_ex_ok = false;
                            break;
                        };
                        v_pos += 1;
                        let mod_len = if sz_b == 0xFF {
                            let Some(ext) = payload.get(v_pos..v_pos + 2) else {
                                mod_ex_ok = false;
                                break;
                            };
                            v_pos += 2;
                            usize::from(u16::from_be_bytes([ext[0], ext[1]])) + 1
                        } else {
                            usize::from(sz_b) + 1
                        };
                        let Some(next) = v_pos.checked_add(mod_len) else {
                            mod_ex_ok = false;
                            break;
                        };
                        let Some(&next_b) = payload.get(next) else {
                            mod_ex_ok = false;
                            break;
                        };
                        v_pos = next + 1;
                        v_pkt_type = next_b & 0x0F;
                    }
                    if mod_ex_ok && v_pkt_type != 6 && v_pos + 4 <= payload.len() {
                        let fourcc = [
                            payload[v_pos],
                            payload[v_pos + 1],
                            payload[v_pos + 2],
                            payload[v_pos + 3],
                        ];
                        let codec = match &fourcc {
                            b"hvc1" => "hevc".to_owned(),
                            b"av01" => "av1".to_owned(),
                            b"vp09" => "vp9".to_owned(),
                            b"avc1" => "h264".to_owned(),
                            _ => format_fourcc(fourcc),
                        };
                        video.get_or_insert_with(|| FlvVideoInfo {
                            codec,
                            width: None,
                            height: None,
                        });
                    }
                } else {
                    let codec_id = header & 0x0F;
                    let codec = match codec_id {
                        2 => "flv1",
                        3 => "screen_video",
                        4 => "vp6",
                        5 => "vp6_alpha",
                        6 => "screen_video_2",
                        7 => "h264",
                        12 => "hevc",
                        _ => "unknown",
                    };
                    let info = video.get_or_insert_with(|| FlvVideoInfo {
                        codec: codec.to_owned(),
                        width: None,
                        height: None,
                    });
                    if info.width.is_none() {
                        if codec_id == 7 && payload.len() >= 5 && payload[1] == 0 {
                            if let Some((w, h)) = crate::legacy_intake::avc_config_size(payload) {
                                info.width = Some(w);
                                info.height = Some(h);
                            }
                        } else if codec_id == 2 && payload.len() > 1 {
                            if let Ok(hdr) =
                                crate::media_pipeline::flv1::parse_flv1_header(&payload[1..])
                            {
                                info.width = Some(hdr.width);
                                info.height = Some(hdr.height);
                            }
                        }
                    }
                }
            }
            8 if !payload.is_empty() => {
                last_timestamp = last_timestamp.max(timestamp);
                let sound = payload[0];
                let sound_format = sound >> 4;
                if sound_format == SOUND_FORMAT_EX_HEADER {
                    match parse_enhanced_audio_tag_scoped(payload)? {
                        EnhancedAudioTagOutcome::Segments(segments) => {
                            for seg in segments {
                                let codec = match &seg.fourcc {
                                    b"mp4a" => "aac".to_owned(),
                                    b"Opus" => "opus".to_owned(),
                                    b"fLaC" => "flac".to_owned(),
                                    b".mp3" => "mp3".to_owned(),
                                    b"ac-3" => "ac3".to_owned(),
                                    b"ec-3" => "eac3".to_owned(),
                                    _ => format_fourcc(seg.fourcc),
                                };
                                let entry =
                                    enhanced_audio.entry(seg.track_id).or_insert_with(|| {
                                        FlvAudioInfo {
                                            codec,
                                            sample_rate_hz: None,
                                            channels: None,
                                            bit_depth: Some(16),
                                        }
                                    });
                                if seg.packet_type == AUDIO_PACKET_SEQUENCE_START {
                                    let cfg =
                                        &payload[seg.body_offset..seg.body_offset + seg.body_len];
                                    if &seg.fourcc == b"mp4a" {
                                        if let Some((sr, ch)) =
                                            crate::legacy_intake::aac_specific_config_info(cfg)
                                        {
                                            entry.sample_rate_hz = Some(sr);
                                            entry.channels = Some(ch);
                                        }
                                    } else if &seg.fourcc == b"Opus"
                                        && cfg.len() >= 10
                                        && &cfg[..8] == b"OpusHead"
                                    {
                                        entry.sample_rate_hz = Some(48_000);
                                        entry.channels = Some(u32::from(cfg[9]));
                                    } else if &seg.fourcc == b"fLaC" {
                                        let streaminfo = if cfg.len() >= 42
                                            && &cfg[..4] == b"fLaC"
                                        {
                                            Some(&cfg[8..42])
                                        } else if cfg.len() >= 34 {
                                            Some(&cfg[..34])
                                        } else {
                                            None
                                        };
                                        if let Some(si) = streaminfo {
                                            let sr = (u32::from(si[10]) << 12)
                                                | (u32::from(si[11]) << 4)
                                                | (u32::from(si[12]) >> 4);
                                            let ch = u32::from((si[12] >> 1) & 0x07) + 1;
                                            let bps = (((u32::from(si[12] & 0x01)) << 4)
                                                | (u32::from(si[13]) >> 4))
                                                + 1;
                                            if sr > 0 {
                                                entry.sample_rate_hz = Some(sr);
                                            }
                                            entry.channels = Some(ch);
                                            entry.bit_depth = Some(bps);
                                        }
                                    }
                                }
                            }
                        }
                        EnhancedAudioTagOutcome::MalformedSequenceEnd(_) => {}
                    }
                } else {
                    let codec = match sound_format {
                        0 => "pcm",
                        1 => "adpcm",
                        2 | 14 => "mp3",
                        3 => "pcm_le",
                        4..=6 => "nellymoser",
                        7 => "alaw",
                        8 => "mulaw",
                        10 => "aac",
                        11 => "speex",
                        _ => "unknown",
                    };
                    let rate = LEGACY_SOUND_RATES_HZ[usize::from((sound >> 2) & 0x03)];
                    let bits = if (sound & 0x02) != 0 { 16 } else { 8 };
                    let channels = if (sound & 0x01) != 0 { 2 } else { 1 };
                    let entry = legacy_audio.get_or_insert_with(|| FlvAudioInfo {
                        codec: codec.to_owned(),
                        sample_rate_hz: Some(rate),
                        channels: Some(channels),
                        bit_depth: Some(bits),
                    });
                    if sound_format == 10 && payload.len() >= 4 && payload[1] == 0 {
                        if let Some((sr, ch)) =
                            crate::legacy_intake::aac_specific_config_info(&payload[2..])
                        {
                            entry.sample_rate_hz = Some(sr);
                            entry.channels = Some(ch);
                        }
                    }
                }
            }
            18 if !payload.is_empty() => {
                let parsed = parse_on_metadata(payload);
                if meta_duration.is_none() {
                    meta_duration = parsed.duration_seconds;
                }
                if meta_width.is_none() {
                    meta_width = parsed.width;
                }
                if meta_height.is_none() {
                    meta_height = parsed.height;
                }
                for (tid, info) in parsed.audio_tracks {
                    track_meta.insert(tid, info);
                }
            }
            _ => {}
        }

        if body_end == bytes.len() {
            break;
        }
        if body_end + 4 > bytes.len() {
            return Err("truncated FLV previous-tag size".to_owned());
        }
        pos = body_end + 4;
    }

    let duration_seconds = meta_duration.or_else(|| {
        (last_timestamp > 0).then(|| f64::from(last_timestamp) / 1000.0)
    });
    if let Some(secs) = duration_seconds {
        technical.duration_seconds = Some(secs);
    }

    if let Some(v) = video {
        let width = v.width.or(meta_width);
        let height = v.height.or(meta_height);
        technical.video_codec = Some(v.codec.clone());
        technical.width = width;
        technical.height = height;
        streams.push(Stream {
            index: streams.len(),
            kind: "video".to_owned(),
            codec: v.codec,
            language: None,
            name: None,
            width,
            height,
            sample_rate_hz: None,
            channels: None,
            bit_depth: None,
            duration_seconds,
        });
    }

    let format_lang = |meta: Option<&FlvAudioTrackMeta>| -> Option<String> {
        let bytes = meta?.language?;
        let text = String::from_utf8_lossy(&bytes).trim().to_ascii_lowercase();
        (text.len() == 3 && text.chars().all(|c| c.is_ascii_lowercase())).then_some(text)
    };

    if let Some(a) = legacy_audio {
        let meta = track_meta.get(&0);
        if technical.audio_codec.is_none() {
            technical.audio_codec = Some(a.codec.clone());
            technical.sample_rate_hz = a.sample_rate_hz;
            technical.channels = a.channels;
            technical.bit_depth = a.bit_depth;
        }
        streams.push(Stream {
            index: streams.len(),
            kind: "audio".to_owned(),
            codec: a.codec,
            language: format_lang(meta),
            name: meta.and_then(|m| m.name.clone()),
            width: None,
            height: None,
            sample_rate_hz: a.sample_rate_hz,
            channels: a.channels,
            bit_depth: a.bit_depth,
            duration_seconds,
        });
    }

    for (track_id, a) in enhanced_audio {
        let meta = track_meta.get(&track_id);
        if technical.audio_codec.is_none() {
            technical.audio_codec = Some(a.codec.clone());
            technical.sample_rate_hz = a.sample_rate_hz;
            technical.channels = a.channels;
            technical.bit_depth = a.bit_depth;
        }
        streams.push(Stream {
            index: streams.len(),
            kind: "audio".to_owned(),
            codec: a.codec,
            language: format_lang(meta),
            name: meta.and_then(|m| m.name.clone()),
            width: None,
            height: None,
            sample_rate_hz: a.sample_rate_hz,
            channels: a.channels,
            bit_depth: a.bit_depth,
            duration_seconds,
        });
    }

    if streams.is_empty() {
        return Err("FLV contains no audio or video streams".to_owned());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// AMR
// ---------------------------------------------------------------------------

/// The AMR narrowband frame sizes, in bytes, per frame type.
const AMR_NB_SIZES: [usize; 16] = [
    12, 13, 15, 17, 19, 20, 26, 31, 33, 36, 43, 46, 50, 57, 60, 65,
];

/// Reads one AMR file's frame count for its duration.
fn read_amr(bytes: &[u8], technical: &mut Technical, streams: &mut Vec<Stream>) -> R<()> {
    if bytes.len() < 8 || &bytes[0..6] != b"#!AMR\n" {
        return Err("not an AMR file".to_owned());
    }
    technical.audio_codec = Some("amr".to_owned());
    let mut pos = 6usize;
    let mut frames = 0usize;
    while pos + 2 <= bytes.len() {
        let header = bytes[pos];
        let frame_type = usize::from((header >> 3) & 0x0f);
        let Some(size) = AMR_NB_SIZES.get(frame_type).copied() else {
            break;
        };
        if pos + 1 + size > bytes.len() {
            break;
        }
        pos += 1 + size;
        frames += 1;
    }
    if frames > 0 {
        technical.duration_seconds = Some(frames as f64 * 0.02);
    }
    streams.push(Stream {
        index: 0,
        kind: "audio".to_owned(),
        codec: "amr".to_owned(),
        language: None,
        name: None,
        width: None,
        height: None,
        sample_rate_hz: Some(8000),
        channels: Some(1),
        bit_depth: None,
        duration_seconds: technical.duration_seconds,
    });
    Ok(())
}

// ---------------------------------------------------------------------------
// MP4 (ISO base media)
// ---------------------------------------------------------------------------

/// Walks the top-level boxes of one ISO base media file from `at` to `end`,
/// calling `visit` for each with its body slice.
fn mp4_boxes(bytes: &[u8], at: usize, end: usize, mut visit: impl FnMut([u8; 4], usize, usize)) {
    let mut pos = at;
    while pos + 8 <= end {
        let size_field =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as u64;
        let mut fourcc = [0u8; 4];
        fourcc.copy_from_slice(&bytes[pos + 4..pos + 8]);
        let (body_at, body_end) = if size_field == 1 {
            if pos + 16 > end {
                break;
            }
            let largesize = u64::from_be_bytes([
                bytes[pos + 8],
                bytes[pos + 9],
                bytes[pos + 10],
                bytes[pos + 11],
                bytes[pos + 12],
                bytes[pos + 13],
                bytes[pos + 14],
                bytes[pos + 15],
            ]);
            let Ok(total) = usize::try_from(largesize) else {
                break;
            };
            if total < 16 || total > end - pos {
                break;
            }
            (pos + 16, (pos + total).min(end))
        } else if size_field == 0 {
            (pos + 8, end)
        } else {
            let total = usize::try_from(size_field).unwrap_or(0);
            if total < 8 || total > end - pos {
                break;
            }
            (pos + 8, (pos + total).min(end))
        };
        visit(fourcc, body_at, body_end);
        if size_field == 0 {
            break;
        }
        pos = if size_field == 1 {
            body_end
        } else {
            (pos + usize::try_from(size_field).unwrap_or(8)).min(end)
        };
    }
}

/// Finds one box body by its code within a range.
fn mp4_find(bytes: &[u8], at: usize, end: usize, code: &[u8; 4]) -> Option<(usize, usize)> {
    let mut found = None;
    mp4_boxes(bytes, at, end, |fourcc, body_at, body_end| {
        if found.is_none() && &fourcc == code {
            found = Some((body_at, body_end));
        }
    });
    found
}

/// Reads the movie header's timescale and duration from one ISO base media
/// file's bytes.
fn mp4_mvhd(bytes: &[u8], at: usize, end: usize) -> Option<(u32, u64)> {
    let (body_at, body_end) = mp4_find(bytes, at, end, b"mvhd")?;
    let body = &bytes[body_at..body_end];
    if body.len() < 20 {
        return None;
    }
    let version = body[0];
    if version == 1 && body.len() >= 32 {
        let timescale = u32::from_be_bytes([body[20], body[21], body[22], body[23]]);
        let duration = u64::from_be_bytes([
            body[24], body[25], body[26], body[27], body[28], body[29], body[30], body[31],
        ]);
        Some((timescale, duration))
    } else if body.len() >= 20 {
        let timescale = u32::from_be_bytes([body[12], body[13], body[14], body[15]]);
        let duration = u32::from_be_bytes([body[16], body[17], body[18], body[19]]) as u64;
        Some((timescale, duration))
    } else {
        None
    }
}

/// The extra MP4 item-list names this module reads beyond the product's tag
/// record, mapped onto the key each projects to.
fn mp4_extra_key(fourcc: &[u8; 4]) -> Option<&'static str> {
    match fourcc {
        b"\xa9com" => Some("COMPOSER"),
        b"\xa9grp" => Some("GROUPING"),
        b"\xa9wrt" => Some("WRITER"),
        b"\xa9too" => Some("ENCODER"),
        b"desc" => Some("DESCRIPTION"),
        b"gnre" => Some("GENRE_INDEX"),
        b"cpil" => Some("COMPILATION"),
        b"pcst" => Some("PODCAST"),
        b"pgap" => Some("GAPLESS"),
        b"tmpo" => Some("BPM"),
        _ => None,
    }
}

/// Reads one ISO base media file's item list beyond the product's tag record
/// and fills the descriptive record's remaining fields.
fn mp4_ilst_extras(
    bytes: &[u8],
    at: usize,
    end: usize,
    descriptive: &mut Descriptive,
    id3v1_genres: &[&str],
) {
    let Some((ilst_at, ilst_end)) = mp4_find(bytes, at, end, b"ilst") else {
        return;
    };
    mp4_boxes(bytes, ilst_at, ilst_end, |fourcc, item_at, item_end| {
        let Some((data_at, data_end)) = mp4_find(bytes, item_at, item_end, b"data") else {
            return;
        };
        let data = &bytes[data_at..data_end];
        if data.len() < 8 {
            return;
        }
        let data_type = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) & 0x00ff_ffff;
        let payload = &data[8..];
        match &fourcc {
            b"\xa9day" => {
                if data_type <= 2 {
                    let text = decode_mp4_text(data_type, payload);
                    if let Some(text) = text {
                        if descriptive.date.is_none() {
                            descriptive.date = Some(text.clone());
                        }
                        if descriptive.year.is_none() {
                            descriptive.year = year_from_date(&text);
                        }
                    }
                }
            }
            b"gnre" => {
                if data.len() >= 10 {
                    let index = usize::from(u16::from_be_bytes([data[8], data[9]]));
                    if let Some(genre) = index.checked_sub(1).and_then(|i| id3v1_genres.get(i)) {
                        descriptive.genre.get_or_insert_with(|| (*genre).to_owned());
                    }
                }
            }
            other => {
                if let Some(key) = mp4_extra_key(other) {
                    if data_type == 0 || data_type == 1 {
                        if let Some(text) = decode_mp4_text(data_type, payload) {
                            match key {
                                "COMPOSER" => {
                                    descriptive.composer.get_or_insert_with(|| text);
                                }
                                "GROUPING" => {
                                    descriptive.collection.get_or_insert_with(|| text);
                                }
                                "WRITER" => {
                                    for person in split_people(&text) {
                                        if !descriptive.people.contains(&person) {
                                            descriptive.people.push(person);
                                        }
                                    }
                                }
                                "DESCRIPTION" => {
                                    descriptive.comment.get_or_insert_with(|| text);
                                }
                                _ => {
                                    descriptive
                                        .tags
                                        .entry(key.to_owned())
                                        .or_insert_with(|| text);
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Decodes one MP4 item-list text payload under its declared type.
fn decode_mp4_text(data_type: u32, payload: &[u8]) -> Option<String> {
    match data_type {
        1 => {
            let text = String::from_utf8_lossy(payload)
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_owned();
            (!text.is_empty()).then_some(text)
        }
        2 => {
            let units: Vec<u16> = payload
                .chunks_exact(2)
                .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
                .collect();
            let text = String::from_utf16_lossy(&units)
                .trim_matches(|c: char| c == '\0' || c.is_whitespace())
                .to_owned();
            (!text.is_empty()).then_some(text)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

/// Reads one JPEG's markers for its picture size and its EXIF tags.
fn read_jpeg(bytes: &[u8], technical: &mut Technical, descriptive: &mut Descriptive) -> R<()> {
    if bytes.len() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8 {
        return Err("not a JPEG file".to_owned());
    }
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xff {
            pos += 1;
            continue;
        }
        let marker = bytes[pos + 1];
        pos += 2;
        match marker {
            0x01 | 0xd0..=0xd7 | 0xd9 => continue,
            0x00 => continue,
            _ => {}
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let length = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if length < 2 {
            break;
        }
        let body_end = match pos.checked_add(length) {
            Some(body_end) if body_end <= bytes.len() => body_end,
            _ => break,
        };
        let body = &bytes[pos + 2..body_end];
        match marker {
            0xd8 => {}
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                if body.len() >= 5 {
                    let height = u32::from(u16::from_be_bytes([body[1], body[2]]));
                    let width = u32::from(u16::from_be_bytes([body[3], body[4]]));
                    technical.width = Some(width);
                    technical.height = Some(height);
                    technical.bit_depth = Some(u32::from(body[0]));
                }
            }
            0xc4 | 0xc8 | 0xcc => {}
            0xda => break, // the compressed data follows
            0xe0..=0xef | 0xfe => {
                if marker == 0xe1 && body.len() >= 6 && &body[0..6] == b"Exif\0\0" {
                    // A malformed Exif directory does not invalidate the rest
                    // of the picture, so the failure stays local to this tag.
                    let _ = read_tiff(&body[6..], technical, descriptive, true);
                } else if marker == 0xfe && !body.is_empty() {
                    let text = String::from_utf8_lossy(body).trim().to_owned();
                    if !text.is_empty() {
                        descriptive.comment.get_or_insert(text);
                    }
                }
            }
            _ => {}
        }
        pos = body_end;
    }
    Ok(())
}

/// Reads one TIFF or Exif image directory, projecting the tags the library
/// recognizes onto the technical and descriptive records.
fn read_tiff(
    bytes: &[u8],
    technical: &mut Technical,
    descriptive: &mut Descriptive,
    exif: bool,
) -> R<()> {
    if bytes.len() < 8 {
        return Err("not a TIFF directory".to_owned());
    }
    let little = &bytes[0..2] == b"II";
    let read_u16 = |at: usize| -> R<u16> {
        let pair = bytes.get(at..at + 2).ok_or("TIFF directory entry")?;
        Ok(if little {
            u16::from_le_bytes([pair[0], pair[1]])
        } else {
            u16::from_be_bytes([pair[0], pair[1]])
        })
    };
    let read_u32 = |at: usize| -> R<u32> {
        let quad = bytes.get(at..at + 4).ok_or("TIFF directory entry")?;
        Ok(if little {
            u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]])
        } else {
            u32::from_be_bytes([quad[0], quad[1], quad[2], quad[3]])
        })
    };
    let first = usize::try_from(read_u32(4)?).map_err(|_| "TIFF directory offset".to_owned())?;
    let mut ifd_at = first;
    for _depth in 0..2 {
        let count = match read_u16(ifd_at) {
            Ok(count) => usize::from(count),
            Err(_) => break,
        };
        let mut cursor = ifd_at + 2;
        let mut exif_ifd: Option<u32> = None;
        for _ in 0..count {
            if cursor + 12 > bytes.len() {
                break;
            }
            let tag = read_u16(cursor)?;
            let field_type = read_u16(cursor + 2)?;
            let count_value = read_u32(cursor + 4)?;
            let value_at = cursor + 8;
            let inline = count_value <= 1 && matches!(field_type, 1 | 2 | 3 | 4 | 6 | 8 | 13);
            let value_at = if inline {
                value_at
            } else {
                match usize::try_from(read_u32(value_at)?) {
                    Ok(offset) => offset,
                    Err(_) => break,
                }
            };
            match tag {
                0x0100 | 0x0101 => {
                    // ImageWidth / ImageHeight, read at the tag's own width.
                    let number = match field_type {
                        3 => read_u16(value_at).ok().map(u32::from),
                        4 => read_u32(value_at).ok(),
                        _ => None,
                    };
                    if let Some(value) = number {
                        if tag == 0x0100 {
                            technical.width = Some(value);
                        } else {
                            technical.height = Some(value);
                        }
                    }
                }
                0x0102 | 0x0103 => {
                    if tag == 0x0102 {
                        if let Ok(value) = read_u16(value_at) {
                            technical.bit_depth = Some(u32::from(value));
                        }
                    }
                }
                0x010e | 0x010f | 0x0110 | 0x0131 | 0x0132 | 0x013b | 0x8298 | 0x9003 | 0x9004 => {
                    let key = match tag {
                        0x010e => "DESCRIPTION",
                        0x010f => "MAKE",
                        0x0110 => "MODEL",
                        0x0131 => "SOFTWARE",
                        0x0132 => "DATETIME",
                        0x013b => "ARTIST",
                        0x8298 => "COPYRIGHT",
                        0x9003 => "DATETIME_ORIGINAL",
                        _ => "DATETIME_DIGITIZED",
                    };
                    let length = if field_type == 2 {
                        usize::try_from(count_value).unwrap_or(0)
                    } else {
                        0
                    };
                    if field_type == 2 && length > 0 {
                        if let Some(slice) = bytes.get(value_at..value_at + length) {
                            let text = String::from_utf8_lossy(slice)
                                .trim_matches('\0')
                                .trim()
                                .to_owned();
                            if !text.is_empty() {
                                if key == "ARTIST" {
                                    descriptive.artist.get_or_insert_with(|| text);
                                } else if key.starts_with("DATETIME") {
                                    if descriptive.date.is_none() {
                                        descriptive.date = Some(text.clone());
                                    }
                                    if descriptive.year.is_none() {
                                        descriptive.year = year_from_date(&text);
                                    }
                                } else {
                                    descriptive
                                        .tags
                                        .entry(key.to_owned())
                                        .or_insert_with(|| text);
                                }
                            }
                        }
                    }
                }
                0x8769 => {
                    exif_ifd = read_u32(value_at).ok();
                }
                _ => {}
            }
            cursor += 12;
        }
        match exif_ifd {
            Some(offset) if exif && _depth == 0 => {
                ifd_at = match usize::try_from(offset) {
                    Ok(offset) => offset,
                    Err(_) => break,
                };
            }
            _ => break,
        }
    }
    Ok(())
}

/// Reads one PNG's chunks for its picture size and its text chunks.
fn png_text(kind: &[u8; 4], body: &[u8]) -> Option<(String, String)> {
    let split = body.iter().position(|b| *b == 0)?;
    let key: String = body[..split].iter().copied().map(char::from).collect();
    let mut data = body.get(split + 1..)?;
    let compressed = match kind {
        b"iTXt" => {
            let flag = *data.first()?;
            if flag > 1 || data.get(1) != Some(&0) {
                return None;
            }
            data = &data[2..];
            for _ in 0..2 {
                data = &data[data.iter().position(|b| *b == 0)? + 1..];
            }
            flag == 1
        }
        b"zTXt" => {
            data = data.strip_prefix(&[0])?;
            true
        }
        _ => false,
    };
    let mut inflated = Vec::new();
    if compressed {
        let available = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .headroom_system();
        disc_library::preview_media_io::inflate_zlib_into_public(
            data,
            &mut inflated,
            usize::try_from(available).unwrap_or(usize::MAX),
        )
        .ok()?;
        data = &inflated;
    }
    let value = if kind == b"iTXt" {
        std::str::from_utf8(data).ok()?.to_owned()
    } else {
        data.iter().copied().map(char::from).collect::<String>()
    };
    let (key, value) = (key.trim(), value.trim());
    (!key.is_empty() && !value.is_empty()).then(|| (key.to_owned(), value.to_owned()))
}

fn read_png(bytes: &[u8], technical: &mut Technical, descriptive: &mut Descriptive) -> R<()> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    if bytes.len() < 8 || bytes[0..8] != SIGNATURE {
        return Err("not a PNG file".to_owned());
    }
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let length =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        let mut kind = [0u8; 4];
        kind.copy_from_slice(&bytes[pos + 4..pos + 8]);
        pos += 8;
        if pos + length > bytes.len() {
            break;
        }
        let body = &bytes[pos..pos + length];
        match &kind {
            b"IHDR" => {
                if body.len() >= 10 {
                    technical.width =
                        Some(u32::from_be_bytes([body[0], body[1], body[2], body[3]]));
                    technical.height =
                        Some(u32::from_be_bytes([body[4], body[5], body[6], body[7]]));
                    technical.bit_depth = Some(u32::from(body[8]));
                }
            }
            b"tEXt" | b"zTXt" | b"iTXt" => {
                if let Some((key, value)) = png_text(&kind, body) {
                    let field = match key.to_ascii_lowercase().as_str() {
                        "author" => "ARTIST",
                        "creation time" => "DATE",
                        _ => &key,
                    };
                    apply_tag_key(descriptive, field, &value);
                    descriptive.tags.entry(key).or_insert(value);
                }
            }
            b"eXIf" => {
                let _ = read_tiff(body, technical, descriptive, true);
            }
            b"IEND" => break,
            _ => {}
        }
        pos += length + 4;
    }
    Ok(())
}

/// Reads one GIF's logical screen descriptor.
fn read_gif(bytes: &[u8], technical: &mut Technical) -> R<()> {
    if bytes.len() < 13 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
        return Err("not a GIF file".to_owned());
    }
    technical.width = Some(u32::from(u16::from_le_bytes([bytes[6], bytes[7]])));
    technical.height = Some(u32::from(u16::from_le_bytes([bytes[8], bytes[9]])));
    Ok(())
}

/// Reads one BMP's device-independent header.
fn read_bmp(bytes: &[u8], technical: &mut Technical) -> R<()> {
    if bytes.len() < 26 || &bytes[0..2] != b"BM" {
        return Err("not a BMP file".to_owned());
    }
    let header_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    if header_size >= 36 {
        if bytes.len() < 30 {
            return Err("Truncated bitmap header".into());
        }
        let width = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let height = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        technical.width = Some(width.unsigned_abs());
        technical.height = Some(height.unsigned_abs());
        technical.bit_depth = Some(u32::from(u16::from_le_bytes([bytes[28], bytes[29]])));
    } else if header_size == 12 && bytes.len() >= 26 {
        let width = u32::from(u16::from_le_bytes([bytes[18], bytes[19]]));
        let height = u32::from(u16::from_le_bytes([bytes[20], bytes[21]]));
        technical.width = Some(width);
        technical.height = Some(height);
        technical.bit_depth = Some(u32::from(u16::from_le_bytes([bytes[24], bytes[25]])));
    }
    Ok(())
}

/// Reads one WebP's chunk headers for its canvas size.
fn read_webp(bytes: &[u8], technical: &mut Technical, descriptive: &mut Descriptive) -> R<()> {
    if bytes.len() < 16 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err("not a WebP file".to_owned());
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let mut kind = [0u8; 4];
        kind.copy_from_slice(&bytes[pos..pos + 4]);
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            break;
        }
        let body = &bytes[pos..pos + size];
        match &kind {
            b"VP8X" => {
                if body.len() >= 10 {
                    let width =
                        1 + (u32::from_le_bytes([body[4], body[5], body[6], 0]) & 0xff_ffff);
                    let height =
                        1 + (u32::from_le_bytes([body[7], body[8], body[9], 0]) & 0xff_ffff);
                    technical.width = Some(width);
                    technical.height = Some(height);
                }
            }
            b"VP8 " => {
                if body.len() >= 10 && body[3] == 0x9d && body[4] == 0x01 && body[5] == 0x2a {
                    let width = u32::from(u16::from_le_bytes([body[6], body[7]])) & 0x3fff;
                    let height = u32::from(u16::from_le_bytes([body[8], body[9]])) & 0x3fff;
                    technical.width = Some(width);
                    technical.height = Some(height);
                }
            }
            b"VP8L" => {
                if body.len() >= 5 && body[0] == 0x2f {
                    let packed = u32::from_le_bytes([body[1], body[2], body[3], body[4]]);
                    let width = 1 + (packed & 0x3fff);
                    let height = 1 + ((packed >> 14) & 0x3fff);
                    technical.width = Some(width);
                    technical.height = Some(height);
                }
            }
            b"EXIF" => {
                let tiff = if body.len() >= 6 && &body[0..6] == b"Exif\0\0" {
                    &body[6..]
                } else {
                    body
                };
                let _ = read_tiff(tiff, technical, descriptive, true);
            }
            _ => {}
        }
        pos += size + (size & 1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The extraction entry points
// ---------------------------------------------------------------------------

/// Extracts one file's metadata under one field selection. The file itself
/// is only read, never written, and a container whose part cannot be read
/// carries a scoped error rather than failing the whole file.
///
/// # Errors
///
/// Returns [`String`] when the file cannot be opened or read at all; a
/// container-level failure is reported in the record's own errors instead.
pub fn extract_file(path: &Path, selection: &FieldSelection) -> R<ExtractedMetadata> {
    let file_meta = std::fs::metadata(path)
        .map_err(|e| format!("media_metadata: reading {}: {e}", path.display()))?;
    let size_bytes = file_meta.len();
    let modified_ns = file_meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos() as i64);
    let head = read_head(path, 377)?;
    let container = detect_container(path, &head);
    let mut out = ExtractedMetadata {
        path: path.display().to_string(),
        container: container.name().to_owned(),
        size_bytes,
        ..ExtractedMetadata::default()
    };
    if selection.technical {
        out.technical = Some(Technical {
            modified_ns,
            ..Technical::default()
        });
    }
    let mut descriptive = Descriptive::default();
    let mut technical = out.technical.clone().unwrap_or_default();
    let mut chapters: Vec<Chapter> = Vec::new();
    let mut cover: Vec<CoverArt> = Vec::new();
    let mut streams: Vec<Stream> = Vec::new();
    let result: R<()> = match container {
        Container::Mp4 => fill_mp4(
            path,
            selection,
            &mut descriptive,
            &mut technical,
            &mut chapters,
            &mut cover,
            &mut streams,
        ),
        Container::Matroska => fill_mkv(
            path,
            selection,
            &mut descriptive,
            &mut technical,
            &mut chapters,
            &mut cover,
            &mut streams,
        ),
        Container::MpegTs => read_mpeg_ts(path, &mut technical, &mut streams),
        Container::Ircam => read_ircam(&head, size_bytes, &mut technical, &mut streams),
        Container::Unknown => survey(path, &mut out.container, &mut technical, &mut streams),
        other => {
            let _lease = crate::memory_budget::reserve_host_memory(size_bytes, 0)?;
            let bytes = std::fs::read(path)
                .map_err(|e| format!("media_metadata: reading {}: {e}", path.display()))?;
            fill_bytes(
                other,
                &bytes,
                selection,
                &mut descriptive,
                &mut technical,
                &mut chapters,
                &mut cover,
                &mut streams,
            )
        }
    };
    if let Err(error) = result {
        out.errors.push(error);
    }
    if selection.chapters {
        // Vorbis-style comment chapters pair CHAPTERnnn with CHAPTERnnnNAME.
        for (key, value) in &descriptive.tags {
            let Some(id) = key.strip_prefix("CHAPTER") else {
                continue;
            };
            if id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let mut time = value.split(':');
            let (Some(hours), Some(minutes), Some(seconds), None) =
                (time.next(), time.next(), time.next(), time.next())
            else {
                continue;
            };
            let (Ok(h), Ok(m), Ok(s)) = (
                hours.parse::<u32>(),
                minutes.parse::<u32>(),
                seconds.parse::<f64>(),
            ) else {
                continue;
            };
            if m < 60 && (0.0..60.0).contains(&s) {
                chapters.push(Chapter {
                    start_seconds: f64::from(h) * 3600.0 + f64::from(m) * 60.0 + s,
                    end_seconds: None,
                    title: descriptive.tags.get(&format!("{key}NAME")).cloned(),
                });
            }
        }
    }
    if selection.descriptive {
        out.descriptive = Some(descriptive);
    }
    if selection.technical {
        // The overall bitrate follows from the size and the duration.
        if let Some(duration) = technical.duration_seconds.filter(|d| *d > 0.0) {
            technical.bitrate_bps = Some(((size_bytes as f64) * 8.0 / duration).round() as u64);
        }
        if technical.duration_seconds.is_some() {
            technical.duration_seconds = technical
                .duration_seconds
                .map(|value| (value * 1000.0).round() / 1000.0);
        }
        out.technical = Some(technical);
    }
    if selection.chapters {
        chapters.sort_by(|left, right| {
            left.start_seconds
                .partial_cmp(&right.start_seconds)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        // A chapter without a stated end runs to the next one's start.
        for index in 0..chapters.len() {
            if chapters[index].end_seconds.is_none() && index + 1 < chapters.len() {
                chapters[index].end_seconds = Some(chapters[index + 1].start_seconds);
            }
        }
        out.chapters = Some(chapters);
    }
    if selection.cover_art {
        out.cover_art = Some(cover);
    }
    if selection.streams {
        out.streams = Some(streams);
    }
    Ok(out)
}

/// Fills one ISO base media file's records.
fn fill_mp4(
    path: &Path,
    selection: &FieldSelection,
    descriptive: &mut Descriptive,
    technical: &mut Technical,
    chapters: &mut Vec<Chapter>,
    cover: &mut Vec<CoverArt>,
    streams: &mut Vec<Stream>,
) -> R<()> {
    use crate::media_pipeline::mp4::{find_box, top_level_box_budgeted, ID3V1_GENRES};
    let yolo = crate::memory_budget::effective_config().mode.is_yolo();
    // Seek over media payloads, including when the movie header follows the samples.
    let moov = top_level_box_budgeted(path, b"moov", yolo)?;
    let movie_duration = mp4_mvhd(&moov, 0, moov.len())
        .filter(|&(scale, ticks)| scale > 0 && ticks > 0 && ticks != u64::MAX)
        .map(|(scale, ticks)| ticks as f64 / f64::from(scale));
    if selection.descriptive || selection.cover_art {
        let udta = find_box(&moov, b"udta");
        fn meta(bytes: &[u8]) -> Option<&[u8]> {
            crate::media_pipeline::mp4::find_box(bytes, b"meta")?.get(4..)
        }
        for parent in [udta, udta.and_then(meta), meta(&moov)]
            .into_iter()
            .flatten()
        {
            let Some(items) = find_box(parent, b"ilst") else {
                continue;
            };
            let mut tags = crate::audio_track_splitter::tags::TrackTags::default();
            crate::audio_track_splitter::mp4_audio::read_mp4_items(&mut tags, items);
            fold_track_tags(&tags, descriptive);
            if selection.cover_art {
                if let Some(picture) = tags.cover {
                    cover.push(cover_art_from_bytes(&picture.mime, &picture.data));
                }
            }
            if selection.descriptive {
                mp4_ilst_extras(parent, 0, parent.len(), descriptive, ID3V1_GENRES);
            }
        }
    }

    if selection.descriptive {
        if let Ok(meta) = crate::media_pipeline::mp4::read_mp4_metadata(path) {
            if descriptive.genre.is_none() {
                descriptive.genre = meta.genre.filter(|text| !text.trim().is_empty());
            }
            if descriptive.collection.is_none() {
                descriptive.collection = meta.collection.filter(|text| !text.trim().is_empty());
            }
            if descriptive.title.is_none() {
                descriptive.title = meta.title.filter(|text| !text.trim().is_empty());
            }
            if descriptive.year.is_none() {
                descriptive.year = meta.year.filter(|year| *year > 0).map(|year| year as u16);
            }
            for person in &meta.people {
                for name in split_people(person) {
                    if !descriptive.people.contains(&name) {
                        descriptive.people.push(name);
                    }
                }
            }
            for actor in &meta.actors {
                for name in split_people(actor) {
                    if !descriptive.actors.contains(&name) {
                        descriptive.actors.push(name);
                    }
                }
            }
            for director in &meta.directors {
                for name in split_people(director) {
                    if !descriptive.directors.contains(&name) {
                        descriptive.directors.push(name);
                    }
                }
            }
            for (name, value) in &meta.tags {
                apply_tag_key(descriptive, name, value);
            }
        }
    }
    if selection.chapters {
        match crate::media_pipeline::mp4::read_chapters(path) {
            Ok(marks) => {
                for mark in marks {
                    chapters.push(Chapter {
                        start_seconds: mark.start_ms as f64 / 1000.0,
                        end_seconds: (mark.end_ms > mark.start_ms)
                            .then(|| mark.end_ms as f64 / 1000.0),
                        title: (!mark.label.trim().is_empty())
                            .then(|| mark.label.trim().to_owned()),
                    });
                }
            }
            Err(_) => {}
        }
    }
    if selection.technical || selection.streams {
        match crate::media_pipeline::mp4::tracks_from_header_budgeted(&moov, yolo) {
            Ok(budgeted) => {
                for (index, track) in budgeted.tracks().iter().enumerate() {
                    let kind = if &track.handler == b"vide" {
                        "video"
                    } else if &track.handler == b"soun" {
                        "audio"
                    } else if matches!(&track.handler, b"sbtl" | b"text" | b"subp" | b"subt") {
                        "subtitle"
                    } else {
                        "other"
                    };
                    let language = {
                        let text = String::from_utf8_lossy(&track.language)
                            .trim()
                            .to_ascii_lowercase();
                        if text.len() == 3 && text.chars().all(|c| c.is_ascii_lowercase()) {
                            Some(text)
                        } else {
                            None
                        }
                    };
                    let duration = if track.timescale > 0 && track.duration_ticks > 0 {
                        Some(track.duration_ticks as f64 / track.timescale as f64)
                    } else {
                        None
                    };
                    if kind == "video" {
                        technical.width = Some(track.width);
                        technical.height = Some(track.height);
                        technical
                            .video_codec
                            .get_or_insert_with(|| track.codec.clone());
                    } else if kind == "audio" && technical.sample_rate_hz.is_none() {
                        technical.sample_rate_hz = Some(track.sample_rate);
                        technical.channels = Some(u32::from(track.channels));
                        technical
                            .audio_codec
                            .get_or_insert_with(|| track.codec.clone());
                    }
                    if kind != "other" {
                        streams.push(Stream {
                            index,
                            kind: kind.to_owned(),
                            codec: track.codec.clone(),
                            language,
                            name: (!track.name.trim().is_empty())
                                .then(|| track.name.trim().to_owned()),
                            width: (kind == "video").then_some(track.width),
                            height: (kind == "video").then_some(track.height),
                            sample_rate_hz: (kind == "audio").then_some(track.sample_rate),
                            channels: (kind == "audio").then(|| u32::from(track.channels)),
                            bit_depth: None,
                            duration_seconds: duration,
                        });
                    }
                    if let Some(seconds) = duration {
                        technical.duration_seconds = Some(
                            technical
                                .duration_seconds
                                .map_or(seconds, |best| best.max(seconds)),
                        );
                    }
                }
            }
            Err(error) => return Err(error),
        }
        technical.duration_seconds = movie_duration.or(technical.duration_seconds);
    }
    Ok(())
}

/// Fills one Matroska file's records.
fn fill_mkv(
    path: &Path,
    selection: &FieldSelection,
    descriptive: &mut Descriptive,
    technical: &mut Technical,
    chapters: &mut Vec<Chapter>,
    cover: &mut Vec<CoverArt>,
    streams: &mut Vec<Stream>,
) -> R<()> {
    let meta = crate::media_pipeline::mkv::read_mkv_metadata(path)?;
    if selection.descriptive {
        if let Some(title) = meta.title.filter(|text| !text.trim().is_empty()) {
            descriptive.title = Some(title);
        }
        apply_tag_list(descriptive, &meta.tags);
    }
    if selection.technical || selection.streams {
        if meta.duration_ms > 0 {
            technical.duration_seconds = Some(meta.duration_ms as f64 / 1000.0);
        }
        for (index, track) in meta.tracks.iter().enumerate() {
            let kind = match track.track_type {
                1 => "video",
                2 => "audio",
                17 | 0x20 => "subtitle",
                _ => "other",
            };
            let language = {
                let text = String::from_utf8_lossy(&track.language)
                    .trim()
                    .to_ascii_lowercase();
                if text.len() == 3 && text.chars().all(|c| c.is_ascii_lowercase()) {
                    Some(text)
                } else {
                    None
                }
            };
            // DefaultDuration is the cadence of one frame, not the track length.
            let duration = None;
            if kind == "video" {
                technical.width = Some(track.width);
                technical.height = Some(track.height);
                technical
                    .video_codec
                    .get_or_insert_with(|| track.codec_id.clone());
            } else if kind == "audio" && technical.sample_rate_hz.is_none() {
                technical.sample_rate_hz = Some(track.sample_rate);
                technical.channels = Some(u32::from(track.channels));
                technical.bit_depth = Some(u32::from(track.bit_depth));
                technical
                    .audio_codec
                    .get_or_insert_with(|| track.codec_id.clone());
            }
            if kind != "other" {
                streams.push(Stream {
                    index,
                    kind: kind.to_owned(),
                    codec: track.codec_id.clone(),
                    language,
                    name: (!track.name.trim().is_empty()).then(|| track.name.trim().to_owned()),
                    width: (kind == "video").then_some(track.width),
                    height: (kind == "video").then_some(track.height),
                    sample_rate_hz: (kind == "audio").then_some(track.sample_rate),
                    channels: (kind == "audio").then(|| u32::from(track.channels)),
                    bit_depth: (kind == "audio").then(|| u32::from(track.bit_depth)),
                    duration_seconds: duration,
                });
            }
        }
    }
    if selection.chapters {
        for mark in &meta.chapters {
            chapters.push(Chapter {
                start_seconds: mark.start_ms as f64 / 1000.0,
                end_seconds: (mark.end_ms > mark.start_ms).then(|| mark.end_ms as f64 / 1000.0),
                title: (!mark.label.trim().is_empty()).then(|| mark.label.trim().to_owned()),
            });
        }
    }
    if selection.cover_art {
        for attachment in &meta.attachments {
            if attachment.data.is_empty() {
                continue;
            }
            let mime = if attachment.mime_type.trim().is_empty() {
                detect_image_mime(&attachment.data)
            } else {
                attachment.mime_type.trim().to_owned()
            };
            if mime.starts_with("image/") {
                cover.push(cover_art_from_bytes(&mime, &attachment.data));
            }
        }
    }
    Ok(())
}

/// The image kind one set of bytes carries, by its magic.
fn detect_image_mime(data: &[u8]) -> String {
    if data.len() >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff {
        "image/jpeg".to_owned()
    } else if data.len() >= 8 && data[0..8] == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] {
        "image/png".to_owned()
    } else if data.len() >= 6 && (&data[0..6] == b"GIF87a" || &data[0..6] == b"GIF89a") {
        "image/gif".to_owned()
    } else if data.len() >= 12 && &data[8..12] == b"WEBP" {
        "image/webp".to_owned()
    } else if data.len() >= 2 && &data[0..2] == b"BM" {
        "image/bmp".to_owned()
    } else if data.len() >= 4 && (matches!(&data[0..4], b"II\x2a\x00" | b"MM\x00\x2a")) {
        "image/tiff".to_owned()
    } else {
        "application/octet-stream".to_owned()
    }
}

/// Fills one non-ISO container's records from its whole bytes.
fn fill_bytes(
    container: Container,
    bytes: &[u8],
    selection: &FieldSelection,
    descriptive: &mut Descriptive,
    technical: &mut Technical,
    chapters: &mut Vec<Chapter>,
    cover: &mut Vec<CoverArt>,
    streams: &mut Vec<Stream>,
) -> R<()> {
    match container {
        Container::Mp3 | Container::Aac => {
            // The ID3 tag carries the descriptive record, the chapters and
            // the cover art; the MPEG frame walk carries the stream facts.
            if selection.descriptive || selection.cover_art || selection.chapters {
                embedded_id3(bytes, descriptive, chapters, cover);
            }
            let start = id3_audio_start(bytes);
            if container == Container::Aac {
                read_aac(bytes, technical, streams)?;
            } else {
                let first = parse_mpeg_frame(bytes, start);
                if first.is_none() && start == 0 {
                    return Err("media_metadata: no MPEG audio frame or ID3 tag".into());
                }
                let codec = match first.as_ref().map(|frame| frame.layer) {
                    Some(1) => "mp1",
                    Some(2) => "mp2",
                    _ => "mp3",
                };
                if selection.technical || selection.streams {
                    if let Some((sample_rate, channels, duration, _frames, _bitrate)) =
                        mpeg_frame_walk(bytes, start)
                    {
                        technical.sample_rate_hz = Some(sample_rate);
                        technical.channels = Some(channels);
                        technical.audio_codec = Some(codec.to_owned());
                        technical.duration_seconds = Some(duration);
                        streams.push(Stream {
                            index: 0,
                            kind: "audio".to_owned(),
                            codec: codec.to_owned(),
                            language: None,
                            name: None,
                            width: None,
                            height: None,
                            sample_rate_hz: Some(sample_rate),
                            channels: Some(channels),
                            bit_depth: None,
                            duration_seconds: Some(duration),
                        });
                    } else if let Some(first) = parse_mpeg_frame(bytes, start) {
                        // The frame walk failed; the first frame's Xing, Info or
                        // VBRI header may still declare the file's frame count.
                        let window_end = (start + 260).min(bytes.len());
                        if let Some((_marker, at)) = xing_frame_offset(
                            &bytes[start..window_end],
                            first.sample_rate,
                            first.version,
                            first.layer,
                            first.channels,
                        ) {
                            if let Some((Some(frames), _byte_count)) =
                                xing_counts(&bytes[start..window_end], at)
                            {
                                let duration = f64::from(frames)
                                    * f64::from(first.samples_per_frame)
                                    / f64::from(first.sample_rate);
                                technical.sample_rate_hz = Some(first.sample_rate);
                                technical.channels = Some(first.channels);
                                technical.audio_codec = Some(codec.to_owned());
                                technical.duration_seconds = Some(duration);
                                streams.push(Stream {
                                    index: 0,
                                    kind: "audio".to_owned(),
                                    codec: codec.to_owned(),
                                    language: None,
                                    name: None,
                                    width: None,
                                    height: None,
                                    sample_rate_hz: Some(first.sample_rate),
                                    channels: Some(first.channels),
                                    bit_depth: None,
                                    duration_seconds: Some(duration),
                                });
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        Container::Flac => {
            let mut cover_slot: Option<CoverArt> = None;
            let result = read_flac(bytes, descriptive, &mut cover_slot, technical, streams);
            if let Some(art) = cover_slot {
                cover.push(art);
            }
            result
        }
        Container::OggVorbis | Container::OggOpus | Container::OggFlac => {
            let mut cover_slot: Option<CoverArt> = None;
            let result = read_ogg(bytes, descriptive, &mut cover_slot, technical, streams);
            if let Some(art) = cover_slot {
                cover.push(art);
            }
            result
        }
        Container::Wav => read_wav(bytes, descriptive, technical, streams, chapters, cover),
        Container::Aiff => read_aiff(bytes, descriptive, technical, streams, chapters, cover),
        Container::Ircam => read_ircam(bytes, bytes.len() as u64, technical, streams),
        Container::Avi => read_avi(bytes, descriptive, technical, streams),
        Container::Asf => read_asf(bytes, descriptive, technical, streams),

        Container::Flv => read_flv(bytes, technical, streams),
        Container::Amr => read_amr(bytes, technical, streams),
        Container::Jpeg => {
            if selection.technical || selection.descriptive {
                read_jpeg(bytes, technical, descriptive)?;
            }
            Ok(())
        }
        Container::Png => {
            if selection.technical || selection.descriptive {
                read_png(bytes, technical, descriptive)?;
            }
            Ok(())
        }
        Container::Tiff => {
            if selection.technical || selection.descriptive {
                read_tiff(bytes, technical, descriptive, false)?;
            }
            Ok(())
        }
        Container::Gif => {
            if selection.technical {
                read_gif(bytes, technical)?;
            }
            Ok(())
        }
        Container::Bmp => {
            if selection.technical {
                read_bmp(bytes, technical)?;
            }
            Ok(())
        }
        Container::Webp => {
            if selection.technical || selection.descriptive {
                read_webp(bytes, technical, descriptive)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The offset the MPEG audio of one file starts at, past any ID3v2 tag.
fn id3_audio_start(bytes: &[u8]) -> usize {
    if bytes.len() >= 10 && &bytes[0..3] == b"ID3" {
        let size = synchsafe(&bytes[6..10]) as usize;
        10usize.saturating_add(size).min(bytes.len())
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Operation
// ---------------------------------------------------------------------------

/// The file extensions this operation recognizes: the product's default
/// media union plus the image containers the library catalogues.
pub fn recognized_extensions() -> Vec<&'static str> {
    let mut extensions: Vec<&'static str> =
        crate::media_organizer::DEFAULT_MEDIA_EXTENSIONS.to_vec();
    for extension in IMAGE_EXTENSIONS {
        if !extensions.contains(extension) {
            extensions.push(extension);
        }
    }
    extensions
}

/// Collects every recognized regular file below `root`, skipping hidden
/// files and directories, in sorted order.
fn collect_files(root: &Path, extensions: &[&'static str]) -> R<Vec<std::path::PathBuf>> {
    let mut files = Vec::new();
    let mut directories = vec![root.to_path_buf()];
    while let Some(directory) = directories.pop() {
        let entries = std::fs::read_dir(&directory)
            .map_err(|e| format!("media_metadata: reading {}: {e}", directory.display()))?;
        for entry in entries {
            let entry = entry
                .map_err(|e| format!("media_metadata: reading {}: {e}", directory.display()))?;
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|e| format!("media_metadata: reading {}: {e}", path.display()))?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            if file_type.is_dir() {
                directories.push(path);
            } else if file_type.is_file()
                && crate::media_organizer::is_media_with(&path, extensions)
            {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Probes independent files across a bounded worker pool and returns the
/// results in deterministic input order, the same shape the library index
/// uses so a panic in one worker never loses another's work.
fn probe_files_parallel(
    files: &[std::path::PathBuf],
    workers: usize,
    selection: &FieldSelection,
) -> Vec<ExtractedMetadata> {
    if files.is_empty() {
        return Vec::new();
    }
    let pool_size = workers.max(1).min(files.len());
    if pool_size <= 1 {
        return files
            .iter()
            .map(|path| probe_one(path, selection))
            .collect();
    }

    let cursor = AtomicUsize::new(0);
    let drain = || {
        let mut local: Vec<(usize, ExtractedMetadata)> = Vec::new();
        loop {
            let idx = cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= files.len() {
                break;
            }
            local.push((idx, probe_one(&files[idx], selection)));
        }
        local
    };

    let mut collected: Vec<(usize, ExtractedMetadata)> = Vec::with_capacity(files.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(pool_size - 1);
        for _ in 1..pool_size {
            match std::thread::Builder::new().spawn_scoped(scope, drain) {
                Ok(handle) => handles.push(handle),
                Err(_) => break,
            }
        }
        collected.extend(drain());
        for handle in handles {
            if let Ok(part) = handle.join() {
                collected.extend(part);
            }
        }
    });
    // Guarantee every file is covered even if a worker panicked unexpectedly.
    if collected.len() < files.len() {
        let mut present = vec![false; files.len()];
        for (idx, _) in &collected {
            if let Some(slot) = present.get_mut(*idx) {
                *slot = true;
            }
        }
        for (idx, covered) in present.into_iter().enumerate() {
            if !covered {
                collected.push((idx, probe_one(&files[idx], selection)));
            }
        }
    }
    collected.sort_by_key(|(idx, _)| *idx);
    collected
        .into_iter()
        .map(|(_, metadata)| metadata)
        .collect()
}

/// Extracts one file, carrying a scoped error when its container cannot be
/// read so one bad file never fails the run.
fn probe_one(path: &Path, selection: &FieldSelection) -> ExtractedMetadata {
    match extract_file(path, selection) {
        Ok(metadata) => metadata,
        Err(error) => ExtractedMetadata {
            path: path.display().to_string(),
            container: "unknown".to_owned(),
            size_bytes: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
            errors: vec![error],
            ..ExtractedMetadata::default()
        },
    }
}

/// Reads one whole-number request field.
fn integer_field(value: &Value, key: &str) -> R<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .filter(|value| *value >= 0)
            .ok_or_else(|| format!("The media metadata {key} must be a whole number of 0 or more")),
        other => Err(format!(
            "The media metadata {key} must be a whole number, not {}",
            match other {
                Value::Null => "null".to_owned(),
                Value::Bool(_) => "a boolean".to_owned(),
                Value::Number(_) => "a number".to_owned(),
                Value::String(_) => "a string".to_owned(),
                Value::Array(_) => "an array".to_owned(),
                Value::Object(_) => "an object".to_owned(),
            }
        )),
    }
}

/// The media metadata operation: reads the descriptive, technical, chapter,
/// cover-art and stream metadata of every recognized file below one root (or
/// of one named file) and reports it, with the field groups and the worker
/// count the request or the runtime settings choose.
pub fn operation(input: &Value) -> R<Value> {
    let selection = match input.get("fields") {
        None | Some(Value::Null) => {
            let configured = crate::engine_cli::runtime_settings()
                .ok()
                .and_then(|settings| settings.get_text("library.search.fields").ok());
            FieldSelection::parse(&configured.unwrap_or_default())?
        }
        Some(Value::String(text)) => FieldSelection::parse(text)?,
        Some(other) => {
            return Err(format!(
                "The media metadata fields must be a string, not {}",
                match other {
                    Value::Null => "null".to_owned(),
                    Value::Bool(_) => "a boolean".to_owned(),
                    Value::Number(_) => "a number".to_owned(),
                    Value::String(_) => "a string".to_owned(),
                    Value::Array(_) => "an array".to_owned(),
                    Value::Object(_) => "an object".to_owned(),
                }
            ));
        }
    };
    let workers = match input.get("workers") {
        None | Some(Value::Null) => crate::library_search::resolve_workers(None),
        Some(value) => {
            let count = integer_field(value, "workers")?;
            let requested = usize::try_from(count)
                .map_err(|_| "The media metadata workers exceeds address space".to_owned())?;
            crate::library_search::resolve_workers(Some(requested))
        }
    };
    for key in ["path", "root"] {
        if input
            .get(key)
            .is_some_and(|v| !v.is_null() && !v.is_string())
        {
            return Err(format!("The media metadata {key} must be text"));
        }
    }
    let named_path = input
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(Path::new);
    let root = input
        .get("root")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(Path::new);
    let (root, files) = match (named_path, root) {
        (Some(path), _) => {
            if path.is_dir() {
                let extensions = recognized_extensions();
                (path.to_path_buf(), collect_files(path, &extensions)?)
            } else if path.is_file() {
                let parent = path
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| Path::new(".").to_path_buf());
                (parent, vec![path.to_path_buf()])
            } else {
                return Err(format!("media_metadata: no such path {}", path.display()));
            }
        }
        (None, Some(root)) => {
            if !root.is_dir() {
                return Err(format!(
                    "media_metadata: no such directory {}",
                    root.display()
                ));
            }
            let extensions = recognized_extensions();
            (root.to_path_buf(), collect_files(root, &extensions)?)
        }
        (None, None) => {
            return Err("media_metadata: provide a path or a root".to_owned());
        }
    };
    let metadata = probe_files_parallel(&files, workers, &selection);
    let files_ok = metadata.iter().filter(|found| found.ok()).count();
    let files_failed = metadata.len().saturating_sub(files_ok);
    let mut containers: BTreeMap<String, usize> = BTreeMap::new();
    for found in &metadata {
        *containers.entry(found.container.clone()).or_insert(0) += 1;
    }
    Ok(json!({
        "operation": "media_metadata",
        "root": root.display().to_string(),
        "path": named_path.map(|path| path.display().to_string()),
        "files": metadata.iter().map(ExtractedMetadata::to_json).collect::<Vec<_>>(),
        "files_total": metadata.len(),
        "files_ok": files_ok,
        "files_failed": files_failed,
        "workers": workers,
        "fields": selection.names(),
        "containers": containers,
    }))
}
// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overrides::{test_env_lock, TestDataDir};
    use std::path::PathBuf;

    fn scratch(tag: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "disc-media-metadata-unit-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn write(root: &Path, relative: &str, bytes: &[u8]) -> PathBuf {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn extract_bytes(name: &str, bytes: &[u8]) -> ExtractedMetadata {
        let dir = scratch(name);
        let path = write(&dir, name, bytes);
        let found = extract_file(&path, &FieldSelection::all()).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        found
    }

    fn synchsafe_value(value: u32) -> [u8; 4] {
        [
            ((value >> 21) & 0x7f) as u8,
            ((value >> 14) & 0x7f) as u8,
            ((value >> 7) & 0x7f) as u8,
            (value & 0x7f) as u8,
        ]
    }

    fn id3v23_frame(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(payload);
        out
    }

    fn id3v23_text(id: &[u8; 4], text: &str) -> Vec<u8> {
        let mut payload = vec![0u8];
        payload.extend_from_slice(text.as_bytes());
        id3v23_frame(id, &payload)
    }

    /// A structurally valid JPEG: SOF0 with three components plus EOI.
    fn tiny_jpeg(width: u16, height: u16) -> Vec<u8> {
        let mut out = vec![0xff, 0xd8];
        out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&[0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01]);
        out.extend_from_slice(&[0xff, 0xd9]);
        out
    }

    fn build_mp3() -> Vec<u8> {
        let mut frames = Vec::new();
        frames.extend_from_slice(&id3v23_text(b"TIT2", "Unit Test Track"));
        frames.extend_from_slice(&id3v23_text(b"TPE1", "Test Artist"));
        frames.extend_from_slice(&id3v23_text(b"TALB", "Unit Test Album"));
        frames.extend_from_slice(&id3v23_text(b"TCON", "Test Genre"));
        frames.extend_from_slice(&id3v23_text(b"TRCK", "3/12"));
        let mut chap = b"owner".to_vec();
        chap.push(0);
        chap.extend_from_slice(&0u32.to_be_bytes());
        chap.extend_from_slice(&5000u32.to_be_bytes());
        frames.extend_from_slice(&id3v23_frame(b"CHAP", &chap));
        let mut apic = vec![0u8];
        apic.extend_from_slice(b"image/jpeg");
        apic.push(0);
        apic.push(3);
        apic.push(0);
        apic.extend_from_slice(&tiny_jpeg(8, 8));
        frames.extend_from_slice(&id3v23_frame(b"APIC", &apic));
        let tag_len = frames.len() as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"ID3");
        out.push(3); // version
        out.push(0); // revision
        out.push(0); // flags
        out.extend_from_slice(&synchsafe_value(tag_len));
        out.extend(frames);
        // Three MPEG-1 Layer III frames: 128 kbit/s at 44.1 kHz, 417 bytes each.
        for _ in 0..3 {
            out.extend_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
            out.extend_from_slice(&[0u8; 413]);
        }
        out
    }

    fn build_wav() -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1u16.to_le_bytes()); // PCM
        fmt.extend_from_slice(&2u16.to_le_bytes()); // channels
        fmt.extend_from_slice(&44100u32.to_le_bytes());
        fmt.extend_from_slice(&(44100u32 * 2 * 2).to_le_bytes()); // byte rate
        fmt.extend_from_slice(&4u16.to_le_bytes()); // block align
        fmt.extend_from_slice(&16u16.to_le_bytes()); // bits
        let mut info = b"INFO".to_vec();
        for (id, text) in [
            ("INAM", "Wav Test Title"),
            ("IART", "Wav Test Artist"),
            ("IPRD", "Wav Test Album"),
            ("IGNR", "Wav Genre"),
        ] {
            info.extend_from_slice(id.as_bytes());
            info.extend_from_slice(&(text.len() as u32).to_le_bytes());
            info.extend_from_slice(text.as_bytes());
            if text.len() % 2 == 1 {
                info.push(0);
            }
        }
        let data = vec![0u8; 88200]; // 0.5 seconds at 176400 bytes per second
        let mut out = b"RIFF".to_vec();
        let total = 4 + 8 + fmt.len() + 8 + info.len() + 8 + data.len();
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(&fmt);
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&(info.len() as u32).to_le_bytes());
        out.extend_from_slice(&info);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    fn build_aiff() -> Vec<u8> {
        let mut comm = Vec::new();
        comm.extend_from_slice(&2u16.to_be_bytes()); // channels
        comm.extend_from_slice(&44100u32.to_be_bytes()); // sample frames
        comm.extend_from_slice(&16u16.to_be_bytes()); // bit depth
                                                      // 44100 Hz as an 80-bit IEEE extended value.
        comm.extend_from_slice(&[0x40, 0x0e, 0xac, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        let mut chunks = b"COMM".to_vec();
        chunks.extend_from_slice(&(comm.len() as u32).to_be_bytes());
        chunks.extend_from_slice(&comm);
        for (id, text) in [("NAME", "Aiff Test Title"), ("AUTH", "Aiff Artist")] {
            let mut pascal = vec![text.len() as u8];
            pascal.extend_from_slice(text.as_bytes());
            if pascal.len() % 2 == 1 {
                pascal.push(0);
            }
            chunks.extend_from_slice(id.as_bytes());
            chunks.extend_from_slice(&(pascal.len() as u32).to_be_bytes());
            chunks.extend_from_slice(&pascal);
        }
        let mut out = b"FORM".to_vec();
        out.extend_from_slice(&((chunks.len() + 4) as u32).to_be_bytes());
        out.extend_from_slice(b"AIFF");
        out.extend_from_slice(&chunks);
        out
    }

    fn vorbis_comment_body(entries: &[(&str, &str)]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(b"test");
        body.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (key, value) in entries {
            let field = format!("{key}={value}");
            body.extend_from_slice(&(field.len() as u32).to_le_bytes());
            body.extend_from_slice(field.as_bytes());
        }
        body
    }

    fn build_flac() -> Vec<u8> {
        // The STREAMINFO block: 34 bytes describing a 44.1 kHz stereo 16-bit
        // stream of 88200 samples (2 seconds).
        let mut streaminfo = Vec::new();
        streaminfo.extend_from_slice(&[0x00, 0x0b, 0x00, 0x0b]); // min/max block size
        streaminfo.extend_from_slice(&[0u8; 3]); // min frame size
        streaminfo.extend_from_slice(&[0u8; 3]); // max frame size
        let packed: u64 = (44100u64 << 44) | (1u64 << 41) | (15u64 << 36) | 88200u64;
        streaminfo.extend_from_slice(&packed.to_be_bytes());
        streaminfo.extend_from_slice(&[0u8; 16]); // MD5
        let comment = vorbis_comment_body(&[
            ("TITLE", "Flac Test Title"),
            ("ARTIST", "Flac Test Artist"),
            ("ALBUM", "Flac Test Album"),
            ("GENRE", "Flac Genre"),
            ("COMPOSER", "Flac Composer"),
            ("TRACKNUMBER", "7"),
            ("DATE", "2024-05-01"),
            ("CHAPTER001", "00:00:00.000"),
            ("CHAPTER001NAME", "Opening"),
            ("CHAPTER002", "00:00:01.250"),
        ]);
        // The PICTURE block carries one small JPEG cover.
        let mut picture = Vec::new();
        picture.extend_from_slice(&3u32.to_be_bytes()); // front cover
        picture.extend_from_slice(&10u32.to_be_bytes());
        picture.extend_from_slice(b"image/jpeg");
        picture.extend_from_slice(&0u32.to_be_bytes()); // empty description
        picture.extend_from_slice(&8u32.to_be_bytes()); // width
        picture.extend_from_slice(&8u32.to_be_bytes()); // height
        picture.extend_from_slice(&24u32.to_be_bytes()); // depth
        picture.extend_from_slice(&0u32.to_be_bytes()); // colors
        let jpeg = tiny_jpeg(8, 8);
        picture.extend_from_slice(&(jpeg.len() as u32).to_be_bytes());
        picture.extend_from_slice(&jpeg);
        let mut out = b"fLaC".to_vec();
        out.extend_from_slice(&[0x00, 0x00, 0x00, streaminfo.len() as u8]);
        out.extend_from_slice(&streaminfo);
        out.push(0x04); // VORBIS_COMMENT
        out.extend_from_slice(&(comment.len() as u32).to_be_bytes()[1..].to_vec());
        out.extend_from_slice(&comment);
        out.push(0x80 | 0x06); // PICTURE, last block
        out.extend_from_slice(&(picture.len() as u32).to_be_bytes()[1..].to_vec());
        out.extend_from_slice(&picture);
        out
    }

    fn ogg_page(granule: u64, serial: u32, sequence: u32, packet: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"OggS");
        out.push(0); // version
        out.push(0x00); // header type; the reader does not check it
        out.extend_from_slice(&granule.to_le_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
        out.extend_from_slice(&sequence.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // checksum
        out.push(1); // one segment
        out.push(packet.len() as u8);
        out.extend_from_slice(packet);
        out
    }

    fn build_ogg_opus() -> Vec<u8> {
        let mut head = b"OpusHead".to_vec();
        head.push(1); // version
        head.push(2); // channels
        head.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
        head.extend_from_slice(&48000u32.to_le_bytes()); // input sample rate
        head.extend_from_slice(&0i16.to_le_bytes()); // output gain
        head.push(0); // mapping family
        let mut tags = b"OpusTags".to_vec();
        tags.extend_from_slice(&vorbis_comment_body(&[
            ("TITLE", "Opus Test Title"),
            ("ARTIST", "Opus Test Artist"),
            ("ALBUM", "Opus Test Album"),
        ]));
        let mut out = ogg_page(0, 1, 0, &head);
        out.extend_from_slice(&ogg_page(96000, 1, 1, &tags));
        out
    }

    fn build_ogg_vorbis() -> Vec<u8> {
        let mut head = b"\x01vorbis".to_vec();
        head.extend_from_slice(&0u32.to_le_bytes()); // version
        head.push(2); // channels
        head.extend_from_slice(&44100u32.to_le_bytes());
        head.extend_from_slice(&[0xff, 0xff, 0xff, 0x7f]); // bitrate maximum
        head.extend_from_slice(&128000u32.to_le_bytes()); // nominal
        head.extend_from_slice(&[0xff, 0xff, 0xff, 0x7f]); // minimum
        head.push(0); // framing flag
        let mut tags = b"\x03vorbis".to_vec();
        tags.extend_from_slice(&vorbis_comment_body(&[("TITLE", "Vorbis Test Title")]));
        let mut out = ogg_page(0, 2, 0, &head);
        out.extend_from_slice(&ogg_page(44100, 2, 1, &tags));
        out
    }

    fn build_jpeg_exif() -> Vec<u8> {
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&0x2a00u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at offset 8
        tiff.extend_from_slice(&2u16.to_le_bytes()); // two entries
                                                     // The string data starts after the directory: 2 + 2*12 + 4 = 30 bytes
                                                     // past the IFD start, i.e. at TIFF offset 38.
        tiff.extend_from_slice(&0x013b_u16.to_le_bytes()); // Artist
        tiff.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        tiff.extend_from_slice(&17u32.to_le_bytes()); // "Exif Test Artist\0"
        tiff.extend_from_slice(&38u32.to_le_bytes());
        tiff.extend_from_slice(&0x010e_u16.to_le_bytes()); // ImageDescription
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&18u32.to_le_bytes()); // "Exif Test Caption\0"
        tiff.extend_from_slice(&55u32.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes()); // no next IFD
        tiff.extend_from_slice(b"Exif Test Artist\0Exif Test Caption\0");
        let mut out = vec![0xff, 0xd8];
        out.extend_from_slice(&[0xff, 0xe1]);
        let segment_len = 2 + 6 + tiff.len();
        out.extend_from_slice(&(segment_len as u16).to_be_bytes());
        out.extend_from_slice(b"Exif\0\0");
        out.extend_from_slice(&tiff);
        out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
        out.extend_from_slice(&240u16.to_be_bytes());
        out.extend_from_slice(&320u16.to_be_bytes());
        out.extend_from_slice(&[0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01]);
        out.extend_from_slice(&[0xff, 0xd9]);
        out
    }

    fn build_png() -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&320u32.to_be_bytes());
        ihdr.extend_from_slice(&240u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        out.extend_from_slice(&(ihdr.len() as u32).to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&ihdr);
        out.extend_from_slice(&0u32.to_be_bytes());
        let mut text = b"Title".to_vec();
        text.push(0);
        text.extend_from_slice(b"Png Test Title");
        out.extend_from_slice(&(text.len() as u32).to_be_bytes());
        out.extend_from_slice(b"tEXt");
        out.extend_from_slice(&text);
        out.extend_from_slice(&0u32.to_be_bytes());
        out
    }

    #[test]
    fn field_selection_parses_groups_and_rejects_unknown_ones() {
        let all = FieldSelection::parse("").unwrap();
        assert!(all.descriptive && all.technical && all.chapters && all.cover_art && all.streams);
        let all = FieldSelection::parse("all").unwrap();
        assert!(all.descriptive && all.technical && all.streams);
        let some = FieldSelection::parse("technical, cover_art").unwrap();
        assert!(some.technical && some.cover_art);
        assert!(!some.descriptive && !some.chapters && !some.streams);
        assert_eq!(
            FieldSelection::parse("nonsense").unwrap_err(),
            "Unknown media metadata field \"nonsense\"; use descriptive, technical, \
             chapters, cover_art, streams"
        );
        let trailing = FieldSelection::parse("descriptive,").unwrap();
        assert!(trailing.descriptive && !trailing.technical && !trailing.streams);
        assert_eq!(
            FieldSelection::all().names().join(","),
            "descriptive,technical,chapters,cover_art,streams"
        );
    }

    #[test]
    fn wav_extraction_reads_format_info_tags_and_streams() {
        let found = extract_bytes("test.wav", &build_wav());
        assert_eq!(found.container, "wav");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let descriptive = found.descriptive.unwrap();
        assert_eq!(descriptive.title.as_deref(), Some("Wav Test Title"));
        assert_eq!(descriptive.artist.as_deref(), Some("Wav Test Artist"));
        assert_eq!(descriptive.album.as_deref(), Some("Wav Test Album"));
        assert_eq!(descriptive.genre.as_deref(), Some("Wav Genre"));
        let technical = found.technical.unwrap();
        assert_eq!(technical.sample_rate_hz, Some(44100));
        assert_eq!(technical.channels, Some(2));
        assert_eq!(technical.bit_depth, Some(16));
        assert_eq!(technical.audio_codec.as_deref(), Some("pcm"));
        let duration = technical.duration_seconds.unwrap();
        assert!((duration - 0.5).abs() < 1e-6, "{duration}");
        assert!(technical.bitrate_bps.is_some());
        let streams = found.streams.unwrap();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].kind, "audio");
        assert_eq!(streams[0].codec, "pcm");
    }

    #[test]
    fn mp3_extraction_reads_tags_frames_chapters_and_cover() {
        let found = extract_bytes("test.mp3", &build_mp3());
        assert_eq!(found.container, "mp3");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let descriptive = found.descriptive.unwrap();
        assert_eq!(descriptive.title.as_deref(), Some("Unit Test Track"));
        assert_eq!(descriptive.artist.as_deref(), Some("Test Artist"));
        assert_eq!(descriptive.album.as_deref(), Some("Unit Test Album"));
        assert_eq!(descriptive.genre.as_deref(), Some("Test Genre"));
        assert_eq!(descriptive.track_number, Some(3));
        assert_eq!(descriptive.track_total, Some(12));
        let technical = found.technical.unwrap();
        assert_eq!(technical.sample_rate_hz, Some(44100));
        assert_eq!(technical.channels, Some(2));
        assert_eq!(technical.audio_codec.as_deref(), Some("mp3"));
        let duration = technical.duration_seconds.unwrap();
        assert!(
            (duration - 3.0f64 * 1152.0 / 44100.0).abs() < 5e-4,
            "{duration}"
        );
        let chapters = found.chapters.unwrap();
        assert_eq!(chapters.len(), 1);
        assert_eq!(chapters[0].title.as_deref(), Some("owner"));
        assert!(chapters[0].start_seconds.abs() < 1e-9);
        assert!((chapters[0].end_seconds.unwrap() - 5.0).abs() < 1e-9);
        let cover = found.cover_art.unwrap();
        assert_eq!(cover.len(), 1);
        assert_eq!(cover[0].mime, "image/jpeg");
        assert_eq!(cover[0].size_bytes, tiny_jpeg(8, 8).len() as u64);
        let streams = found.streams.unwrap();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].kind, "audio");
        assert_eq!(streams[0].codec, "mp3");
    }

    #[test]
    fn mpeg_frame_walk_counts_every_standard_frame() {
        let bytes = build_mp3();
        let start = id3_audio_start(&bytes);
        // The ID3 tag is ten header bytes plus the 181 bytes of frames.
        assert_eq!(start, 191);
        for offset in [start, start + 417, start + 834] {
            let frame =
                parse_mpeg_frame(&bytes, offset).unwrap_or_else(|| panic!("frame at {offset}"));
            assert_eq!(
                (
                    frame.sample_rate,
                    frame.bitrate_bps,
                    frame.length,
                    frame.samples_per_frame
                ),
                (44100, 128000, 417, 1152),
                "frame at {offset}"
            );
        }
        let walk = mpeg_frame_walk(&bytes, start).expect("the walk should succeed");
        assert_eq!((walk.0, walk.1, walk.3), (44100, 2, 3));
        assert!((walk.2 - 3.0 * 1152.0 / 44100.0).abs() < 1e-9);
    }

    #[test]
    fn flac_extraction_reads_streaminfo_comments_and_picture() {
        let found = extract_bytes("test.flac", &build_flac());
        assert_eq!(found.container, "flac");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let descriptive = found.descriptive.unwrap();
        assert_eq!(descriptive.title.as_deref(), Some("Flac Test Title"));
        assert_eq!(descriptive.artist.as_deref(), Some("Flac Test Artist"));
        assert_eq!(descriptive.album.as_deref(), Some("Flac Test Album"));
        assert_eq!(descriptive.genre.as_deref(), Some("Flac Genre"));
        assert_eq!(descriptive.composer.as_deref(), Some("Flac Composer"));
        assert_eq!(descriptive.track_number, Some(7));
        assert_eq!(descriptive.year, Some(2024));
        let chapters = found.chapters.unwrap();
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].title.as_deref(), Some("Opening"));
        assert_eq!(chapters[0].end_seconds, Some(1.25));
        let technical = found.technical.unwrap();
        assert_eq!(technical.sample_rate_hz, Some(44100));
        assert_eq!(technical.channels, Some(2));
        assert_eq!(technical.bit_depth, Some(16));
        assert_eq!(technical.audio_codec.as_deref(), Some("flac"));
        let duration = technical.duration_seconds.unwrap();
        assert!((duration - 2.0).abs() < 1e-6, "{duration}");
        let cover = found.cover_art.unwrap();
        assert_eq!(cover.len(), 1);
        assert_eq!(cover[0].mime, "image/jpeg");
        let streams = found.streams.unwrap();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].codec, "flac");
    }

    #[test]
    fn ogg_opus_extraction_reads_identification_and_comments() {
        let found = extract_bytes("test.opus", &build_ogg_opus());
        assert_eq!(found.container, "ogg_opus");
        assert_eq!(found.streams.unwrap()[0].codec, "opus");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let descriptive = found.descriptive.unwrap();
        assert_eq!(descriptive.title.as_deref(), Some("Opus Test Title"));
        assert_eq!(descriptive.artist.as_deref(), Some("Opus Test Artist"));
        assert_eq!(descriptive.album.as_deref(), Some("Opus Test Album"));
        let technical = found.technical.unwrap();
        assert_eq!(technical.sample_rate_hz, Some(48000));
        assert_eq!(technical.channels, Some(2));
        assert_eq!(technical.audio_codec.as_deref(), Some("opus"));
        let duration = technical.duration_seconds.unwrap();
        // The report rounds durations to whole milliseconds.
        assert!(
            (duration - (96000.0 - 312.0) / 48000.0).abs() < 1e-3,
            "{duration}"
        );
    }

    #[test]
    fn ogg_flac_reads_the_mapping_header_and_unlabelled_stream() {
        let mut mapping = b"\x7fFLAC\x01\x00\x00\x01".to_vec();
        mapping.extend_from_slice(&build_flac()[..42]);
        let comments = vorbis_comment_body(&[("TITLE", "River")]);
        let mut block = vec![0x84, 0, 0, comments.len() as u8];
        block.extend(comments);
        let mut media = ogg_page(0, 1, 0, &mapping);
        media.extend(ogg_page(0, 1, 1, &block));
        let result = extract_bytes("album.oga", &media);
        assert!(result.ok(), "{:?}", result.errors);
        assert_eq!(result.descriptive.unwrap().title.as_deref(), Some("River"));
        assert_eq!(result.technical.unwrap().duration_seconds, Some(2.0));
        let streams = result.streams.unwrap();
        assert_eq!(streams[0].sample_rate_hz, Some(44100));
        assert_eq!(streams[0].channels, Some(2));
        assert_eq!(streams[0].language, None);
    }

    #[test]
    fn wave_cues_labels_and_embedded_art_are_read_together() {
        let mut wav = build_wav();
        let mut cue = vec![0; 28];
        cue[..4].copy_from_slice(&1u32.to_le_bytes());
        cue[4..8].copy_from_slice(&7u32.to_le_bytes());
        cue[12..16].copy_from_slice(b"data");
        cue[24..].copy_from_slice(&11025u32.to_le_bytes());
        let id3 = build_mp3();
        let label = b"adtllabl\x0a\0\0\0\x07\0\0\0Start\0";
        for (id, body) in [
            (b"cue ", cue.as_slice()),
            (b"LIST", &label[..]),
            (b"id3 ", &id3[..id3_audio_start(&id3)]),
        ] {
            wav.extend(id);
            wav.extend((body.len() as u32).to_le_bytes());
            wav.extend(body);
            if body.len() % 2 == 1 {
                wav.push(0);
            }
        }
        let size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&size.to_le_bytes());
        let found = extract_bytes("cue.wav", &wav);
        assert_eq!(found.cover_art.unwrap().len(), 1);
        let chapters = found.chapters.unwrap();
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[1].start_seconds, 0.25);
        assert_eq!(chapters[1].title.as_deref(), Some("Start"));
        assert_eq!(
            aiff_pascal_text(b"Plain text").as_deref(),
            Some("Plain text")
        );
    }

    #[test]
    fn ogg_vorbis_extraction_reads_identification_and_comments() {
        let found = extract_bytes("test.ogg", &build_ogg_vorbis());
        assert_eq!(found.container, "ogg_vorbis");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        assert_eq!(
            found.descriptive.unwrap().title.as_deref(),
            Some("Vorbis Test Title")
        );
        let technical = found.technical.unwrap();
        assert_eq!(technical.sample_rate_hz, Some(44100));
        assert_eq!(technical.channels, Some(2));
        assert_eq!(technical.audio_codec.as_deref(), Some("vorbis"));
        let duration = technical.duration_seconds.unwrap();
        assert!((duration - 1.0).abs() < 1e-6, "{duration}");
    }

    #[test]
    fn aiff_extraction_reads_comm_and_name_chunks() {
        let found = extract_bytes("test.aiff", &build_aiff());
        assert_eq!(found.container, "aiff");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let descriptive = found.descriptive.unwrap();
        assert_eq!(descriptive.title.as_deref(), Some("Aiff Test Title"));
        assert_eq!(descriptive.artist.as_deref(), Some("Aiff Artist"));
        let technical = found.technical.unwrap();
        assert_eq!(technical.sample_rate_hz, Some(44100));
        assert_eq!(technical.channels, Some(2));
        assert_eq!(technical.bit_depth, Some(16));
        assert_eq!(technical.audio_codec.as_deref(), Some("pcm"));
        let duration = technical.duration_seconds.unwrap();
        assert!((duration - 1.0).abs() < 1e-6, "{duration}");
        let streams = found.streams.unwrap();
        assert_eq!(streams[0].codec, "pcm");
    }

    #[test]
    fn jpeg_extraction_reads_sof_dimensions_and_exif_tags() {
        let found = extract_bytes("test.jpg", &build_jpeg_exif());
        assert_eq!(found.container, "jpeg");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let technical = found.technical.unwrap();
        assert_eq!(technical.width, Some(320));
        assert_eq!(technical.height, Some(240));
        assert_eq!(technical.bit_depth, Some(8));
        let descriptive = found.descriptive.unwrap();
        assert_eq!(descriptive.artist.as_deref(), Some("Exif Test Artist"));
        assert_eq!(
            descriptive.tags.get("DESCRIPTION").map(String::as_str),
            Some("Exif Test Caption")
        );
    }

    #[test]
    fn avi_and_asf_read_audio_format_tags_and_declared_timing() {
        assert_eq!(avi_codec(&[0; 4], Some(1)), "pcm");
        let mut avi = b"RIFF\0\0\0\0AVI strh\x38\0\0\0auds".to_vec();
        avi.extend([0; 52]);
        avi.extend(b"strf\x0e\0\0\0\x01\0\x02\0");
        avi.extend(48000u32.to_le_bytes());
        avi.extend([0; 6]);
        let size = (avi.len() - 8) as u32;
        avi[4..8].copy_from_slice(&size.to_le_bytes());
        let audio = extract_bytes("sound.avi", &avi).streams.unwrap();
        assert_eq!(audio[0].codec, "pcm");
        assert_eq!(audio[0].bit_depth, None);
        let mut asf = ASF_HEADER.to_vec();
        asf.extend(174u64.to_le_bytes());
        asf.extend([2, 0, 0, 0, 1, 2]);
        asf.extend(ASF_FILE_PROPERTIES);
        asf.extend(104u64.to_le_bytes());
        let mut props = [0; 80];
        props[40..48].copy_from_slice(&35_000_000u64.to_le_bytes());
        props[56..64].copy_from_slice(&500u64.to_le_bytes());
        asf.extend(props);
        asf.extend([
            0x33, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0, 0xaa, 0, 0x62, 0xce,
            0x6c,
        ]);
        asf.extend(40u64.to_le_bytes());
        asf.extend([6, 0, 0, 0, 0, 0, 0, 0, 0, 0, b'H', 0, b'i', 0, 0, 0]);
        let info = extract_bytes("movie.asf", &asf);
        assert_eq!(info.technical.unwrap().duration_seconds, Some(3.0));
        assert_eq!(info.descriptive.unwrap().title.as_deref(), Some("Hi"));
    }

    #[test]
    fn compressed_png_text_after_image_data_maps_to_catalog_fields() {
        let mut png = build_png();
        for (kind, payload) in [
            (b"IDAT", Vec::new()),
            (
                b"zTXt",
                [
                    b"Author\0\0".as_slice(),
                    &disc_library::png_encoder::deflate(b"Ren\xe9", 6, 1),
                ]
                .concat(),
            ),
            (
                b"iTXt",
                [
                    b"Description\0\x01\0en\0\0".as_slice(),
                    &disc_library::png_encoder::deflate("Dawn ☀".as_bytes(), 6, 1),
                ]
                .concat(),
            ),
        ] {
            png.extend((payload.len() as u32).to_be_bytes());
            png.extend(kind);
            png.extend(payload);
            png.extend([0; 4]);
        }
        let info = extract_bytes("image.png", &png).descriptive.unwrap();
        assert_eq!(info.title.as_deref(), Some("Png Test Title"));
        assert_eq!(info.artist.as_deref(), Some("René"));
        assert_eq!(info.comment.as_deref(), Some("Dawn ☀"));
    }

    #[test]
    fn png_extraction_reads_ihdr_and_text_chunks() {
        let found = extract_bytes("test.png", &build_png());
        assert_eq!(found.container, "png");
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let technical = found.technical.unwrap();
        assert_eq!(technical.width, Some(320));
        assert_eq!(technical.height, Some(240));
        assert_eq!(technical.bit_depth, Some(8));
        assert_eq!(
            found
                .descriptive
                .unwrap()
                .tags
                .get("Title")
                .map(String::as_str),
            Some("Png Test Title")
        );
    }

    #[test]
    fn detect_container_uses_magic_before_the_extension() {
        let wav = build_wav();
        assert_eq!(detect_container(Path::new("x.mp3"), &wav), Container::Wav);
        assert_eq!(
            detect_container(Path::new("x.mp3"), b"\xff\xfb\x90\x00\x00\x00"),
            Container::Mp3
        );
        assert_eq!(
            detect_container(Path::new("notes.xyz"), b"RIFF\x00\x00\x00\x00WAVE"),
            Container::Wav
        );
        assert_eq!(
            detect_container(Path::new("notes.xyz"), b"nothing"),
            Container::Unknown
        );
        assert_eq!(
            detect_container(Path::new("x.flac"), b"fLaC\x00\x00\x00\""),
            Container::Flac
        );
        assert_eq!(
            detect_container(Path::new("x.bin"), &[0x64, 0xA3, 0x02, 0x00]),
            Container::Ircam
        );
        assert_eq!(
            detect_container(Path::new("x.bin"), &[0x00, 0x03, 0xA3, 0x64]),
            Container::Ircam
        );
        assert_eq!(
            detect_container(Path::new("x.sf"), b"nothing"),
            Container::Ircam
        );
    }

    #[test]
    fn extract_file_reads_ircam_codec_and_technical_fields() {
        let dir = scratch("ircam-meta");
        for (name, big, code, expected_codec, expected_bits, payload_len) in [
            ("be-pcm16.sf", true, 0x0000_0002u32, "pcm", 16u32, 48_000 * 2 * 2),
            ("le-pcm32.sf", false, 0x0004_0004u32, "pcm", 32u32, 48_000 * 4),
            ("le-float.sf", false, 0x0000_0004u32, "pcm_float", 32u32, 48_000 * 2 * 4),
            ("be-alaw.sf", true, 0x0001_0001u32, "aLaw", 8u32, 8_000),
            ("le-ulaw.sf", false, 0x0002_0001u32, "uLaw", 8u32, 8_000),
        ] {
            let channels = if name.contains("pcm16") || name.contains("float") {
                2u32
            } else {
                1u32
            };
            let rate = if expected_bits == 8 { 8_000.0f32 } else { 48_000.0f32 };
            let mut bytes = vec![0u8; disc_library::audio_codecs::ircam::HEADER_SIZE + payload_len];
            if big {
                bytes[0..4].copy_from_slice(&[0x64, 0xA3, 0x02, 0x00]);
                bytes[4..8].copy_from_slice(&rate.to_be_bytes());
                bytes[8..12].copy_from_slice(&channels.to_be_bytes());
                bytes[12..16].copy_from_slice(&code.to_be_bytes());
            } else {
                bytes[0..4].copy_from_slice(&[0x00, 0x03, 0xA3, 0x64]);
                bytes[4..8].copy_from_slice(&rate.to_le_bytes());
                bytes[8..12].copy_from_slice(&channels.to_le_bytes());
                bytes[12..16].copy_from_slice(&code.to_le_bytes());
            }
            let path = write(&dir, name, &bytes);
            let found = extract_file(&path, &FieldSelection::all()).unwrap();
            assert!(found.ok(), "{name}: {:?}", found.errors);
            assert_eq!(found.container, "ircam", "{name}");
            let technical = found.technical.as_ref().unwrap();
            assert_eq!(technical.audio_codec.as_deref(), Some(expected_codec), "{name}");
            assert_eq!(technical.video_codec, None, "{name}");
            assert_eq!(technical.width, None, "{name}");
            assert_eq!(technical.height, None, "{name}");
            assert_eq!(technical.channels, Some(channels), "{name}");
            assert_eq!(technical.sample_rate_hz, Some(rate as u32), "{name}");
            assert_eq!(technical.bit_depth, Some(expected_bits), "{name}");
            assert_eq!(technical.duration_seconds, Some(1.0), "{name}");
            let streams = found.streams.as_ref().unwrap();
            assert_eq!(streams.len(), 1, "{name}");
            assert_eq!(streams[0].kind, "audio", "{name}");
            assert_eq!(streams[0].codec, expected_codec, "{name}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_one_scopes_failures_to_one_file() {
        let dir = scratch("scoped");
        let broken = write(&dir, "broken.wav", b"GARBAGEGARBAGEGARBAGE");
        let found = probe_one(&broken, &FieldSelection::all());
        assert!(!found.ok());
        assert_eq!(found.container, "wav");
        assert!(found
            .errors
            .iter()
            .any(|error| error.contains("not a RIFF WAVE file")));
        let missing = probe_one(&dir.join("missing.mp3"), &FieldSelection::all());
        assert!(!missing.ok());
        assert_eq!(missing.container, "unknown");
        assert!(missing
            .errors
            .iter()
            .any(|error| error.contains("media_metadata:")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn recognized_extensions_cover_audio_video_and_images() {
        let extensions = recognized_extensions();
        for expected in [
            "mp3", "flac", "wav", "ogg", "opus", "m4a", "mp4", "mkv", "jpg", "jpeg", "png", "webp",
            "gif", "bmp", "tiff",
        ] {
            assert!(extensions.contains(&expected), "missing {expected}");
        }
    }

    #[test]
    fn collect_files_skips_hidden_and_unrecognized_entries() {
        let dir = scratch("collect");
        write(&dir, "b.wav", &build_wav());
        write(&dir, "a.mp3", &build_mp3());
        write(&dir, "notes.txt", b"not media");
        write(&dir, ".hidden.wav", &build_wav());
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        write(&dir, ".git/inside.wav", &build_wav());
        let files = collect_files(&dir, &recognized_extensions()).unwrap();
        let names: Vec<String> = files
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["a.mp3".to_string(), "b.wav".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chapter_timestamps_use_milliseconds_and_nested_titles() {
        let mut chapter = b"intro\0".to_vec();
        for n in [256u32, 1024, u32::MAX, u32::MAX] {
            chapter.extend(n.to_be_bytes());
        }
        chapter.extend(id3v23_text(b"TIT2", "Opening"));
        assert_eq!(
            chap_chapter(&chapter, 3),
            Some((256, 1024, Some("Opening".into())))
        );
        assert!(chap_chapter(b"unterminated", 3).is_none());
        assert!(chap_chapter(b"truncated\0\x01", 3).is_none());
        let mut media = build_mp3();
        let chapter = media.windows(6).position(|v| v == b"owner\0").unwrap() + 6;
        media[chapter..chapter + 4].copy_from_slice(&256u32.to_be_bytes());
        media[chapter + 4..chapter + 8].copy_from_slice(&1024u32.to_be_bytes());
        let found = extract_bytes("times.mp3", &media);
        let chapters = found.chapters.unwrap();
        assert_eq!(chapters[0].start_seconds, 0.256);
        assert_eq!(chapters[0].end_seconds, Some(1.024));
    }

    #[test]
    fn container_signatures_and_malformed_headers_are_scoped() {
        let path = Path::new("sample.bin");
        for (head, kind) in [
            (&b"ID3\x03"[..], Container::Mp3),
            (b"BM\0\0", Container::Bmp),
            (b"#!AMR\n", Container::Amr),
            (b"\x89PNG\r\n\x1a\n", Container::Png),
            (b"\xff\xf1\x50\x80", Container::Aac),
        ] {
            assert_eq!(detect_container(path, head), kind);
        }
        assert_eq!(detect_container(path, &[0x47; 376]), Container::Unknown);
        assert!(!extract_bytes("bad.mp4", b"invalid").ok());
        assert!(!extract_bytes("bad.mp3", b"invalid").ok());
        assert!(!extract_bytes("bad.aac", b"\xff\xf1\x50\x80\x00\x00\x00").ok());
        assert!(!extract_bytes("bad.ts", b"invalid").ok());
        let mut header = [0u8; 26];
        header[..2].copy_from_slice(b"BM");
        header[14] = 40;
        assert!(!extract_bytes("short.bmp", &header).ok());
        assert!(!extract_bytes("bad.bin", b"invalid").ok());
        let invalid = b"\0\0\0\x01mvhd\0\0\0\0\0\0\0\0";
        assert_eq!(mp4_mvhd(invalid, 0, invalid.len()), None);
    }

    #[test]
    fn operation_walks_a_root_with_workers_and_field_selection() {
        let _lock = test_env_lock();
        let dir = TestDataDir::new("media-metadata-operation");
        write(&dir.path, "one.wav", &build_wav());
        write(&dir.path, "sub/two.flac", &build_flac());
        write(&dir.path, "notes.txt", b"not media");
        write(&dir.path, ".hidden.wav", &build_wav());
        let automatic = operation(&json!({"root": dir.path, "workers": 0})).unwrap();
        assert_eq!(
            automatic["workers"],
            crate::library_search::resolve_workers(None)
        );
        assert!(automatic["workers"].as_u64().unwrap() > 0);
        let report = operation(&json!({
            "root": dir.path.display().to_string(),
            "fields": "descriptive,technical",
            "workers": 2,
        }))
        .expect("the operation should succeed");
        assert_eq!(report["operation"], json!("media_metadata"));
        assert_eq!(report["files_total"], json!(2));
        assert_eq!(report["files_ok"], json!(2));
        assert_eq!(report["files_failed"], json!(0));
        assert_eq!(report["workers"], json!(2));
        assert_eq!(report["fields"], json!(["descriptive", "technical"]));
        assert_eq!(report["containers"]["wav"], json!(1));
        assert_eq!(report["containers"]["flac"], json!(1));
        let files = report["files"].as_array().unwrap();
        assert_eq!(files.len(), 2);
        assert!(files.iter().all(|file| file["ok"] == json!(true)));
        assert!(files
            .iter()
            .any(|file| file["descriptive"]["title"] == json!("Wav Test Title")));
        // The chapters group is not selected, so it stays null.
        assert!(files.iter().all(|file| file["chapters"].is_null()));
    }

    #[test]
    fn operation_reports_a_scoped_failure_without_dropping_the_run() {
        let _lock = test_env_lock();
        let dir = TestDataDir::new("media-metadata-scoped");
        write(&dir.path, "good.wav", &build_wav());
        write(&dir.path, "broken.wav", b"GARBAGEGARBAGEGARBAGE");
        let report = operation(&json!({"root": dir.path.display().to_string()}))
            .expect("a scoped failure does not fail the operation");
        assert_eq!(report["files_total"], json!(2));
        assert_eq!(report["files_ok"], json!(1));
        assert_eq!(report["files_failed"], json!(1));
        let files = report["files"].as_array().unwrap();
        let broken = files
            .iter()
            .find(|file| file["path"].as_str().unwrap().ends_with("broken.wav"))
            .unwrap();
        assert_eq!(broken["ok"], json!(false));
        assert!(broken["errors"][0]
            .as_str()
            .unwrap()
            .contains("not a RIFF WAVE file"));
        assert!(files.iter().any(|file| file["ok"] == json!(true)));
    }

    #[test]
    fn operation_rejects_missing_inputs_and_bad_selections() {
        let _lock = test_env_lock();
        let dir = TestDataDir::new("media-metadata-errors");
        assert!(operation(&json!({"path": 42, "root": dir.path})).is_err());
        let err = operation(&json!({})).unwrap_err();
        assert!(err.contains("provide a path or a root"), "{err}");
        let err = operation(&json!({"root": dir.path.join("missing").display().to_string()}))
            .unwrap_err();
        assert!(err.contains("no such directory"), "{err}");
        let err = operation(&json!({"path": dir.path.join("missing.wav").display().to_string()}))
            .unwrap_err();
        assert!(err.contains("no such path"), "{err}");
        let path = write(&dir.path, "bad.wav", b"GARBAGE");
        let path_text = path.display().to_string();
        let err = operation(&json!({"path": path_text, "fields": "nonsense"})).unwrap_err();
        assert!(
            err.contains("Unknown media metadata field \"nonsense\""),
            "{err}"
        );
        let err = operation(&json!({"path": path_text, "workers": -1})).unwrap_err();
        assert!(err.contains("workers"), "{err}");
        let err = operation(&json!({"path": path_text, "fields": 5})).unwrap_err();
        assert!(err.contains("must be a string"), "{err}");
    }

    #[test]
    fn operation_honors_the_runtime_field_setting() {
        let _lock = test_env_lock();
        let dir = TestDataDir::new("media-metadata-settings");
        std::fs::write(
            dir.path.join("studio.json"),
            r#"{"overrides":{"library.search.fields":"technical"}}"#,
        )
        .unwrap();
        write(&dir.path, "one.wav", &build_wav());
        let report = operation(&json!({"root": dir.path.display().to_string()}))
            .expect("the operation should succeed");
        assert_eq!(report["fields"], json!(["technical"]));
        let files = report["files"].as_array().unwrap();
        assert!(files[0]["descriptive"].is_null());
        assert!(files[0]["technical"].is_object());
    }
}
