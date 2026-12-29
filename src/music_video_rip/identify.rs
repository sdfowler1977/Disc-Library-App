//! Who the music video is: the artist, the title and the album it belongs
//! to.
//!
//! A recording of a music-video channel says very little about itself. Its
//! file name may name the channel and the hour, its tags may be empty, and
//! its title may only live in the local library catalog. This module reads
//! what the recording does say, in the order that the strongest answer
//! comes first: the tags inside the recording, the names the tracks inside
//! it carry, the name of the file, and the entry the library catalog holds
//! for it.
//!
//! Nothing here guesses. A recording that names nothing is reported as
//! naming nothing, and the clip that is cut from it carries no artist it
//! did not read.

use std::path::Path;

use super::R;
use crate::audio_track_splitter::tags::TrackTags;

/// Where a fact about a recording came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Source {
    /// The tags inside the recording itself.
    Embedded,
    /// The name a track inside the recording carries.
    StreamTitle,
    /// The name of the file.
    FileName,
    /// The entry the local library catalog holds for the recording.
    Catalog,
    /// Nothing stated it.
    #[default]
    None,
}

impl Source {
    /// The name this source reports in results.
    pub fn name(self) -> &'static str {
        match self {
            Self::Embedded => "embedded_tags",
            Self::StreamTitle => "stream_titles",
            Self::FileName => "file_name",
            Self::Catalog => "catalog",
            Self::None => "none",
        }
    }
}

/// What a recording says about itself.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Identity {
    /// The artist of the music video.
    pub artist: Option<String>,
    /// The title of the music video.
    pub title: Option<String>,
    /// The album or collection the music video belongs to.
    pub album: Option<String>,
    /// Where the artist came from.
    pub artist_source: Source,
    /// Where the title came from.
    pub title_source: Source,
    /// Where the album came from.
    pub album_source: Source,
}

impl Identity {
    /// True when the recording named nothing at all.
    pub fn is_empty(&self) -> bool {
        self.artist.is_none() && self.title.is_none() && self.album.is_none()
    }
}

/// Read what a recording says about itself.
///
/// The catalog is looked in when a directory is named; a recording that the
/// catalog does not hold keeps the answers the other places gave.
pub fn identify(path: &Path, catalog_dir: Option<&Path>) -> R<Identity> {
    from_tags(path, catalog_dir, &read_tags(path)?)
}

pub(super) fn from_tags(path: &Path, catalog_dir: Option<&Path>, tags: &TrackTags) -> R<Identity> {
    let mut identity = Identity::default();

    if let Some(title) = tags.title.as_ref().map(|value| clean(value)) {
        identity.title = Some(title);
        identity.title_source = Source::Embedded;
    }
    if let Some(artist) = tags.artist.as_ref().map(|value| clean(value)) {
        identity.artist = Some(artist);
        identity.artist_source = Source::Embedded;
    }
    if let Some(album) = tags.album.as_ref().map(|value| clean(value)) {
        identity.album = Some(album);
        identity.album_source = Source::Embedded;
    }

    if identity.title.is_none() {
        if let Some(title) = stream_title(path) {
            identity.title = Some(title);
            identity.title_source = Source::StreamTitle;
        }
    }

    if identity.title.is_none() || identity.artist.is_none() {
        let (artist, title) = name_from_file(path);
        if identity.artist.is_none() {
            if let Some(artist) = artist {
                identity.artist = Some(artist);
                identity.artist_source = Source::FileName;
            }
        }
        if identity.title.is_none() {
            if let Some(title) = title {
                identity.title = Some(title);
                identity.title_source = Source::FileName;
            }
        }
    }

    if let Some(dir) = catalog_dir {
        let (artist, title) = catalog_match(path, dir)?;
        if identity.artist.is_none() {
            if let Some(artist) = artist {
                identity.artist = Some(artist);
                identity.artist_source = Source::Catalog;
            }
        }
        if identity.title.is_none() {
            if let Some(title) = title {
                identity.title = Some(title);
                identity.title_source = Source::Catalog;
            }
        }
    }

    Ok(identity)
}

/// The tags a recording carries inside itself, read from container headers
/// without loading full media payloads into memory.
pub(super) fn read_tags(path: &Path) -> R<TrackTags> {
    use crate::audio_track_splitter::stream::InputFormat;
    use crate::audio_track_splitter::tags::CoverImage;
    use crate::media_pipeline::mp4;

    let Some(format) = super::detect_file_format(path) else {
        std::fs::File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        return Ok(TrackTags::default());
    };
    Ok(match format {
        InputFormat::Mp4 => {
            let policy = crate::memory_budget::shared_system_policy();
            let moov = mp4::top_level_box_budgeted(path, b"moov", policy.mode.is_yolo())?;
            let mut tags = TrackTags::default();
            if let Some(ilst) = mp4::find_box(&moov, b"udta")
                .and_then(|udta| mp4::find_box(udta, b"meta"))
                .and_then(|meta| meta.get(4..))
                .and_then(|children| mp4::find_box(children, b"ilst"))
            {
                let _lease = super::acquire_budget(&policy, "mp4_tags", ilst.len() as u64)?;
                crate::audio_track_splitter::mp4_audio::read_mp4_items(&mut tags, ilst);
            }
            tags
        }
        InputFormat::Mkv => {
            let meta = crate::media_pipeline::mkv::read_mkv_metadata(path)?;
            let mut tags = TrackTags::default();
            for (name, value) in &meta.tags {
                let value = value.trim();
                if value.is_empty() {
                    continue;
                }
                match name.trim().to_ascii_uppercase().as_str() {
                    "TITLE" => tags.title = Some(value.to_owned()),
                    "ARTIST" => tags.artist = Some(value.to_owned()),
                    "ALBUM" => tags.album = Some(value.to_owned()),
                    "GENRE" => tags.genre = Some(value.to_owned()),
                    "COMMENT" => tags.comment = Some(value.to_owned()),
                    "LYRICS" | "UNSYNCEDLYRICS" => tags.lyrics = Some(value.to_owned()),
                    "DATE_CREATED" | "DATE" | "YEAR" => {
                        if let Ok(year) = value.chars().take(4).collect::<String>().parse::<u16>() {
                            tags.year = Some(year);
                        }
                    }
                    _ => {}
                }
            }
            if tags.title.is_none() {
                tags.title = meta.title.filter(|t| !t.trim().is_empty());
            }
            tags.cover = meta
                .attachments
                .into_iter()
                .filter(|att| {
                    !att.data.is_empty()
                        && (att.mime_type.starts_with("image/")
                            || att.file_name.to_ascii_lowercase().starts_with("cover"))
                })
                .min_by_key(|att| !att.file_name.to_ascii_lowercase().starts_with("cover."))
                .map(|att| CoverImage {
                    mime: if att.mime_type.trim().is_empty() {
                        if att.data.starts_with(b"\x89PNG\r\n\x1a\n") {
                            "image/png"
                        } else {
                            "image/jpeg"
                        }
                        .into()
                    } else {
                        att.mime_type
                    },
                    data: att.data,
                });
            tags
        }
        other => audio_tags(path, other)?,
    })
}

/// Follow declared block lengths. Large artwork, padding and sound chunks
/// can precede the requested comments, even at the end of an AIFF file.
fn audio_tags(
    path: &Path,
    format: crate::audio_track_splitter::stream::InputFormat,
) -> R<TrackTags> {
    use crate::audio_track_splitter::{audio_codecs::ogg, stream::InputFormat, tags};
    use crate::memory_budget::{self, AccountedVec};
    use std::io::{Read, Seek, SeekFrom};

    let policy = memory_budget::shared_system_policy();
    if format == InputFormat::Ogg {
        let mut flac = None;
        let mut result = TrackTags::default();
        ogg::visit_audio_packets(path, |packet| {
            if let Some(is_flac) = flac {
                let _lease = super::acquire_budget(&policy, "ogg_comments", packet.len() as u64)?;
                result = tags::ogg_comment_tags(packet, is_flac).unwrap_or_default();
                return Ok(false);
            }
            flac = Some(packet.starts_with(b"\x7fFLAC"));
            Ok(true)
        })?;
        return Ok(result);
    }
    let io = |e: std::io::Error| format!("Cannot read tags in {}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    let mut pos = match format {
        InputFormat::Mp3 => 0,
        InputFormat::Aiff => 12,
        InputFormat::Flac => 4,
        _ => return Ok(TrackTags::default()),
    };
    while pos < len {
        file.seek(SeekFrom::Start(pos)).map_err(io)?;
        let (start, size) = match format {
            InputFormat::Flac => {
                let mut block = [0; 4];
                file.read_exact(&mut block).map_err(io)?;
                let size = u64::from(u32::from_be_bytes(block) & 0x00ff_ffff);
                if block[0] & 0x7f != 4 {
                    if block[0] & 0x80 != 0 {
                        break;
                    }
                    pos += 4 + size;
                    continue;
                }
                (pos + 4, size)
            }
            InputFormat::Aiff => {
                let mut chunk = [0; 8];
                file.read_exact(&mut chunk).map_err(io)?;
                let size = u64::from(u32::from_be_bytes(chunk[4..].try_into().unwrap()));
                if &chunk[..4] != b"ID3 " {
                    pos += 8 + size + (size & 1);
                    continue;
                }
                (pos + 8, size)
            }
            _ => {
                let mut header = [0; 10];
                file.read_exact(&mut header).map_err(io)?;
                if &header[..3] != b"ID3" {
                    break;
                }
                if header[6..].iter().any(|b| b & 128 != 0) {
                    return Err("Invalid ID3 header length".into());
                }
                let size = header[6..]
                    .iter()
                    .fold(0u64, |n, b| (n << 7) | u64::from(*b));
                (0, 10 + size)
            }
        };
        if size > len.saturating_sub(start) {
            return Err(format!("Truncated metadata in {}", path.display()));
        }
        let size = usize::try_from(size).map_err(|_| "Audio tags exceed addressable memory")?;
        let mut data = AccountedVec::new("music_video_rip:audio_tags", policy.mode.is_yolo());
        data.resize_filled(size, 0, "audio tag block")?;
        file.seek(SeekFrom::Start(start)).map_err(io)?;
        file.read_exact(&mut data).map_err(io)?;
        let _lease = super::acquire_budget(&policy, "tag_values", (size as u64).saturating_mul(2))?;
        return Ok(if format == InputFormat::Flac {
            tags::parse_vorbis_comment(&data)
        } else {
            tags::parse_id3v2(&data)
        }
        .unwrap_or_default());
    }
    Ok(TrackTags::default())
}

/// The name the picture track of a recording carries.
///
/// A recording made of one music video often names the track inside it
/// after the song, even when the file itself does not. The name of the
/// sound track is not the name of the video, so it is not read.
fn stream_title(path: &Path) -> Option<String> {
    use crate::audio_track_splitter::stream::InputFormat;
    let named = |s: &str| {
        !s.is_empty()
            && !s.eq_ignore_ascii_case("video")
            && !s.eq_ignore_ascii_case("picture")
            && !crate::media_pipeline::mp4::is_generic_mp4_handler_name(s)
    };
    match super::detect_file_format(path) {
        Some(InputFormat::Mkv) => {
            let meta = crate::media_pipeline::mkv::read_mkv_metadata(path).ok()?;
            for track in meta.tracks.iter().filter(|track| track.track_type == 1) {
                let name = clean(&track.name);
                if named(&name) {
                    return Some(name);
                }
            }
            None
        }
        Some(InputFormat::Mp4) => {
            let tracks = super::mp4_tracks(path).ok()?;
            for track in tracks.iter().filter(|track| track.is_video()) {
                let name = clean(&track.name);
                if named(&name) {
                    return Some(name);
                }
            }
            None
        }
        _ => None,
    }
}

/// The artist and the title a file name states.
///
/// A name that holds a dash between two parts names an artist and a title,
/// as `Artist - Title` does. A name that holds no dash names a title alone.
fn name_from_file(path: &Path) -> (Option<String>, Option<String>) {
    let Some(stem) = path.file_stem() else {
        return (None, None);
    };
    let name = stem.to_string_lossy().replace(['_'], " ");
    let name = name.trim();
    if name.is_empty() {
        return (None, None);
    }
    for separator in [" - ", " – ", " — "] {
        if let Some((artist, title)) = name.split_once(separator) {
            let artist = clean(artist);
            let title = clean(title);
            if !artist.is_empty() && !title.is_empty() {
                return (Some(artist), Some(title));
            }
        }
    }
    (None, Some(clean(name)))
}

/// The artist and the title the library catalog holds for a recording.
///
/// The catalog holds every file it has seen, each with the path it was
/// found at and the fingerprint of its own bytes. A recording is found by
/// the path the catalog recorded it under, or by the fingerprint of its
/// bytes when the path has moved since.
fn catalog_match(path: &Path, catalog_dir: &Path) -> R<(Option<String>, Option<String>)> {
    let state = catalog_dir.join("catalog.json");
    let Ok(text) = std::fs::read_to_string(&state) else {
        return Ok((None, None));
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return Ok((None, None));
    };
    let Some(entries) = value.get("entries").and_then(|entries| entries.as_array()) else {
        return Ok((None, None));
    };
    let size = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    let fingerprint = crate::content_fingerprint::fingerprint(path, size).ok();
    let wanted = path.to_string_lossy();
    for entry in entries {
        let entry_path = entry
            .get("path")
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        let entry_fingerprint = entry
            .get("fingerprint")
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        let by_path = entry_path == wanted;
        let by_content = match (&fingerprint, entry_fingerprint.is_empty()) {
            (Some(left), false) => left == entry_fingerprint,
            _ => false,
        };
        if !by_path && !by_content {
            continue;
        }
        let Some(title) = entry.get("title") else {
            continue;
        };
        let name = match title.get("kind").and_then(|kind| kind.as_str()) {
            Some("movie") => title.get("name").and_then(|name| name.as_str()),
            Some("episode") => title.get("show").and_then(|show| show.as_str()),
            _ => None,
        };
        let Some(name) = name else { continue };
        return Ok(name_from_text(name));
    }
    Ok((None, None))
}

/// The artist and the title a piece of text states.
fn name_from_text(name: &str) -> (Option<String>, Option<String>) {
    let name = clean(name);
    if name.is_empty() {
        return (None, None);
    }
    for separator in [" - ", " – ", " — "] {
        if let Some((artist, title)) = name.split_once(separator) {
            let artist = clean(artist);
            let title = clean(title);
            if !artist.is_empty() && !title.is_empty() {
                return (Some(artist), Some(title));
            }
        }
    }
    (None, Some(name))
}

/// A name with the space around it removed.
fn clean(value: &str) -> String {
    value.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_with_a_dash_states_an_artist_and_a_title() {
        let (artist, title) = name_from_text("The Artist - The Song");
        assert_eq!(artist.as_deref(), Some("The Artist"));
        assert_eq!(title.as_deref(), Some("The Song"));
    }

    #[test]
    fn a_name_with_no_dash_states_a_title_alone() {
        let (artist, title) = name_from_text("The Song");
        assert_eq!(artist, None);
        assert_eq!(title.as_deref(), Some("The Song"));
    }

    #[test]
    fn an_empty_name_states_nothing() {
        let (artist, title) = name_from_text("   ");
        assert_eq!(artist, None);
        assert_eq!(title, None);
    }

    #[test]
    fn a_source_reports_its_name() {
        assert_eq!(Source::Embedded.name(), "embedded_tags");
        assert_eq!(Source::None.name(), "none");
    }

    #[test]
    fn an_identity_that_names_nothing_is_empty() {
        assert!(Identity::default().is_empty());
        let identity = Identity {
            title: Some("The Song".to_owned()),
            ..Identity::default()
        };
        assert!(!identity.is_empty());
    }
}
