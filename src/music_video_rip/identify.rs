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

use crate::audio_track_splitter::tags::TrackTags;
use super::R;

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
    let mut identity = Identity::default();

    let tags = read_tags(path);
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
fn read_tags(path: &Path) -> TrackTags {
    use crate::audio_track_splitter::stream::InputFormat;
    use std::io::Read;

    let Some(format) = super::detect_file_format(path) else {
        return TrackTags::default();
    };
    match format {
        InputFormat::Mp4 => {
            let Ok(moov) = crate::media_pipeline::mp4::top_level_box(path, b"moov") else {
                return TrackTags::default();
            };
            let Some(udta) = crate::media_pipeline::mp4::find_box(&moov, b"udta") else {
                return TrackTags::default();
            };
            let Some(meta) = crate::media_pipeline::mp4::find_box(udta, b"meta") else {
                return TrackTags::default();
            };
            let Some(children) = meta.get(4..) else {
                return TrackTags::default();
            };
            let Some(ilst) = crate::media_pipeline::mp4::find_box(children, b"ilst") else {
                return TrackTags::default();
            };
            let mut tags = TrackTags::default();
            crate::audio_track_splitter::mp4_audio::read_mp4_items(&mut tags, ilst);
            tags
        }
        InputFormat::Mkv => {
            let Ok(meta) = crate::media_pipeline::mkv::read_mkv_metadata(path) else {
                return TrackTags::default();
            };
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
            tags
        }
        other => {
            const HEAD: usize = 1024 * 1024;
            let Ok(mut file) = std::fs::File::open(path) else {
                return TrackTags::default();
            };
            let mut head = vec![0u8; HEAD];
            let mut filled = 0usize;
            while filled < HEAD {
                match file.read(&mut head[filled..]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => filled += n,
                }
            }
            head.truncate(filled);
            crate::audio_track_splitter::tags::read_input_tags(other, &head)
        }
    }
}

/// The name the picture track of a recording carries.
///
/// A recording made of one music video often names the track inside it
/// after the song, even when the file itself does not. The name of the
/// sound track is not the name of the video, so it is not read.
fn stream_title(path: &Path) -> Option<String> {
    use crate::audio_track_splitter::stream::InputFormat;
    match super::detect_file_format(path) {
        Some(InputFormat::Mkv) => {
            let meta = crate::media_pipeline::mkv::read_mkv_metadata(path).ok()?;
            for track in meta.tracks.iter().filter(|track| track.track_type == 1) {
                let name = clean(&track.name);
                if !name.is_empty() && !name.eq_ignore_ascii_case("video") {
                    return Some(name);
                }
            }
            None
        }
        _ => {
            let tracks = crate::media_pipeline::mp4::read_tracks(path).ok()?;
            for track in tracks.iter().filter(|track| track.is_video()) {
                let name = clean(&track.name);
                if !name.is_empty() {
                    return Some(name);
                }
            }
            None
        }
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
        let entry_path = entry.get("path").and_then(|value| value.as_str()).unwrap_or_default();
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
