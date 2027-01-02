//! Read only container metadata. Embedded values override individual filename
//! fields, so a track with just a title can still inherit its album and number.
use super::{MediaKind, MediaTags, R};
use disc_library::audio_track_splitter::tags::TrackTags;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub(super) fn overlay(path: &Path, tags: &mut MediaTags) -> R<Option<TrackTags>> {
    let extension = path
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let embedded = match extension.as_str() {
        "wav" | "wave" => wave(path)?,
        "flac" | "mp3" | "mp2" | "aac" | "ogg" | "oga" | "opus" | "m4a" | "m4b" | "alac"
        | "aif" | "aiff" | "aifc" | "mka" => {
            disc_library::music_video_rip::identify::read_tags(path)?
        }
        _ => return Ok(None),
    };
    if embedded.title.is_none()
        && embedded.artist.is_none()
        && embedded.album_artist.is_none()
        && embedded.album.is_none()
        && embedded.track_number.is_none()
        && embedded.disc_number.is_none()
        && embedded.year.is_none()
    {
        return Ok(None);
    }
    tags.kind = MediaKind::Music;
    tags.season = None;
    tags.episode = None;
    let text = |s: &Option<String>| {
        s.as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    tags.title = text(&embedded.title).or(tags.title.take());
    tags.artist = text(&embedded.artist)
        .or_else(|| text(&embedded.album_artist))
        .or(tags.artist.take());
    tags.album = text(&embedded.album).or(tags.album.take());
    tags.track = embedded.track_number.map(u32::from).or(tags.track);
    tags.year = embedded.year.map(u32::from).or(tags.year);
    Ok(Some(embedded))
}

// RIFF WAVE (Multimedia Programming Interface and Data Specifications,
// "Resource Interchange File Format") has a 12-byte RIFF/size/form header,
// 8-byte chunk headers (FourCC + little-endian u32) and even-byte alignment.
// Seek past PCM and unknown chunks, including when INFO follows the sound.
fn wave(path: &Path) -> R<TrackTags> {
    use crate::memory_budget::{shared_system_policy, AccountedVec};
    let io = |e: std::io::Error| format!("Cannot inspect {}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io)?;
    let end = file.metadata().map_err(io)?.len();
    let mut header = [0; 12];
    if end < header.len() as u64 {
        return Ok(TrackTags::default());
    }
    file.read_exact(&mut header).map_err(io)?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
        return Ok(TrackTags::default());
    }
    let mut blocks = AccountedVec::new(
        "library_tag_naming.wave",
        shared_system_policy().mode.is_yolo(),
    );
    blocks.resize_filled(header.len(), 0, "WAVE header")?;
    blocks.copy_from_slice(&header);
    let mut pos = header.len() as u64;
    let mut tagged = false;
    let mut chunk = [0; 8];
    while end - pos >= chunk.len() as u64 {
        file.seek(SeekFrom::Start(pos)).map_err(io)?;
        file.read_exact(&mut chunk).map_err(io)?;
        let size = u32::from_le_bytes(chunk[4..].try_into().unwrap()) as u64;
        pos += chunk.len() as u64;
        if size > end - pos {
            return Err(format!("Truncated WAVE chunk in {}", path.display()));
        }
        if matches!(&chunk[..4], b"fmt " | b"LIST" | b"id3 " | b"ID3 ") {
            tagged |= &chunk[..4] != b"fmt ";
            let start = blocks.len();
            let body = start + chunk.len();
            let stop = body + size as usize;
            blocks.resize_filled(stop + (size as usize & 1), 0, "WAVE tags")?;
            blocks[start..body].copy_from_slice(&chunk);
            file.read_exact(&mut blocks[body..stop]).map_err(io)?;
        }
        pos += size;
        if pos < end {
            pos += size & 1;
        }
    }
    if !tagged {
        return Ok(TrackTags::default());
    }
    let info = crate::media_metadata::wave_tags(&blocks)?;
    Ok(TrackTags {
        title: info.title,
        artist: info.artist,
        album: info.album,
        year: info.year,
        track_number: info.track_number,
        disc_number: info.disc_number,
        album_artist: info.album_artist,
        genre: info.genre,
        ..TrackTags::default()
    })
}
