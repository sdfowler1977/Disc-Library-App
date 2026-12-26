//! The actions the wishlist, splitter and cover-art pipeline runs.
//!
//! Every action reads the same capture and writes the same kinds of file:
//! one track per song, each carrying the tags and the picture the capture
//! named.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::audio_track_splitter::audio_codecs::{aiff, flac, ogg, PcmTrack};
use crate::audio_track_splitter::mp4_audio;
use crate::audio_track_splitter::stream::{
    decode_input, detect_format, render_output_with_cover, InputFormat, OutputFormat, R,
};
use crate::audio_track_splitter::tags::{build_id3v2_with_cover, read_input_tags, TrackTags};
use crate::audio_track_splitter::{
    detect_boundaries, render_name, sanitize_name, track_spans, Boundary, BoundaryKind, SplitPolicy,
};
use crate::cover_art::CoverArt;
use crate::media_hub::RadioWishlist;

use super::manifest::CaptureManifest;
use super::picture::read_cover;
use super::{reject_parent_dir, resolved_path, status_report, AutotagRequest, CONTEXT};

/// The level a stretch of audio has to fall below to count as silence, in
/// decibels below full scale.
const DEFAULT_SILENCE_THRESHOLD_DB: f64 = -54.0;

/// The shortest stretch of silence that counts as a cut, in seconds.
const DEFAULT_MIN_SILENCE_SECONDS: f64 = 0.3;

/// The silence kept on each side of a cut, in milliseconds.
const DEFAULT_PADDING_MS: u64 = 150;

/// The margin around a detected silence that a metadata boundary may sit in
/// and still be that silence's cut: the detector's own analysis window plus
/// the padding the split keeps.
const BOUNDARY_MARGIN_MS: u64 = 50;

/// The file name a written track carries when the caller names no template.
const DEFAULT_NAME_TEMPLATE: &str = "{index:02} - {artist} - {title}";

/// The file name a written track carries when the capture named no artist.
const DEFAULT_NAME_TEMPLATE_NO_ARTIST: &str = "{index:02} - {title}";

/// The extensions a capture folder is searched for.
const AUDIO_EXTENSIONS: &[&str] = &[
    "wav", "wave", "flac", "mp3", "mp2", "ogg", "oga", "opus", "m4a", "mp4", "aac", "alac", "aiff",
    "aifc",
];

/// One track inside a capture.
#[derive(Clone, Debug)]
struct Segment {
    /// The position of the track in the capture, counting from one.
    index: usize,
    /// The file the track was read from, when the capture held one file per
    /// track.
    path: Option<PathBuf>,
    /// Where the track starts, in seconds from the start of the capture.
    start_seconds: f64,
    /// How long the track runs, in seconds.
    duration_seconds: f64,
    /// The artist of the track.
    artist: Option<String>,
    /// The title of the track.
    title: Option<String>,
    /// The album the track belongs to.
    album: Option<String>,
    /// The position of the track on its album.
    track_number: Option<u16>,
    /// The genre of the track.
    genre: Option<String>,
    /// What produced the boundary the track starts at.
    boundary: String,
    /// The silence that was kept at the end of the track, in milliseconds.
    gap_ms: u64,
    /// The frames the track covers, when it was cut out of a longer capture.
    cut: Option<(u64, u64)>,
}

impl Segment {
    /// The report one track is described by.
    fn report(&self) -> Value {
        json!({
            "index": self.index,
            "path": self.path.as_ref().map(|path| path.display().to_string()),
            "start_seconds": round_seconds(self.start_seconds),
            "duration_seconds": round_seconds(self.duration_seconds),
            "artist": self.artist,
            "title": self.title,
            "album": self.album,
            "track_number": self.track_number,
            "genre": self.genre,
            "boundary": self.boundary,
            "gap_ms": self.gap_ms,
        })
    }
}

/// Where the capture lives.
enum Capture {
    /// One captured stream file.
    File(PathBuf),
    /// A folder of captured song files.
    Folder(PathBuf),
}

/// Report what the operation can do.
pub fn status(request: &AutotagRequest) -> R<Value> {
    let mut report = status_report();
    if let Some(dir) = request.wishlist_dir.as_deref().map(str::trim).filter(|d| !d.is_empty()) {
        let path = resolved_path(Path::new(dir))?;
        reject_parent_dir(&path)?;
        let wishlist = RadioWishlist::load(&path);
        report["wishlist_dir"] = json!(path.display().to_string());
        report["wishlist_entries"] = json!(wishlist.entries.len());
    }
    Ok(report)
}

/// Report the song boundaries a capture holds, without writing anything.
pub fn analyze(request: &AutotagRequest) -> R<Value> {
    let capture = resolve_capture(request)?;
    let manifest = load_manifest(request)?;
    let (segments, kind) = match &capture {
        Capture::File(path) => (segments_of_file(path, request, manifest.as_ref())?, "file"),
        Capture::Folder(path) => (segments_of_folder(path, manifest.as_ref())?, "folder"),
    };
    Ok(json!({
        "source": capture_path(&capture),
        "kind": kind,
        "segments": segments.iter().map(Segment::report).collect::<Vec<_>>(),
        "count": segments.len(),
    }))
}

/// Cut one captured stream into individual tracks.
pub fn split(request: &AutotagRequest) -> R<Value> {
    let capture = resolve_capture(request)?;
    let Capture::File(path) = &capture else {
        return Err(format!(
            "{CONTEXT}: split needs one captured stream file; a capture folder already holds one file per track"
        ));
    };
    let manifest = load_manifest(request)?;
    let cover = load_cover(request)?;
    let out_dir = resolve_output_dir(request, path)?;
    let (segments, pcm, format) = split_source(path, request, manifest.as_ref())?;
    let out_format = resolve_tagged_output_format(request.output_format.as_deref(), format)?;
    let template = request
        .name_template
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let write_tags = request.write_tags.unwrap_or(true);
    let embed_cover = request.embed_cover.unwrap_or(true) && cover.is_some();
    let min_track = request.min_track_seconds.unwrap_or(0.0);

    let mut tracks: Vec<Value> = Vec::new();
    let mut names: BTreeMap<String, usize> = BTreeMap::new();
    for segment in &segments {
        if segment.duration_seconds < min_track {
            continue;
        }
        let tags = track_tags(segment, request, write_tags);
        let artist = segment.artist.clone().unwrap_or_default();
        let title = segment.title.clone().unwrap_or_default();
        let album = segment.album.clone().unwrap_or_default();
        let template = template
            .clone()
            .unwrap_or_else(|| default_name_template(&artist).to_owned());
        let name = render_name(
            CONTEXT,
            &template,
            segment.index,
            &title,
            &artist,
            &album,
        )?;
        let file_name = sanitize_name(&name);
        if names.insert(file_name.clone(), segment.index).is_some() {
            return Err(format!(
                "{CONTEXT}: the name template gives two tracks the file name {file_name}; include {{index}} to tell them apart"
            ));
        }
        let file_path = out_dir.join(format!("{file_name}.{}", out_format.extension()));
        let bytes = render_segment(&pcm, segment, out_format, &tags, cover.as_ref())?;
        std::fs::write(&file_path, &bytes)
            .map_err(|error| format!("Cannot write {}: {error}", file_path.display()))?;
        tracks.push(json!({
            "index": segment.index,
            "path": file_path.display().to_string(),
            "title": tags.title,
            "artist": tags.artist,
            "album": tags.album,
            "track_number": tags.track_number,
            "start_seconds": round_seconds(segment.start_seconds),
            "duration_seconds": round_seconds(segment.duration_seconds),
            "boundary": segment.boundary,
            "bytes": bytes.len(),
            "cover_embedded": embed_cover,
        }));
    }
    Ok(json!({
        "source": path.display().to_string(),
        "output_dir": out_dir.display().to_string(),
        "output_format": out_format.name(),
        "tracks": tracks,
        "count": tracks.len(),
    }))
}

/// Match the songs of a capture against the wishlist and save the ones that
/// match as separate tagged tracks.
pub fn wishlist(request: &AutotagRequest) -> R<Value> {
    let capture = resolve_capture(request)?;
    let manifest = load_manifest(request)?;
    let cover = load_cover(request)?;
    let wishlist_dir = resolve_wishlist_dir(request)?;
    let out_dir = resolve_output_dir(request, match &capture {
        Capture::File(path) => path.as_path(),
        Capture::Folder(path) => path.as_path(),
    })?;
    // A capture that is one long stream is cut on the spot; a capture that
    // is a folder of song files is saved by copying and tagging the file it
    // already holds.
    let (segments, source_audio) = match &capture {
        Capture::File(path) => {
            let (segments, pcm, format) = split_source(path, request, manifest.as_ref())?;
            (segments, Some((pcm, format)))
        }
        Capture::Folder(path) => (
            segments_of_folder(path, manifest.as_ref())?,
            None,
        ),
    };

    let mut wishlist = RadioWishlist::load(&wishlist_dir);
    let match_genre = request.match_genre.unwrap_or(true);
    let write_tags = request.write_tags.unwrap_or(true);
    let embed_cover = request.embed_cover.unwrap_or(true) && cover.is_some();
    let template = request
        .name_template
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    let mut matched: Vec<Value> = Vec::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut dirty = false;
    for segment in &segments {
        let artist = segment.artist.clone().unwrap_or_default();
        let title = segment.title.clone().unwrap_or_default();
        if title.trim().is_empty() {
            continue;
        }
        let genre = segment.genre.clone().unwrap_or_default();
        let dedup_key = format!(
            "{}::{}",
            artist.to_ascii_lowercase(),
            title.to_ascii_lowercase()
        );
        let rule = wishlist.entries.iter_mut().find(|rule| {
            !rule.captured_keys.contains(&dedup_key)
                && rule.matches(
                    Some(artist.as_str()),
                    &title,
                    if match_genre { genre.as_str() } else { "" },
                )
        });
        let Some(rule) = rule else {
            continue;
        };
        let rule_id = rule.id.clone();
        rule.fulfilled_count = rule.fulfilled_count.saturating_add(1);
        rule.captured_keys.push(dedup_key.clone());
        dirty = true;

        let saved = save_matched_track(
            segment,
            request,
            &out_dir,
            template
                .clone()
                .unwrap_or_else(|| default_name_template(&artist).to_owned())
                .as_str(),
            write_tags,
            cover.as_ref(),
            embed_cover,
            source_audio.as_ref(),
        )?;
        let file_name = saved
            .as_ref()
            .and_then(|value| value.get("path"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !file_name.is_empty() {
            let name = Path::new(&file_name)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            if seen.insert(name.clone(), segment.index).is_some() {
                return Err(format!(
                    "{CONTEXT}: the name template gives two matched tracks the file name {name}; include {{index}} to tell them apart"
                ));
            }
        }
        let mut report = json!({
            "index": segment.index,
            "rule_id": rule_id,
            "artist": artist,
            "title": title,
            "source": segment.path.as_ref().map(|path| path.display().to_string()),
            "source_start_seconds": round_seconds(segment.start_seconds),
            "duration_seconds": round_seconds(segment.duration_seconds),
        });
        if let Some(saved) = &saved {
            report["path"] = saved.get("path").cloned().unwrap_or(Value::Null);
            report["format"] = saved.get("format").cloned().unwrap_or(Value::Null);
            report["bytes"] = saved.get("bytes").cloned().unwrap_or(Value::Null);
            report["cover_embedded"] = saved.get("cover_embedded").cloned().unwrap_or(Value::Null);
        }
        matched.push(report);
    }
    if dirty {
        wishlist.save(&wishlist_dir)?;
    }
    Ok(json!({
        "source": capture_path(&capture),
        "output_dir": out_dir.display().to_string(),
        "wishlist_dir": wishlist_dir.display().to_string(),
        "wishlist_entries": wishlist.entries.len(),
        "matched": matched,
        "count": matched.len(),
    }))
}

/// Fill the tags a capture is missing from the metadata the capture recorded.
pub fn enrich(request: &AutotagRequest) -> R<Value> {
    let capture = resolve_capture(request)?;
    let manifest = load_manifest(request)?;
    let cover = load_cover(request)?;
    let files = capture_files(&capture)?;
    let mut updated: Vec<Value> = Vec::new();
    for (index, path) in files.iter().enumerate() {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
        let Some(format) = detect_format(&bytes) else {
            return Err(format!(
                "{CONTEXT}: {} is not an audio file this build reads",
                path.display()
            ));
        };
        let existing = read_input_tags(format, &bytes);
        let segment = segment_for_file(path, index + 1, manifest.as_ref());
        let filled = filled_tags(&existing, segment.as_ref(), request, manifest.as_ref());
        if filled == existing {
            continue;
        }
        // The picture the file already carries is carried forward, so an
        // enrichment never drops the artwork.
        let keep = read_cover(format, &bytes);
        let picture = cover.as_ref().or(keep.as_ref());
        let updated_bytes = write_tags_into(format, &bytes, &filled, picture)?;
        let target = match request.output.as_deref().map(str::trim).filter(|o| !o.is_empty()) {
            Some(output) if files.len() == 1 => {
                let path = resolved_path(Path::new(output))?;
                reject_parent_dir(&path)?;
                path
            }
            _ => path.clone(),
        };
        std::fs::write(&target, &updated_bytes)
            .map_err(|error| format!("Cannot write {}: {error}", target.display()))?;
        updated.push(json!({
            "index": index + 1,
            "path": target.display().to_string(),
            "before": tags_report(&existing),
            "after": tags_report(&filled),
        }));
    }
    Ok(json!({
        "source": capture_path(&capture),
        "updated": updated,
        "count": updated.len(),
    }))
}

/// Write a picture into the files of a capture.
pub fn embed_cover(request: &AutotagRequest) -> R<Value> {
    let capture = resolve_capture(request)?;
    let cover = load_cover(request)?;
    let Some(cover) = cover else {
        return Err(format!("{CONTEXT}: cover is required to embed a picture"));
    };
    let files = capture_files(&capture)?;
    let mut embedded: Vec<Value> = Vec::new();
    for path in files.iter() {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
        let Some(format) = detect_format(&bytes) else {
            return Err(format!(
                "{CONTEXT}: {} is not an audio file this build reads",
                path.display()
            ));
        };
        let tags = read_input_tags(format, &bytes);
        let updated = write_tags_into(format, &bytes, &tags, Some(&cover))?;
        let target = match request.output.as_deref().map(str::trim).filter(|o| !o.is_empty()) {
            Some(output) if files.len() == 1 => {
                let path = resolved_path(Path::new(output))?;
                reject_parent_dir(&path)?;
                path
            }
            _ => path.clone(),
        };
        std::fs::write(&target, &updated)
            .map_err(|error| format!("Cannot write {}: {error}", target.display()))?;
        embedded.push(json!({
            "path": target.display().to_string(),
            "format": format.name(),
            "mime": cover.mime(),
            "cover_bytes": cover.data.len(),
            "bytes": updated.len(),
        }));
    }
    Ok(json!({
        "source": capture_path(&capture),
        "embedded": embedded,
        "count": embedded.len(),
    }))
}

/// Resolve the capture the request names.
fn resolve_capture(request: &AutotagRequest) -> R<Capture> {
    let Some(raw) = request
        .source
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Err(format!("{CONTEXT}: source is required"));
    };
    let path = resolved_path(Path::new(raw))?;
    reject_parent_dir(&path)?;
    let metadata = std::fs::metadata(&path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    if metadata.is_dir() {
        Ok(Capture::Folder(path))
    } else {
        Ok(Capture::File(path))
    }
}

/// The path the capture lives at.
fn capture_path(capture: &Capture) -> String {
    match capture {
        Capture::File(path) | Capture::Folder(path) => path.display().to_string(),
    }
}

/// Read the capture manifest the request names.
fn load_manifest(request: &AutotagRequest) -> R<Option<CaptureManifest>> {
    let Some(raw) = request
        .metadata
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    let path = resolved_path(Path::new(raw))?;
    reject_parent_dir(&path)?;
    Ok(Some(CaptureManifest::read(&path)?))
}

/// Read the picture the request names.
fn load_cover(request: &AutotagRequest) -> R<Option<CoverArt>> {
    let Some(raw) = request
        .cover
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    let path = resolved_path(Path::new(raw))?;
    reject_parent_dir(&path)?;
    Ok(Some(CoverArt::from_file(&path)?))
}

/// The folder the radio wishlist is kept in.
fn resolve_wishlist_dir(request: &AutotagRequest) -> R<PathBuf> {
    let raw = request
        .wishlist_dir
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let path = match raw {
        Some(value) => resolved_path(Path::new(value))?,
        None => crate::media_hub::default_data_dir(),
    };
    reject_parent_dir(&path)?;
    Ok(path)
}

/// The folder the written tracks go to.
fn resolve_output_dir(request: &AutotagRequest, source: &Path) -> R<PathBuf> {
    let path = match request
        .output_dir
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(value) => resolved_path(Path::new(value))?,
        None => source
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    reject_parent_dir(&path)?;
    std::fs::create_dir_all(&path)
        .map_err(|error| format!("Cannot create {}: {error}", path.display()))?;
    Ok(path)
}

/// The audio files a capture holds.
fn capture_files(capture: &Capture) -> R<Vec<PathBuf>> {
    match capture {
        Capture::File(path) => Ok(vec![path.clone()]),
        Capture::Folder(path) => {
            let mut files: Vec<PathBuf> = Vec::new();
            let entries = std::fs::read_dir(path)
                .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
            for entry in entries {
                let entry = entry
                    .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
                let entry_path = entry.path();
                if !entry_path.is_file() {
                    continue;
                }
                let Some(extension) = entry_path.extension().and_then(|ext| ext.to_str()) else {
                    continue;
                };
                if !AUDIO_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()) {
                    continue;
                }
                files.push(entry_path);
            }
            files.sort();
            Ok(files)
        }
    }
}

/// The segments one captured stream file holds.
fn segments_of_file(
    path: &Path,
    request: &AutotagRequest,
    manifest: Option<&CaptureManifest>,
) -> R<Vec<Segment>> {
    let (segments, _, _) = split_source(path, request, manifest)?;
    Ok(segments)
}

/// The segments a capture folder holds: one per file.
fn segments_of_folder(
    path: &Path,
    manifest: Option<&CaptureManifest>,
) -> R<Vec<Segment>> {
    let files = capture_files(&Capture::Folder(path.to_path_buf()))?;
    let mut segments = Vec::with_capacity(files.len());
    for (index, file) in files.iter().enumerate() {
        let bytes = std::fs::read(file)
            .map_err(|error| format!("Cannot read {}: {error}", file.display()))?;
        let Some(format) = detect_format(&bytes) else {
            return Err(format!(
                "{CONTEXT}: {} is not an audio file this build reads",
                file.display()
            ));
        };
        let tags = read_input_tags(format, &bytes);
        let manifest_segment = manifest.and_then(|manifest| manifest.segment_for_file(
            &file
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
        ));
        let mut segment = Segment {
            index: index + 1,
            path: Some(file.clone()),
            start_seconds: 0.0,
            duration_seconds: manifest_segment
                .and_then(|entry| entry.duration_seconds)
                .unwrap_or(0.0),
            artist: tags.artist.clone(),
            title: tags.title.clone(),
            album: tags.album.clone(),
            track_number: tags.track_number,
            genre: tags.genre.clone(),
            boundary: "file".to_owned(),
            gap_ms: 0,
            cut: None,
        };
        if let Some(entry) = manifest_segment {
            if segment.artist.is_none() {
                segment.artist = entry.artist.clone();
            }
            if segment.title.is_none() {
                segment.title = entry.title.clone();
            }
            if segment.album.is_none() {
                segment.album = entry
                    .album
                    .clone()
                    .or_else(|| manifest.and_then(|manifest| manifest.album.clone()));
            }
            if segment.track_number.is_none() {
                segment.track_number = entry.track_number;
            }
            if segment.genre.is_none() {
                segment.genre = entry
                    .genre
                    .clone()
                    .or_else(|| manifest.and_then(|manifest| manifest.genre.clone()));
            }
        }
        if segment.duration_seconds <= 0.0 {
            segment.duration_seconds = measure_duration(file, format)?;
        }
        segments.push(segment);
    }
    Ok(segments)
}

/// How long one audio file runs, in seconds.
fn measure_duration(path: &Path, format: InputFormat) -> R<f64> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let track = decode_input(format, &bytes, path)?;
    Ok(track.frames() as f64 / f64::from(track.sample_rate.max(1)))
}

/// The segments of one captured stream, and the audio they were cut from.
fn split_source(
    path: &Path,
    request: &AutotagRequest,
    manifest: Option<&CaptureManifest>,
) -> R<(Vec<Segment>, PcmTrack, InputFormat)> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let format = detect_format(&bytes).ok_or_else(|| {
        format!(
            "{CONTEXT}: {} is not an audio file this build reads",
            path.display()
        )
    })?;
    let pcm = decode_input(format, &bytes, path)?;
    let rate = pcm.sample_rate;
    let policy = split_policy(request);
    let mut boundaries = detect_boundaries(&pcm, &policy)?;
    if let Some(manifest) = manifest {
        merge_manifest_boundaries(
            &mut boundaries,
            manifest,
            rate,
            policy.padding_ms,
            pcm.frames() as u64,
        );
    }
    let spans = track_spans(pcm.frames() as u64, &boundaries);
    let input_tags = read_input_tags(format, &bytes);
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut segments = Vec::with_capacity(spans.len());
    for (index, &(start, end)) in spans.iter().enumerate() {
        let start_seconds = start as f64 / f64::from(rate.max(1));
        let duration_seconds = (end - start) as f64 / f64::from(rate.max(1));
        let manifest_segment = manifest.and_then(|manifest| {
            manifest
                .segment_for_file(&file_name)
                .or_else(|| manifest.segment_over_span(start_seconds, start_seconds + duration_seconds))
        });
        let mut segment = Segment {
            index: index + 1,
            path: Some(path.to_path_buf()),
            start_seconds,
            duration_seconds,
            artist: manifest_segment.and_then(|entry| entry.artist.clone()),
            title: manifest_segment.and_then(|entry| entry.title.clone()),
            album: manifest_segment
                .and_then(|entry| entry.album.clone())
                .or_else(|| manifest.and_then(|manifest| manifest.album.clone()))
                .or_else(|| input_tags.album.clone()),
            track_number: manifest_segment.and_then(|entry| entry.track_number),
            genre: manifest_segment
                .and_then(|entry| entry.genre.clone())
                .or_else(|| manifest.and_then(|manifest| manifest.genre.clone())),
            boundary: boundary_label(&boundaries, index),
            gap_ms: gap_milliseconds(&boundaries, index, rate),
            cut: Some((start, end)),
        };
        if segment.artist.is_none() {
            segment.artist = input_tags.artist.clone();
        }
        if segment.title.is_none() {
            segment.title = input_tags.title.clone();
        }
        if segment.genre.is_none() {
            segment.genre = input_tags.genre.clone();
        }
        segments.push(segment);
    }
    Ok((segments, pcm, format))
}

/// The detector settings one run uses.
fn split_policy(request: &AutotagRequest) -> SplitPolicy {
    SplitPolicy::new(
        request
            .silence_threshold_db
            .unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB),
        request
            .min_silence_seconds
            .unwrap_or(DEFAULT_MIN_SILENCE_SECONDS),
        request.detect_fades.unwrap_or(true),
        request.padding_ms.unwrap_or(DEFAULT_PADDING_MS),
        Vec::new(),
    )
}

/// Merge the metadata boundaries of a capture into the cuts the audio
/// detector found.
///
/// A metadata boundary that sits inside a detected silence is that
/// silence's cut: the capture reported where the song changed and the
/// detector found the silence it changed at, so the two are one cut. A
/// metadata boundary that sits outside every detected silence is a cut of
/// its own, so a capture that names its songs but carries no gaps between
/// them still splits.
fn merge_manifest_boundaries(
    boundaries: &mut Vec<Boundary>,
    manifest: &CaptureManifest,
    rate: u32,
    padding_ms: u64,
    total_frames: u64,
) {
    let margin = ((BOUNDARY_MARGIN_MS + padding_ms) as f64 * f64::from(rate) / 1000.0) as u64;
    for seconds in manifest.boundary_seconds() {
        let frame = (seconds * f64::from(rate)) as u64;
        if frame == 0 || frame >= total_frames {
            continue;
        }
        let covered = boundaries.iter().any(|boundary| {
            boundary.frame.abs_diff(frame) < margin
                || boundary.gap.is_some_and(|(start, end)| {
                    frame >= start.saturating_sub(margin) && frame <= end.saturating_add(margin)
                })
        });
        if covered {
            continue;
        }
        boundaries.push(Boundary {
            frame,
            kind: BoundaryKind::Metadata,
            gap: None,
        });
    }
    boundaries.sort_by_key(|boundary| boundary.frame);
}

/// The label of the boundary one track starts at.
fn boundary_label(boundaries: &[Boundary], index: usize) -> String {
    if index == 0 {
        return "start".to_owned();
    }
    boundaries
        .get(index - 1)
        .map(|boundary| boundary.kind.label().to_owned())
        .unwrap_or_else(|| "silence".to_owned())
}

/// The silence kept at the end of one track, in milliseconds.
fn gap_milliseconds(boundaries: &[Boundary], index: usize, rate: u32) -> u64 {
    boundaries
        .get(index)
        .and_then(|boundary| boundary.gap)
        .map(|(start, end)| {
            let frames = end.saturating_sub(start);
            ((frames as f64 * 1000.0) / f64::from(rate.max(1))).round() as u64
        })
        .unwrap_or(0)
}

/// The tags one written track carries.
fn track_tags(segment: &Segment, request: &AutotagRequest, write_tags: bool) -> TrackTags {
    if !write_tags {
        return TrackTags::default();
    }
    let mut tags = TrackTags {
        title: segment.title.clone(),
        artist: segment.artist.clone(),
        album: segment
            .album
            .clone()
            .or_else(|| request.album.clone()),
        track_number: Some(segment.index as u16),
        genre: segment.genre.clone().or_else(|| request.genre.clone()),
        ..Default::default()
    };
    if tags.artist.is_none() {
        tags.artist = request.artist.clone();
    }
    if tags.album.is_none() {
        tags.album = request.album.clone();
    }
    if tags.genre.is_none() {
        tags.genre = request.genre.clone();
    }
    tags
}

/// The tags a file carries after the metadata the capture recorded is folded
/// into it.
fn filled_tags(
    existing: &TrackTags,
    segment: Option<&super::manifest::ManifestSegment>,
    request: &AutotagRequest,
    manifest: Option<&CaptureManifest>,
) -> TrackTags {
    let mut tags = existing.clone();
    if tags.title.is_none() {
        tags.title = segment.and_then(|entry| entry.title.clone());
    }
    if tags.artist.is_none() {
        tags.artist = segment
            .and_then(|entry| entry.artist.clone())
            .or_else(|| request.artist.clone());
    }
    if tags.album.is_none() {
        tags.album = segment
            .and_then(|entry| entry.album.clone())
            .or_else(|| manifest.and_then(|manifest| manifest.album.clone()))
            .or_else(|| request.album.clone());
    }
    if tags.genre.is_none() {
        tags.genre = segment
            .and_then(|entry| entry.genre.clone())
            .or_else(|| manifest.and_then(|manifest| manifest.genre.clone()))
            .or_else(|| request.genre.clone());
    }
    if tags.track_number.is_none() {
        tags.track_number = segment.and_then(|entry| entry.track_number);
    }
    tags
}

/// The manifest segment that names one file of a capture.
fn segment_for_file(
    path: &Path,
    index: usize,
    manifest: Option<&CaptureManifest>,
) -> Option<super::manifest::ManifestSegment> {
    let Some(manifest) = manifest else {
        return None;
    };
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    if let Some(segment) = manifest.segment_for_file(&name) {
        return Some(segment.clone());
    }
    manifest.segments.get(index - 1).cloned()
}

/// The tags one record is reported by.
fn tags_report(tags: &TrackTags) -> Value {
    json!({
        "title": tags.title,
        "artist": tags.artist,
        "album": tags.album,
        "track_number": tags.track_number,
        "genre": tags.genre,
    })
}

/// Render one segment of a capture into the bytes of one track.
fn render_segment(
    pcm: &PcmTrack,
    segment: &Segment,
    format: OutputFormat,
    tags: &TrackTags,
    cover: Option<&CoverArt>,
) -> R<Vec<u8>> {
    let channels = pcm.channels.max(1);
    // The cut is the one the detector made, so the track holds exactly the
    // frames the boundary named.
    let (start, end) = match segment.cut {
        Some(cut) => cut,
        None => {
            let start = (segment.start_seconds * f64::from(pcm.sample_rate.max(1))) as u64;
            let frames = (segment.duration_seconds * f64::from(pcm.sample_rate.max(1))) as u64;
            (start, start + frames)
        }
    };
    let start_index = (start as usize) * channels;
    let end_index = ((end as usize) * channels).min(pcm.samples.len());
    if start_index >= end_index {
        return Err(format!(
            "{CONTEXT}: track {} holds no audio",
            segment.index
        ));
    }
    let mut track = PcmTrack::new(
        pcm.sample_rate,
        pcm.channels,
        pcm.samples[start_index..end_index].to_vec(),
    );
    track.bit_depth = pcm.bit_depth;
    track.float = pcm.float;
    track.language = pcm.language;
    render_output_with_cover(format, &track, tags, 0, cover)
}

/// Save one track that the wishlist matched.
///
/// A track that was cut out of one long capture is rendered from the audio
/// it was cut from. A track that already had a file of its own is copied
/// and tagged, so the audio is never re-encoded.
fn save_matched_track(
    segment: &Segment,
    request: &AutotagRequest,
    out_dir: &Path,
    template: &str,
    write_tags: bool,
    cover: Option<&CoverArt>,
    embed_cover: bool,
    source_audio: Option<&(PcmTrack, InputFormat)>,
) -> R<Option<Value>> {
    let title = segment.title.clone().unwrap_or_default();
    let artist = segment.artist.clone().unwrap_or_default();
    let album = segment
        .album
        .clone()
        .or_else(|| request.album.clone())
        .unwrap_or_default();
    let name = render_name(CONTEXT, template, segment.index, &title, &artist, &album)?;
    let file_name = sanitize_name(&name);
    let picture = if embed_cover { cover } else { None };

    if let Some((pcm, format)) = source_audio {
        let out_format = resolve_tagged_output_format(request.output_format.as_deref(), *format)?;
        let tags = track_tags(segment, request, write_tags);
        let bytes = render_segment(pcm, segment, out_format, &tags, picture)?;
        let file_path = out_dir.join(format!("{file_name}.{}", out_format.extension()));
        std::fs::write(&file_path, &bytes)
            .map_err(|error| format!("Cannot write {}: {error}", file_path.display()))?;
        return Ok(Some(json!({
            "path": file_path.display().to_string(),
            "format": out_format.name(),
            "bytes": bytes.len(),
            "cover_embedded": picture.is_some(),
        })));
    }

    let Some(source_path) = segment.path.clone() else {
        return Ok(None);
    };
    let extension = source_path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("mp3")
        .to_owned();
    let file_path = out_dir.join(format!("{file_name}.{extension}"));
    let bytes = std::fs::read(&source_path)
        .map_err(|error| format!("Cannot read {}: {error}", source_path.display()))?;
    let Some(format) = detect_format(&bytes) else {
        return Err(format!(
            "{CONTEXT}: {} is not an audio file this build reads",
            source_path.display()
        ));
    };
    let existing = read_input_tags(format, &bytes);
    let mut tags = if write_tags {
        track_tags(segment, request, true)
    } else {
        existing.clone()
    };
    if write_tags {
        tags.title = segment.title.clone().or_else(|| existing.title.clone());
        tags.artist = segment.artist.clone().or_else(|| existing.artist.clone());
        tags.album = segment.album.clone().or_else(|| existing.album.clone());
        tags.genre = segment.genre.clone().or_else(|| existing.genre.clone());
        tags.track_number = Some(segment.index as u16);
    }
    let written = write_tags_into(format, &bytes, &tags, picture)?;
    std::fs::write(&file_path, &written)
        .map_err(|error| format!("Cannot write {}: {error}", file_path.display()))?;
    Ok(Some(json!({
        "path": file_path.display().to_string(),
        "format": format.name(),
        "bytes": written.len(),
        "cover_embedded": picture.is_some(),
    })))
}

/// Write the tags and the picture into one file, in the container's own tag
/// form, without decoding or re-encoding the audio.
fn write_tags_into(
    format: InputFormat,
    bytes: &[u8],
    tags: &TrackTags,
    cover: Option<&CoverArt>,
) -> R<Vec<u8>> {
    match format {
        InputFormat::Mp3 => {
            let tag = build_id3v2_with_cover(tags, cover).unwrap_or_default();
            let strip = id3_tag_length(bytes);
            let mut out = Vec::with_capacity(tag.len() + bytes.len() - strip);
            out.extend_from_slice(&tag);
            out.extend_from_slice(&bytes[strip..]);
            Ok(out)
        }
        InputFormat::Flac => {
            let picture = cover.map(crate::cover_art::flac_picture_block);
            flac::patch_flac_comments_and_picture(bytes, &tags.vorbis_comments(), picture.as_deref())
        }
        InputFormat::Ogg => {
            let mut comments = tags.vorbis_comments();
            if let Some(art) = cover {
                comments.push(crate::cover_art::ogg_picture_comment(art));
            }
            ogg::patch_ogg_comments(bytes, &comments)
        }
        InputFormat::Mp4 => mp4_audio::patch_mp4_tags_with_cover(bytes, tags, cover),
        InputFormat::Aiff => {
            let tag = build_id3v2_with_cover(tags, cover).unwrap_or_default();
            aiff::patch_id3_chunk(bytes, Some(&tag))
        }
        other => Err(format!(
            "{CONTEXT}: {} carries no tag block this build can write",
            other.name()
        )),
    }
}

/// The length of the ID3 tag at the head of one file.
fn id3_tag_length(bytes: &[u8]) -> usize {
    if bytes.len() < 10 || &bytes[..3] != b"ID3" {
        return 0;
    }
    let size = ((u32::from(bytes[6]) & 0x7F) << 21)
        | ((u32::from(bytes[7]) & 0x7F) << 14)
        | ((u32::from(bytes[8]) & 0x7F) << 7)
        | (u32::from(bytes[9]) & 0x7F);
    let footer = if bytes[5] & 0x10 != 0 { 10 } else { 0 };
    (10 + size as usize + footer).min(bytes.len())
}

/// The container one track is written in.
fn resolve_output_format(requested: Option<&str>, input: InputFormat) -> R<OutputFormat> {
    let format = OutputFormat::from_option(requested.unwrap_or("source"))?;
    Ok(match format {
        OutputFormat::Source => match input {
            InputFormat::Wav => OutputFormat::Wav,
            InputFormat::Flac => OutputFormat::Flac,
            InputFormat::Mp3 => OutputFormat::Mp3,
            InputFormat::Ogg => OutputFormat::Ogg,
            InputFormat::Mp4 => OutputFormat::M4a,
            InputFormat::Aiff => OutputFormat::Aiff,
            InputFormat::Mkv => OutputFormat::Wav,
        },
        other => other,
    })
}

/// The container a written track carries when it has to carry tags.
///
/// A capture whose own container carries no tags - a wave, for one - would
/// write tracks that carry none, so the metadata the capture recorded would
/// never reach the disk. Such a capture is written in a container that does
/// carry tags, unless the caller named the container itself.
fn resolve_tagged_output_format(requested: Option<&str>, input: InputFormat) -> R<OutputFormat> {
    let format = resolve_output_format(requested, input)?;
    let named = requested
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .is_some_and(|value| !value.eq_ignore_ascii_case("source") && !value.eq_ignore_ascii_case("auto"));
    if named || carries_tags(format) {
        return Ok(format);
    }
    Ok(OutputFormat::Mp3)
}

/// Whether one container carries the tags a written track holds.
fn carries_tags(format: OutputFormat) -> bool {
    matches!(
        format,
        OutputFormat::Mp3
            | OutputFormat::Flac
            | OutputFormat::M4a
            | OutputFormat::Alac
            | OutputFormat::Ogg
            | OutputFormat::Opus
    )
}

/// The file name template a written track carries when the caller named
/// none: a track with no artist does not carry an empty artist in its name.
fn default_name_template(artist: &str) -> &'static str {
    if artist.trim().is_empty() {
        DEFAULT_NAME_TEMPLATE_NO_ARTIST
    } else {
        DEFAULT_NAME_TEMPLATE
    }
}

/// Round a number of seconds to the millisecond.
fn round_seconds(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}
