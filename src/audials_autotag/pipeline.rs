//! The actions the wishlist, splitter and cover-art pipeline runs.
//!
//! Every action reads the same capture and writes the same kinds of file:
//! one track per song, each carrying the tags and the picture the capture
//! named.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde_json::{json, Value};

use crate::audio_track_splitter::audio_codecs::{aiff, flac, mpeg_audio, ogg, PcmTrack};
use crate::audio_track_splitter::stream::{
    decode_input, detect_format, detect_ogg_codec, render_output_with_cover,
    resolve_output_format as resolve_stream_output_format, InputFormat, OutputFormat, R,
};
use crate::audio_track_splitter::tags::{build_id3v2_with_cover, read_input_tags, TrackTags};
use crate::audio_track_splitter::{
    detect_boundaries, mkv_audio, mp4_audio, render_name, sanitize_name, track_spans, Boundary,
    BoundaryKind, SplitPolicy,
};
use crate::cover_art::CoverArt;
use crate::media_hub::{RadioWishlist, RadioWishlistEntry};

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

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

/// A set of staged temporary files committed atomically, or cleaned up on Drop
/// if an error occurs before commit.
struct StagedFiles {
    entries: Vec<(PathBuf, PathBuf)>,
    committed: bool,
}

impl StagedFiles {
    fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            committed: false,
        }
    }

    fn push(&mut self, tmp: PathBuf, target: PathBuf) {
        self.entries.push((tmp, target));
    }

    fn commit(&mut self) -> R<()> {
        for (tmp, target) in &self.entries {
            std::fs::rename(tmp, target).map_err(|error| {
                format!(
                    "Cannot move {} into {}: {error}",
                    tmp.display(),
                    target.display()
                )
            })?;
        }
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedFiles {
    fn drop(&mut self) {
        if !self.committed {
            for (tmp, _) in &self.entries {
                let _ = std::fs::remove_file(tmp);
            }
        }
    }
}

/// Stage bytes into a sibling temporary file beside `target`.
fn stage_sibling_temp(target: &Path, bytes: &[u8]) -> R<PathBuf> {
    refuse_symlink(target)?;
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        refuse_symlink(parent)?;
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
    }
    let stem = target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "track".to_owned());
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{stem}.autotag-{}-{seq}.tmp", std::process::id());
    let tmp = target.with_file_name(tmp_name);
    std::fs::write(&tmp, bytes)
        .map_err(|error| format!("Cannot write {}: {error}", target.display()))?;
    Ok(tmp)
}

/// Atomically write bytes to `target` via a sibling temporary file.
fn write_atomic(target: &Path, bytes: &[u8]) -> R<()> {
    let tmp = stage_sibling_temp(target, bytes)?;
    if let Err(error) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("Cannot write {}: {error}", target.display()));
    }
    Ok(())
}

/// Refuse any destination path that is a symbolic link.
fn refuse_symlink(path: &Path) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "{CONTEXT}: refusing to write through the symlink {}",
            path.display()
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("Cannot inspect {}: {error}", path.display())),
    }
}

/// Canonical comparison path without requiring the leaf to exist.
fn canonical_compare_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let mut cleaned = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    let mut existing = cleaned.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        match existing.parent() {
            Some(parent) => existing = parent,
            None => break,
        }
    }
    let mut resolved = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for name in tail.iter().rev() {
        resolved.push(name);
    }
    resolved
}

/// Whether two paths resolve to the same file on disk.
fn resolves_to_same_file(first: &Path, second: &Path) -> bool {
    canonical_compare_path(first) == canonical_compare_path(second)
}

/// Read `radio-wishlist.json` explicitly: a missing file yields an empty
/// wishlist, whereas an existing corrupt file fails with a clear diagnostic.
fn load_wishlist_checked(dir: &Path) -> R<RadioWishlist> {
    let path = dir.join("radio-wishlist.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text).map_err(|error| {
            format!(
                "{CONTEXT}: the wishlist {} is not valid JSON: {error}",
                path.display()
            )
        }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(RadioWishlist::default()),
        Err(error) => Err(format!("Cannot read {}: {error}", path.display())),
    }
}

/// Report what the operation can do and its resolved runtime defaults.
pub fn status(request: &AutotagRequest) -> R<Value> {
    let mut report = status_report();
    report["defaults"] = json!({
        "silence_threshold_db": request
            .silence_threshold_db
            .unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB),
        "min_silence_seconds": request
            .min_silence_seconds
            .unwrap_or(DEFAULT_MIN_SILENCE_SECONDS),
        "detect_fades": request.detect_fades.unwrap_or(true),
        "padding_ms": request.padding_ms.unwrap_or(DEFAULT_PADDING_MS),
        "output_format": request.output_format.as_deref().unwrap_or("source"),
        "name_template": request
            .name_template
            .as_deref()
            .unwrap_or(DEFAULT_NAME_TEMPLATE),
        "write_tags": request.write_tags.unwrap_or(true),
        "embed_cover": request.embed_cover.unwrap_or(true),
        "match_genre": request.match_genre.unwrap_or(true),
        "min_track_seconds": request.min_track_seconds.unwrap_or(0.0),
    });
    let wishlist_dir = resolve_wishlist_dir(request)?;
    let wishlist = load_wishlist_checked(&wishlist_dir)?;
    report["wishlist_dir"] = json!(wishlist_dir.display().to_string());
    report["wishlist_entries"] = json!(wishlist.entries.len());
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

/// Planned track output for parallel encoding in `split`.
struct SplitPlan {
    segment: Segment,
    tags: TrackTags,
    file_path: PathBuf,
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
    let out_dir = plan_output_dir(request, path)?;
    let (segments, pcm, format, source_codec) = split_source(path, request, manifest.as_ref())?;
    let out_format = resolve_tagged_output_format(
        request.output_format.as_deref(),
        format,
        source_codec.as_deref(),
    )?;
    let template = request
        .name_template
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let write_tags = request.write_tags.unwrap_or(true);
    let picture = if request.embed_cover.unwrap_or(true) && supports_cover(out_format) {
        cover.as_ref()
    } else {
        None
    };
    let cover_embedded = picture.is_some();
    let min_track = request.min_track_seconds.unwrap_or(0.0);

    // Plan and validate every output path before creating directories or
    // writing any file, so a name collision or unsafe destination writes nothing.
    let mut plans: Vec<SplitPlan> = Vec::new();
    let mut names: BTreeMap<String, usize> = BTreeMap::new();
    for segment in &segments {
        if segment.duration_seconds < min_track {
            continue;
        }
        let tags = track_tags(segment, request, write_tags);
        let artist = segment
            .artist
            .as_deref()
            .or(request.artist.as_deref())
            .unwrap_or_default();
        let title = segment.title.as_deref().unwrap_or_default();
        let album = segment
            .album
            .as_deref()
            .or(request.album.as_deref())
            .unwrap_or_default();
        let active_template = template
            .as_deref()
            .unwrap_or_else(|| default_name_template(artist));
        let name = render_name(CONTEXT, active_template, segment.index, title, artist, album)?;
        let file_name = sanitize_name(&name);
        if names.insert(file_name.clone(), segment.index).is_some() {
            return Err(format!(
                "{CONTEXT}: the name template gives two tracks the file name {file_name}; include {{index}} to tell them apart"
            ));
        }
        let file_path = out_dir.join(format!("{file_name}.{}", out_format.extension()));
        refuse_symlink(&file_path)?;
        if resolves_to_same_file(&file_path, path) {
            return Err(format!(
                "{CONTEXT}: refusing to overwrite the source file {}",
                path.display()
            ));
        }
        plans.push(SplitPlan {
            segment: segment.clone(),
            tags,
            file_path,
        });
    }

    ensure_output_dir(&out_dir)?;

    let workers = parallel_worker_count(plans.len());
    let encoded: Vec<(PathBuf, usize)> = if workers <= 1 {
        let mut results = Vec::with_capacity(plans.len());
        let mut staged = StagedFiles::new(plans.len());
        for plan in &plans {
            let bytes = render_segment(&pcm, &plan.segment, out_format, &plan.tags, picture)?;
            let len = bytes.len();
            let tmp = stage_sibling_temp(&plan.file_path, &bytes)?;
            staged.push(tmp, plan.file_path.clone());
            results.push((plan.file_path.clone(), len));
        }
        staged.commit()?;
        results
    } else {
        let cursor = AtomicUsize::new(0);
        let plans_ref = &plans;
        let pcm_ref = &pcm;
        let worker_outputs: Vec<Vec<(usize, R<(PathBuf, usize)>)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    handles.push(scope.spawn(|| {
                        let mut local = Vec::new();
                        loop {
                            let idx = cursor.fetch_add(1, Ordering::Relaxed);
                            if idx >= plans_ref.len() {
                                break;
                            }
                            let plan = &plans_ref[idx];
                            let outcome = render_segment(
                                pcm_ref,
                                &plan.segment,
                                out_format,
                                &plan.tags,
                                picture,
                            )
                            .and_then(|bytes| {
                                let len = bytes.len();
                                let tmp = stage_sibling_temp(&plan.file_path, &bytes)?;
                                Ok((tmp, len))
                            });
                            local.push((idx, outcome));
                        }
                        local
                    }));
                }
                handles
                    .into_iter()
                    .map(|handle| {
                        handle
                            .join()
                            .unwrap_or_else(|_| vec![(0, Err(format!("{CONTEXT}: worker thread panicked")))])
                    })
                    .collect()
            });
        let mut ordered: Vec<Option<(PathBuf, usize)>> = vec![None; plans.len()];
        let mut staged = StagedFiles::new(plans.len());
        let mut first_error: Option<String> = None;
        for batch in worker_outputs {
            for (idx, outcome) in batch {
                match outcome {
                    Ok((tmp, len)) => {
                        staged.push(tmp, plans[idx].file_path.clone());
                        ordered[idx] = Some((plans[idx].file_path.clone(), len));
                    }
                    Err(error) => {
                        if first_error.is_none() {
                            first_error = Some(error);
                        }
                    }
                }
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        staged.commit()?;
        ordered
            .into_iter()
            .enumerate()
            .map(|(idx, entry)| {
                entry.ok_or_else(|| format!("{CONTEXT}: missing encoded track {}", idx + 1))
            })
            .collect::<R<Vec<_>>>()?
    };

    let tracks: Vec<Value> = plans
        .iter()
        .zip(encoded.iter())
        .map(|(plan, (file_path, byte_len))| {
            json!({
                "index": plan.segment.index,
                "path": file_path.display().to_string(),
                "title": plan.tags.title,
                "artist": plan.tags.artist,
                "album": plan.tags.album,
                "track_number": plan.tags.track_number,
                "start_seconds": round_seconds(plan.segment.start_seconds),
                "duration_seconds": round_seconds(plan.segment.duration_seconds),
                "boundary": plan.segment.boundary,
                "bytes": byte_len,
                "cover_embedded": cover_embedded,
            })
        })
        .collect();
    Ok(json!({
        "source": path.display().to_string(),
        "output_dir": out_dir.display().to_string(),
        "output_format": out_format.name(),
        "tracks": tracks,
        "count": tracks.len(),
    }))
}

/// Match one song against one wishlist rule, honoring `match_genre`.
fn wishlist_rule_matches(
    rule: &RadioWishlistEntry,
    artist: &str,
    title: &str,
    genre: &str,
    match_genre: bool,
) -> bool {
    if match_genre {
        return rule.matches(Some(artist), title, genre);
    }
    if rule.fulfilled_count >= rule.max_matches {
        return false;
    }
    let has_artist = !rule.artist.trim().is_empty();
    let has_title = !rule.title.trim().is_empty();
    if !has_artist && !has_title {
        return false;
    }
    if has_artist
        && !artist
            .to_ascii_lowercase()
            .contains(&rule.artist.trim().to_ascii_lowercase())
    {
        return false;
    }
    if has_title
        && !title
            .to_ascii_lowercase()
            .contains(&rule.title.trim().to_ascii_lowercase())
    {
        return false;
    }
    true
}

/// Planned matched track for `wishlist`, checked for collisions before writing.
struct MatchedPlan {
    segment: Segment,
    rule_id: String,
    artist: String,
    title: String,
    file_path: PathBuf,
    out_format: OutputFormat,
    source_format: InputFormat,
    source_codec: Option<String>,
}

/// Match the songs of a capture against the wishlist and save the ones that
/// match as separate tagged tracks.
pub fn wishlist(request: &AutotagRequest) -> R<Value> {
    let capture = resolve_capture(request)?;
    let manifest = load_manifest(request)?;
    let cover = load_cover(request)?;
    let wishlist_dir = resolve_wishlist_dir(request)?;
    let out_dir = plan_output_dir(
        request,
        match &capture {
            Capture::File(path) => path.as_path(),
            Capture::Folder(path) => path.as_path(),
        },
    )?;
    // A capture that is one long stream is cut on the spot; a capture that
    // is a folder of song files is saved by copying and tagging the file it
    // already holds (or transcoding when the requested container differs or
    // cannot carry tags).
    let (segments, source_audio) = match &capture {
        Capture::File(path) => {
            let (segments, pcm, format, codec) = split_source(path, request, manifest.as_ref())?;
            (segments, Some((pcm, format, codec)))
        }
        Capture::Folder(path) => (segments_of_folder(path, manifest.as_ref())?, None),
    };

    let mut wishlist = load_wishlist_checked(&wishlist_dir)?;
    let match_genre = request.match_genre.unwrap_or(true);
    let write_tags = request.write_tags.unwrap_or(true);
    let embed_cover_setting = request.embed_cover.unwrap_or(true);
    let template = request
        .name_template
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    let mut plans: Vec<MatchedPlan> = Vec::new();
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut dirty = false;

    for segment in &segments {
        let artist = segment
            .artist
            .clone()
            .or_else(|| request.artist.clone())
            .unwrap_or_default();
        let title = segment.title.clone().unwrap_or_default();
        let genre = segment
            .genre
            .clone()
            .or_else(|| request.genre.clone())
            .unwrap_or_default();
        if title.trim().is_empty() && artist.trim().is_empty() && genre.trim().is_empty() {
            continue;
        }
        let dedup_key = if !title.trim().is_empty() {
            format!(
                "{}::{}",
                artist.to_ascii_lowercase(),
                title.to_ascii_lowercase()
            )
        } else {
            format!("{}::track-{}", artist.to_ascii_lowercase(), segment.index)
        };
        let rule = wishlist.entries.iter_mut().find(|rule| {
            !rule.captured_keys.contains(&dedup_key)
                && wishlist_rule_matches(rule, &artist, &title, &genre, match_genre)
        });
        let Some(rule) = rule else {
            continue;
        };
        let rule_id = rule.id.clone();

        let (source_format, source_codec, out_format) = if let Some((_, format, codec)) =
            source_audio.as_ref()
        {
            let out_format = if write_tags || (embed_cover_setting && cover.is_some()) {
                resolve_tagged_output_format(
                    request.output_format.as_deref(),
                    *format,
                    codec.as_deref(),
                )?
            } else {
                resolve_output_format(request.output_format.as_deref(), *format, codec.as_deref())?
            };
            (*format, codec.clone(), out_format)
        } else {
            let Some(source_path) = segment.path.as_deref() else {
                continue;
            };
            let bytes = std::fs::read(source_path)
                .map_err(|error| format!("Cannot read {}: {error}", source_path.display()))?;
            let format = detect_format(&bytes).ok_or_else(|| {
                format!(
                    "{CONTEXT}: {} is not an audio file this build reads",
                    source_path.display()
                )
            })?;
            let codec = detect_source_codec(format, &bytes);
            let out_format = if write_tags || (embed_cover_setting && cover.is_some()) {
                resolve_tagged_output_format(
                    request.output_format.as_deref(),
                    format,
                    codec.as_deref(),
                )?
            } else {
                resolve_output_format(request.output_format.as_deref(), format, codec.as_deref())?
            };
            (format, codec, out_format)
        };

        let album = segment
            .album
            .as_deref()
            .or(request.album.as_deref())
            .unwrap_or_default();
        let active_template = template
            .as_deref()
            .unwrap_or_else(|| default_name_template(&artist));
        let rendered_name = render_name(CONTEXT, active_template, segment.index, &title, &artist, album)?;
        let file_stem = sanitize_name(&rendered_name);
        let full_name = format!("{file_stem}.{}", out_format.extension());
        if seen.insert(full_name.clone(), segment.index).is_some() {
            return Err(format!(
                "{CONTEXT}: the name template gives two matched tracks the file name {full_name}; include {{index}} to tell them apart"
            ));
        }
        let file_path = out_dir.join(&full_name);
        refuse_symlink(&file_path)?;
        if let Some(source_path) = segment.path.as_deref() {
            if resolves_to_same_file(&file_path, source_path) {
                return Err(format!(
                    "{CONTEXT}: refusing to overwrite the source file {}",
                    source_path.display()
                ));
            }
        }

        rule.fulfilled_count = rule.fulfilled_count.saturating_add(1);
        rule.captured_keys.push(dedup_key);
        dirty = true;

        plans.push(MatchedPlan {
            segment: segment.clone(),
            rule_id,
            artist,
            title,
            file_path,
            out_format,
            source_format,
            source_codec,
        });
    }

    ensure_output_dir(&out_dir)?;

    let mut staged = StagedFiles::new(plans.len());
    let mut matched: Vec<Value> = Vec::with_capacity(plans.len());
    for plan in &plans {
        let (bytes, cover_embedded) = render_matched_track(
            plan,
            request,
            write_tags,
            cover.as_ref(),
            embed_cover_setting,
            source_audio.as_ref().map(|(pcm, _, _)| pcm),
        )?;
        let byte_len = bytes.len();
        let tmp = stage_sibling_temp(&plan.file_path, &bytes)?;
        staged.push(tmp, plan.file_path.clone());
        matched.push(json!({
            "index": plan.segment.index,
            "rule_id": plan.rule_id,
            "artist": plan.artist,
            "title": plan.title,
            "source": plan.segment.path.as_ref().map(|path| path.display().to_string()),
            "source_start_seconds": round_seconds(plan.segment.start_seconds),
            "duration_seconds": round_seconds(plan.segment.duration_seconds),
            "path": plan.file_path.display().to_string(),
            "format": plan.out_format.name(),
            "bytes": byte_len,
            "cover_embedded": cover_embedded,
        }));
    }
    staged.commit()?;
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

/// Fill the tags a capture is missing from the metadata the capture recorded,
/// and optionally embed cover art.
pub fn enrich(request: &AutotagRequest) -> R<Value> {
    let capture = resolve_capture(request)?;
    let manifest = load_manifest(request)?;
    let cover = load_cover(request)?;
    let files = capture_files(&capture)?;
    let explicit_output = resolve_single_output(request, files.len())?;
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
        if filled == existing && cover.is_none() {
            continue;
        }
        // The picture the file already carries is carried forward when no new
        // cover is supplied, so an enrichment never drops existing artwork.
        let keep = read_cover(format, &bytes);
        let picture = cover.as_ref().or(keep.as_ref());
        let updated_bytes = write_tags_into(format, &bytes, &filled, picture)?;
        let target = explicit_output.clone().unwrap_or_else(|| path.clone());
        write_atomic(&target, &updated_bytes)?;
        updated.push(json!({
            "index": index + 1,
            "path": target.display().to_string(),
            "before": tags_report(&existing),
            "after": tags_report(&filled),
            "cover_embedded": picture.is_some(),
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
    let explicit_output = resolve_single_output(request, files.len())?;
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
        let target = explicit_output.clone().unwrap_or_else(|| path.clone());
        write_atomic(&target, &updated)?;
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

/// Resolve an optional explicit single-file `output` path, refusing it when
/// operating on a multi-file capture folder.
fn resolve_single_output(request: &AutotagRequest, file_count: usize) -> R<Option<PathBuf>> {
    let Some(output) = request
        .output
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    if file_count > 1 {
        return Err(format!(
            "{CONTEXT}: output can only be named for a single source file, not a folder with {file_count} files"
        ));
    }
    reject_parent_dir(Path::new(output))?;
    let path = resolved_path(Path::new(output))?;
    reject_parent_dir(&path)?;
    refuse_symlink(&path)?;
    Ok(Some(path))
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
    reject_parent_dir(Path::new(raw))?;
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
    reject_parent_dir(Path::new(raw))?;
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
    reject_parent_dir(Path::new(raw))?;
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
        Some(value) => {
            reject_parent_dir(Path::new(value))?;
            resolved_path(Path::new(value))?
        }
        None => crate::media_hub::default_data_dir(),
    };
    reject_parent_dir(&path)?;
    Ok(path)
}

/// Plan the output folder path and validate it without creating it yet.
fn plan_output_dir(request: &AutotagRequest, source: &Path) -> R<PathBuf> {
    let path = match request
        .output_dir
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(value) => {
            reject_parent_dir(Path::new(value))?;
            resolved_path(Path::new(value))?
        }
        None => source
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    reject_parent_dir(&path)?;
    refuse_symlink(&path)?;
    if let Ok(meta) = std::fs::symlink_metadata(&path) {
        if !meta.is_dir() {
            return Err(format!(
                "Cannot create {}: the path is not a directory",
                path.display()
            ));
        }
    }
    Ok(path)
}

/// Create the validated output directory on disk.
fn ensure_output_dir(path: &Path) -> R<()> {
    refuse_symlink(path)?;
    std::fs::create_dir_all(path)
        .map_err(|error| format!("Cannot create {}: {error}", path.display()))
}

/// Bounded multicore CPU worker count honoring the active R16 resource mode:
/// Standard obeys `parallel_encodes`, Performance scales within half-core
/// headroom, and YOLO uses all available CPU cores.
fn parallel_worker_count(task_count: usize) -> usize {
    if task_count <= 1 {
        return 1;
    }
    let policy = crate::memory_budget::shared_system_policy();
    let limits = policy.runtime_limits();
    let max_workers = match policy.mode {
        crate::memory_budget::ResourceMode::Standard => limits.parallel_encodes,
        crate::memory_budget::ResourceMode::Performance => {
            (limits.cpu_cores / 2).max(limits.parallel_encodes)
        }
        crate::memory_budget::ResourceMode::Yolo => limits.cpu_cores,
    };
    max_workers.min(task_count).max(1)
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
    let (segments, _, _, _) = split_source(path, request, manifest)?;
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
        let manifest_segment = manifest.and_then(|manifest| {
            manifest.segment_for_file(
                &file
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            )
        });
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
        } else if let Some(manifest) = manifest {
            if segment.album.is_none() {
                segment.album = manifest.album.clone();
            }
            if segment.genre.is_none() {
                segment.genre = manifest.genre.clone();
            }
        }
        if segment.duration_seconds <= 0.0 {
            let track = decode_input(format, &bytes, file)?;
            segment.duration_seconds = track.frames() as f64 / f64::from(track.sample_rate.max(1));
        }
        segments.push(segment);
    }
    Ok(segments)
}

/// Detect the codec inside a container so `output_format: "source"` keeps the
/// exact source format (MP2, Opus, FLAC-in-Ogg, ALAC, MKV codec).
fn detect_source_codec(format: InputFormat, bytes: &[u8]) -> Option<String> {
    match format {
        InputFormat::Mp3 => match mpeg_audio::detect_mpeg_layer(bytes) {
            Some(2) => Some("mp2".to_owned()),
            Some(3) => Some("mp3".to_owned()),
            _ => None,
        },
        InputFormat::Ogg => detect_ogg_codec(bytes).map(str::to_owned),
        InputFormat::Mp4 => mp4_audio::read_mp4_audio(bytes).ok().map(|a| a.codec),
        InputFormat::Mkv => mkv_audio::read_mkv_audio(bytes).ok().map(|a| a.codec),
        _ => None,
    }
}

/// The segments of one captured stream, and the audio they were cut from.
fn split_source(
    path: &Path,
    request: &AutotagRequest,
    manifest: Option<&CaptureManifest>,
) -> R<(Vec<Segment>, PcmTrack, InputFormat, Option<String>)> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let format = detect_format(&bytes).ok_or_else(|| {
        format!(
            "{CONTEXT}: {} is not an audio file this build reads",
            path.display()
        )
    })?;
    let (source_codec, pcm) = match format {
        InputFormat::Mp4 => {
            let audio = mp4_audio::read_mp4_audio(&bytes)?;
            let codec = audio.codec.clone();
            let track = mp4_audio::decode_mp4_audio(&audio)?;
            (Some(codec), track)
        }
        InputFormat::Mkv => {
            let audio = mkv_audio::read_mkv_audio(&bytes)?;
            (Some(audio.codec), audio.track)
        }
        InputFormat::Ogg => (
            detect_ogg_codec(&bytes).map(str::to_owned),
            decode_input(InputFormat::Ogg, &bytes, path)?,
        ),
        InputFormat::Mp3 => {
            let codec = match mpeg_audio::detect_mpeg_layer(&bytes) {
                Some(2) => Some("mp2".to_owned()),
                Some(3) => Some("mp3".to_owned()),
                _ => None,
            };
            (codec, decode_input(InputFormat::Mp3, &bytes, path)?)
        }
        other => (None, decode_input(other, &bytes, path)?),
    };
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
        // For multi-song streams, timed span overlap takes precedence so a
        // manifest that repeats the capture filename on every segment does not
        // stamp segment 1 onto every song.
        let manifest_segment = manifest.and_then(|manifest| {
            manifest
                .segment_over_span(start_seconds, start_seconds + duration_seconds)
                .or_else(|| {
                    if spans.len() == 1 {
                        manifest.segment_for_file(&file_name)
                    } else {
                        None
                    }
                })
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
    Ok((segments, pcm, format, source_codec))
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
    boundaries.dedup_by_key(|boundary| boundary.frame);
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
    TrackTags {
        title: segment.title.clone(),
        artist: segment
            .artist
            .clone()
            .or_else(|| request.artist.clone()),
        album: segment.album.clone().or_else(|| request.album.clone()),
        track_number: segment.track_number.or(Some(segment.index as u16)),
        genre: segment.genre.clone().or_else(|| request.genre.clone()),
        ..Default::default()
    }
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
    let manifest = manifest?;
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

/// Whether a source container + codec matches the target `OutputFormat` so
/// tags and cover art can be patched losslessly without re-encoding.
fn can_patch_losslessly(
    input: InputFormat,
    source_codec: Option<&str>,
    target: OutputFormat,
) -> bool {
    match (input, source_codec, target) {
        (InputFormat::Wav, _, OutputFormat::Wav) => true,
        (InputFormat::Flac, _, OutputFormat::Flac) => true,
        (InputFormat::Mp3, Some("mp2"), OutputFormat::Mp2) => true,
        (InputFormat::Mp3, Some("mp3") | None, OutputFormat::Mp3) => true,
        (InputFormat::Ogg, Some("opus"), OutputFormat::Opus) => true,
        (InputFormat::Ogg, Some("vorbis") | None, OutputFormat::Ogg) => true,
        (InputFormat::Mp4, Some("alac"), OutputFormat::Alac) => true,
        (InputFormat::Mp4, Some("mp4a") | None, OutputFormat::M4a) => true,
        (InputFormat::Aiff, _, OutputFormat::Aiff) => true,
        _ => false,
    }
}

/// Render or losslessly copy-and-tag one matched wishlist track.
///
/// Returns `(file_bytes, cover_embedded)`.
fn render_matched_track(
    plan: &MatchedPlan,
    request: &AutotagRequest,
    write_tags: bool,
    cover: Option<&CoverArt>,
    embed_cover_setting: bool,
    source_pcm: Option<&PcmTrack>,
) -> R<(Vec<u8>, bool)> {
    let target_supports_cover = supports_cover(plan.out_format);

    if let Some(pcm) = source_pcm {
        let picture = if embed_cover_setting && target_supports_cover {
            cover
        } else {
            None
        };
        let tags = track_tags(&plan.segment, request, write_tags);
        let bytes = render_segment(pcm, &plan.segment, plan.out_format, &tags, picture)?;
        return Ok((bytes, picture.is_some()));
    }

    let source_path = plan
        .segment
        .path
        .as_deref()
        .ok_or_else(|| format!("{CONTEXT}: matched track {} has no source file", plan.segment.index))?;
    let bytes = std::fs::read(source_path)
        .map_err(|error| format!("Cannot read {}: {error}", source_path.display()))?;
    let existing = read_input_tags(plan.source_format, &bytes);
    let existing_cover = read_cover(plan.source_format, &bytes);

    let tags = if write_tags {
        let mut merged = existing.clone();
        merged.title = plan.segment.title.clone().or(merged.title);
        merged.artist = plan
            .segment
            .artist
            .clone()
            .or(merged.artist)
            .or_else(|| request.artist.clone());
        merged.album = plan
            .segment
            .album
            .clone()
            .or(merged.album)
            .or_else(|| request.album.clone());
        merged.genre = plan
            .segment
            .genre
            .clone()
            .or(merged.genre)
            .or_else(|| request.genre.clone());
        merged.track_number = plan
            .segment
            .track_number
            .or(merged.track_number)
            .or(Some(plan.segment.index as u16));
        merged
    } else {
        existing
    };

    let had_existing_cover = existing_cover.is_some();
    let effective_cover: Option<CoverArt> = if !embed_cover_setting || !target_supports_cover {
        None
    } else if let Some(art) = cover {
        Some(art.clone())
    } else {
        existing_cover
    };

    if can_patch_losslessly(
        plan.source_format,
        plan.source_codec.as_deref(),
        plan.out_format,
    ) {
        if plan.out_format == OutputFormat::Wav {
            return Ok((bytes, false));
        }
        let written = write_tags_into(
            plan.source_format,
            &bytes,
            &tags,
            effective_cover.as_ref(),
        )?;
        let carried_cover = effective_cover.is_some()
            || (matches!(plan.source_format, InputFormat::Flac | InputFormat::Mp4)
                && had_existing_cover);
        return Ok((written, carried_cover));
    }

    let pcm = decode_input(plan.source_format, &bytes, source_path)?;
    let written = render_output_with_cover(
        plan.out_format,
        &pcm,
        &tags,
        0,
        effective_cover.as_ref(),
    )?;
    Ok((written, effective_cover.is_some()))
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
            let audio = strip_id3v2_prefix(bytes)?;
            let mut out = Vec::with_capacity(tag.len() + audio.len());
            out.extend_from_slice(&tag);
            out.extend_from_slice(audio);
            Ok(out)
        }
        InputFormat::Flac => {
            let picture = cover.map(crate::cover_art::flac_picture_block);
            flac::patch_flac_comments_and_picture(
                bytes,
                &tags.vorbis_comments(),
                picture.as_deref(),
            )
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
            let tag = build_id3v2_with_cover(tags, cover);
            aiff::patch_id3_chunk(bytes, tag.as_deref())
        }
        other => Err(format!(
            "{CONTEXT}: {} carries no tag block this build can write",
            other.name()
        )),
    }
}

/// Strip one or more leading ID3v2 tags from an MPEG file, handling the
/// optional ID3v2.4 footer flag and validating synchsafe header sizes.
fn strip_id3v2_prefix(bytes: &[u8]) -> R<&[u8]> {
    let mut pos = 0usize;
    while bytes.len().saturating_sub(pos) >= 10 && &bytes[pos..pos + 3] == b"ID3" {
        if (bytes[pos + 6] | bytes[pos + 7] | bytes[pos + 8] | bytes[pos + 9]) & 0x80 != 0 {
            return Err(format!(
                "{CONTEXT}: the MPEG file carries an invalid ID3v2 synchsafe size"
            ));
        }
        let size = ((bytes[pos + 6] as u32) << 21)
            | ((bytes[pos + 7] as u32) << 14)
            | ((bytes[pos + 8] as u32) << 7)
            | (bytes[pos + 9] as u32);
        let footer = if bytes[pos + 3] >= 4 && (bytes[pos + 5] & 0x10) != 0 {
            10usize
        } else {
            0usize
        };
        let end = pos
            .checked_add(10)
            .and_then(|v| v.checked_add(size as usize))
            .and_then(|v| v.checked_add(footer))
            .ok_or_else(|| format!("{CONTEXT}: the MPEG file carries an overflowing ID3v2 size"))?;
        if end > bytes.len() {
            return Err(format!(
                "{CONTEXT}: the MPEG file carries a truncated ID3v2 tag"
            ));
        }
        pos = end;
    }
    Ok(&bytes[pos..])
}

/// The container one track is written in.
fn resolve_output_format(
    requested: Option<&str>,
    input: InputFormat,
    source_codec: Option<&str>,
) -> R<OutputFormat> {
    let format = OutputFormat::from_option(requested.unwrap_or("source"))?;
    resolve_stream_output_format(format, input, source_codec)
}

/// The container a written track carries when it has to carry tags.
///
/// A capture whose own container carries no tags - a wave, for one - would
/// write tracks that carry none, so the metadata the capture recorded would
/// never reach the disk. Such a capture is written in a container that does
/// carry tags, unless the caller named the container itself.
fn resolve_tagged_output_format(
    requested: Option<&str>,
    input: InputFormat,
    source_codec: Option<&str>,
) -> R<OutputFormat> {
    let format = resolve_output_format(requested, input, source_codec)?;
    let named = requested
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .is_some_and(|value| {
            !value.eq_ignore_ascii_case("source") && !value.eq_ignore_ascii_case("auto")
        });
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
            | OutputFormat::Mp2
            | OutputFormat::Flac
            | OutputFormat::M4a
            | OutputFormat::Alac
            | OutputFormat::Ogg
            | OutputFormat::Opus
            | OutputFormat::Aiff
    )
}

/// Whether one container carries embedded cover artwork.
fn supports_cover(format: OutputFormat) -> bool {
    carries_tags(format)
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
