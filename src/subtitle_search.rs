//! Subtitle lookup for an existing library video. Search is read-only.
//! Delivery resolves the chosen service ID against a fresh filtered result.
mod language;
pub use language::language_tag;
pub use language::iso_code;
use language::same_language;
mod service;

use crate::captions_engine::{self as captions, Cue};
use crate::media_pipeline::mp4;
use crate::memory_budget::{self, BudgetLease, ResourceMode};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

pub const DEFAULT_LANGUAGE: &str = "en";
pub const DEFAULT_TIMEOUT_MS: u64 = 15000;

#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub source: &'a Path,
    pub service: &'a str,
    pub online: bool,
    pub title: Option<&'a str>,
    /// None reads the movie's year. Zero leaves it out of the search.
    pub year: Option<u32>,
    pub language: &'a str,
    pub identity: &'a str,
    pub workers: usize,
    pub resource_mode: &'a str,
    pub timeout_ms: u64,
    pub max_bytes: usize,
    pub download: Option<Download<'a>>,
}

#[derive(Clone, Copy)]
pub struct Download<'a> {
    pub match_id: &'a str,
    pub embed: bool,
    pub output: Option<&'a Path>,
    pub overwrite: bool,
}

#[derive(Debug)]
pub struct Match {
    pub id: String,
    pub title: String,
    pub year: Option<u32>,
    pub language: String,
    pub release: String,
    pub format: String,
    pub exact_file: bool,
    // Service locations are never output paths or returned as credentials.
    location: String,
}

#[derive(Debug)]
pub struct Report {
    pub title: String,
    pub year: Option<u32>,
    pub language: String,
    pub moviehash: Option<String>,
    pub bytes: u64,
    pub workers: usize,
    pub resource_mode: ResourceMode,
    pub matches: Vec<Match>,
    pub saved: Option<PathBuf>,
    pub cues: usize,
    pub message: String,
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        Err("Subtitle operation cancelled".into())
    } else {
        Ok(())
    }
}

fn title_key(value: &str) -> String {
    value
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn movie_name(request: &Request<'_>) -> R<(String, Option<u32>)> {
    let tags = if request.title.is_none() || request.year.is_none() {
        mp4::read_mp4_metadata(request.source).unwrap_or_default()
    } else {
        Default::default()
    };
    let stem = request
        .source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let mut fallback = stem;
    let mut year = tags.year.and_then(|n| u32::try_from(n).ok());
    if let Some((name, suffix)) = stem.rsplit_once(" (") {
        // ISO 8601 four-digit calendar year `(YYYY)` suffix in movie filenames.
        if let Some(date) = suffix.strip_suffix(')').filter(|s| s.len() == 4) {
            if let Ok(n) = date.parse::<u32>() {
                fallback = name;
                year = year.or(Some(n));
            }
        }
    }
    let title = request
        .title
        .or(tags.title.as_deref())
        .unwrap_or(fallback)
        .trim();
    if title_key(title).is_empty() || title.chars().any(char::is_control) {
        return Err("Enter a movie title".into());
    }
    Ok((title.to_owned(), request.year.or(year).filter(|&n| n != 0)))
}

// Divide only the available work. Explicit scheduler widths are never
// reduced to the host core count, even when that count is smaller.
fn parallel<T: Sync, U: Send>(
    items: &[T],
    workers: usize,
    task: impl Fn(&[T]) -> R<U> + Sync,
) -> R<Vec<U>> {
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let count = workers.min(items.len());
    let (base, extra) = (items.len() / count, items.len() % count);
    std::thread::scope(|scope| {
        let mut pending = Vec::new();
        let mut rest = items;
        for i in 0..count - 1 {
            let (chunk, left) = rest.split_at(base + usize::from(i < extra));
            rest = left;
            let task = &task;
            pending.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || task(chunk))
                    .map_err(|e| format!("Cannot start subtitle worker: {e}"))?,
            );
        }
        let last = task(rest);
        let mut values = Vec::with_capacity(count);
        for t in pending {
            values.push(t.join().map_err(|_| "Subtitle worker stopped")??);
        }
        values.push(last?);
        Ok(values)
    })
}

// Service movie identity: byte size plus the little-endian 64-bit words
// in the first and last 65,536 bytes (64 KiB). Clips smaller than 131,072
// bytes (128 KiB) have no two disjoint 64 KiB windows and use whole-file SHA-256.
fn movie_hash(path: &Path, bytes: u64, workers: usize, cancel: &AtomicBool) -> R<String> {
    const REGION: usize = 65536;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut data = vec![0u8; bytes.min(2 * REGION as u64) as usize];
    if bytes < 2 * REGION as u64 {
        file.read_exact(&mut data).map_err(|e| e.to_string())?;
        return Ok(format!(
            "sha256:{}",
            crate::hdr_replay_widgets::sha256_hex(&data)
        ));
    }
    file.read_exact(&mut data[..REGION])
        .map_err(|e| e.to_string())?;
    file.seek(SeekFrom::End(-(REGION as i64)))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut data[REGION..])
        .map_err(|e| e.to_string())?;
    let (words, _) = data.as_chunks::<8>();
    let sums = parallel(words, workers, |chunk| {
        check(cancel)?;
        Ok(chunk
            .iter()
            .fold(0u64, |sum, w| sum.wrapping_add(u64::from_le_bytes(*w))))
    })?;
    Ok(format!(
        "{:016x}",
        sums.into_iter().fold(bytes, u64::wrapping_add)
    ))
}

pub fn run(request: &Request<'_>, cancel: &AtomicBool) -> R<Report> {
    check(cancel)?;
    let mut config = memory_budget::effective_config();
    if request.resource_mode != "auto" {
        config.mode =
            ResourceMode::parse_strict(request.resource_mode).ok_or("Invalid resource mode")?;
    }
    let _mode = memory_budget::enter_local_config(config);
    let workers = if request.workers == 0 {
        memory_budget::host_cpu_cores()
    } else {
        request.workers
    };
    let language = language_tag(request.language)?;
    if !matches!(request.identity, "prefer" | "require" | "off") {
        return Err("Choose prefer, require or off for file identity".into());
    }
    let meta = fs::metadata(request.source).map_err(|e| format!("Cannot open media: {e}"))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err("Choose a non-empty media file".into());
    }
    let duration = crate::watch_state::file_duration(request.source)
        .map_err(|e| format!("Cannot read video: {e}"))?;
    let (title, year) = movie_name(request)?;
    let mut report = Report {
        title,
        year,
        language,
        bytes: meta.len(),
        workers,
        resource_mode: config.mode,
        moviehash: (request.identity != "off")
            .then(|| movie_hash(request.source, meta.len(), workers, cancel))
            .transpose()?,
        matches: Vec::new(),
        saved: None,
        cues: 0,
        message: String::new(),
    };
    check(cancel)?;
    let service = service::Service::new(request, cancel)?;
    report.matches = service.search(&report, request.identity == "require")?;
    check(cancel)?;
    if report.matches.is_empty() {
        report.message = format!(
            "No subtitle matches for {} in {}. Check the title, year and file identity.",
            report.title, report.language
        );
        if request.download.is_some() {
            return Err(report.message);
        }
    } else if let Some(download) = request.download {
        let selected = report
            .matches
            .iter()
            .find(|m| m.id == download.match_id)
            .ok_or("Selected subtitle is no longer in these matches. Search again.")?;
        let output = destination(request.source, selected, download)?;
        let data = service.download(selected, &output)?;
        check(cancel)?;
        // Reserve 12x the raw subtitle byte count (matching the 1/12 auto
        // response limit ratio in service.rs) for raw + UTF-8 + parsed cues.
        let _lease = BudgetLease::reserve(
            "subtitle cues",
            (data.len() as u64).saturating_mul(12),
            config.mode.is_yolo(),
        )?;
        let cues = parse_cues(&data, &selected.format)?;
        if !cues.iter().any(|c| c.start_ms < duration) {
            return Err("The selected subtitles begin after this video ends".into());
        }
        let unchanged = || {
            check(cancel)?;
            let now = fs::metadata(request.source).map_err(|e| e.to_string())?;
            if meta.len() != now.len() || meta.modified().ok() != now.modified().ok() {
                return Err("The video changed during subtitle lookup. Search again.".into());
            }
            Ok(())
        };
        unchanged()?;
        publish(&output, download.overwrite, unchanged, |file| {
            if download.embed {
                mp4::append_timed_text(
                    request.source,
                    file,
                    &cues,
                    iso_code(&selected.language)?,
                    &selected.language,
                    config.mode.is_yolo(),
                    &|| check(cancel),
                )
            } else {
                file.write_all(&data).map_err(|e| e.to_string())
            }
        })?;
        report.cues = cues.len();
        report.message = format!("Saved {} cues · {}", cues.len(), output.display());
        report.saved = Some(output);
    } else {
        report.message = format!(
            "{} subtitle match(es) for {} · {}",
            report.matches.len(),
            report.title,
            report.language
        );
    }
    Ok(report)
}

fn parse_cues(data: &[u8], format: &str) -> R<Vec<Cue>> {
    let text = std::str::from_utf8(data)
        .map_err(|_| "Subtitles require UTF-8 text")?
        .trim_start_matches('\u{feff}');
    if text.contains('\0') {
        return Err("Invalid subtitle text".into());
    }
    let mut cues = match format {
        "srt" => captions::parse_srt(text)?,
        "vtt" => captions::parse_vtt(text)?,
        "ass" | "ssa" => captions::parse_ass(text)?.to_cues(),
        "ttml" => captions::parse_ttml(text)?,
        _ => return Err("Unsupported subtitle format".into()),
    };
    // The saved sidecar keeps the original bytes. The preview and timed
    // text track need visible text, without renderer-specific directives.
    for cue in &mut cues {
        match format {
            "ass" | "ssa" => cue.text = cue.plain_text(),
            "srt" | "vtt" => cue.text = visible_text(&cue.text),
            _ => {}
        }
    }
    if cues.is_empty()
        || cues
            .iter()
            .any(|c| c.end_ms <= c.start_ms || c.text.trim().is_empty())
    {
        return Err("No valid timed subtitles or empty cue in the selected file".into());
    }
    Ok(cues)
}

fn visible_text(mut input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    while let Some((prefix, rest)) = input.split_once('<') {
        out.push_str(prefix);
        let end = rest.find(['<', '>']);
        if let Some(end) = end.filter(|&i| rest.as_bytes()[i] == b'>') {
            let tag = rest[..end].trim_matches('/');
            let name = tag
                .split([' ', '.'])
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if name == "br" {
                out.push('\n');
            } else if !matches!(
                name.as_str(),
                "i" | "u" | "b" | "font" | "v" | "c" | "lang" | "ruby" | "rt"
            ) && captions::parse_timecode(tag).is_none()
            {
                out.push('<');
                out.push_str(&rest[..=end]);
            }
            input = &rest[end + 1..];
        } else {
            out.push('<');
            input = rest;
        }
    }
    out.push_str(input);
    out.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", "\u{a0}")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Reopen the saved sidecar or the last timed-text track added to the
/// movie. Preview follows the persisted sample clock, including clear gaps.
pub fn preview_cues(path: &Path) -> R<Vec<Cue>> {
    let format = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(format.as_str(), "mp4" | "mov" | "m4v") {
        let data = fs::read(path).map_err(|e| e.to_string())?;
        return parse_cues(&data, &format);
    }
    let tracks = mp4::read_tracks_budgeted(path, memory_budget::effective_config().mode.is_yolo())?;
    let track = tracks
        .tracks()
        .iter()
        .rev()
        .find(|t| t.codec == "tx3g" && t.timescale == 1000)
        .ok_or("The saved subtitle track is missing")?;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut cues = Vec::new();
    let mut start = 0u64;
    for (i, &size) in track.sizes.iter().enumerate() {
        // RFC 4396 / 3GPP TS 26.245 tx3g sample payload starts with a 2-byte
        // big-endian u16 text byte length (0..=65,535), so a valid plain text
        // sample is 2..=65,537 bytes (u16::MAX + 2).
        if !(2..=u32::from(u16::MAX) + 2).contains(&size) {
            return Err("Invalid timed text sample size".into());
        }
        let sample = mp4::read_sample(&mut file, track, i)?;
        let len = u16::from_be_bytes([sample[0], sample[1]]) as usize;
        let text = sample
            .get(2..2 + len)
            .ok_or("Incomplete timed text sample")?;
        let end = start
            + u64::from(
                track
                    .sample_durations
                    .get(i)
                    .copied()
                    .unwrap_or(track.sample_delta),
            );
        if !text.is_empty() {
            cues.push(Cue::new(
                start,
                end,
                std::str::from_utf8(text).map_err(|e| e.to_string())?,
            ));
        }
        start = end;
    }
    Ok(cues)
}

fn destination(source: &Path, selected: &Match, download: Download<'_>) -> R<PathBuf> {
    let ext = if download.embed {
        let ext = source
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "mp4" | "m4v" | "mov") {
            return Err(
                "Embedding requires MP4, M4V or MOV. Choose a sidecar for this video.".into(),
            );
        }
        ext
    } else {
        selected.format.clone()
    };
    let output = download
        .output
        .map(Path::to_owned)
        .unwrap_or_else(|| source.with_extension(format!("{}.{}", selected.language, ext)));
    if !output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(&ext))
    {
        return Err(format!("Choose a .{ext} output path"));
    }
    if let Ok(info) = output.symlink_metadata() {
        if !info.is_file() || output.canonicalize().ok() == source.canonicalize().ok() {
            return Err("Output must be a separate regular file".into());
        }
        if !download.overwrite {
            return Err("Output already exists. Choose another name or allow replacement.".into());
        }
    }
    Ok(output)
}

// The destination is touched only by a single publish operation. hard_link
// supplies no-replace semantics even under a concurrent writer.
fn publish(
    output: &Path,
    overwrite: bool,
    check_ready: impl Fn() -> R<()>,
    write: impl FnOnce(&mut File) -> R<()>,
) -> R<()> {
    struct Stage(PathBuf);
    impl Drop for Stage {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let (path, file) = mp4::open_unique_scratch_file(output, "subtitle")?;
    let stage = Stage(path);
    let mut file = file;
    write(&mut file)?;
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    check_ready()?;
    if overwrite {
        fs::rename(&stage.0, output)
    } else {
        fs::hard_link(&stage.0, output)
    }
    .map_err(|e| format!("Cannot save subtitles to {}: {e}", output.display()))
}

#[cfg(test)]
mod tests;
