//! Subtitle language translation for an existing library.
//!
//! Translate the subtitle tracks already present in a movie, or an individual
//! SubRip / WebVTT subtitle file, into another language. The default engine
//! is an in-house deterministic dictionary substitution that runs entirely
//! offline on the CPU; an optional AI method reuses the configured provider
//! layer. Timing, formatting and non-translatable markup are preserved,
//! untranslated segments are flagged for review, and the result is either a
//! translated subtitle file or a new subtitle track appended to a copy of the
//! movie. The original file is never modified.
//!
//! Bilingual dictionaries and glossaries are plain JSON files in the data
//! home (`subtitle_translation/dictionary.json` and
//! `subtitle_translation/glossary.json`). They are seeded with a small
//! built-in vocabulary on first use and stay user-editable afterwards.
mod dictionary;
mod engine;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde_json::{json, Map, Value as V};

use crate::captions_engine::{self as captions, Cue};
use crate::media_pipeline::mp4;
use crate::memory_budget::{self, BudgetLease, ResourceMode};
use disc_library::subtitle_search::language_tag;

type R<T> = Result<T, String>;

pub const NAME: &str = "subtitle_translation";
pub const ACTIONS: [&str; 2] = ["inspect", "translate"];
pub const METHODS: [&str; 2] = ["dictionary", "ai"];
pub const FORMATS: [&str; 2] = ["srt", "vtt"];
pub const RESOURCE_MODES: [&str; 4] = ["auto", "standard", "performance", "yolo"];
pub const DEFAULT_SOURCE_LANGUAGE: &str = "auto";
pub const DEFAULT_TARGET_LANGUAGE: &str = "en";
pub const DEFAULT_FORMAT: &str = "srt";
pub const DEFAULT_METHOD: &str = "dictionary";

/// The longest phrase the deterministic engine matches across word tokens.
const MAX_PHRASE_WORDS: usize = 5;

#[derive(Clone, Debug)]
struct Request<'a> {
    action: &'a str,
    source: &'a Path,
    track: Option<String>,
    source_language: &'a str,
    target_language: &'a str,
    method: &'a str,
    dictionary_path: Option<&'a Path>,
    glossary_path: Option<&'a Path>,
    format: &'a str,
    output: Option<&'a Path>,
    embed: bool,
    overwrite: bool,
    workers: usize,
    resource_mode: &'a str,
}

fn optional_path<'a>(x: &'a V, key: &str) -> Option<&'a Path> {
    x[key]
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(Path::new)
}

fn optional_text<'a>(x: &'a V, key: &str) -> Option<&'a str> {
    x[key].as_str().map(str::trim).filter(|text| !text.is_empty())
}

fn parse_request(x: &V) -> R<Request<'_>> {
    let action = x["action"].as_str().map(str::trim).unwrap_or("translate");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Choose inspect or translate for the subtitle_translation action, got {action}"
        ));
    }
    let source = optional_text(x, "source").ok_or(
        "Choose a subtitle file or a movie whose subtitle track should be translated",
    )?;
    let source = Path::new(source);
    let meta = fs::metadata(source).map_err(|e| format!("Cannot open {source:?}: {e}"))?;
    if !meta.is_file() || meta.len() == 0 {
        return Err(format!("Choose a non-empty subtitle file or movie: {source:?}"));
    }
    // The embedded track travels as a number from the panel and the saved
    // settings and as a language code from the command line and RPC.
    let track = match x.get("track") {
        None | Some(V::Null) => None,
        Some(value) => {
            if let Some(text) = value.as_str() {
                let text = text.trim();
                if text.is_empty() {
                    None
                } else {
                    Some(text.to_owned())
                }
            } else if let Some(number) = value.as_u64() {
                Some(number.to_string())
            } else {
                return Err(
                    "The subtitle_translation track must be a track number or a language code"
                        .into(),
                );
            }
        }
    };
    let source_language =
        optional_text(x, "source_language").unwrap_or(DEFAULT_SOURCE_LANGUAGE);
    let target_language =
        optional_text(x, "target_language").unwrap_or(DEFAULT_TARGET_LANGUAGE);
    let method = optional_text(x, "method").unwrap_or(DEFAULT_METHOD);
    if !METHODS.contains(&method) {
        return Err(format!(
            "Choose dictionary or ai for the subtitle_translation method, got {method}"
        ));
    }
    let format = optional_text(x, "format").unwrap_or(DEFAULT_FORMAT);
    if !FORMATS.contains(&format) {
        return Err(format!(
            "Choose srt or vtt for the subtitle_translation format, got {format}"
        ));
    }
    let resource_mode = optional_text(x, "resource_mode").unwrap_or("auto");
    if resource_mode != "auto" && ResourceMode::parse_strict(resource_mode).is_none() {
        return Err(format!(
            "Choose auto, standard, performance or yolo for resource_mode, got {resource_mode}"
        ));
    }
    let workers = match x.get("workers") {
        None => 0,
        Some(value) => {
            if value.is_null() {
                0
            } else {
                value
                    .as_u64()
                    .ok_or("The subtitle_translation workers count must be an integer")?
                    as usize
            }
        }
    };
    let embed = match x.get("embed") {
        None | Some(V::Null) => false,
        Some(value) => value
            .as_bool()
            .ok_or("The subtitle_translation embed choice must be true or false")?,
    };
    let overwrite = match x.get("overwrite") {
        None | Some(V::Null) => false,
        Some(value) => value
            .as_bool()
            .ok_or("The subtitle_translation overwrite choice must be true or false")?,
    };
    if action == "translate" {
        let target = language_tag(target_language)
            .map_err(|e| format!("subtitle_translation: {e}"))?;
        if target == "auto" {
            return Err("Choose a target language; auto cannot be a translation target".into());
        }
        if !source_language.is_empty() && source_language != "auto" {
            let source_tag =
                language_tag(source_language).map_err(|e| format!("subtitle_translation: {e}"))?;
            if source_tag == target {
                return Err(
                    "The source and target languages are the same. Choose another target.".into(),
                );
            }
        }
        if embed {
            let extension = source
                .extension()
                .and_then(|extension| extension.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(extension.as_str(), "mp4" | "m4v" | "mov") {
                return Err(
                    "Embedding requires an MP4, M4V or MOV movie. Choose a sidecar instead."
                        .into(),
                );
            }
        }
    }
    Ok(Request {
        action,
        source,
        track,
        source_language,
        target_language,
        method,
        dictionary_path: optional_path(x, "dictionary_path"),
        glossary_path: optional_path(x, "glossary_path"),
        format,
        output: optional_path(x, "output"),
        embed,
        overwrite,
        workers,
        resource_mode,
    })
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        Err("Subtitle translation cancelled".into())
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The source: a subtitle file or the embedded text tracks of a movie
// ---------------------------------------------------------------------------

enum SourceKind {
    File,
    Movie,
}

#[derive(Clone)]
struct TrackInfo {
    /// Position among the movie's embedded text tracks.
    index: usize,
    language: String,
    codec: String,
    name: String,
    timescale: u32,
    cues: usize,
}

struct Loaded {
    kind: SourceKind,
    format: String,
    cues: Vec<Cue>,
    track: Option<TrackInfo>,
    tracks: Vec<TrackInfo>,
    bytes: u64,
}

fn is_text_track(track: &mp4::Mp4Track) -> bool {
    track.codec == "tx3g" || track.codec == "wvtt" || track.handler == *b"sbtl" || track.handler == *b"text"
}

fn track_language(language: &[u8; 3]) -> String {
    let text = String::from_utf8_lossy(language).trim().to_ascii_lowercase();
    if text.chars().all(|c| c.is_ascii_alphabetic()) && !text.is_empty() {
        text
    } else {
        "und".into()
    }
}

fn track_info(index: usize, track: &mp4::Mp4Track) -> TrackInfo {
    TrackInfo {
        index,
        language: track_language(&track.language),
        codec: track.codec.clone(),
        name: track.name.clone(),
        timescale: track.timescale,
        cues: track.sample_durations.len(),
    }
}

/// Convert media ticks from a track's `mdhd` timescale into milliseconds,
/// using 128-bit rounded arithmetic to preserve feature-length accuracy
/// without overflow or cumulative rounding drift.
fn ticks_to_ms(ticks: u64, timescale: u32) -> R<u64> {
    if timescale == 0 {
        return Err("The embedded subtitle track has a zero media timescale".into());
    }
    let scale = u128::from(timescale);
    let ms = (u128::from(ticks) * 1000 + scale / 2) / scale;
    u64::try_from(ms).map_err(|_| "Embedded subtitle timestamp exceeds supported range".into())
}

/// Read one embedded text track into cues, converting media ticks from each
/// track's `mdhd` timescale into milliseconds (RFC 4396 timed text samples
/// carry a big-endian u16 text byte length before the UTF-8 text).
fn read_embedded_cues(path: &Path, track: &mp4::Mp4Track) -> R<Vec<Cue>> {
    if track.timescale == 0 {
        return Err("The embedded subtitle track has a zero media timescale".into());
    }
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut cues = Vec::new();
    let mut start_ticks = 0u64;
    let delay_ms = track.start_delay_ms;
    for (index, &size) in track.sizes.iter().enumerate() {
        if !(2..=u32::from(u16::MAX) + 2).contains(&size) {
            return Err("Invalid timed text sample size".into());
        }
        let sample = mp4::read_sample(&mut file, track, index)?;
        let length = u16::from_be_bytes([sample[0], sample[1]]) as usize;
        let text = sample
            .get(2..2 + length)
            .ok_or("Incomplete timed text sample")?;
        let duration_ticks = u64::from(
            track
                .sample_durations
                .get(index)
                .copied()
                .unwrap_or(track.sample_delta),
        );
        let end_ticks = start_ticks
            .checked_add(duration_ticks)
            .ok_or("Embedded subtitle timeline overflows media ticks")?;
        if !text.is_empty() && end_ticks > track.media_start {
            let start_ms = delay_ms
                .checked_add(ticks_to_ms(
                    start_ticks.saturating_sub(track.media_start),
                    track.timescale,
                )?)
                .ok_or("Embedded subtitle timestamp exceeds supported range")?;
            let end_ms = delay_ms
                .checked_add(ticks_to_ms(
                    end_ticks.saturating_sub(track.media_start),
                    track.timescale,
                )?)
                .ok_or("Embedded subtitle timestamp exceeds supported range")?;
            let end_ms = if duration_ticks > 0 {
                end_ms.max(start_ms.saturating_add(1))
            } else {
                end_ms
            };
            cues.push(Cue::new(
                start_ms,
                end_ms,
                std::str::from_utf8(text).map_err(|e| e.to_string())?,
            ));
        }
        start_ticks = end_ticks;
    }
    Ok(cues)
}

/// Resolve the embedded track the request selects. A numeric selection is a
/// zero-based index among the movie's text tracks; anything else is matched
/// as a language tag against the track languages.
fn select_track(tracks: &[TrackInfo], selection: Option<&str>) -> R<usize> {
    if tracks.is_empty() {
        return Err("The movie has no embedded text subtitle tracks".into());
    }
    let selection = match selection {
        None if tracks.len() == 1 => return Ok(0),
        None => {
            let listed = tracks
                .iter()
                .map(|track| {
                    format!(
                        "{} ({} {})",
                        track.index, track.language, track.codec
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "The movie has several embedded subtitle tracks; choose one with track: {listed}"
            ));
        }
        Some(selection) => selection,
    };
    if let Ok(index) = selection.parse::<usize>() {
        return tracks
            .get(index)
            .map(|track| Ok(track.index))
            .unwrap_or_else(|| {
                Err(format!(
                    "There is no embedded subtitle track {index}; the movie has {} text track(s)",
                    tracks.len()
                ))
            });
    }
    let tag = language_tag(selection).map_err(|e| format!("subtitle_translation: {e}"))?;
    let base = tag.split('-').next().unwrap_or_default();
    let iso = disc_library::subtitle_search::iso_code(&tag)
        .ok()
        .map(|code| String::from_utf8_lossy(&code).into_owned());
    tracks
        .iter()
        .find(|track| {
            track.language == base
                || iso
                    .as_deref()
                    .is_some_and(|code| track.language == code)
        })
        .map(|track| track.index)
        .ok_or_else(|| {
            let listed = tracks
                .iter()
                .map(|track| format!("{} ({})", track.index, track.language))
                .collect::<Vec<_>>()
                .join(", ");
            format!("No embedded subtitle track speaks {tag}; the movie has: {listed}")
        })
}

fn load_source(request: &Request<'_>, yolo: bool) -> R<Loaded> {
    let extension = request
        .source
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = fs::metadata(request.source).map_err(|e| e.to_string())?.len();
    let (kind, format, cues, track, tracks) = match extension.as_str() {
        "srt" | "vtt" => {
            let data = fs::read(request.source).map_err(|e| e.to_string())?;
            let text = String::from_utf8(data).map_err(|e| format!("The subtitle is not UTF-8 text: {e}"))?;
            let cues = if extension == "srt" {
                captions::parse_srt(&text)?
            } else {
                captions::parse_vtt(&text)?
            };
            if cues.is_empty() {
                return Err("The subtitle file has no cues".into());
            }
            (SourceKind::File, extension, cues, None, Vec::new())
        }
        "mp4" | "m4v" | "mov" => {
            let budgeted = mp4::read_tracks_budgeted(request.source, yolo)?;
            let text_tracks: Vec<&mp4::Mp4Track> =
                budgeted.tracks().iter().filter(|track| is_text_track(track)).collect();
            let infos: Vec<TrackInfo> = text_tracks
                .iter()
                .enumerate()
                .map(|(index, track)| track_info(index, track))
                .collect();
            let selected = select_track(&infos, request.track.as_deref())?;
            let track = text_tracks[selected];
            let cues = read_embedded_cues(request.source, track)?;
            if cues.is_empty() {
                return Err("The embedded subtitle track has no samples".into());
            }
            let info = TrackInfo {
                cues: cues.len(),
                ..infos[selected].clone()
            };
            (
                SourceKind::Movie,
                track.codec.clone(),
                cues,
                Some(info),
                infos,
            )
        }
        _ => return Err(format!("Unsupported source {:?}: choose an SRT, VTT, MP4, M4V or MOV file", request.source)),
    };
    Ok(Loaded {
        kind,
        format,
        cues,
        track,
        tracks,
        bytes,
    })
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

pub fn operation(x: &V, cancel: &AtomicBool) -> R<V> {
    let request = parse_request(x)?;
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
    let yolo = config.mode.is_yolo();
    let loaded = load_source(&request, yolo)?;
    check(cancel)?;
    let _lease = BudgetLease::reserve(
        "subtitle translation",
        loaded
            .cues
            .iter()
            .map(|cue| cue.text.len() as u64)
            .sum::<u64>()
            .saturating_mul(12)
            .max(4096),
        yolo,
    )?;

    let dictionary_path = request
        .dictionary_path
        .map(Path::to_owned)
        .unwrap_or_else(|| crate::queue::home().join(NAME).join("dictionary.json"));
    let glossary_path = request
        .glossary_path
        .map(Path::to_owned)
        .unwrap_or_else(|| crate::queue::home().join(NAME).join("glossary.json"));
    // Only the default locations are seeded (dictionary with built-ins,
    // glossary as an empty document); a user-specified dictionary or glossary
    // path must already exist.
    let dictionaries = dictionary::load_all(
        &dictionary_path,
        &glossary_path,
        request.dictionary_path.is_none(),
        request.glossary_path.is_none(),
    )?;
    check(cancel)?;

    if request.action == "inspect" {
        return inspect(&request, &loaded, &dictionaries, workers);
    }

    let target = language_tag(request.target_language)
        .map_err(|e| format!("subtitle_translation: {e}"))?;
    let source_language = if request.source_language == "auto" || request.source_language.is_empty()
    {
        let guess = engine::guess_language(&loaded.cues, &dictionaries.entries);
        if guess == "und" {
            return Err(
                "Could not detect the source language from the subtitle text. Set \
                 source_language explicitly or extend the dictionary."
                    .into(),
            );
        }
        guess
    } else {
        language_tag(request.source_language).map_err(|e| format!("subtitle_translation: {e}"))?
    };
    if source_language == target {
        return Err(
            "The source and target languages are the same. Choose another target.".into(),
        );
    }

    let output = destination(&request, &target)?;

    let (translated, pair_entries) = if request.method == "ai" {
        let mut results = ai::translate_cues(
            &loaded.cues,
            &source_language,
            &target,
            &dictionaries.glossary,
            cancel,
        )?;
        for (index, result) in results.iter_mut().enumerate() {
            if ai::markup_drift(&loaded.cues[index].text, &result.text) {
                result.flagged = true;
                result.reason = "markup_changed".into();
            } else if result.text.trim() == loaded.cues[index].text.trim() {
                result.flagged = true;
                result.reason = "unchanged".into();
                result.translated_words = 0;
            } else if !result.text.trim().is_empty() {
                result.translated_words = engine::tokenize(&result.text)
                    .into_iter()
                    .filter(|token| {
                        matches!(token, engine::Token::Word(w) if w.chars().any(|c| c.is_alphabetic()))
                    })
                    .count()
                    .max(1);
            }
        }
        (results, None)
    } else {
        if dictionaries.entries.is_empty() && dictionaries.glossary.is_empty() {
            return Err(format!(
                "The dictionaries carry no {} entries. Edit {} or extend the \
                 vocabulary.",
                format!("{source_language} to {target}"),
                dictionary_path.display()
            ));
        }
        let lexicon = engine::Lexicon::build(
            &dictionaries.entries,
            &dictionaries.glossary,
            &source_language,
            &target,
        );
        let pair_count = lexicon.len();
        (
            dictionary_result(&loaded.cues, &lexicon, workers, cancel)?,
            Some(pair_count),
        )
    };

    check(cancel)?;
    let flags = translated
        .iter()
        .enumerate()
        .filter_map(|(index, result)| {
            if result.flagged {
                Some(json!({
                    "index": index,
                    "start_ms": loaded.cues[index].start_ms,
                    "end_ms": loaded.cues[index].end_ms,
                    "original": loaded.cues[index].text,
                    "translated": result.text,
                    "untranslated": result.untranslated,
                    "reason": result.reason,
                }))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let fully_translated = translated
        .iter()
        .filter(|result| !result.flagged)
        .count();
    let translated_words: usize = translated.iter().map(|result| result.translated_words).sum();
    let untranslated_words: usize = translated.iter().map(|result| result.untranslated.len()).sum();
    let supported_languages = dictionaries.supported_languages();
    let supported_pairs = dictionaries.supported_pairs();
    let no_words_translated = if request.method == "dictionary" {
        translated_words == 0 && (pair_entries == Some(0) || untranslated_words > 0)
    } else {
        translated_words == 0 && !loaded.cues.is_empty()
    };

    let output_cues: Vec<Cue> = translated
        .iter()
        .enumerate()
        .map(|(index, result)| {
            let mut cue = loaded.cues[index].clone();
            cue.text = result.text.clone();
            cue
        })
        .collect();

    publish(&request, &loaded, &output, &output_cues, &target, yolo, cancel)?;

    let languages_label = if supported_languages.is_empty() {
        "none".to_string()
    } else {
        supported_languages.join(", ")
    };
    let warning = if !no_words_translated {
        None
    } else if request.method == "dictionary" && pair_entries == Some(0) {
        Some(format!(
            "No words could be translated from {source_language} to {target}: the loaded \
             dictionary and glossary have no {source_language}->{target} entries (supported \
             languages: {languages_label}). All cues were kept verbatim and flagged for review; \
             add entries to {} or {}, or use method \"ai\".",
            dictionary_path.display(),
            glossary_path.display()
        ))
    } else if request.method == "dictionary" {
        Some(format!(
            "No words could be translated from {source_language} to {target}: none of the \
             subtitle words matched the {} loaded {source_language}->{target} dictionary/glossary \
             entries (supported languages: {languages_label}). All cues with words were kept \
             verbatim and flagged for review; extend {} or {}, or use method \"ai\".",
            pair_entries.unwrap_or(0),
            dictionary_path.display(),
            glossary_path.display()
        ))
    } else {
        Some(format!(
            "No words could be translated from {source_language} to {target} with the AI \
             provider; all cues remained unchanged or empty and were flagged for review."
        ))
    };

    let message = if let Some(ref warn) = warning {
        format!("{warn} · saved to {}", output.display())
    } else {
        format!(
            "Translated {} cues {source_language} to {target} with the {} method · {} fully \
             translated · {} flagged · saved to {}",
            output_cues.len(),
            request.method,
            fully_translated,
            flags.len(),
            output.display()
        )
    };
    Ok(json!({
        "operation": NAME,
        "action": request.action,
        "kind": if matches!(loaded.kind, SourceKind::Movie) { "movie" } else { "file" },
        "source": request.source.display().to_string(),
        "source_language": source_language,
        "target_language": target,
        "method": request.method,
        "format": if request.embed { loaded.format.clone() } else { request.format.to_string() },
        "output": output.display().to_string(),
        "embedded": request.embed,
        "track": loaded.track.as_ref().map(|info| json!({
            "index": info.index,
            "language": info.language,
            "codec": info.codec,
            "timescale": info.timescale,
            "cues": info.cues,
        })),
        "cues": output_cues.len(),
        "translated": fully_translated,
        "translated_words": translated_words,
        "no_words_translated": no_words_translated,
        "pair_entries": pair_entries,
        "supported_languages": supported_languages,
        "supported_pairs": supported_pairs,
        "warning": warning,
        "flagged": flags.len(),
        "workers": workers,
        "resource_mode": config.mode.key(),
        "dictionary": dictionaries.dictionary_summary(),
        "glossary": dictionaries.glossary_summary(),
        "provider": if request.method == "ai" {
            ai::last_provider()
        } else {
            V::Null
        },
        "flagged_segments": flags,
        "message": message,
    }))
}

struct CueTranslation {
    text: String,
    untranslated: Vec<String>,
    translated_words: usize,
    reason: String,
    flagged: bool,
}

fn dictionary_result(
    cues: &[Cue],
    lexicon: &engine::Lexicon,
    workers: usize,
    cancel: &AtomicBool,
) -> R<Vec<CueTranslation>> {
    let no_pair_entries = lexicon.is_empty();
    let results = parallel_map(cues.len(), workers, cancel, |index| {
        let result = engine::translate_cue(&cues[index].text, lexicon);
        let reason = if !result.flagged {
            ""
        } else if no_pair_entries {
            "no_dictionary_entries"
        } else {
            "untranslated_words"
        };
        Ok(CueTranslation {
            text: result.text,
            untranslated: result.untranslated,
            translated_words: result.translated_words,
            reason: reason.into(),
            flagged: result.flagged,
        })
    })?;
    Ok(results)
}

fn inspect(
    request: &Request<'_>,
    loaded: &Loaded,
    dictionaries: &dictionary::Dictionaries,
    workers: usize,
) -> R<V> {
    let entries = &dictionaries.entries;
    let glossary = &dictionaries.glossary;
    let guess = engine::guess_language(&loaded.cues, entries);
    let supported_languages = dictionaries.supported_languages();
    let supported_pairs = dictionaries.supported_pairs();
    let languages_label = supported_languages.join(", ");
    let mut result = json!({
        "operation": NAME,
        "action": "inspect",
        "kind": if matches!(loaded.kind, SourceKind::Movie) { "movie" } else { "file" },
        "source": request.source.display().to_string(),
        "format": loaded.format,
        "cues": loaded.cues.len(),
        "bytes": loaded.bytes,
        "language_guess": guess,
        "workers": workers,
        "dictionary": dictionaries.dictionary_summary(),
        "glossary": dictionaries.glossary_summary(),
        "glossary_entries": glossary.len(),
        "languages": dictionaries.language_count(),
        "supported_languages": supported_languages,
        "supported_pairs": supported_pairs,
    });
    if matches!(loaded.kind, SourceKind::Movie) {
        let tracks: Vec<V> = loaded
            .tracks
            .iter()
            .map(|info| {
                json!({
                    "index": info.index,
                    "language": info.language,
                    "codec": info.codec,
                    "name": info.name,
                    "timescale": info.timescale,
                    "cues": info.cues,
                    "selected": loaded.track.as_ref().is_some_and(|selected| selected.index == info.index),
                })
            })
            .collect();
        result["tracks"] = V::Array(tracks);
    }
    let message = if matches!(loaded.kind, SourceKind::Movie) {
        format!(
            "{} embedded subtitle track(s) in {}; the dictionary carries {} entries across {} languages ({})",
            loaded.tracks.len(),
            request.source.display(),
            entries.len(),
            dictionaries.language_count(),
            languages_label
        )
    } else {
        format!(
            "{} {} cue(s), best language guess {}; the dictionary carries {} entries across {} languages ({})",
            loaded.cues.len(),
            loaded.format,
            guess,
            entries.len(),
            dictionaries.language_count(),
            languages_label
        )
    };
    result["message"] = json!(message);
    Ok(result)
}

// ---------------------------------------------------------------------------
// Output destinations and publication
// ---------------------------------------------------------------------------

/// Resolve a path to a canonical form for alias detection. When the leaf does
/// not exist yet, canonicalize its existing parent directory and reattach the
/// file name so symlinked ancestors and relative segments still resolve.
fn canonical_path_for_alias(path: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = fs::canonicalize(path) {
        return Some(canonical);
    }
    let name = path.file_name()?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::canonicalize(parent).ok().map(|dir| dir.join(name))
}

/// True when `output` points to the same underlying file as `source` via a
/// lexical match, relative path, symbolic link, symlinked ancestor, or hard
/// link.
fn paths_alias_same_file(source: &Path, output: &Path) -> bool {
    if source == output {
        return true;
    }
    if disc_os_ffi::fs::same_file_identity(source, output) {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (fs::symlink_metadata(source), fs::symlink_metadata(output)) {
            if a.dev() == b.dev() && a.ino() == b.ino() {
                return true;
            }
        }
    }
    matches!(
        (
            canonical_path_for_alias(source),
            canonical_path_for_alias(output),
        ),
        (Some(a), Some(b)) if a == b
    )
}

fn ensure_distinct_output(source: &Path, output: &Path) -> R<()> {
    if paths_alias_same_file(source, output) {
        return Err(
            "The output would overwrite the source. Choose a different output path.".into(),
        );
    }
    Ok(())
}

fn destination(request: &Request<'_>, target: &str) -> R<PathBuf> {
    let output = if let Some(output) = request.output {
        output.to_owned()
    } else {
        let stem = request
            .source
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or("The source path has no usable file name")?;
        let parent = request
            .source
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_owned);
        let extension = if request.embed {
            request
                .source
                .extension()
                .and_then(|extension| extension.to_str())
                .unwrap_or("mp4")
                .to_ascii_lowercase()
        } else {
            request.format.to_string()
        };
        parent.join(format!("{stem}.{target}.{extension}"))
    };
    ensure_distinct_output(request.source, &output)?;
    Ok(output)
}

/// The destination is touched only by a single publish operation. hard_link
/// supplies no-replace semantics even under a concurrent writer.
fn publish(
    request: &Request<'_>,
    loaded: &Loaded,
    output: &Path,
    cues: &[Cue],
    target: &str,
    yolo: bool,
    cancel: &AtomicBool,
) -> R<()> {
    ensure_distinct_output(request.source, output)?;
    struct Stage(PathBuf);
    impl Drop for Stage {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let (path, mut file) = mp4::open_unique_scratch_file(output, "subtitle-translation")?;
    let stage = Stage(path);
    if request.embed {
        mp4::append_timed_text(
            request.source,
            &mut file,
            cues,
            disc_library::subtitle_search::iso_code(target)
                .map_err(|e| format!("subtitle_translation: {e}"))?,
            target,
            yolo,
            &|| check(cancel),
        )?;
    } else {
        let data = if request.format == "vtt" {
            captions::write_vtt(cues)
        } else {
            captions::write_srt(cues)
        };
        file.write_all(data.as_bytes())
            .map_err(|e| format!("Cannot write the translated subtitle: {e}"))?;
    }
    file.sync_all().map_err(|e| e.to_string())?;
    drop(file);
    check(cancel)?;
    let unchanged = || {
        let now = fs::metadata(request.source).map_err(|e| e.to_string())?;
        if loaded.bytes != now.len() {
            return Err("The source changed during translation. Run it again.".to_string());
        }
        Ok(())
    };
    unchanged()?;
    ensure_distinct_output(request.source, output)?;
    if request.overwrite {
        fs::rename(&stage.0, output)
    } else {
        fs::hard_link(&stage.0, output)
    }
    .map_err(|e| format!("Cannot save the translated subtitle to {}: {e}", output.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Parallelism: the default is one worker per CPU core
// ---------------------------------------------------------------------------

fn parallel_map<T, F>(len: usize, workers: usize, cancel: &AtomicBool, work: F) -> R<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> R<T> + Sync,
{
    let mut slots: Vec<Option<T>> = Vec::with_capacity(len);
    slots.resize_with(len, || None);
    let results = Mutex::new(slots);
    let worker_count = workers.max(1);
    let chunk = len.div_ceil(worker_count).max(1);
    // Share the work function by reference; F: Sync makes the borrow Send.
    let work = &work;
    std::thread::scope(|scope| -> R<()> {
        let mut handles = Vec::new();
        for start in (0..len).step_by(chunk) {
            let end = (start + chunk).min(len);
            let results = &results;
            handles.push(scope.spawn(move || -> R<()> {
                for index in start..end {
                    if cancel.load(Ordering::Acquire) {
                        return Err("Subtitle translation cancelled".to_string());
                    }
                    results
                        .lock()
                        .map_err(|e| e.to_string())?[index] = Some(work(index)?);
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "A subtitle translation worker panicked".to_string())??;
        }
        Ok(())
    })?;
    results
        .into_inner()
        .map_err(|_| "The subtitle translation results lock is poisoned".to_string())?
        .into_iter()
        .map(|slot| slot.ok_or("The subtitle translation lost a cue".to_string()))
        .collect()
}

// ---------------------------------------------------------------------------
// Saved settings validation (`--settings-set subtitle_translation=...`)
// ---------------------------------------------------------------------------

fn text_choice(key: &str, value: &V, choices: &[&str]) -> R<()> {
    let text = value
        .as_str()
        .ok_or_else(|| format!("subtitle_translation.{key} must be text"))?;
    if !choices.contains(&text) {
        return Err(format!(
            "Unknown subtitle_translation.{key} {text}; choose {}",
            choices.join(", ")
        ));
    }
    Ok(())
}

pub fn validate_defaults(values: &Map<String, V>) -> R<()> {
    for (key, value) in values {
        match key.as_str() {
            "action" => text_choice(key, value, &ACTIONS)?,
            "source" => {
                if !value.as_str().is_some_and(|text| !text.trim().is_empty()) {
                    return Err(format!("subtitle_translation.{key} must be a non-empty path"));
                }
            }
            "output" | "dictionary_path" | "glossary_path" => {
                // An empty path selects the automatic destination and the
                // built-in dictionaries, so only a non-string is refused.
                if !value.is_string() {
                    return Err(format!("subtitle_translation.{key} must be a path"));
                }
            }
            "track" => {
                let numeric = value.as_u64().is_some();
                let text = value.as_str().is_some_and(|text| !text.trim().is_empty());
                if !numeric && !text {
                    return Err(
                        "subtitle_translation.track must be a track number or a language code"
                            .into(),
                    );
                }
            }
            "source_language" | "target_language" => {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("subtitle_translation.{key} must be text"))?;
                if key == "target_language" || (text != "auto" && !text.trim().is_empty()) {
                    language_tag(text).map_err(|e| format!("subtitle_translation: {e}"))?;
                }
            }
            "method" => text_choice(key, value, &METHODS)?,
            "format" => text_choice(key, value, &FORMATS)?,
            "resource_mode" => text_choice(key, value, &RESOURCE_MODES)?,
            "embed" | "overwrite" => {
                if !value.is_boolean() {
                    return Err(format!("subtitle_translation.{key} must be true or false"));
                }
            }
            "workers" => {
                if !value.is_u64() {
                    return Err(
                        "subtitle_translation.workers must be a non-negative integer".into(),
                    );
                }
            }
            other => {
                return Err(format!("Unknown subtitle_translation setting {other}"));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The optional AI method through the configured provider layer
// ---------------------------------------------------------------------------

mod ai {
    use super::*;

    static PROVIDER: Mutex<Option<String>> = Mutex::new(None);

    pub(crate) fn last_provider() -> V {
        PROVIDER
            .lock()
            .map(|guard| guard.clone().map(V::String).unwrap_or(V::Null))
            .unwrap_or(V::Null)
    }

    fn set_provider(id: &str) {
        if let Ok(mut guard) = PROVIDER.lock() {
            *guard = Some(id.to_string());
        }
    }

    /// Translate every cue with one configured AI peer. The reply is parsed
    /// strictly: exactly one `index|text` line per cue, in order.
    pub fn translate_cues(
        cues: &[Cue],
        source: &str,
        target: &str,
        glossary: &[super::dictionary::Entry],
        cancel: &AtomicBool,
    ) -> R<Vec<CueTranslation>> {
        let path = crate::ai_providers::config_path(&crate::queue::home());
        let registry = crate::ai_providers::Registry::read(&path)
            .map_err(|e| format!("subtitle_translation: ai: {e}"))?;
        let selection = registry.select(crate::ai_providers::Capability::Text);
        let provider = selection
            .provider_id()
            .ok_or_else(|| match &selection {
                crate::ai_providers::Selection::Unavailable { note, .. } => {
                    format!("subtitle_translation: ai: {note}")
                }
                _ => "subtitle_translation: ai: no provider answered".to_string(),
            })?;
        let mut context = format!(
            "Translate each numbered subtitle cue from {source} to {target}. \
             Return exactly one line per cue in the form <index>|<translated text>. \
             Keep every markup tag such as <i>, </i> and <font color=\"red\"> exactly where \
             it appears and translate only the words between the tags. Do not add, drop or \
             renumber cues.\n\n"
        );
        let terms: Vec<String> = glossary
            .iter()
            .filter(|entry| {
                engine::base_language(&entry.source_language) == engine::base_language(source)
                    && engine::base_language(&entry.target_language) == engine::base_language(target)
            })
            .map(|entry| format!("\"{}\" -> \"{}\"", entry.source, entry.target))
            .collect();
        if !terms.is_empty() {
            context.push_str("Apply this glossary exactly:\n");
            for term in &terms {
                context.push_str("- ");
                context.push_str(term);
                context.push('\n');
            }
            context.push('\n');
        }
        for (index, cue) in cues.iter().enumerate() {
            let flat = cue.text.replace('\n', " ").replace('\r', " ");
            context.push_str(&format!("{index}|{flat}\n"));
        }
        let goal = format!("Translate subtitle cues from {source} to {target}");
        let reply =
            crate::ai_providers::answer_cancellable(&registry, Some(&path), &goal, &context, None, cancel)?;
        set_provider(provider);
        parse_reply(&reply, cues.len())
            .map_err(|e| format!("subtitle_translation: ai: {e}"))
    }

    fn parse_reply(reply: &str, count: usize) -> R<Vec<CueTranslation>> {
        let mut texts: Vec<Option<String>> = vec![None; count];
        for line in reply.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (head, text) = line
                .split_once('|')
                .ok_or_else(|| format!("The AI reply line {line:?} is not <index>|<text>"))?;
            let index: usize = head
                .trim()
                .parse()
                .map_err(|_| format!("The AI reply index {head:?} is not a number"))?;
            if index >= count {
                return Err(format!(
                    "The AI reply has a cue {index} beyond the {} cue(s) sent",
                    count
                ));
            }
            if texts[index].is_some() {
                return Err(format!("The AI reply repeats cue {index}"));
            }
            texts[index] = Some(text.trim().to_string());
        }
        texts
            .into_iter()
            .enumerate()
            .map(|(index, slot)| {
                let text = slot.ok_or_else(|| format!("The AI reply is missing cue {index}"))?;
                let (flagged, reason) = if text.trim().is_empty() {
                    (true, "empty_reply")
                } else {
                    (false, "")
                };
                Ok(CueTranslation {
                    text,
                    untranslated: Vec::new(),
                    translated_words: 0,
                    reason: reason.into(),
                    flagged,
                })
            })
            .collect()
    }

    /// True when the AI dropped or reordered markup relative to the source.
    pub fn markup_drift(original: &str, translated: &str) -> bool {
        let tags = |text: &str| -> Vec<String> {
            let mut found = Vec::new();
            let mut rest = text;
            while let Some(start) = rest.find('<') {
                let after = &rest[start..];
                match after.find('>') {
                    Some(end) => {
                        found.push(after[..=end].to_string());
                        rest = &after[end + 1..];
                    }
                    None => break,
                }
            }
            found
        };
        tags(original) != tags(translated)
    }
}
