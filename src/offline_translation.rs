//! Offline text translation engine and operation surface.
//!
//! Runs purely in-house in Rust with zero network calls and zero third-party
//! runtime dependencies. Provides Unicode-aware sentence segmentation,
//! automatic language and script detection, reusable local translation models
//! and dictionaries (JSON packs with optional pure-Rust neural seq2seq weights,
//! TSV/CSV glossaries, TMX translation memories, Gettext PO catalogs, Moses
//! phrase tables, and StarDict dictionaries), bounded memory accounting under
//! R16, and multicore CPU batch translation under R4.

pub mod engine;
pub mod language;
pub mod lexicon;
pub mod model;
pub mod segment;

use crate::memory_budget::{self, BudgetConfig, BudgetLease, ResourceMode};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use engine::{translate_batch, translate_document, TranslateOptions};
use language::{base_language, detect_language, language_display_name, normalize_language_tag};
use lexicon::{builtin_entry_count, BUILTIN_LANGUAGES};
use model::{
    cached_model_summaries, clear_model_cache, discover_model_files, effective_model_cap,
    load_pack_cached, parse_csv_row, parse_pack_file, TranslationPack,
};
use segment::segment_sentences;

pub const NAME: &str = "offline_translation";
pub const DEFAULT_SOURCE_LANGUAGE: &str = "auto";
pub const DEFAULT_TARGET_LANGUAGE: &str = "en";
pub const DEFAULT_FORMAT: &str = "auto";
pub const DEFAULT_BEAM_WIDTH: u64 = 4;
pub const DEFAULT_TM_THRESHOLD: f64 = 0.85;
pub const DEFAULT_RESOURCE_MODE: &str = "auto";

const ALLOWED_FIELDS: &[&str] = &[
    "action",
    "text",
    "texts",
    "source",
    "output",
    "source_language",
    "target_language",
    "format",
    "model_dir",
    "model_paths",
    "glossary_path",
    "glossary",
    "preserve_formatting",
    "use_pivot",
    "beam_width",
    "tm_threshold",
    "max_input_bytes",
    "max_model_bytes",
    "workers",
    "resource_mode",
    "overwrite",
    "clear_cache",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Translate,
    Batch,
    Segment,
    Detect,
    Models,
    Inspect,
}

impl Action {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "" | "translate" => Ok(Self::Translate),
            "batch" => Ok(Self::Batch),
            "segment" => Ok(Self::Segment),
            "detect" => Ok(Self::Detect),
            "models" => Ok(Self::Models),
            "inspect" => Ok(Self::Inspect),
            other => Err(format!(
                "Unknown offline_translation action {other:?}; use translate, batch, segment, detect, models, or inspect"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Translate => "translate",
            Self::Batch => "batch",
            Self::Segment => "segment",
            Self::Detect => "detect",
            Self::Models => "models",
            Self::Inspect => "inspect",
        }
    }
}

/// Validate saved default settings for the `offline_translation.*` namespace.
pub fn validate_defaults(values: &Map<String, Value>) -> Result<(), String> {
    for (key, val) in values {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("offline_translation: unknown default field {key:?}"));
        }
        match key.as_str() {
            "source_language" => {
                if let Some(s) = val.as_str() {
                    if !s.trim().is_empty() {
                        normalize_language_tag(s, true)?;
                    }
                } else if !val.is_null() {
                    return Err("source_language must be a language tag or \"auto\"".into());
                }
            }
            "target_language" => {
                if let Some(s) = val.as_str() {
                    if !s.trim().is_empty() {
                        normalize_language_tag(s, false)?;
                    }
                } else if !val.is_null() {
                    return Err("target_language must be a BCP-47 language code".into());
                }
            }
            "format" => {
                let s = val.as_str().ok_or("format must be text")?;
                if !matches!(s, "auto" | "text" | "json" | "jsonl" | "tsv" | "csv") {
                    return Err(format!("Invalid offline_translation format {s:?}"));
                }
            }
            "beam_width" => {
                let n = val.as_u64().ok_or("beam_width must be a positive integer")?;
                if !(1..=32).contains(&n) {
                    return Err("beam_width must be between 1 and 32".into());
                }
            }
            "tm_threshold" => {
                let v = val.as_f64().ok_or("tm_threshold must be a number")?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err("tm_threshold must be between 0.0 and 1.0".into());
                }
            }
            "resource_mode" => {
                let s = val.as_str().ok_or("resource_mode must be text")?;
                if s != "auto" && ResourceMode::parse_strict(s).is_none() {
                    return Err(format!("Invalid resource_mode {s:?}"));
                }
            }
            "workers" | "max_input_bytes" | "max_model_bytes" => {
                if !val.is_null() && val.as_u64().is_none() {
                    return Err(format!("{key} must be a non-negative integer"));
                }
            }
            "preserve_formatting" | "use_pivot" | "overwrite" | "clear_cache" => {
                if !val.is_null() && !val.is_boolean() {
                    return Err(format!("{key} must be a boolean"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Primary unified entry point for CLI (`--offline-translation`), served JSON-RPC/MCP,
/// and the desktop Operations tab.
pub fn operation(input: &Value, cancel: &AtomicBool) -> Result<Value, String> {
    let map = input
        .as_object()
        .ok_or("offline_translation: expected a JSON object")?;
    for key in map.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("offline_translation: unknown field {key:?}"));
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }

    let action = Action::parse(map.get("action").and_then(Value::as_str).unwrap_or("translate"))?;
    let resource_mode_raw = map
        .get("resource_mode")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_RESOURCE_MODE);
    let _local_budget_guard = if resource_mode_raw == "auto" {
        None
    } else {
        let mode = ResourceMode::parse_strict(resource_mode_raw)
            .ok_or_else(|| format!("Invalid resource_mode {resource_mode_raw:?}"))?;
        let mut cfg: BudgetConfig = memory_budget::shared_config();
        cfg.mode = mode;
        Some(memory_budget::enter_local_config(cfg))
    };
    let active_mode = memory_budget::shared_mode();
    let yolo = active_mode.is_yolo();

    let source_language = normalize_language_tag(
        map.get("source_language")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_SOURCE_LANGUAGE),
        true,
    )?;
    let target_language = normalize_language_tag(
        map.get("target_language")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_TARGET_LANGUAGE),
        false,
    )?;

    let format = map
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_FORMAT);
    if !matches!(format, "auto" | "text" | "json" | "jsonl" | "tsv" | "csv") {
        return Err(format!(
            "Invalid format {format:?}; use auto, text, json, jsonl, tsv, or csv"
        ));
    }

    let preserve_formatting = map
        .get("preserve_formatting")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let use_pivot = map
        .get("use_pivot")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let beam_width = match map.get("beam_width") {
        None | Some(Value::Null) => DEFAULT_BEAM_WIDTH as usize,
        Some(v) => {
            let n = v.as_u64().ok_or("beam_width must be a positive integer")?;
            if !(1..=32).contains(&n) {
                return Err("beam_width must be between 1 and 32".into());
            }
            n as usize
        }
    };
    let tm_threshold = match map.get("tm_threshold") {
        None | Some(Value::Null) => DEFAULT_TM_THRESHOLD,
        Some(v) => {
            let f = v.as_f64().ok_or("tm_threshold must be a number")?;
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err("tm_threshold must be between 0.0 and 1.0".into());
            }
            f
        }
    };
    let workers = match map.get("workers") {
        None | Some(Value::Null) => 0usize,
        Some(v) => v.as_u64().ok_or("workers must be a non-negative integer")? as usize,
    };
    let max_input_bytes = match map.get("max_input_bytes") {
        None | Some(Value::Null) => 0u64,
        Some(v) => v
            .as_u64()
            .ok_or("max_input_bytes must be a non-negative integer")?,
    };
    let max_model_bytes = match map.get("max_model_bytes") {
        None | Some(Value::Null) => 0u64,
        Some(v) => v
            .as_u64()
            .ok_or("max_model_bytes must be a non-negative integer")?,
    };
    let overwrite = map
        .get("overwrite")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let clear_cache = map
        .get("clear_cache")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let model_dir = opt_path(map, "model_dir")?;
    let model_paths = opt_path_list(map, "model_paths")?;
    let glossary_path = opt_path(map, "glossary_path")?;
    let inline_glossary = parse_inline_glossary(map.get("glossary"))?;
    let source_path = opt_path(map, "source")?;
    let output_path = opt_path(map, "output")?;

    let input_cap = effective_input_cap(max_input_bytes, yolo);

    match action {
        Action::Models => {
            let (evicted_count, evicted_bytes) = if clear_cache {
                clear_model_cache()
            } else {
                (0, 0)
            };
            let mut discovered = Vec::new();
            let mut candidate_files: Vec<PathBuf> = Vec::new();
            if let Some(dir) = &model_dir {
                candidate_files.extend(discover_model_files(dir)?);
            }
            candidate_files.extend(model_paths.iter().cloned());
            if let Some(gp) = &glossary_path {
                candidate_files.push(gp.clone());
            }
            candidate_files.sort();
            candidate_files.dedup();

            let mut load_errors = Vec::new();
            for path in &candidate_files {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                match load_pack_cached(
                    path,
                    (source_language != "auto").then_some(source_language.as_str()),
                    Some(target_language.as_str()),
                    max_model_bytes,
                    yolo,
                ) {
                    Ok(pack) => discovered.push(pack.summary()),
                    Err(err) => load_errors.push(json!({
                        "path": path.to_string_lossy(),
                        "error": err,
                    })),
                }
            }
            let (cached, resident_bytes) = cached_model_summaries();
            let builtin_languages: Vec<Value> = BUILTIN_LANGUAGES
                .iter()
                .map(|&code| {
                    json!({
                        "code": code,
                        "name": language_display_name(code),
                        "builtin_entries": if code == "en" {
                            BUILTIN_LANGUAGES.iter().filter(|&&c| c != "en").map(|c| builtin_entry_count(c)).sum()
                        } else {
                            builtin_entry_count(code)
                        },
                    })
                })
                .collect();
            Ok(json!({
                "operation": NAME,
                "action": action.as_str(),
                "offline_only": true,
                "resource_mode": active_mode.key(),
                "model_budget_bytes": effective_model_cap(max_model_bytes, yolo),
                "cleared_cache": clear_cache,
                "evicted_models": evicted_count,
                "evicted_bytes": evicted_bytes,
                "builtin_languages": builtin_languages,
                "discovered_models": discovered,
                "cached_models": cached,
                "resident_cache_bytes": resident_bytes,
                "load_errors": load_errors,
            }))
        }

        Action::Inspect => {
            if let Some(src) = &source_path {
                let meta = fs::metadata(src)
                    .map_err(|e| format!("Inspect {}: {e}", src.display()))?;
                if !meta.is_file() {
                    return Err(format!("Path is not a regular file: {}", src.display()));
                }
                let file_bytes = meta.len();
                if model::is_supported_model_extension(src) {
                    let cap = effective_model_cap(max_model_bytes, yolo);
                    if let Ok(pack) = parse_pack_file(
                        src,
                        (source_language != "auto").then_some(source_language.as_str()),
                        Some(target_language.as_str()),
                        cap,
                        yolo,
                    ) {
                        return Ok(json!({
                            "operation": NAME,
                            "action": action.as_str(),
                            "offline_only": true,
                            "kind": "translation_model",
                            "resource_mode": active_mode.key(),
                            "model": pack.summary(),
                        }));
                    }
                }
                let text = read_bounded_text_file(src, input_cap, yolo)?;
                let det = detect_language(&text);
                let sentences = segment_sentences(&text, preserve_formatting);
                return Ok(json!({
                    "operation": NAME,
                    "action": action.as_str(),
                    "offline_only": true,
                    "kind": "text_document",
                    "source": src.to_string_lossy(),
                    "bytes": file_bytes,
                    "char_count": text.chars().count(),
                    "line_count": text.lines().count(),
                    "sentence_count": sentences.len(),
                    "detected": det,
                    "resource_mode": active_mode.key(),
                }));
            }
            if let Some(first_model) = model_paths.first() {
                let cap = effective_model_cap(max_model_bytes, yolo);
                let pack = parse_pack_file(
                    first_model,
                    (source_language != "auto").then_some(source_language.as_str()),
                    Some(target_language.as_str()),
                    cap,
                    yolo,
                )?;
                return Ok(json!({
                    "operation": NAME,
                    "action": action.as_str(),
                    "offline_only": true,
                    "kind": "translation_model",
                    "resource_mode": active_mode.key(),
                    "model": pack.summary(),
                }));
            }
            if let Some(text) = map.get("text").and_then(Value::as_str) {
                check_input_size(text.len() as u64, input_cap)?;
                let det = detect_language(text);
                let sentences = segment_sentences(text, preserve_formatting);
                return Ok(json!({
                    "operation": NAME,
                    "action": action.as_str(),
                    "offline_only": true,
                    "kind": "inline_text",
                    "bytes": text.len(),
                    "char_count": text.chars().count(),
                    "sentence_count": sentences.len(),
                    "detected": det,
                    "resource_mode": active_mode.key(),
                }));
            }
            Err("inspect requires source, model_paths, or text".into())
        }

        Action::Detect => {
            if let Some(arr) = map.get("texts").and_then(Value::as_array) {
                let texts = extract_text_array(arr, input_cap)?;
                let results: Vec<Value> = texts
                    .iter()
                    .enumerate()
                    .map(|(idx, t)| {
                        let det = detect_language(t);
                        json!({
                            "index": idx,
                            "language": det.language,
                            "name": det.name,
                            "confidence": det.confidence,
                            "script": det.script,
                            "is_rtl": det.is_rtl,
                            "candidates": det.candidates,
                        })
                    })
                    .collect();
                return Ok(json!({
                    "operation": NAME,
                    "action": action.as_str(),
                    "offline_only": true,
                    "count": results.len(),
                    "results": results,
                }));
            }
            let text = load_single_input_text(map, source_path.as_deref(), input_cap, yolo)?;
            let det = detect_language(&text);
            Ok(json!({
                "operation": NAME,
                "action": action.as_str(),
                "offline_only": true,
                "language": det.language,
                "name": det.name,
                "confidence": det.confidence,
                "script": det.script,
                "is_rtl": det.is_rtl,
                "candidates": det.candidates,
            }))
        }

        Action::Segment => {
            let text = load_single_input_text(map, source_path.as_deref(), input_cap, yolo)?;
            let det = detect_language(&text);
            let spans = segment_sentences(&text, preserve_formatting);
            Ok(json!({
                "operation": NAME,
                "action": action.as_str(),
                "offline_only": true,
                "detected_language": det.language,
                "detection_confidence": det.confidence,
                "script": det.script,
                "sentence_count": spans.len(),
                "sentences": spans,
            }))
        }

        Action::Translate => {
            let text = load_single_input_text(map, source_path.as_deref(), input_cap, yolo)?;
            let resolved_src_hint = if source_language == "auto" {
                detect_language(&text).language
            } else {
                source_language.clone()
            };
            let packs = load_requested_packs(
                model_dir.as_deref(),
                &model_paths,
                glossary_path.as_deref(),
                Some(&resolved_src_hint),
                Some(&target_language),
                max_model_bytes,
                yolo,
                cancel,
            )?;

            let options = TranslateOptions {
                source_language: source_language.clone(),
                target_language: target_language.clone(),
                preserve_formatting,
                use_pivot,
                beam_width,
                tm_threshold,
                workers,
                yolo,
            };
            let result = translate_document(&text, &options, &packs, &inline_glossary, cancel)?;

            let mut saved_bytes: Option<usize> = None;
            if let Some(out_path) = &output_path {
                ensure_output_writable(out_path, overwrite)?;
                let effective_fmt = resolve_output_format(format, out_path, false);
                let payload = match effective_fmt {
                    "json" => serde_json::to_string_pretty(&result)
                        .map_err(|e| format!("Serialize translation JSON: {e}"))?,
                    _ => result.translated_text.clone(),
                };
                write_atomic(out_path, payload.as_bytes())?;
                saved_bytes = Some(payload.len());
            }

            let mut doc = serde_json::to_value(&result)
                .map_err(|e| format!("Serialize translation output: {e}"))?;
            if let Some(obj) = doc.as_object_mut() {
                obj.insert("operation".into(), json!(NAME));
                obj.insert("action".into(), json!(action.as_str()));
                obj.insert("offline_only".into(), json!(true));
                obj.insert("resource_mode".into(), json!(active_mode.key()));
                if let Some(src) = &source_path {
                    obj.insert("source".into(), json!(src.to_string_lossy()));
                }
                if let Some(out) = &output_path {
                    obj.insert("output".into(), json!(out.to_string_lossy()));
                }
                if let Some(b) = saved_bytes {
                    obj.insert("output_bytes".into(), json!(b));
                }
            }
            Ok(doc)
        }

        Action::Batch => {
            let items = load_batch_items(map, source_path.as_deref(), format, input_cap, yolo)?;
            if items.is_empty() {
                return Err("batch requires a non-empty texts array or a non-empty source file".into());
            }
            let sample_hint = if source_language == "auto" {
                items
                    .iter()
                    .find(|s| !s.trim().is_empty())
                    .map(|s| detect_language(s).language)
            } else {
                Some(source_language.clone())
            };
            let packs = load_requested_packs(
                model_dir.as_deref(),
                &model_paths,
                glossary_path.as_deref(),
                sample_hint.as_deref(),
                Some(&target_language),
                max_model_bytes,
                yolo,
                cancel,
            )?;

            let options = TranslateOptions {
                source_language: source_language.clone(),
                target_language: target_language.clone(),
                preserve_formatting,
                use_pivot,
                beam_width,
                tm_threshold,
                workers,
                yolo,
            };
            let (outputs, workers_used) =
                translate_batch(&items, &options, &packs, &inline_glossary, cancel)?;

            let total_sentences: usize = outputs.iter().map(|o| o.sentence_count).sum();
            let total_translated_tokens: usize = outputs.iter().map(|o| o.translated_tokens).sum();
            let total_untranslated_tokens: usize =
                outputs.iter().map(|o| o.untranslated_tokens).sum();
            let total_tokens = total_translated_tokens + total_untranslated_tokens;
            let coverage_ratio = if total_tokens == 0 {
                1.0
            } else {
                ((total_translated_tokens as f64 / total_tokens as f64) * 10000.0).round() / 10000.0
            };

            let mut saved_bytes: Option<usize> = None;
            if let Some(out_path) = &output_path {
                ensure_output_writable(out_path, overwrite)?;
                let effective_fmt = resolve_output_format(format, out_path, true);
                let payload = format_batch_output(&items, &outputs, effective_fmt)?;
                write_atomic(out_path, payload.as_bytes())?;
                saved_bytes = Some(payload.len());
            }

            let translated_texts: Vec<&str> =
                outputs.iter().map(|o| o.translated_text.as_str()).collect();
            Ok(json!({
                "operation": NAME,
                "action": action.as_str(),
                "offline_only": true,
                "resource_mode": active_mode.key(),
                "source_language": source_language,
                "target_language": target_language,
                "target_language_name": language_display_name(&target_language),
                "item_count": outputs.len(),
                "sentence_count": total_sentences,
                "translated_tokens": total_translated_tokens,
                "untranslated_tokens": total_untranslated_tokens,
                "coverage_ratio": coverage_ratio,
                "workers_used": workers_used,
                "translations": translated_texts,
                "items": outputs,
                "source": source_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "output": output_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "output_bytes": saved_bytes,
            }))
        }
    }
}

fn opt_path(map: &Map<String, Value>, key: &str) -> Result<Option<PathBuf>, String> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => Ok(Some(PathBuf::from(s.trim()))),
        Some(_) => Err(format!("{key} must be a file or directory path")),
    }
}

fn opt_path_list(map: &Map<String, Value>, key: &str) -> Result<Vec<PathBuf>, String> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(trimmed
                    .split([',', ';', '\n'])
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(PathBuf::from)
                    .collect())
            }
        }
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.trim().is_empty() {
                        out.push(PathBuf::from(s.trim()));
                    }
                } else if let Some(obj) = item.as_object() {
                    if let Some(p) = obj.get("path").and_then(Value::as_str) {
                        if !p.trim().is_empty() {
                            out.push(PathBuf::from(p.trim()));
                        }
                    } else {
                        return Err(format!("{key} objects must contain a non-empty path string"));
                    }
                } else {
                    return Err(format!("{key} items must be path strings"));
                }
            }
            Ok(out)
        }
        Some(_) => Err(format!("{key} must be a list of paths or a comma-separated path string")),
    }
}

fn parse_inline_glossary(value: Option<&Value>) -> Result<Vec<(String, String)>, String> {
    let mut pairs = Vec::new();
    match value {
        None | Some(Value::Null) => {}
        Some(Value::Object(obj)) => {
            for (k, v) in obj {
                let target = v
                    .as_str()
                    .ok_or_else(|| format!("glossary entry for {k:?} must be a string"))?;
                if !k.trim().is_empty() && !target.trim().is_empty() {
                    pairs.push((k.trim().to_owned(), target.trim().to_owned()));
                }
            }
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                let obj = item
                    .as_object()
                    .ok_or("glossary list items must be objects with source and target")?;
                let src = obj
                    .get("source")
                    .and_then(Value::as_str)
                    .ok_or("glossary list item missing source")?;
                let tgt = obj
                    .get("target")
                    .and_then(Value::as_str)
                    .ok_or("glossary list item missing target")?;
                if !src.trim().is_empty() && !tgt.trim().is_empty() {
                    pairs.push((src.trim().to_owned(), tgt.trim().to_owned()));
                }
            }
        }
        Some(Value::String(s)) => {
            // Accept newline or semicolon separated `source=target` pairs in text/UI inputs.
            for line in s.split(['\n', ';']) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some((src, tgt)) = trimmed.split_once('=').or_else(|| trimmed.split_once('\t'))
                else {
                    return Err(format!(
                        "Inline glossary entry {trimmed:?} must use `source=target` syntax"
                    ));
                };
                if !src.trim().is_empty() && !tgt.trim().is_empty() {
                    pairs.push((src.trim().to_owned(), tgt.trim().to_owned()));
                }
            }
        }
        Some(_) => return Err("glossary must be an object, a list of {source, target}, or `source=target` text".into()),
    }
    Ok(pairs)
}

fn effective_input_cap(max_input_bytes: u64, yolo: bool) -> u64 {
    if yolo {
        if max_input_bytes > 0 {
            return max_input_bytes;
        }
        return u64::MAX;
    }
    let policy = memory_budget::shared_system_policy();
    let policy_cap = if policy.system_ceiling() == memory_budget::UNBOUNDED_CEILING {
        64 * 1024 * 1024
    } else {
        (policy.system_ceiling() / 16).max(4 * 1024 * 1024)
    };
    if max_input_bytes > 0 {
        max_input_bytes.min(policy_cap)
    } else {
        policy_cap
    }
}

fn check_input_size(bytes: u64, cap: u64) -> Result<(), String> {
    if bytes > cap {
        return Err(format!(
            "Input text ({bytes} bytes) exceeds active memory budget limit ({cap} bytes)"
        ));
    }
    Ok(())
}

fn read_bounded_text_file(path: &Path, cap: u64, yolo: bool) -> Result<String, String> {
    let meta = fs::metadata(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("Source path is not a regular file: {}", path.display()));
    }
    let bytes = meta.len();
    check_input_size(bytes, cap)?;
    let _lease = BudgetLease::reserve("offline_translation.input", bytes, yolo)?;
    let raw = fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    let stripped = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
    String::from_utf8(stripped.to_vec())
        .map_err(|_| format!("Source file {} is not valid UTF-8 text", path.display()))
}

fn load_single_input_text(
    map: &Map<String, Value>,
    source_path: Option<&Path>,
    cap: u64,
    yolo: bool,
) -> Result<String, String> {
    if let Some(src) = source_path {
        return read_bounded_text_file(src, cap, yolo);
    }
    if let Some(val) = map.get("text") {
        let s = val.as_str().ok_or("text must be a UTF-8 string")?;
        if s.trim().is_empty() {
            return Err("Provide non-empty text or a source file".into());
        }
        check_input_size(s.len() as u64, cap)?;
        return Ok(s.to_owned());
    }
    Err("Provide either inline text or a source file path".into())
}

fn extract_text_array(arr: &[Value], cap: u64) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(arr.len());
    let mut total_bytes = 0u64;
    for (idx, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .ok_or_else(|| format!("texts[{idx}] must be a string"))?;
        total_bytes = total_bytes.saturating_add(s.len() as u64);
        check_input_size(total_bytes, cap)?;
        out.push(s.to_owned());
    }
    Ok(out)
}

fn load_batch_items(
    map: &Map<String, Value>,
    source_path: Option<&Path>,
    format: &str,
    cap: u64,
    yolo: bool,
) -> Result<Vec<String>, String> {
    if let Some(arr) = map.get("texts").and_then(Value::as_array) {
        return extract_text_array(arr, cap);
    }
    if let Some(src) = source_path {
        let content = read_bounded_text_file(src, cap, yolo)?;
        let effective = resolve_input_format(format, src);
        return match effective {
            "json" => {
                let parsed: Value = serde_json::from_str(&content)
                    .map_err(|e| format!("Invalid JSON batch input {}: {e}", src.display()))?;
                if let Some(arr) = parsed.as_array() {
                    let mut out = Vec::with_capacity(arr.len());
                    for (idx, v) in arr.iter().enumerate() {
                        if let Some(s) = v.as_str() {
                            out.push(s.to_owned());
                        } else if let Some(s) = v.get("text").and_then(Value::as_str) {
                            out.push(s.to_owned());
                        } else {
                            return Err(format!("Batch JSON item {idx} must be a string or {{\"text\": ...}}"));
                        }
                    }
                    Ok(out)
                } else if let Some(arr) = parsed.get("texts").and_then(Value::as_array) {
                    extract_text_array(arr, cap)
                } else {
                    Err(format!("JSON batch input {} must be an array of strings or {{\"texts\": [...]}}", src.display()))
                }
            }
            "jsonl" => {
                let mut out = Vec::new();
                for (line_no, raw) in content.lines().enumerate() {
                    let line = raw.trim();
                    if line.is_empty() {
                        continue;
                    }
                    let val: Value = serde_json::from_str(line).map_err(|e| {
                        format!("Invalid JSONL line {} in {}: {e}", line_no + 1, src.display())
                    })?;
                    if let Some(s) = val.as_str() {
                        out.push(s.to_owned());
                    } else if let Some(s) = val.get("text").and_then(Value::as_str) {
                        out.push(s.to_owned());
                    } else {
                        return Err(format!(
                            "JSONL line {} in {} must be a string or {{\"text\": ...}}",
                            line_no + 1,
                            src.display()
                        ));
                    }
                }
                Ok(out)
            }
            "tsv" => Ok(content
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.split('\t').next().unwrap_or("").to_owned())
                .collect()),
            "csv" => Ok(content
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| parse_csv_row(l).into_iter().next().unwrap_or_default())
                .collect()),
            _ => Ok(content
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(str::to_owned)
                .collect()),
        };
    }
    if let Some(text) = map.get("text").and_then(Value::as_str) {
        check_input_size(text.len() as u64, cap)?;
        return Ok(text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(str::to_owned)
            .collect());
    }
    Err("batch requires texts, source, or multi-line text".into())
}

fn resolve_input_format<'a>(format: &'a str, path: &Path) -> &'a str {
    if format != "auto" {
        return format;
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("json") => "json",
        Some("jsonl") | Some("ndjson") => "jsonl",
        Some("tsv") | Some("tab") => "tsv",
        Some("csv") => "csv",
        _ => "text",
    }
}

fn resolve_output_format<'a>(format: &'a str, path: &Path, is_batch: bool) -> &'a str {
    if format != "auto" {
        return format;
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("json") => "json",
        Some("jsonl") | Some("ndjson") => "jsonl",
        Some("tsv") | Some("tab") => "tsv",
        Some("csv") => "csv",
        _ => {
            if is_batch {
                "text"
            } else {
                "text"
            }
        }
    }
}

fn format_batch_output(
    sources: &[String],
    outputs: &[engine::TranslationOutput],
    fmt: &str,
) -> Result<String, String> {
    match fmt {
        "json" => serde_json::to_string_pretty(&outputs)
            .map_err(|e| format!("Serialize batch JSON: {e}")),
        "jsonl" => {
            let mut out = String::new();
            for (src, item) in sources.iter().zip(outputs.iter()) {
                let row = json!({
                    "source": src,
                    "translated": item.translated_text,
                    "source_language": item.source_language,
                    "target_language": item.target_language,
                    "coverage_ratio": item.coverage_ratio,
                    "method": item.method,
                });
                out.push_str(&row.to_string());
                out.push('\n');
            }
            Ok(out)
        }
        "tsv" => {
            let mut out = String::new();
            for (src, item) in sources.iter().zip(outputs.iter()) {
                let s = src.replace(['\t', '\r', '\n'], " ");
                let t = item.translated_text.replace(['\t', '\r', '\n'], " ");
                out.push_str(&format!("{s}\t{t}\n"));
            }
            Ok(out)
        }
        "csv" => {
            let mut out = String::from("source,translated\n");
            for (src, item) in sources.iter().zip(outputs.iter()) {
                out.push_str(&csv_escape(src));
                out.push(',');
                out.push_str(&csv_escape(&item.translated_text));
                out.push('\n');
            }
            Ok(out)
        }
        _ => {
            let mut out = String::new();
            for item in outputs {
                out.push_str(&item.translated_text);
                out.push('\n');
            }
            Ok(out)
        }
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

#[allow(clippy::too_many_arguments)]
fn load_requested_packs(
    model_dir: Option<&Path>,
    model_paths: &[PathBuf],
    glossary_path: Option<&Path>,
    hint_src: Option<&str>,
    hint_tgt: Option<&str>,
    max_model_bytes: u64,
    yolo: bool,
    cancel: &AtomicBool,
) -> Result<Vec<Arc<TranslationPack>>, String> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Some(dir) = model_dir {
        paths.extend(discover_model_files(dir)?);
    }
    paths.extend(model_paths.iter().cloned());
    if let Some(gp) = glossary_path {
        paths.push(gp.to_path_buf());
    }
    let mut packs = Vec::with_capacity(paths.len());
    for path in paths {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        packs.push(load_pack_cached(
            &path,
            hint_src,
            hint_tgt,
            max_model_bytes,
            yolo,
        )?);
    }
    Ok(packs)
}

fn ensure_output_writable(path: &Path, overwrite: bool) -> Result<(), String> {
    if path.exists() && !overwrite {
        return Err(format!(
            "Output file already exists: {} (set overwrite=true to replace it)",
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Create output directory {}: {e}", parent.display()))?;
        }
    }
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("translation");
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| format!("Write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Finalize {}: {e}", path.display())
    })
}

/// Normalize a language code to its primary base tag (exposed for callers).
pub fn normalize_base_language(tag: &str) -> Result<String, String> {
    let norm = normalize_language_tag(tag, false)?;
    Ok(base_language(&norm))
}
