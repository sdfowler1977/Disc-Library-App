//! Deterministic offline translation engine: translation memory, pure-Rust
//! neural seq2seq inference, statistical phrase-lattice Viterbi decoding,
//! morphological fallback, syntactic transfer, and multicore CPU batch execution.

use crate::memory_budget::{self, BudgetLease};
use serde::Serialize;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::language::{
    base_language, detect_language, is_cjk_language, is_romance_language, is_rtl_language,
    language_display_name,
};
use super::lexicon::{
    has_builtin_language, has_builtin_pair, insert_entry, normalize_lookup_key,
    populate_builtin_pair, LexiconEntry, PartOfSpeech,
};
use super::model::{NeuralSeq2SeqModel, TranslationPack};
use super::segment::{is_unspaced_word, segment_sentences, tokenize, SentenceSpan, Token};

const MAX_PHRASE_WORDS: usize = 8;

/// Options controlling one translation run.
#[derive(Clone, Debug)]
pub struct TranslateOptions {
    pub source_language: String,
    pub target_language: String,
    pub preserve_formatting: bool,
    pub use_pivot: bool,
    pub beam_width: usize,
    pub tm_threshold: f64,
    pub workers: usize,
    pub yolo: bool,
}

/// Detailed result for a single translated sentence.
#[derive(Clone, Debug, Serialize)]
pub struct TranslatedSentence {
    pub index: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub source: String,
    pub translated: String,
    pub method: String,
    pub translated_tokens: usize,
    pub untranslated_tokens: usize,
    pub unknown_words: Vec<String>,
}

/// Aggregate result for translating one document/string.
#[derive(Clone, Debug, Serialize)]
pub struct TranslationOutput {
    pub source_language: String,
    pub source_language_name: String,
    pub detected_language: Option<String>,
    pub detection_confidence: Option<f64>,
    pub target_language: String,
    pub target_language_name: String,
    pub target_rtl: bool,
    pub pivot_language: Option<String>,
    pub method: String,
    pub translated_text: String,
    pub sentence_count: usize,
    pub translated_tokens: usize,
    pub untranslated_tokens: usize,
    pub coverage_ratio: f64,
    pub unknown_words: Vec<String>,
    pub sentences: Vec<TranslatedSentence>,
    pub models_used: Vec<String>,
    pub workers_used: usize,
    pub estimated_working_bytes: u64,
}

/// Compiled lookup bundle for a single directed language pair `(src_base, tgt_base)`.
struct PairContext {
    src_base: String,
    tgt_base: String,
    lexicon: HashMap<String, Vec<LexiconEntry>>,
    memory: Vec<(String, String, f32)>,
    neural: Option<NeuralSeq2SeqModel>,
    models_used: Vec<String>,
    max_cjk_key_chars: usize,
    estimated_bytes: u64,
    _lease: BudgetLease,
}

impl PairContext {
    fn build(
        src_base: &str,
        tgt_base: &str,
        packs: &[Arc<TranslationPack>],
        inline_glossary: &[(String, String)],
        yolo: bool,
    ) -> Result<Self, String> {
        let mut lexicon: HashMap<String, Vec<LexiconEntry>> = HashMap::new();
        let mut memory: Vec<(String, String, f32)> = Vec::new();
        let mut neural: Option<NeuralSeq2SeqModel> = None;
        let mut models_used: BTreeSet<String> = BTreeSet::new();

        // 1. Built-in lexicon for direct English pairs
        let builtin_added = populate_builtin_pair(src_base, tgt_base, &mut lexicon);
        if builtin_added > 0 {
            models_used.insert(format!("builtin:{src_base}->{tgt_base}"));
        }

        // 2. Loaded local packs / dictionaries / TMX / PO / Moses / StarDict / Neural
        let key = (src_base.to_owned(), tgt_base.to_owned());
        for pack in packs {
            let mut touched = false;
            if let Some(pair_map) = pack.pairs.get(&key) {
                for (src_k, entries) in pair_map {
                    for e in entries {
                        insert_entry(
                            &mut lexicon,
                            src_k,
                            &e.target,
                            e.weight + 0.5,
                            e.pos,
                            false,
                        );
                    }
                }
                touched = true;
            }
            if let Some(mem_rows) = pack.memory.get(&key) {
                memory.extend(mem_rows.iter().cloned());
                touched = true;
            }
            if neural.is_none() {
                if let Some(n) = pack.neural_models.get(&key) {
                    neural = Some(n.clone());
                    touched = true;
                }
            }
            if touched {
                models_used.insert(format!("pack:{}", pack.name));
            }
        }

        // 3. Highest-priority inline user glossary overrides
        if !inline_glossary.is_empty() {
            for (s, t) in inline_glossary {
                insert_entry(
                    &mut lexicon,
                    s,
                    t,
                    10.0,
                    if s.contains(' ') {
                        PartOfSpeech::Phrase
                    } else {
                        PartOfSpeech::Other
                    },
                    true,
                );
            }
            models_used.insert("inline:glossary".into());
        }

        let mut max_cjk_key_chars = 1usize;
        let mut bytes = 1024u64;
        for (k, list) in &lexicon {
            let c_len = k.chars().count();
            if c_len > max_cjk_key_chars && c_len <= 16 {
                max_cjk_key_chars = c_len;
            }
            bytes += (k.len() + 48) as u64;
            for item in list {
                bytes += (item.target.len() + 40) as u64;
            }
        }
        for (s, t, _) in &memory {
            bytes += (s.len() + t.len() + 40) as u64;
        }
        if let Some(n) = &neural {
            bytes += n.estimated_bytes();
        }
        let lease = BudgetLease::reserve("offline_translation.pair_index", bytes, yolo)?;

        Ok(Self {
            src_base: src_base.to_owned(),
            tgt_base: tgt_base.to_owned(),
            lexicon,
            memory,
            neural,
            models_used: models_used.into_iter().collect(),
            max_cjk_key_chars,
            estimated_bytes: bytes,
            _lease: lease,
        })
    }

    fn has_coverage(&self) -> bool {
        !self.lexicon.is_empty() || !self.memory.is_empty() || self.neural.is_some()
    }
}

/// Resolve effective CPU worker count honoring R4 multicore baseline and user override.
pub fn resolve_workers(requested: usize, work_items: usize, yolo: bool) -> usize {
    if work_items <= 1 {
        return 1;
    }
    let cores = memory_budget::host_cpu_cores().max(1);
    let target = if requested > 0 {
        requested
    } else if yolo {
        cores
    } else {
        cores
    };
    target.clamp(1, work_items.min(cores.saturating_mul(2).max(1)))
}

/// Translate a single document/string with Unicode segmentation, optional pivot,
/// and multicore CPU parallelism across sentences.
pub fn translate_document(
    text: &str,
    options: &TranslateOptions,
    packs: &[Arc<TranslationPack>],
    inline_glossary: &[(String, String)],
    cancel: &AtomicBool,
) -> Result<TranslationOutput, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }

    let (resolved_src, detected_lang, detection_conf) = if options.source_language == "auto" {
        let det = detect_language(text);
        (det.language.clone(), Some(det.language), Some(det.confidence))
    } else {
        (options.source_language.clone(), None, None)
    };

    let src_base = base_language(&resolved_src);
    let tgt_base = base_language(&options.target_language);

    let spans = segment_sentences(text, options.preserve_formatting);
    if spans.is_empty() {
        return Ok(TranslationOutput {
            source_language: resolved_src.clone(),
            source_language_name: language_display_name(&resolved_src).into(),
            detected_language: detected_lang,
            detection_confidence: detection_conf,
            target_language: options.target_language.clone(),
            target_language_name: language_display_name(&options.target_language).into(),
            target_rtl: is_rtl_language(&tgt_base),
            pivot_language: None,
            method: "identity".into(),
            translated_text: String::new(),
            sentence_count: 0,
            translated_tokens: 0,
            untranslated_tokens: 0,
            coverage_ratio: 1.0,
            unknown_words: Vec::new(),
            sentences: Vec::new(),
            models_used: Vec::new(),
            workers_used: 1,
            estimated_working_bytes: 0,
        });
    }

    // Identity fast-path when source and target base languages match and no inline glossary forces changes.
    if src_base == tgt_base && inline_glossary.is_empty() {
        let sentences: Vec<TranslatedSentence> = spans
            .iter()
            .map(|s| {
                let word_count = tokenize(&s.text, options.preserve_formatting)
                    .iter()
                    .filter(|t| matches!(t, Token::Word(_)))
                    .count();
                TranslatedSentence {
                    index: s.index,
                    start_byte: s.start_byte,
                    end_byte: s.end_byte,
                    source: s.text.clone(),
                    translated: s.text.clone(),
                    method: "identity".into(),
                    translated_tokens: word_count,
                    untranslated_tokens: 0,
                    unknown_words: Vec::new(),
                }
            })
            .collect();
        let total_toks: usize = sentences.iter().map(|s| s.translated_tokens).sum();
        return Ok(TranslationOutput {
            source_language: resolved_src.clone(),
            source_language_name: language_display_name(&resolved_src).into(),
            detected_language: detected_lang,
            detection_confidence: detection_conf,
            target_language: options.target_language.clone(),
            target_language_name: language_display_name(&options.target_language).into(),
            target_rtl: is_rtl_language(&tgt_base),
            pivot_language: None,
            method: "identity".into(),
            translated_text: text.to_owned(),
            sentence_count: sentences.len(),
            translated_tokens: total_toks,
            untranslated_tokens: 0,
            coverage_ratio: 1.0,
            unknown_words: Vec::new(),
            sentences,
            models_used: Vec::new(),
            workers_used: 1,
            estimated_working_bytes: text.len() as u64,
        });
    }

    // Determine direct vs 2-hop English pivot strategy.
    let direct_ctx = PairContext::build(&src_base, &tgt_base, packs, inline_glossary, options.yolo)?;
    let (pivot_ctx, pivot_lang) = if direct_ctx.has_coverage() {
        (None, None)
    } else if options.use_pivot && src_base != "en" && tgt_base != "en" {
        let leg1 = PairContext::build(&src_base, "en", packs, &[], options.yolo)?;
        let leg2 = PairContext::build("en", &tgt_base, packs, inline_glossary, options.yolo)?;
        if leg1.has_coverage() && leg2.has_coverage() {
            (Some((leg1, leg2)), Some("en".to_owned()))
        } else {
            return Err(format!(
                "No offline translation model or built-in dictionary available for {src_base} -> {tgt_base}. Provide a local model/glossary via model_paths or model_dir, or choose one of the built-in languages."
            ));
        }
    } else if !has_builtin_pair(&src_base, &tgt_base)
        && !(options.use_pivot && has_builtin_language(&src_base) && has_builtin_language(&tgt_base))
    {
        return Err(format!(
            "No offline translation model or built-in dictionary available for {src_base} -> {tgt_base}. Provide a local model/glossary via model_paths or model_dir."
        ));
    } else {
        (None, None)
    };

    // Reserve working memory for sentence buffers under R16.
    let work_bytes = (text.len().saturating_mul(6).max(4096)) as u64;
    let _work_lease = BudgetLease::reserve("offline_translation.document_work", work_bytes, options.yolo)?;

    let workers = resolve_workers(options.workers, spans.len(), options.yolo);
    let translated_spans: Vec<(usize, TranslatedSentence, String)> = if workers == 1 {
        let mut results = Vec::with_capacity(spans.len());
        for span in &spans {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let (sent, full_piece) = translate_one_span(
                span,
                &direct_ctx,
                pivot_ctx.as_ref(),
                options,
            )?;
            results.push((span.index, sent, full_piece));
        }
        results
    } else {
        // Multicore CPU parallel sentence translation with deterministic index-ordered assembly.
        let chunk_size = spans.len().div_ceil(workers);
        let direct_ref = &direct_ctx;
        let pivot_ref = pivot_ctx.as_ref();
        let mut partials: Vec<Result<Vec<(usize, TranslatedSentence, String)>, String>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in spans.chunks(chunk_size) {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len());
                        for span in chunk {
                            if cancel.load(Ordering::Relaxed) {
                                return Err("Cancelled".to_owned());
                            }
                            let (sent, full_piece) =
                                translate_one_span(span, direct_ref, pivot_ref, options)?;
                            local.push((span.index, sent, full_piece));
                        }
                        Ok(local)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("Translation worker panicked".to_owned()))
                    })
                    .collect()
            });
        let mut merged = Vec::with_capacity(spans.len());
        for part in partials.drain(..) {
            merged.extend(part?);
        }
        merged.sort_by_key(|(idx, _, _)| *idx);
        merged
    };

    let mut translated_text = String::with_capacity(text.len().saturating_mul(2));
    let mut sentences = Vec::with_capacity(translated_spans.len());
    let mut total_translated = 0usize;
    let mut total_untranslated = 0usize;
    let mut unknown_set: BTreeSet<String> = BTreeSet::new();
    let mut methods_seen: BTreeSet<String> = BTreeSet::new();

    for (_, sent, full_piece) in translated_spans {
        translated_text.push_str(&full_piece);
        total_translated += sent.translated_tokens;
        total_untranslated += sent.untranslated_tokens;
        for w in &sent.unknown_words {
            unknown_set.insert(w.clone());
        }
        methods_seen.insert(sent.method.clone());
        sentences.push(sent);
    }

    let total_words = total_translated + total_untranslated;
    let coverage_ratio = if total_words == 0 {
        1.0
    } else {
        ((total_translated as f64 / total_words as f64) * 10000.0).round() / 10000.0
    };

    let dominant_method = if pivot_lang.is_some() {
        "pivot".to_owned()
    } else if methods_seen.len() == 1 {
        methods_seen.into_iter().next().unwrap_or_else(|| "phrase_lattice".into())
    } else if methods_seen.contains("neural_model") {
        "hybrid_neural_phrase".to_owned()
    } else if methods_seen.contains("translation_memory") {
        "hybrid_tm_phrase".to_owned()
    } else {
        "phrase_lattice".to_owned()
    };

    let mut models_used: BTreeSet<String> = direct_ctx.models_used.into_iter().collect();
    let mut total_est_bytes = direct_ctx.estimated_bytes + work_bytes;
    if let Some((leg1, leg2)) = pivot_ctx {
        for m in leg1.models_used {
            models_used.insert(m);
        }
        for m in leg2.models_used {
            models_used.insert(m);
        }
        total_est_bytes += leg1.estimated_bytes + leg2.estimated_bytes;
    }

    Ok(TranslationOutput {
        source_language: resolved_src.clone(),
        source_language_name: language_display_name(&resolved_src).into(),
        detected_language: detected_lang,
        detection_confidence: detection_conf,
        target_language: options.target_language.clone(),
        target_language_name: language_display_name(&options.target_language).into(),
        target_rtl: is_rtl_language(&tgt_base),
        pivot_language: pivot_lang,
        method: dominant_method,
        translated_text,
        sentence_count: sentences.len(),
        translated_tokens: total_translated,
        untranslated_tokens: total_untranslated,
        coverage_ratio,
        unknown_words: unknown_set.into_iter().collect(),
        sentences,
        models_used: models_used.into_iter().collect(),
        workers_used: workers,
        estimated_working_bytes: total_est_bytes,
    })
}

/// Translate a batch of independent strings in parallel across CPU cores,
/// preserving exact deterministic output order.
pub fn translate_batch(
    texts: &[String],
    options: &TranslateOptions,
    packs: &[Arc<TranslationPack>],
    inline_glossary: &[(String, String)],
    cancel: &AtomicBool,
) -> Result<(Vec<TranslationOutput>, usize), String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    if texts.is_empty() {
        return Ok((Vec::new(), 1));
    }

    let workers = resolve_workers(options.workers, texts.len(), options.yolo);
    if workers == 1 {
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            out.push(translate_document(text, options, packs, inline_glossary, cancel)?);
        }
        return Ok((out, 1));
    }

    // Outer parallelism across batch items; inner sentences run single-threaded per worker
    // to prevent oversubscription (R4).
    let mut inner_opts = options.clone();
    inner_opts.workers = 1;
    let inner_ref = &inner_opts;
    let indexed: Vec<(usize, &String)> = texts.iter().enumerate().collect();
    let chunk_size = indexed.len().div_ceil(workers);

    let results: Vec<Result<Vec<(usize, TranslationOutput)>, String>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in indexed.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for &(idx, text) in chunk {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("Cancelled".to_owned());
                    }
                    let doc = translate_document(text, inner_ref, packs, inline_glossary, cancel)?;
                    local.push((idx, doc));
                }
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("Batch translation worker panicked".to_owned()))
            })
            .collect()
    });

    let mut flat: Vec<(usize, TranslationOutput)> = Vec::with_capacity(texts.len());
    for part in results {
        flat.extend(part?);
    }
    flat.sort_by_key(|(idx, _)| *idx);
    Ok((flat.into_iter().map(|(_, doc)| doc).collect(), workers))
}

fn translate_one_span(
    span: &SentenceSpan,
    direct: &PairContext,
    pivot: Option<&(PairContext, PairContext)>,
    options: &TranslateOptions,
) -> Result<(TranslatedSentence, String), String> {
    if span.text.is_empty() {
        let piece = format!("{}{}", span.leading_gap, span.trailing_gap);
        return Ok((
            TranslatedSentence {
                index: span.index,
                start_byte: span.start_byte,
                end_byte: span.end_byte,
                source: String::new(),
                translated: String::new(),
                method: "identity".into(),
                translated_tokens: 0,
                untranslated_tokens: 0,
                unknown_words: Vec::new(),
            },
            piece,
        ));
    }

    let (translated, method, translated_tokens, untranslated_tokens, unknown_words) =
        if let Some((leg1, leg2)) = pivot {
            let mid = translate_sentence_with_ctx(&span.text, leg1, options)?;
            let fin = translate_sentence_with_ctx(&mid.0, leg2, options)?;
            // Unknown words from leg 1 or leg 2 are reported honestly
            let mut unknowns: BTreeSet<String> = mid.4.into_iter().collect();
            for u in fin.4 {
                unknowns.insert(u);
            }
            (
                fin.0,
                "pivot".to_owned(),
                fin.2.min(mid.2.max(fin.2)),
                mid.3.max(fin.3),
                unknowns.into_iter().collect(),
            )
        } else {
            translate_sentence_with_ctx(&span.text, direct, options)?
        };

    let full_piece = format!("{}{}{}", span.leading_gap, translated, span.trailing_gap);
    Ok((
        TranslatedSentence {
            index: span.index,
            start_byte: span.start_byte,
            end_byte: span.end_byte,
            source: span.text.clone(),
            translated,
            method,
            translated_tokens,
            untranslated_tokens,
            unknown_words,
        },
        full_piece,
    ))
}

fn translate_sentence_with_ctx(
    sentence: &str,
    ctx: &PairContext,
    options: &TranslateOptions,
) -> Result<(String, String, usize, usize, Vec<String>), String> {
    // 1. Translation Memory lookup (exact & fuzzy)
    if !ctx.memory.is_empty() {
        if let Some(hit) = lookup_translation_memory(sentence, &ctx.memory, options.tm_threshold) {
            let words = tokenize(sentence, options.preserve_formatting)
                .iter()
                .filter(|t| matches!(t, Token::Word(_)))
                .count();
            return Ok((hit, "translation_memory".into(), words.max(1), 0, Vec::new()));
        }
    }

    // 2. Optional pure-Rust Neural Seq2Seq execution when model covers the sentence vocabulary
    if let Some(neural) = &ctx.neural {
        let raw_tokens = tokenize(sentence, options.preserve_formatting);
        let word_tokens: Vec<String> = raw_tokens
            .iter()
            .filter_map(|t| match t {
                Token::Word(w) => Some(w.to_lowercase()),
                _ => None,
            })
            .collect();
        if !word_tokens.is_empty() {
            let known = word_tokens
                .iter()
                .filter(|w| neural.src_vocab.contains_key(*w))
                .count();
            // Run neural model when at least half the sentence tokens are in its vocabulary.
            if known * 2 >= word_tokens.len() {
                let decoded = neural.decode_tokens(&word_tokens, options.beam_width, options.yolo)?;
                if !decoded.is_empty() {
                    let joiner = if is_cjk_language(&ctx.tgt_base) { "" } else { " " };
                    let mut out = decoded.join(joiner);
                    if sentence.chars().next().is_some_and(|c| c.is_uppercase()) {
                        out = capitalize_first(&out);
                    }
                    // Preserve terminal punctuation if original sentence had one and decoded lacks it
                    if let Some(last_c) = sentence.chars().last() {
                        if matches!(last_c, '.' | '!' | '?' | '。' | '！' | '？')
                            && !out.ends_with(last_c)
                        {
                            out.push(map_punctuation(last_c, &ctx.tgt_base));
                        }
                    }
                    let unknowns: Vec<String> = word_tokens
                        .iter()
                        .filter(|w| !neural.src_vocab.contains_key(*w))
                        .cloned()
                        .collect();
                    return Ok((
                        out,
                        "neural_model".into(),
                        known,
                        word_tokens.len().saturating_sub(known),
                        unknowns,
                    ));
                }
            }
        }
    }

    // 3. Phrase-lattice Viterbi decoder + morphology + syntactic transfer
    let mut tokens = tokenize(sentence, options.preserve_formatting);
    tokens = expand_contractions(tokens, &ctx.src_base);
    tokens = split_unspaced_runs(tokens, ctx);

    // Collect indices of Word tokens for multi-word phrase lattice decoding.
    let mut word_positions: Vec<usize> = Vec::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if matches!(tok, Token::Word(_)) {
            word_positions.push(idx);
        }
    }

    if word_positions.is_empty() {
        return Ok((sentence.to_owned(), "identity".into(), 0, 0, Vec::new()));
    }

    // Build Viterbi lattice over `0..=word_positions.len()`
    let n = word_positions.len();
    #[derive(Clone)]
    struct Edge {
        end: usize,
        target: String,
        pos: PartOfSpeech,
        translated: bool,
        score: f64,
        source_sample: String,
    }

    let mut edges_from: Vec<Vec<Edge>> = vec![Vec::new(); n];
    for start in 0..n {
        let mut max_span = MAX_PHRASE_WORDS.min(n - start);
        // Stop multi-word span across non-space punctuation or protected tokens
        for span_len in 1..=max_span {
            if span_len > 1 {
                let prev_tok_idx = word_positions[start + span_len - 2];
                let curr_tok_idx = word_positions[start + span_len - 1];
                if !is_joinable_gap(&tokens[prev_tok_idx + 1..curr_tok_idx]) {
                    max_span = span_len - 1;
                    break;
                }
            }
            let phrase_words: Vec<&str> = (start..start + span_len)
                .map(|k| match &tokens[word_positions[k]] {
                    Token::Word(w) => w.as_str(),
                    _ => "",
                })
                .collect();
            let joiner = if phrase_words.iter().all(|w| is_unspaced_word(w)) {
                ""
            } else {
                " "
            };
            let raw_phrase = phrase_words.join(joiner);
            let norm_key = normalize_lookup_key(&raw_phrase);

            if let Some(candidates) = ctx.lexicon.get(&norm_key) {
                for cand in candidates.iter().take(options.beam_width.clamp(1, 8)) {
                    let span_bonus = 2.6 * ((span_len - 1) as f64);
                    let override_bonus = if cand.is_user_override { 12.0 } else { 0.0 };
                    let score = (cand.weight as f64) + span_bonus + override_bonus;
                    edges_from[start].push(Edge {
                        end: start + span_len,
                        target: cand.target.clone(),
                        pos: cand.pos,
                        translated: true,
                        score,
                        source_sample: raw_phrase.clone(),
                    });
                }
            } else if span_len == 1 {
                // Single-word morphological fallback
                if let Some((lemma_target, pos, weight)) =
                    morphological_lookup(phrase_words[0], &ctx.src_base, &ctx.tgt_base, &ctx.lexicon)
                {
                    edges_from[start].push(Edge {
                        end: start + 1,
                        target: lemma_target,
                        pos,
                        translated: true,
                        score: weight as f64,
                        source_sample: raw_phrase.clone(),
                    });
                } else {
                    // Honest passthrough for unknown word
                    edges_from[start].push(Edge {
                        end: start + 1,
                        target: phrase_words[0].to_owned(),
                        pos: PartOfSpeech::Other,
                        translated: false,
                        score: -3.0,
                        source_sample: raw_phrase.clone(),
                    });
                }
            }
        }
    }

    // Viterbi forward pass
    let mut best_score = vec![f64::NEG_INFINITY; n + 1];
    let mut back: Vec<Option<(usize, Edge)>> = vec![None; n + 1];
    best_score[0] = 0.0;
    for i in 0..n {
        if !best_score[i].is_finite() {
            continue;
        }
        for edge in &edges_from[i] {
            let cand_score = best_score[i] + edge.score;
            if cand_score > best_score[edge.end] {
                best_score[edge.end] = cand_score;
                back[edge.end] = Some((i, edge.clone()));
            }
        }
    }

    // Backtrack optimal phrase sequence
    let mut chosen: Vec<(usize, Edge)> = Vec::new();
    let mut cur = n;
    while cur > 0 {
        if let Some((prev, edge)) = back[cur].clone() {
            chosen.push((prev, edge));
            cur = prev;
        } else {
            break;
        }
    }
    chosen.reverse();

    // Represent decoded items aligned with surrounding gaps/protected tokens.
    #[derive(Clone)]
    enum OutPiece {
        Translated {
            text: String,
            pos: PartOfSpeech,
            source_case: CasePattern,
            translated: bool,
        },
        Gap(String),
        Protected(String),
    }

    let mut pieces: Vec<OutPiece> = Vec::new();
    let mut translated_tokens = 0usize;
    let mut untranslated_tokens = 0usize;
    let mut unknown_words: Vec<String> = Vec::new();

    let mut tok_cursor = 0usize;
    for (word_start, edge) in chosen {
        let first_tok_idx = word_positions[word_start];
        let last_tok_idx = word_positions[edge.end - 1];
        while tok_cursor < first_tok_idx {
            match &tokens[tok_cursor] {
                Token::Gap(g) => pieces.push(OutPiece::Gap(g.clone())),
                Token::Protected(p) => pieces.push(OutPiece::Protected(p.clone())),
                Token::Word(w) => pieces.push(OutPiece::Protected(w.clone())),
            }
            tok_cursor += 1;
        }

        let span_words = edge.end - word_start;
        if edge.translated {
            translated_tokens += span_words;
        } else {
            untranslated_tokens += span_words;
            unknown_words.push(edge.source_sample.clone());
        }
        let case_pat = detect_case_pattern(&edge.source_sample);
        pieces.push(OutPiece::Translated {
            text: edge.target,
            pos: edge.pos,
            source_case: case_pat,
            translated: edge.translated,
        });
        tok_cursor = last_tok_idx + 1;
    }
    while tok_cursor < tokens.len() {
        match &tokens[tok_cursor] {
            Token::Gap(g) => pieces.push(OutPiece::Gap(g.clone())),
            Token::Protected(p) => pieces.push(OutPiece::Protected(p.clone())),
            Token::Word(w) => pieces.push(OutPiece::Protected(w.clone())),
        }
        tok_cursor += 1;
    }

    // 4. Syntactic transfer & reordering pass (POS-aware)
    // `en -> Romance`: reorder `[Adj][Gap(" ")][Noun]` -> `[Noun][Gap(" ")][Adj]`
    if ctx.src_base == "en" && is_romance_language(&ctx.tgt_base) {
        let mut i = 0usize;
        while i + 2 < pieces.len() {
            let swap = matches!(
                (&pieces[i], &pieces[i + 1], &pieces[i + 2]),
                (
                    OutPiece::Translated { pos: PartOfSpeech::Adj, translated: true, .. },
                    OutPiece::Gap(g),
                    OutPiece::Translated { pos: PartOfSpeech::Noun, translated: true, .. }
                ) if g == " "
            );
            if swap {
                // Transfer original leading capitalization cleanly when swapping
                let first_case = if let OutPiece::Translated { source_case, .. } = &pieces[i] {
                    *source_case
                } else {
                    CasePattern::Lower
                };
                pieces.swap(i, i + 2);
                if matches!(first_case, CasePattern::Title) {
                    if let OutPiece::Translated { source_case, .. } = &mut pieces[i] {
                        *source_case = CasePattern::Title;
                    }
                    if let OutPiece::Translated { source_case, .. } = &mut pieces[i + 2] {
                        *source_case = CasePattern::Lower;
                    }
                }
                i += 3;
            } else {
                i += 1;
            }
        }
    }
    // `Romance -> en`: reorder `[Noun][Gap(" ")][Adj]` -> `[Adj][Gap(" ")][Noun]`
    if is_romance_language(&ctx.src_base) && ctx.tgt_base == "en" {
        let mut i = 0usize;
        while i + 2 < pieces.len() {
            let swap = matches!(
                (&pieces[i], &pieces[i + 1], &pieces[i + 2]),
                (
                    OutPiece::Translated { pos: PartOfSpeech::Noun, translated: true, .. },
                    OutPiece::Gap(g),
                    OutPiece::Translated { pos: PartOfSpeech::Adj, translated: true, .. }
                ) if g == " "
            );
            if swap {
                let first_case = if let OutPiece::Translated { source_case, .. } = &pieces[i] {
                    *source_case
                } else {
                    CasePattern::Lower
                };
                pieces.swap(i, i + 2);
                if matches!(first_case, CasePattern::Title) {
                    if let OutPiece::Translated { source_case, .. } = &mut pieces[i] {
                        *source_case = CasePattern::Title;
                    }
                    if let OutPiece::Translated { source_case, .. } = &mut pieces[i + 2] {
                        *source_case = CasePattern::Lower;
                    }
                }
                i += 3;
            } else {
                i += 1;
            }
        }
    }

    // 5. Render pieces with casing transfer, CJK spacing adaptation, and target contractions.
    let target_is_cjk = is_cjk_language(&ctx.tgt_base);
    let source_is_cjk = is_cjk_language(&ctx.src_base);
    let mut rendered = String::with_capacity(sentence.len().saturating_mul(2));
    for (idx, piece) in pieces.iter().enumerate() {
        match piece {
            OutPiece::Translated {
                text,
                source_case,
                translated,
                ..
            } => {
                // When translating from unspaced CJK into a spaced language, insert a space
                // between adjacent translated words if no gap was present.
                if source_is_cjk && !target_is_cjk && !rendered.is_empty() {
                    if let Some(prev_ch) = rendered.chars().last() {
                        if prev_ch.is_alphanumeric() {
                            rendered.push(' ');
                        }
                    }
                }
                let formatted = if *translated && !target_is_cjk && ctx.tgt_base != "de" {
                    apply_case_pattern(text, *source_case)
                } else if *translated && ctx.tgt_base == "de" {
                    // German preserves capitalized nouns from lexicon unless sentence-initial or ALL CAPS
                    match source_case {
                        CasePattern::Upper => text.to_uppercase(),
                        CasePattern::Title if idx == 0 => capitalize_first(text),
                        _ => text.clone(),
                    }
                } else {
                    text.clone()
                };
                rendered.push_str(&formatted);
            }
            OutPiece::Gap(g) => {
                if target_is_cjk && g == " " {
                    // Drop ASCII inter-word spaces between two CJK tokens
                    let prev_cjk = rendered.chars().last().is_some_and(|c| !c.is_ascii());
                    let next_cjk = matches!(
                        pieces.get(idx + 1),
                        Some(OutPiece::Translated { text, .. }) if text.chars().next().is_some_and(|c| !c.is_ascii())
                    );
                    if prev_cjk && next_cjk {
                        continue;
                    }
                }
                for ch in g.chars() {
                    rendered.push(map_punctuation(ch, &ctx.tgt_base));
                }
            }
            OutPiece::Protected(p) => {
                if source_is_cjk && !target_is_cjk && !rendered.is_empty() {
                    if let Some(prev_ch) = rendered.chars().last() {
                        if prev_ch.is_alphanumeric() {
                            rendered.push(' ');
                        }
                    }
                }
                rendered.push_str(p);
            }
        }
    }

    rendered = apply_target_postprocessing(&rendered, &ctx.tgt_base, sentence);

    Ok((
        rendered,
        "phrase_lattice".into(),
        translated_tokens,
        untranslated_tokens,
        unknown_words,
    ))
}

fn is_joinable_gap(gap_tokens: &[Token]) -> bool {
    if gap_tokens.is_empty() {
        return true;
    }
    gap_tokens.iter().all(|t| match t {
        Token::Gap(g) => g.chars().all(|c| c == ' ' || c == '\t' || c == '\u{00A0}'),
        _ => false,
    })
}

fn expand_contractions(tokens: Vec<Token>, src_base: &str) -> Vec<Token> {
    if src_base != "en" && src_base != "es" && src_base != "fr" {
        return tokens;
    }
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        if let Token::Word(ref w) = tok {
            let low = w.to_lowercase().replace('’', "'");
            let expanded: Option<&[&str]> = match (src_base, low.as_str()) {
                ("en", "don't") => Some(&["do", "not"]),
                ("en", "doesn't") => Some(&["does", "not"]),
                ("en", "didn't") => Some(&["did", "not"]),
                ("en", "can't") => Some(&["cannot"]),
                ("en", "won't") => Some(&["will", "not"]),
                ("en", "isn't") => Some(&["is", "not"]),
                ("en", "aren't") => Some(&["are", "not"]),
                ("en", "wasn't") => Some(&["was", "not"]),
                ("en", "weren't") => Some(&["were", "not"]),
                ("en", "haven't") => Some(&["have", "not"]),
                ("en", "hasn't") => Some(&["has", "not"]),
                ("en", "wouldn't") => Some(&["would", "not"]),
                ("en", "couldn't") => Some(&["could", "not"]),
                ("en", "shouldn't") => Some(&["should", "not"]),
                ("en", "i'm") => Some(&["I", "am"]),
                ("en", "you're") => Some(&["you", "are"]),
                ("en", "we're") => Some(&["we", "are"]),
                ("en", "they're") => Some(&["they", "are"]),
                ("en", "it's") => Some(&["it", "is"]),
                ("en", "that's") => Some(&["that", "is"]),
                ("en", "there's") => Some(&["there", "is"]),
                ("en", "i've") => Some(&["I", "have"]),
                ("en", "we've") => Some(&["we", "have"]),
                ("en", "you've") => Some(&["you", "have"]),
                ("es", "del") => Some(&["de", "el"]),
                ("es", "al") => Some(&["a", "el"]),
                ("fr", "du") => Some(&["de", "le"]),
                ("fr", "au") => Some(&["à", "le"]),
                _ => None,
            };
            if let Some(parts) = expanded {
                let is_cap = w.chars().next().is_some_and(|c| c.is_uppercase());
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        out.push(Token::Gap(" ".into()));
                    }
                    let piece = if i == 0 && is_cap {
                        capitalize_first(part)
                    } else {
                        (*part).to_owned()
                    };
                    out.push(Token::Word(piece));
                }
                continue;
            }
        }
        out.push(tok);
    }
    out
}

/// Segment unspaced CJK/Thai runs using greedy longest-match against the active lexicon.
fn split_unspaced_runs(tokens: Vec<Token>, ctx: &PairContext) -> Vec<Token> {
    let mut out = Vec::with_capacity(tokens.len());
    for tok in tokens {
        if let Token::Word(ref w) = tok {
            if is_unspaced_word(w) && w.chars().count() > 1 {
                let chars: Vec<char> = w.chars().collect();
                let n = chars.len();
                let mut pos = 0usize;
                while pos < n {
                    let max_len = ctx.max_cjk_key_chars.min(n - pos);
                    let mut matched = None;
                    for len in (1..=max_len).rev() {
                        let candidate: String = chars[pos..pos + len].iter().collect();
                        if ctx.lexicon.contains_key(&candidate) {
                            matched = Some((len, candidate));
                            break;
                        }
                    }
                    if let Some((len, piece)) = matched {
                        out.push(Token::Word(piece));
                        pos += len;
                    } else {
                        out.push(Token::Word(chars[pos].to_string()));
                        pos += 1;
                    }
                }
                continue;
            }
        }
        out.push(tok);
    }
    out
}

/// Lookup exact or high-similarity fuzzy sentence matches in translation memory.
fn lookup_translation_memory(
    sentence: &str,
    memory: &[(String, String, f32)],
    threshold: f64,
) -> Option<String> {
    let norm = normalize_lookup_key(sentence);
    if norm.is_empty() {
        return None;
    }
    // 1. Exact normalized match
    let mut best_exact: Option<(&str, f32)> = None;
    for (src, tgt, weight) in memory {
        if src == &norm {
            if best_exact.is_none_or(|(_, w)| *weight > w) {
                best_exact = Some((tgt.as_str(), *weight));
            }
        }
    }
    if let Some((tgt, _)) = best_exact {
        return Some(tgt.to_owned());
    }
    if threshold >= 1.0 {
        return None;
    }

    // 2. Fuzzy token Dice similarity with numeric slot transfer
    let query_tokens: Vec<&str> = norm.split_whitespace().collect();
    if query_tokens.len() < 3 {
        return None;
    }
    let query_set: BTreeSet<&str> = query_tokens.iter().copied().collect();
    let mut best_fuzzy: Option<(&str, f64, &str)> = None;
    for (src, tgt, _) in memory {
        let cand_tokens: Vec<&str> = src.split_whitespace().collect();
        if cand_tokens.is_empty() {
            continue;
        }
        let cand_set: BTreeSet<&str> = cand_tokens.iter().copied().collect();
        let common = query_set.intersection(&cand_set).count();
        let dice = (2.0 * common as f64) / ((query_set.len() + cand_set.len()) as f64);
        if dice >= threshold && best_fuzzy.is_none_or(|(_, s, _)| dice > s) {
            best_fuzzy = Some((tgt.as_str(), dice, src.as_str()));
        }
    }

    if let Some((tgt, _, matched_src)) = best_fuzzy {
        // Transfer numeric tokens if source and matched memory differ only in numbers.
        let src_nums: Vec<&str> = matched_src
            .split_whitespace()
            .filter(|t| t.chars().all(|c| c.is_ascii_digit() || c == '.'))
            .collect();
        let qry_nums: Vec<&str> = query_tokens
            .iter()
            .copied()
            .filter(|t| t.chars().all(|c| c.is_ascii_digit() || c == '.'))
            .collect();
        if src_nums.len() == qry_nums.len() && !src_nums.is_empty() {
            let mut substituted = tgt.to_owned();
            for (old_n, new_n) in src_nums.iter().zip(qry_nums.iter()) {
                if old_n != new_n {
                    substituted = substituted.replacen(old_n, new_n, 1);
                }
            }
            return Some(substituted);
        }
        return Some(tgt.to_owned());
    }
    None
}

/// Morphological analyzer + target inflector fallback when an inflected word is not directly in the lexicon.
fn morphological_lookup(
    word: &str,
    src_base: &str,
    tgt_base: &str,
    lexicon: &HashMap<String, Vec<LexiconEntry>>,
) -> Option<(String, PartOfSpeech, f32)> {
    let low = word.to_lowercase();
    if low.chars().count() < 4 {
        return None;
    }

    // Generate candidate (stem, is_plural) pairs based on source language morphology.
    let mut candidates: Vec<(String, bool)> = Vec::new();
    match src_base {
        "en" => {
            if let Some(stem) = low.strip_suffix("ies") {
                candidates.push((format!("{stem}y"), true));
            }
            if let Some(stem) = low.strip_suffix("es") {
                candidates.push((stem.to_owned(), true));
                candidates.push((format!("{stem}e"), true));
            }
            if let Some(stem) = low.strip_suffix('s') {
                if !low.ends_with("ss") {
                    candidates.push((stem.to_owned(), true));
                }
            }
            if let Some(stem) = low.strip_suffix("ied") {
                candidates.push((format!("{stem}y"), false));
            }
            if let Some(stem) = low.strip_suffix("ed") {
                candidates.push((stem.to_owned(), false));
                candidates.push((format!("{stem}e"), false));
            }
            if let Some(stem) = low.strip_suffix("ing") {
                candidates.push((stem.to_owned(), false));
                candidates.push((format!("{stem}e"), false));
            }
            if let Some(stem) = low.strip_suffix("ly") {
                candidates.push((stem.to_owned(), false));
            }
        }
        "es" | "pt" => {
            if let Some(stem) = low.strip_suffix("es") {
                candidates.push((stem.to_owned(), true));
            }
            if let Some(stem) = low.strip_suffix('s') {
                candidates.push((stem.to_owned(), true));
            }
            if let Some(stem) = low.strip_suffix("mente") {
                candidates.push((stem.to_owned(), false));
            }
        }
        "fr" => {
            if let Some(stem) = low.strip_suffix("aux") {
                candidates.push((format!("{stem}al"), true));
            }
            if let Some(stem) = low.strip_suffix('s') {
                candidates.push((stem.to_owned(), true));
            }
            if let Some(stem) = low.strip_suffix('x') {
                candidates.push((stem.to_owned(), true));
            }
        }
        "de" => {
            for suf in ["en", "er", "es", "e", "n", "s"] {
                if let Some(stem) = low.strip_suffix(suf) {
                    if stem.chars().count() >= 3 {
                        candidates.push((stem.to_owned(), matches!(suf, "en" | "er" | "e" | "s")));
                    }
                }
            }
            // German compound noun splitting (e.g. "Offlineübersetzung", "Textdatei")
            let chars: Vec<char> = low.chars().collect();
            for split in 3..chars.len().saturating_sub(3) {
                let left: String = chars[..split].iter().collect();
                let right: String = chars[split..].iter().collect();
                let left_hit = lexicon
                    .get(&left)
                    .or_else(|| left.strip_suffix('s').and_then(|s| lexicon.get(s)));
                let right_hit = lexicon.get(&right);
                if let (Some(lh), Some(rh)) = (left_hit, right_hit) {
                    if let (Some(le), Some(re)) = (lh.first(), rh.first()) {
                        return Some((
                            format!("{} {}", le.target, re.target),
                            PartOfSpeech::Noun,
                            0.85,
                        ));
                    }
                }
            }
        }
        "it" => {
            if let Some(stem) = low.strip_suffix('i') {
                candidates.push((format!("{stem}o"), true));
                candidates.push((format!("{stem}e"), true));
            }
            if let Some(stem) = low.strip_suffix('e') {
                candidates.push((format!("{stem}a"), true));
            }
        }
        "nl" => {
            if let Some(stem) = low.strip_suffix("en") {
                candidates.push((stem.to_owned(), true));
            }
            if let Some(stem) = low.strip_suffix('s') {
                candidates.push((stem.to_owned(), true));
            }
        }
        _ => {}
    }

    for (stem, is_plural) in candidates {
        if stem.chars().count() < 2 {
            continue;
        }
        if let Some(entries) = lexicon.get(&stem) {
            if let Some(entry) = entries.first() {
                let mut target = entry.target.clone();
                if is_plural && entry.pos == PartOfSpeech::Noun {
                    target = inflect_plural(&target, tgt_base);
                }
                return Some((target, entry.pos, (entry.weight * 0.88).max(0.5)));
            }
        }
    }
    None
}

fn inflect_plural(noun: &str, tgt_base: &str) -> String {
    if noun.contains(' ') || noun.is_empty() {
        return noun.to_owned();
    }
    match tgt_base {
        "en" => {
            if noun.ends_with('s') || noun.ends_with('x') || noun.ends_with("ch") || noun.ends_with("sh") {
                format!("{noun}es")
            } else if noun.ends_with('y') && !noun.ends_with("ay") && !noun.ends_with("ey") && !noun.ends_with("oy") {
                format!("{}ies", &noun[..noun.len() - 1])
            } else {
                format!("{noun}s")
            }
        }
        "es" | "pt" => {
            let last = noun.chars().last().unwrap_or(' ');
            if matches!(last, 'a' | 'e' | 'i' | 'o' | 'u' | 'á' | 'é' | 'í' | 'ó' | 'ú') {
                format!("{noun}s")
            } else if last == 'z' {
                format!("{}ces", &noun[..noun.len() - 1])
            } else {
                format!("{noun}es")
            }
        }
        "fr" => {
            if noun.ends_with('s') || noun.ends_with('x') || noun.ends_with('z') {
                noun.to_owned()
            } else {
                format!("{noun}s")
            }
        }
        _ => noun.to_owned(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CasePattern {
    Lower,
    Title,
    Upper,
}

fn detect_case_pattern(text: &str) -> CasePattern {
    let mut alpha = 0usize;
    let mut upper = 0usize;
    let mut first_upper = false;
    for (idx, ch) in text.chars().filter(|c| c.is_alphabetic()).enumerate() {
        alpha += 1;
        if ch.is_uppercase() {
            upper += 1;
            if idx == 0 {
                first_upper = true;
            }
        }
    }
    if alpha > 1 && upper == alpha {
        CasePattern::Upper
    } else if first_upper {
        CasePattern::Title
    } else {
        CasePattern::Lower
    }
}

fn apply_case_pattern(target: &str, pattern: CasePattern) -> String {
    match pattern {
        CasePattern::Lower => target.to_owned(),
        CasePattern::Upper => target.to_uppercase(),
        CasePattern::Title => capitalize_first(target),
    }
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(s.len());
    for uc in first.to_uppercase() {
        out.push(uc);
    }
    out.push_str(chars.as_str());
    out
}

fn map_punctuation(ch: char, tgt_base: &str) -> char {
    if is_cjk_language(tgt_base) {
        match ch {
            '.' => '。',
            ',' => if tgt_base == "ja" { '、' } else { '，' },
            '?' => '？',
            '!' => '！',
            _ => ch,
        }
    } else {
        match ch {
            '。' | '｡' => '.',
            '、' | '，' => ',',
            '？' | '؟' => '?',
            '！' => '!',
            _ => ch,
        }
    }
}

fn apply_target_postprocessing(text: &str, tgt_base: &str, original: &str) -> String {
    let mut out = text.to_owned();
    match tgt_base {
        "es" => {
            out = replace_whole_phrase(&out, "de el", "del");
            out = replace_whole_phrase(&out, "De el", "Del");
            out = replace_whole_phrase(&out, "a el", "al");
            out = replace_whole_phrase(&out, "A el", "Al");
            // Add Spanish opening inverted punctuation when translating a question/exclamation
            let trimmed = out.trim();
            if original.trim_end().ends_with('?') && !trimmed.starts_with('¿') {
                out = format!("¿{out}");
            } else if original.trim_end().ends_with('!') && !trimmed.starts_with('¡') {
                out = format!("¡{out}");
            }
        }
        "fr" => {
            out = replace_whole_phrase(&out, "de le", "du");
            out = replace_whole_phrase(&out, "De le", "Du");
            out = replace_whole_phrase(&out, "à le", "au");
            out = replace_whole_phrase(&out, "À le", "Au");
        }
        "pt" => {
            out = replace_whole_phrase(&out, "de o", "do");
            out = replace_whole_phrase(&out, "de a", "da");
            out = replace_whole_phrase(&out, "em o", "no");
            out = replace_whole_phrase(&out, "em a", "na");
        }
        _ => {}
    }
    out
}

fn replace_whole_phrase(text: &str, from: &str, to: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(pos) = rest.find(from) {
        let before_ok = pos == 0
            || !rest[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric());
        let after = pos + from.len();
        let after_ok = after >= rest.len()
            || !rest[after..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric());
        if before_ok && after_ok {
            result.push_str(&rest[..pos]);
            result.push_str(to);
            rest = &rest[after..];
        } else {
            result.push_str(&rest[..pos + 1]);
            rest = &rest[pos + 1..];
        }
    }
    result.push_str(rest);
    result
}
