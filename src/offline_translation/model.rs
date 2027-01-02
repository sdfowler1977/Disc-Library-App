//! Reusable local translation models, dictionary loaders, pure-Rust seq2seq
//! neural model execution, and R16 memory-bounded LRU caching.
//!
//! Supported local file formats (zero network access, pure Rust):
//! - JSON translation packs (`.json`): bilingual lexicons, weighted phrase
//!   tables, sentence translation memory, and optional pure-Rust encoder-decoder
//!   neural weights (`neural`).
//! - TSV / TAB / CSV glossaries and phrase tables (`.tsv`, `.tab`, `.csv`, `.txt`).
//! - TMX (Translation Memory eXchange, `.tmx`).
//! - Gettext PO catalogs (`.po`).
//! - Moses / OpenMT phrase tables (`.phrase-table`, `.pt`, or ` ||| ` format).
//! - StarDict dictionaries (`.ifo` + `.idx` + `.dict`).

use crate::memory_budget::{self, BudgetLease};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use super::language::{base_language, normalize_language_tag};
use super::lexicon::{insert_entry, normalize_lookup_key, LexiconEntry, PartOfSpeech};

/// Format of a loaded local translation model or dictionary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PackFormat {
    JsonPack,
    TsvGlossary,
    CsvGlossary,
    TmxMemory,
    GettextPo,
    MosesPhraseTable,
    StarDict,
}

impl PackFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::JsonPack => "json_pack",
            Self::TsvGlossary => "tsv_glossary",
            Self::CsvGlossary => "csv_glossary",
            Self::TmxMemory => "tmx_memory",
            Self::GettextPo => "gettext_po",
            Self::MosesPhraseTable => "moses_phrase_table",
            Self::StarDict => "stardict",
        }
    }
}

/// Optional pure-Rust encoder-decoder attention translation model embedded in a local pack.
///
/// Uses compact feed-forward / GRU-like recurrent state and additive/dot attention
/// with beam search decoding in pure Rust, allowing user-supplied local neural
/// weights to execute completely offline without external libraries or runtimes.
#[derive(Clone, Debug)]
pub struct NeuralSeq2SeqModel {
    pub source_language: String,
    pub target_language: String,
    pub src_vocab: HashMap<String, usize>,
    pub tgt_vocab: Vec<String>,
    pub bos_id: usize,
    pub eos_id: usize,
    pub unk_id: usize,
    pub embed_dim: usize,
    pub hidden_dim: usize,
    /// `[src_vocab_size * embed_dim]`
    pub src_embed: Vec<f32>,
    /// `[tgt_vocab_size * embed_dim]`
    pub tgt_embed: Vec<f32>,
    /// `[hidden_dim * (embed_dim + hidden_dim)]`
    pub enc_w: Vec<f32>,
    /// `[hidden_dim]`
    pub enc_b: Vec<f32>,
    /// `[hidden_dim * (embed_dim + hidden_dim + hidden_dim)]`
    pub dec_w: Vec<f32>,
    /// `[hidden_dim]`
    pub dec_b: Vec<f32>,
    /// `[tgt_vocab_size * hidden_dim]`
    pub out_w: Vec<f32>,
    /// `[tgt_vocab_size]`
    pub out_b: Vec<f32>,
    pub max_output_tokens: usize,
}

impl NeuralSeq2SeqModel {
    pub fn estimated_bytes(&self) -> u64 {
        let floats = self.src_embed.len()
            + self.tgt_embed.len()
            + self.enc_w.len()
            + self.enc_b.len()
            + self.dec_w.len()
            + self.dec_b.len()
            + self.out_w.len()
            + self.out_b.len();
        let vocab_bytes: usize = self.src_vocab.keys().map(|k| k.len() + 32).sum::<usize>()
            + self.tgt_vocab.iter().map(|k| k.len() + 24).sum::<usize>();
        (floats * std::mem::size_of::<f32>() + vocab_bytes) as u64
    }

    /// Run pure-Rust beam-search encoder-decoder inference on tokenized lowercase words.
    pub fn decode_tokens(&self, tokens: &[String], beam_width: usize, yolo: bool) -> Result<Vec<String>, String> {
        if tokens.is_empty() || self.tgt_vocab.is_empty() || self.hidden_dim == 0 || self.embed_dim == 0 {
            return Ok(Vec::new());
        }
        let beam_k = beam_width.clamp(1, 16);
        let max_steps = self.max_output_tokens.clamp(1, 128).min(tokens.len().saturating_mul(3).max(8));

        // Reserve working scratch memory in the R16 ledger before allocation.
        let scratch_bytes = ((tokens.len() * self.hidden_dim + beam_k * (self.hidden_dim + self.tgt_vocab.len()))
            * std::mem::size_of::<f32>()) as u64;
        let _lease = BudgetLease::reserve("offline_translation.neural_scratch", scratch_bytes, yolo)?;

        // 1. Encode source tokens sequentially into hidden states.
        let mut enc_states: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut h = vec![0.0f32; self.hidden_dim];
        let enc_in_dim = self.embed_dim + self.hidden_dim;
        for tok in tokens {
            let id = self.src_vocab.get(tok).copied().unwrap_or(self.unk_id);
            let emb = slice_row(&self.src_embed, id, self.embed_dim);
            let mut next_h = vec![0.0f32; self.hidden_dim];
            for row in 0..self.hidden_dim {
                let w_off = row * enc_in_dim;
                let mut acc = self.enc_b.get(row).copied().unwrap_or(0.0);
                for (j, &e) in emb.iter().enumerate() {
                    acc += self.enc_w.get(w_off + j).copied().unwrap_or(0.0) * e;
                }
                for (j, &prev) in h.iter().enumerate() {
                    acc += self.enc_w.get(w_off + self.embed_dim + j).copied().unwrap_or(0.0) * prev;
                }
                next_h[row] = acc.tanh();
            }
            h = next_h;
            enc_states.push(h.clone());
        }

        // 2. Beam search decoding with scaled dot-product attention over encoder states.
        #[derive(Clone)]
        struct Hyp {
            ids: Vec<usize>,
            state: Vec<f32>,
            log_prob: f32,
            finished: bool,
        }

        let mut beams = vec![Hyp {
            ids: vec![self.bos_id],
            state: h,
            log_prob: 0.0,
            finished: false,
        }];
        let scale = (self.hidden_dim as f32).sqrt().max(1.0);
        let dec_in_dim = self.embed_dim + self.hidden_dim + self.hidden_dim;
        let vocab_n = self.tgt_vocab.len();

        for _ in 0..max_steps {
            let mut next_beams: Vec<Hyp> = Vec::new();
            let mut any_active = false;
            for hyp in &beams {
                if hyp.finished {
                    next_beams.push(hyp.clone());
                    continue;
                }
                any_active = true;
                // Attention context vector
                let mut scores = Vec::with_capacity(enc_states.len());
                let mut max_s = f32::NEG_INFINITY;
                for st in &enc_states {
                    let dot: f32 = st.iter().zip(hyp.state.iter()).map(|(a, b)| a * b).sum();
                    let s = dot / scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                let mut ctx = vec![0.0f32; self.hidden_dim];
                for (st, &w) in enc_states.iter().zip(scores.iter()) {
                    let att = w * inv;
                    for (c, &v) in ctx.iter_mut().zip(st.iter()) {
                        *c += att * v;
                    }
                }

                let prev_id = *hyp.ids.last().unwrap_or(&self.bos_id);
                let emb = slice_row(&self.tgt_embed, prev_id, self.embed_dim);
                let mut dec_h = vec![0.0f32; self.hidden_dim];
                for row in 0..self.hidden_dim {
                    let w_off = row * dec_in_dim;
                    let mut acc = self.dec_b.get(row).copied().unwrap_or(0.0);
                    for (j, &e) in emb.iter().enumerate() {
                        acc += self.dec_w.get(w_off + j).copied().unwrap_or(0.0) * e;
                    }
                    for (j, &prev) in hyp.state.iter().enumerate() {
                        acc += self.dec_w.get(w_off + self.embed_dim + j).copied().unwrap_or(0.0) * prev;
                    }
                    for (j, &c) in ctx.iter().enumerate() {
                        acc += self.dec_w.get(w_off + self.embed_dim + self.hidden_dim + j).copied().unwrap_or(0.0) * c;
                    }
                    dec_h[row] = acc.tanh();
                }

                // Output logits + log-softmax
                let mut logits = vec![0.0f32; vocab_n];
                let mut max_logit = f32::NEG_INFINITY;
                for v in 0..vocab_n {
                    let w_off = v * self.hidden_dim;
                    let mut acc = self.out_b.get(v).copied().unwrap_or(0.0);
                    for (j, &d) in dec_h.iter().enumerate() {
                        acc += self.out_w.get(w_off + j).copied().unwrap_or(0.0) * d;
                    }
                    logits[v] = acc;
                    if acc > max_logit {
                        max_logit = acc;
                    }
                }
                let log_sum_exp: f32 = max_logit
                    + logits.iter().map(|&l| (l - max_logit).exp()).sum::<f32>().ln();

                // Pick top beam_k next tokens
                let mut indexed: Vec<(usize, f32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(idx, &l)| (idx, l - log_sum_exp))
                    .collect();
                indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (tok_id, lp) in indexed.into_iter().take(beam_k) {
                    let mut ids = hyp.ids.clone();
                    let finished = tok_id == self.eos_id;
                    if !finished {
                        ids.push(tok_id);
                    }
                    next_beams.push(Hyp {
                        ids,
                        state: dec_h.clone(),
                        log_prob: hyp.log_prob + lp,
                        finished,
                    });
                }
            }
            if !any_active {
                break;
            }
            next_beams.sort_by(|a, b| {
                let norm_a = a.log_prob / (a.ids.len().max(1) as f32);
                let norm_b = b.log_prob / (b.ids.len().max(1) as f32);
                norm_b.total_cmp(&norm_a)
            });
            next_beams.truncate(beam_k);
            beams = next_beams;
        }

        let best = beams.into_iter().next();
        let mut out = Vec::new();
        if let Some(hyp) = best {
            for &id in hyp.ids.iter().skip(1) {
                if id == self.eos_id {
                    break;
                }
                if let Some(word) = self.tgt_vocab.get(id) {
                    out.push(word.clone());
                }
            }
        }
        Ok(out)
    }
}

fn slice_row(data: &[f32], row: usize, width: usize) -> &[f32] {
    let start = row.saturating_mul(width);
    let end = start.saturating_add(width);
    if end <= data.len() {
        &data[start..end]
    } else if width <= data.len() {
        &data[..width]
    } else {
        data
    }
}

/// A parsed reusable translation model or dictionary pack held in memory.
#[derive(Debug)]
pub struct TranslationPack {
    pub name: String,
    pub path: PathBuf,
    pub format: PackFormat,
    /// Directed pairs `(src_base, tgt_base)` -> phrase/word entries.
    pub pairs: HashMap<(String, String), HashMap<String, Vec<LexiconEntry>>>,
    /// Sentence-level translation memory `(src_base, tgt_base)` -> list of `(normalized_src, original_tgt, weight)`.
    pub memory: HashMap<(String, String), Vec<(String, String, f32)>>,
    /// Optional pure-Rust neural seq2seq models keyed by `(src_base, tgt_base)`.
    pub neural_models: HashMap<(String, String), NeuralSeq2SeqModel>,
    pub entry_count: usize,
    pub memory_sentence_count: usize,
    pub estimated_bytes: u64,
    pub file_bytes: u64,
}

impl TranslationPack {
    pub fn supported_pairs(&self) -> Vec<(String, String)> {
        let mut set: BTreeSet<(String, String)> = BTreeSet::new();
        for pair in self.pairs.keys() {
            set.insert(pair.clone());
        }
        for pair in self.memory.keys() {
            set.insert(pair.clone());
        }
        for pair in self.neural_models.keys() {
            set.insert(pair.clone());
        }
        set.into_iter().collect()
    }

    pub fn summary(&self) -> ModelPackSummary {
        let pairs = self
            .supported_pairs()
            .into_iter()
            .map(|(s, t)| format!("{s}->{t}"))
            .collect();
        ModelPackSummary {
            name: self.name.clone(),
            path: self.path.to_string_lossy().into_owned(),
            format: self.format,
            pairs,
            entry_count: self.entry_count,
            memory_sentence_count: self.memory_sentence_count,
            has_neural: !self.neural_models.is_empty(),
            file_bytes: self.file_bytes,
            resident_bytes: self.estimated_bytes,
            cached: true,
        }
    }
}

/// Serializable metadata summary for a discovered or cached translation pack.
#[derive(Clone, Debug, Serialize)]
pub struct ModelPackSummary {
    pub name: String,
    pub path: String,
    pub format: PackFormat,
    pub pairs: Vec<String>,
    pub entry_count: usize,
    pub memory_sentence_count: usize,
    pub has_neural: bool,
    pub file_bytes: u64,
    pub resident_bytes: u64,
    pub cached: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CacheKey {
    path: PathBuf,
    file_bytes: u64,
    mtime_nanos: u128,
    hint_src: String,
    hint_tgt: String,
}

struct CachedPack {
    pack: Arc<TranslationPack>,
    last_used_seq: u64,
    _lease: BudgetLease,
}

struct ModelCache {
    seq: u64,
    entries: HashMap<CacheKey, CachedPack>,
}

impl ModelCache {
    fn new() -> Self {
        Self {
            seq: 0,
            entries: HashMap::new(),
        }
    }

    fn resident_bytes(&self) -> u64 {
        self.entries.values().map(|c| c.pack.estimated_bytes).sum()
    }

    fn evict_to_fit(&mut self, incoming: u64, cap: u64) {
        if cap == u64::MAX {
            return;
        }
        while !self.entries.is_empty() && self.resident_bytes().saturating_add(incoming) > cap {
            let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_seq)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.entries.remove(&oldest_key);
        }
    }
}

fn global_cache() -> &'static Mutex<ModelCache> {
    static CACHE: OnceLock<Mutex<ModelCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ModelCache::new()))
}

/// Clear all cached translation models and release their R16 ledger leases.
pub fn clear_model_cache() -> (usize, u64) {
    let mut guard = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    let count = guard.entries.len();
    let bytes = guard.resident_bytes();
    guard.entries.clear();
    (count, bytes)
}

/// Snapshot of currently cached models and their total resident bytes.
pub fn cached_model_summaries() -> (Vec<ModelPackSummary>, u64) {
    let guard = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    let mut list: Vec<ModelPackSummary> = guard.entries.values().map(|c| c.pack.summary()).collect();
    list.sort_by(|a, b| a.path.cmp(&b.path));
    (list, guard.resident_bytes())
}

/// Effective upper byte cap for model loading under active R16 policy and optional user override.
pub fn effective_model_cap(max_model_bytes: u64, yolo: bool) -> u64 {
    if yolo {
        if max_model_bytes > 0 {
            return max_model_bytes;
        }
        return u64::MAX;
    }
    let policy = memory_budget::shared_system_policy();
    let policy_cap = if policy.system_ceiling() == memory_budget::UNBOUNDED_CEILING {
        512 * 1024 * 1024
    } else {
        // Reserve at most 25% of the active system memory ceiling for translation models by default.
        (policy.system_ceiling() / 4).max(16 * 1024 * 1024)
    };
    if max_model_bytes > 0 {
        max_model_bytes.min(policy_cap)
    } else {
        policy_cap
    }
}

/// Load (or retrieve from the bounded LRU cache) a local translation model or dictionary.
pub fn load_pack_cached(
    path: &Path,
    hint_src: Option<&str>,
    hint_tgt: Option<&str>,
    max_model_bytes: u64,
    yolo: bool,
) -> Result<Arc<TranslationPack>, String> {
    let canonical = fs::canonicalize(path).map_err(|e| format!("Model {}: {e}", path.display()))?;
    let meta = fs::metadata(&canonical).map_err(|e| format!("Stat {}: {e}", canonical.display()))?;
    if !meta.is_file() {
        return Err(format!("Model path is not a regular file: {}", canonical.display()));
    }
    let file_bytes = meta.len();
    let cap = effective_model_cap(max_model_bytes, yolo);
    if file_bytes > cap {
        return Err(format!(
            "Translation model {} ({file_bytes} bytes) exceeds the active memory budget limit ({cap} bytes)",
            canonical.display()
        ));
    }
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let key = CacheKey {
        path: canonical.clone(),
        file_bytes,
        mtime_nanos,
        hint_src: hint_src.map(base_language).unwrap_or_default(),
        hint_tgt: hint_tgt.map(base_language).unwrap_or_default(),
    };

    {
        let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        if cache.entries.contains_key(&key) {
            cache.seq = cache.seq.saturating_add(1);
            let seq = cache.seq;
            if let Some(hit) = cache.entries.get_mut(&key) {
                hit.last_used_seq = seq;
                return Ok(Arc::clone(&hit.pack));
            }
        }
    }

    let pack = parse_pack_file(&canonical, hint_src, hint_tgt, cap, yolo)?;
    let estimated = pack.estimated_bytes.max(file_bytes);
    if estimated > cap {
        return Err(format!(
            "Loaded translation model {} needs {estimated} bytes, exceeding active memory limit ({cap} bytes)",
            canonical.display()
        ));
    }

    let arc = Arc::new(pack);
    let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.evict_to_fit(estimated, cap);
    let lease = BudgetLease::reserve("offline_translation.model_cache", estimated, yolo)?;
    cache.seq = cache.seq.saturating_add(1);
    let seq = cache.seq;
    cache.entries.insert(
        key,
        CachedPack {
            pack: Arc::clone(&arc),
            last_used_seq: seq,
            _lease: lease,
        },
    );
    Ok(arc)
}

/// Discover supported translation pack files in a local directory (non-recursive + 1 level deep).
pub fn discover_model_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    if !dir.exists() {
        return Err(format!("Model directory does not exist: {}", dir.display()));
    }
    if !dir.is_dir() {
        return Err(format!("Model directory is not a folder: {}", dir.display()));
    }
    let mut out = Vec::new();
    collect_model_files(dir, 0, &mut out);
    out.sort();
    Ok(out)
}

fn collect_model_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 2 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_model_files(&path, depth + 1, out);
        } else if path.is_file() && is_supported_model_extension(&path) {
            out.push(path);
        }
    }
}

pub fn is_supported_model_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "json" | "tsv" | "tab" | "csv" | "tmx" | "po" | "pt" | "phrase-table" | "ifo"
    )
}

/// Parse a local translation model/dictionary file directly without inserting into the cache.
pub fn parse_pack_file(
    path: &Path,
    hint_src: Option<&str>,
    hint_tgt: Option<&str>,
    cap: u64,
    yolo: bool,
) -> Result<TranslationPack, String> {
    let meta = fs::metadata(path).map_err(|e| format!("Stat {}: {e}", path.display()))?;
    let file_bytes = meta.len();
    if file_bytes > cap {
        return Err(format!(
            "Model file {} ({file_bytes} bytes) exceeds active memory budget ({cap} bytes)",
            path.display()
        ));
    }
    let _read_lease = BudgetLease::reserve("offline_translation.model_parse", file_bytes, yolo)?;

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let inferred = infer_pair_from_filename(path);
    let default_src = hint_src
        .map(base_language)
        .filter(|s| !s.is_empty() && s != "auto")
        .or_else(|| inferred.as_ref().map(|(s, _)| s.clone()));
    let default_tgt = hint_tgt
        .map(base_language)
        .filter(|s| !s.is_empty() && s != "auto")
        .or_else(|| inferred.as_ref().map(|(_, t)| t.clone()));

    match ext.as_str() {
        "ifo" => parse_stardict(path, default_src.as_deref(), default_tgt.as_deref(), cap),
        "json" => {
            let text = read_utf8_file(path)?;
            parse_json_pack(path, &text, default_src.as_deref(), default_tgt.as_deref(), file_bytes)
        }
        "tmx" => {
            let text = read_utf8_file(path)?;
            parse_tmx_pack(path, &text, file_bytes)
        }
        "po" => {
            let text = read_utf8_file(path)?;
            parse_po_pack(path, &text, default_src.as_deref(), default_tgt.as_deref(), file_bytes)
        }
        "pt" | "phrase-table" => {
            let text = read_utf8_file(path)?;
            parse_moses_phrase_table(
                path,
                &text,
                default_src.as_deref(),
                default_tgt.as_deref(),
                file_bytes,
            )
        }
        "csv" => {
            let text = read_utf8_file(path)?;
            parse_delimited_glossary(
                path,
                &text,
                ',',
                PackFormat::CsvGlossary,
                default_src.as_deref(),
                default_tgt.as_deref(),
                file_bytes,
            )
        }
        _ => {
            let text = read_utf8_file(path)?;
            if text.lines().take(5).any(|l| l.contains(" ||| ")) {
                parse_moses_phrase_table(
                    path,
                    &text,
                    default_src.as_deref(),
                    default_tgt.as_deref(),
                    file_bytes,
                )
            } else {
                parse_delimited_glossary(
                    path,
                    &text,
                    '\t',
                    PackFormat::TsvGlossary,
                    default_src.as_deref(),
                    default_tgt.as_deref(),
                    file_bytes,
                )
            }
        }
    }
}

fn read_utf8_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    // Strip UTF-8 BOM if present
    let slice = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
    String::from_utf8(slice.to_vec())
        .map_err(|_| format!("File {} is not valid UTF-8", path.display()))
}

fn infer_pair_from_filename(path: &Path) -> Option<(String, String)> {
    let stem = path.file_stem()?.to_str()?;
    // Try patterns like `en-es`, `en_es`, `glossary-fr-de`, `model_en_ja`
    let tokens: Vec<&str> = stem.split(['-', '_', '.']).filter(|s| !s.is_empty()).collect();
    if tokens.len() >= 2 {
        for win in tokens.windows(2) {
            let a = win[0];
            let b = win[1];
            if (2..=3).contains(&a.len())
                && (2..=3).contains(&b.len())
                && a.bytes().all(|c| c.is_ascii_alphabetic())
                && b.bytes().all(|c| c.is_ascii_alphabetic())
            {
                let la = a.to_ascii_lowercase();
                let lb = b.to_ascii_lowercase();
                if la != lb && !matches!(la.as_str(), "src" | "tgt" | "tmp" | "out" | "doc" | "txt")
                    && !matches!(lb.as_str(), "src" | "tgt" | "tmp" | "out" | "doc" | "txt")
                {
                    return Some((la, lb));
                }
            }
        }
    }
    None
}

fn estimate_pack_bytes(pack: &TranslationPack) -> u64 {
    let mut bytes = 256u64;
    for ((s, t), map) in &pack.pairs {
        bytes += (s.len() + t.len() + 64) as u64;
        for (k, list) in map {
            bytes += (k.len() + 48) as u64;
            for item in list {
                bytes += (item.target.len() + 40) as u64;
            }
        }
    }
    for ((s, t), rows) in &pack.memory {
        bytes += (s.len() + t.len() + 48) as u64;
        for (src, tgt, _) in rows {
            bytes += (src.len() + tgt.len() + 48) as u64;
        }
    }
    for model in pack.neural_models.values() {
        bytes += model.estimated_bytes();
    }
    bytes
}

fn parse_json_pack(
    path: &Path,
    text: &str,
    default_src: Option<&str>,
    default_tgt: Option<&str>,
    file_bytes: u64,
) -> Result<TranslationPack, String> {
    let root: Value = serde_json::from_str(text)
        .map_err(|e| format!("Invalid JSON translation pack {}: {e}", path.display()))?;
    let obj = root
        .as_object()
        .ok_or_else(|| format!("Translation pack {} must be a JSON object", path.display()))?;

    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("pack")
                .to_owned()
        });

    let src_lang = obj
        .get("source_language")
        .or_else(|| obj.get("source"))
        .and_then(Value::as_str)
        .map(|s| normalize_language_tag(s, false).map(|t| base_language(&t)))
        .transpose()?
        .or_else(|| default_src.map(str::to_owned))
        .unwrap_or_else(|| "en".into());

    let tgt_lang = obj
        .get("target_language")
        .or_else(|| obj.get("target"))
        .and_then(Value::as_str)
        .map(|s| normalize_language_tag(s, false).map(|t| base_language(&t)))
        .transpose()?
        .or_else(|| default_tgt.map(str::to_owned))
        .unwrap_or_else(|| "en".into());

    let bidirectional = obj
        .get("bidirectional")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut pairs: HashMap<(String, String), HashMap<String, Vec<LexiconEntry>>> = HashMap::new();
    let mut memory: HashMap<(String, String), Vec<(String, String, f32)>> = HashMap::new();
    let mut neural_models: HashMap<(String, String), NeuralSeq2SeqModel> = HashMap::new();
    let mut entry_count = 0usize;
    let mut memory_sentence_count = 0usize;

    // 1. Phrase / lexicon entries array (`entries` or `phrases`)
    for key in ["entries", "phrases"] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            for item in arr {
                let Some(eobj) = item.as_object() else {
                    continue;
                };
                let Some(s) = eobj.get("source").and_then(Value::as_str) else {
                    continue;
                };
                let Some(t) = eobj.get("target").and_then(Value::as_str) else {
                    continue;
                };
                let s_lang = eobj
                    .get("source_language")
                    .and_then(Value::as_str)
                    .map(base_language)
                    .unwrap_or_else(|| src_lang.clone());
                let t_lang = eobj
                    .get("target_language")
                    .and_then(Value::as_str)
                    .map(base_language)
                    .unwrap_or_else(|| tgt_lang.clone());
                let weight = eobj
                    .get("weight")
                    .and_then(Value::as_f64)
                    .map(|w| (w as f32).clamp(0.01, 100.0))
                    .unwrap_or(1.5);
                let pos = eobj
                    .get("pos")
                    .and_then(Value::as_str)
                    .map(PartOfSpeech::from_tag)
                    .unwrap_or(if s.contains(' ') {
                        PartOfSpeech::Phrase
                    } else {
                        PartOfSpeech::Other
                    });
                insert_entry(
                    pairs.entry((s_lang.clone(), t_lang.clone())).or_default(),
                    s,
                    t,
                    weight,
                    pos,
                    false,
                );
                entry_count += 1;
                if bidirectional {
                    insert_entry(
                        pairs.entry((t_lang, s_lang)).or_default(),
                        t,
                        s,
                        weight * 0.95,
                        pos,
                        false,
                    );
                    entry_count += 1;
                }
            }
        }
    }

    // 2. Simple dictionary object map (`dictionary`: { "src": "tgt" })
    if let Some(dict) = obj.get("dictionary").and_then(Value::as_object) {
        for (s, v) in dict {
            if let Some(t) = v.as_str() {
                let pos = if s.contains(' ') {
                    PartOfSpeech::Phrase
                } else {
                    PartOfSpeech::Other
                };
                insert_entry(
                    pairs.entry((src_lang.clone(), tgt_lang.clone())).or_default(),
                    s,
                    t,
                    1.5,
                    pos,
                    false,
                );
                entry_count += 1;
                if bidirectional {
                    insert_entry(
                        pairs.entry((tgt_lang.clone(), src_lang.clone())).or_default(),
                        t,
                        s,
                        1.4,
                        pos,
                        false,
                    );
                    entry_count += 1;
                }
            }
        }
    }

    // 3. Sentence translation memory (`sentences` or `memory`)
    for key in ["sentences", "memory"] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            for item in arr {
                let Some(sobj) = item.as_object() else {
                    continue;
                };
                let Some(s) = sobj.get("source").and_then(Value::as_str) else {
                    continue;
                };
                let Some(t) = sobj.get("target").and_then(Value::as_str) else {
                    continue;
                };
                let s_lang = sobj
                    .get("source_language")
                    .and_then(Value::as_str)
                    .map(base_language)
                    .unwrap_or_else(|| src_lang.clone());
                let t_lang = sobj
                    .get("target_language")
                    .and_then(Value::as_str)
                    .map(base_language)
                    .unwrap_or_else(|| tgt_lang.clone());
                let weight = sobj
                    .get("weight")
                    .and_then(Value::as_f64)
                    .map(|w| (w as f32).clamp(0.01, 100.0))
                    .unwrap_or(2.0);
                let norm_s = normalize_lookup_key(s);
                if !norm_s.is_empty() && !t.trim().is_empty() {
                    memory
                        .entry((s_lang.clone(), t_lang.clone()))
                        .or_default()
                        .push((norm_s, t.trim().to_owned(), weight));
                    memory_sentence_count += 1;
                    if bidirectional {
                        let norm_t = normalize_lookup_key(t);
                        if !norm_t.is_empty() {
                            memory
                                .entry((t_lang, s_lang))
                                .or_default()
                                .push((norm_t, s.trim().to_owned(), weight * 0.95));
                            memory_sentence_count += 1;
                        }
                    }
                }
            }
        }
    }

    // 4. Optional pure-Rust neural seq2seq weights block (`neural`)
    if let Some(neural_val) = obj.get("neural") {
        let model = parse_neural_block(neural_val, &src_lang, &tgt_lang, path)?;
        neural_models.insert(
            (model.source_language.clone(), model.target_language.clone()),
            model,
        );
    }

    // 5. Fallback: if JSON object was a flat {"hello": "hola"} glossary with no schema keys
    if entry_count == 0 && memory_sentence_count == 0 && neural_models.is_empty() {
        let mut flat = 0usize;
        for (k, v) in obj {
            if matches!(
                k.as_str(),
                "name" | "source_language" | "target_language" | "bidirectional"
            ) {
                continue;
            }
            if let Some(t) = v.as_str() {
                insert_entry(
                    pairs.entry((src_lang.clone(), tgt_lang.clone())).or_default(),
                    k,
                    t,
                    1.5,
                    if k.contains(' ') {
                        PartOfSpeech::Phrase
                    } else {
                        PartOfSpeech::Other
                    },
                    false,
                );
                flat += 1;
            }
        }
        entry_count = flat;
    }

    if entry_count == 0 && memory_sentence_count == 0 && neural_models.is_empty() {
        return Err(format!(
            "Translation pack {} contained no valid dictionary entries, sentence memory, or neural weights",
            path.display()
        ));
    }

    let mut pack = TranslationPack {
        name,
        path: path.to_path_buf(),
        format: PackFormat::JsonPack,
        pairs,
        memory,
        neural_models,
        entry_count,
        memory_sentence_count,
        estimated_bytes: 0,
        file_bytes,
    };
    pack.estimated_bytes = estimate_pack_bytes(&pack);
    Ok(pack)
}

fn parse_f32_array(obj: &serde_json::Map<String, Value>, key: &str, path: &Path) -> Result<Vec<f32>, String> {
    let arr = obj
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Neural model in {} missing float array {key:?}", path.display()))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let n = v
            .as_f64()
            .ok_or_else(|| format!("Neural model in {} has non-numeric value in {key:?}", path.display()))?;
        if !n.is_finite() {
            return Err(format!("Neural model in {} has non-finite float in {key:?}", path.display()));
        }
        out.push(n as f32);
    }
    Ok(out)
}

fn parse_neural_block(
    val: &Value,
    default_src: &str,
    default_tgt: &str,
    path: &Path,
) -> Result<NeuralSeq2SeqModel, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| format!("Neural block in {} must be an object", path.display()))?;
    let src_lang = obj
        .get("source_language")
        .and_then(Value::as_str)
        .map(base_language)
        .unwrap_or_else(|| default_src.to_owned());
    let tgt_lang = obj
        .get("target_language")
        .and_then(Value::as_str)
        .map(base_language)
        .unwrap_or_else(|| default_tgt.to_owned());
    let embed_dim = obj
        .get("embed_dim")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("Neural model in {} missing embed_dim", path.display()))?
        as usize;
    let hidden_dim = obj
        .get("hidden_dim")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("Neural model in {} missing hidden_dim", path.display()))?
        as usize;
    if embed_dim == 0 || hidden_dim == 0 || embed_dim > 2048 || hidden_dim > 4096 {
        return Err(format!(
            "Neural model dimensions in {} out of supported bounds (embed_dim={embed_dim}, hidden_dim={hidden_dim})",
            path.display()
        ));
    }

    let src_vocab_arr = obj
        .get("src_vocab")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Neural model in {} missing src_vocab", path.display()))?;
    let mut src_vocab = HashMap::with_capacity(src_vocab_arr.len());
    for (idx, v) in src_vocab_arr.iter().enumerate() {
        let tok = v
            .as_str()
            .ok_or_else(|| format!("Neural src_vocab entry {idx} in {} must be a string", path.display()))?;
        src_vocab.insert(tok.to_lowercase(), idx);
    }

    let tgt_vocab_arr = obj
        .get("tgt_vocab")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Neural model in {} missing tgt_vocab", path.display()))?;
    let mut tgt_vocab = Vec::with_capacity(tgt_vocab_arr.len());
    for (idx, v) in tgt_vocab_arr.iter().enumerate() {
        let tok = v
            .as_str()
            .ok_or_else(|| format!("Neural tgt_vocab entry {idx} in {} must be a string", path.display()))?;
        tgt_vocab.push(tok.to_owned());
    }
    if src_vocab.is_empty() || tgt_vocab.is_empty() {
        return Err(format!("Neural model in {} has empty vocabulary", path.display()));
    }

    let bos_id = obj.get("bos_id").and_then(Value::as_u64).unwrap_or(0) as usize;
    let eos_id = obj.get("eos_id").and_then(Value::as_u64).unwrap_or(1) as usize;
    let unk_id = obj.get("unk_id").and_then(Value::as_u64).unwrap_or(0) as usize;
    let max_output_tokens = obj
        .get("max_output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(64) as usize;

    let src_embed = parse_f32_array(obj, "src_embed", path)?;
    let tgt_embed = parse_f32_array(obj, "tgt_embed", path)?;
    let enc_w = parse_f32_array(obj, "enc_w", path)?;
    let enc_b = parse_f32_array(obj, "enc_b", path)?;
    let dec_w = parse_f32_array(obj, "dec_w", path)?;
    let dec_b = parse_f32_array(obj, "dec_b", path)?;
    let out_w = parse_f32_array(obj, "out_w", path)?;
    let out_b = parse_f32_array(obj, "out_b", path)?;

    if src_embed.len() != src_vocab_arr.len() * embed_dim {
        return Err(format!("Neural src_embed shape mismatch in {}", path.display()));
    }
    if tgt_embed.len() != tgt_vocab.len() * embed_dim {
        return Err(format!("Neural tgt_embed shape mismatch in {}", path.display()));
    }
    if enc_w.len() != hidden_dim * (embed_dim + hidden_dim) || enc_b.len() != hidden_dim {
        return Err(format!("Neural encoder weight shape mismatch in {}", path.display()));
    }
    if dec_w.len() != hidden_dim * (embed_dim + hidden_dim + hidden_dim) || dec_b.len() != hidden_dim {
        return Err(format!("Neural decoder weight shape mismatch in {}", path.display()));
    }
    if out_w.len() != tgt_vocab.len() * hidden_dim || out_b.len() != tgt_vocab.len() {
        return Err(format!("Neural output projection shape mismatch in {}", path.display()));
    }

    Ok(NeuralSeq2SeqModel {
        source_language: src_lang,
        target_language: tgt_lang,
        src_vocab,
        tgt_vocab,
        bos_id: bos_id.min(tgt_vocab_arr.len().saturating_sub(1)),
        eos_id: eos_id.min(tgt_vocab_arr.len().saturating_sub(1)),
        unk_id: unk_id.min(src_vocab_arr.len().saturating_sub(1)),
        embed_dim,
        hidden_dim,
        src_embed,
        tgt_embed,
        enc_w,
        enc_b,
        dec_w,
        dec_b,
        out_w,
        out_b,
        max_output_tokens,
    })
}

fn parse_delimited_glossary(
    path: &Path,
    text: &str,
    delim: char,
    format: PackFormat,
    default_src: Option<&str>,
    default_tgt: Option<&str>,
    file_bytes: u64,
) -> Result<TranslationPack, String> {
    let mut src_lang = default_src.unwrap_or("en").to_owned();
    let mut tgt_lang = default_tgt.unwrap_or("en").to_owned();
    let mut pairs: HashMap<(String, String), HashMap<String, Vec<LexiconEntry>>> = HashMap::new();
    let mut entry_count = 0usize;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            let trimmed = comment.trim();
            if let Some(rest) = trimmed.strip_prefix("pair:") {
                if let Some((a, b)) = rest.split_once("->").or_else(|| rest.split_once(':')) {
                    if let (Ok(na), Ok(nb)) = (
                        normalize_language_tag(a, false),
                        normalize_language_tag(b, false),
                    ) {
                        src_lang = base_language(&na);
                        tgt_lang = base_language(&nb);
                    }
                }
            }
            continue;
        }

        let cols = if delim == ',' {
            parse_csv_row(line)
        } else {
            line.split(delim).map(|s| s.trim().to_owned()).collect()
        };
        if cols.len() < 2 {
            continue;
        }
        if line_idx == 0
            && cols[0].eq_ignore_ascii_case("source")
            && cols[1].eq_ignore_ascii_case("target")
        {
            continue;
        }
        let source = cols[0].trim();
        let target = cols[1].trim();
        if source.is_empty() || target.is_empty() {
            continue;
        }
        let weight = cols
            .get(2)
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|w| w.is_finite() && *w > 0.0)
            .unwrap_or(1.6);
        let pos = cols
            .get(3)
            .map(|s| PartOfSpeech::from_tag(s))
            .unwrap_or(if source.contains(' ') {
                PartOfSpeech::Phrase
            } else {
                PartOfSpeech::Other
            });
        insert_entry(
            pairs.entry((src_lang.clone(), tgt_lang.clone())).or_default(),
            source,
            target,
            weight,
            pos,
            false,
        );
        entry_count += 1;
    }

    if entry_count == 0 {
        return Err(format!(
            "Glossary {} contained no valid source/target pairs",
            path.display()
        ));
    }

    let mut pack = TranslationPack {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("glossary")
            .to_owned(),
        path: path.to_path_buf(),
        format,
        pairs,
        memory: HashMap::new(),
        neural_models: HashMap::new(),
        entry_count,
        memory_sentence_count: 0,
        estimated_bytes: 0,
        file_bytes,
    };
    pack.estimated_bytes = estimate_pack_bytes(&pack);
    Ok(pack)
}

pub fn parse_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    fields.push(cur);
    fields
}

fn parse_moses_phrase_table(
    path: &Path,
    text: &str,
    default_src: Option<&str>,
    default_tgt: Option<&str>,
    file_bytes: u64,
) -> Result<TranslationPack, String> {
    let src_lang = default_src.unwrap_or("en").to_owned();
    let tgt_lang = default_tgt.unwrap_or("en").to_owned();
    let mut pairs: HashMap<(String, String), HashMap<String, Vec<LexiconEntry>>> = HashMap::new();
    let mut entry_count = 0usize;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split(" ||| ").collect();
        if parts.len() < 2 {
            continue;
        }
        let source = parts[0].trim();
        let target = parts[1].trim();
        if source.is_empty() || target.is_empty() {
            continue;
        }
        // Moses score field contains space-separated probabilities (e.g. `0.5 0.3 0.8 0.6`);
        // convert to a positive translation weight using geometric mean of available scores.
        let weight = if let Some(scores_str) = parts.get(2) {
            let nums: Vec<f32> = scores_str
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .collect();
            if nums.is_empty() {
                1.5
            } else {
                let log_avg: f32 = nums.iter().map(|v| v.ln()).sum::<f32>() / (nums.len() as f32);
                (1.0 + log_avg.exp().clamp(0.01, 5.0)).clamp(0.1, 6.0)
            }
        } else {
            1.5
        };
        insert_entry(
            pairs.entry((src_lang.clone(), tgt_lang.clone())).or_default(),
            source,
            target,
            weight,
            if source.contains(' ') {
                PartOfSpeech::Phrase
            } else {
                PartOfSpeech::Other
            },
            false,
        );
        entry_count += 1;
    }

    if entry_count == 0 {
        return Err(format!(
            "Phrase table {} contained no valid `source ||| target` entries",
            path.display()
        ));
    }

    let mut pack = TranslationPack {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("phrase_table")
            .to_owned(),
        path: path.to_path_buf(),
        format: PackFormat::MosesPhraseTable,
        pairs,
        memory: HashMap::new(),
        neural_models: HashMap::new(),
        entry_count,
        memory_sentence_count: 0,
        estimated_bytes: 0,
        file_bytes,
    };
    pack.estimated_bytes = estimate_pack_bytes(&pack);
    Ok(pack)
}

fn parse_tmx_pack(path: &Path, text: &str, file_bytes: u64) -> Result<TranslationPack, String> {
    let mut pairs: HashMap<(String, String), HashMap<String, Vec<LexiconEntry>>> = HashMap::new();
    let mut memory: HashMap<(String, String), Vec<(String, String, f32)>> = HashMap::new();
    let mut entry_count = 0usize;
    let mut memory_sentence_count = 0usize;

    let mut rest = text;
    while let Some(tu_start) = find_tag_start(rest, "tu") {
        let after_tu = &rest[tu_start..];
        let Some(tu_end) = find_closing_tag(after_tu, "tu") else {
            break;
        };
        let tu_block = &after_tu[..tu_end];
        let mut variants: Vec<(String, String)> = Vec::new();
        let mut tuv_rest = tu_block;
        while let Some(tuv_start) = find_tag_start(tuv_rest, "tuv") {
            let after_tuv = &tuv_rest[tuv_start..];
            let Some(tag_close) = after_tuv.find('>') else {
                break;
            };
            let header = &after_tuv[..tag_close];
            let lang = extract_xml_attr(header, "xml:lang")
                .or_else(|| extract_xml_attr(header, "lang"))
                .map(|l| base_language(&l));
            let Some(tuv_end) = find_closing_tag(after_tuv, "tuv") else {
                break;
            };
            let body = &after_tuv[tag_close + 1..tuv_end];
            if let (Some(lang_code), Some(seg_start)) = (lang, find_tag_start(body, "seg")) {
                let after_seg = &body[seg_start..];
                if let (Some(seg_open_end), Some(seg_close)) =
                    (after_seg.find('>'), find_closing_tag(after_seg, "seg"))
                {
                    let seg_raw = &after_seg[seg_open_end + 1..seg_close];
                    let seg_text = decode_xml_entities(&strip_xml_tags(seg_raw)).trim().to_owned();
                    if !seg_text.is_empty() && !lang_code.is_empty() {
                        variants.push((lang_code, seg_text));
                    }
                }
            }
            tuv_rest = &after_tuv[tuv_end + 6..];
        }

        for i in 0..variants.len() {
            for j in 0..variants.len() {
                if i == j || variants[i].0 == variants[j].0 {
                    continue;
                }
                let (s_lang, s_text) = &variants[i];
                let (t_lang, t_text) = &variants[j];
                let norm_s = normalize_lookup_key(s_text);
                if !norm_s.is_empty() {
                    memory
                        .entry((s_lang.clone(), t_lang.clone()))
                        .or_default()
                        .push((norm_s, t_text.clone(), 2.2));
                    memory_sentence_count += 1;
                    // Also index short phrases (<= 6 words) into the phrase lexicon
                    if s_text.split_whitespace().count() <= 6 {
                        insert_entry(
                            pairs.entry((s_lang.clone(), t_lang.clone())).or_default(),
                            s_text,
                            t_text,
                            1.8,
                            PartOfSpeech::Phrase,
                            false,
                        );
                        entry_count += 1;
                    }
                }
            }
        }
        rest = &after_tu[tu_end + 5..];
    }

    if memory_sentence_count == 0 {
        return Err(format!(
            "TMX file {} contained no valid `<tu>` translation units",
            path.display()
        ));
    }

    let mut pack = TranslationPack {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tmx")
            .to_owned(),
        path: path.to_path_buf(),
        format: PackFormat::TmxMemory,
        pairs,
        memory,
        neural_models: HashMap::new(),
        entry_count,
        memory_sentence_count,
        estimated_bytes: 0,
        file_bytes,
    };
    pack.estimated_bytes = estimate_pack_bytes(&pack);
    Ok(pack)
}

fn find_tag_start(haystack: &str, tag: &str) -> Option<usize> {
    let needle = format!("<{tag}");
    let mut off = 0usize;
    while let Some(pos) = haystack[off..].find(&needle) {
        let abs = off + pos;
        let after = abs + needle.len();
        if let Some(ch) = haystack[after..].chars().next() {
            if ch == '>' || ch.is_whitespace() {
                return Some(abs);
            }
        }
        off = after;
    }
    None
}

fn find_closing_tag(haystack: &str, tag: &str) -> Option<usize> {
    let needle = format!("</{tag}>");
    haystack.find(&needle)
}

fn extract_xml_attr(header: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{attr}={quote}");
        if let Some(idx) = header.find(&pat) {
            let start = idx + pat.len();
            if let Some(end) = header[start..].find(quote) {
                return Some(header[start..start + end].to_owned());
            }
        }
    }
    None
}

fn strip_xml_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut inside = false;
    for ch in s.chars() {
        if ch == '<' {
            inside = true;
        } else if ch == '>' {
            inside = false;
        } else if !inside {
            out.push(ch);
        }
    }
    out
}

fn decode_xml_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let ent = &after[..semi];
            let decoded = match ent {
                "amp" => Some("&".to_owned()),
                "lt" => Some("<".to_owned()),
                "gt" => Some(">".to_owned()),
                "quot" => Some("\"".to_owned()),
                "apos" => Some("'".to_owned()),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    u32::from_str_radix(&ent[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string())
                }
                _ if ent.starts_with('#') => ent[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ => None,
            };
            if let Some(d) = decoded {
                out.push_str(&d);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn parse_po_pack(
    path: &Path,
    text: &str,
    default_src: Option<&str>,
    default_tgt: Option<&str>,
    file_bytes: u64,
) -> Result<TranslationPack, String> {
    let src_lang = default_src.unwrap_or("en").to_owned();
    let mut tgt_lang = default_tgt.unwrap_or("en").to_owned();
    let mut pairs: HashMap<(String, String), HashMap<String, Vec<LexiconEntry>>> = HashMap::new();
    let mut memory: HashMap<(String, String), Vec<(String, String, f32)>> = HashMap::new();

    #[derive(PartialEq, Eq)]
    enum Section {
        None,
        MsgId,
        MsgStr,
    }
    let mut section = Section::None;
    let mut cur_id = String::new();
    let mut cur_str = String::new();
    let mut records: Vec<(String, String)> = Vec::new();

    let flush = |id: &mut String, str_val: &mut String, records: &mut Vec<(String, String)>, tgt: &mut String| {
        if id.is_empty() && !str_val.is_empty() {
            // Header block: inspect "Language: xx\n"
            for line in str_val.lines() {
                if let Some(val) = line.strip_prefix("Language:") {
                    if let Ok(norm) = normalize_language_tag(val.trim(), false) {
                        *tgt = base_language(&norm);
                    }
                }
            }
        } else if !id.is_empty() && !str_val.is_empty() {
            records.push((std::mem::take(id), std::mem::take(str_val)));
        }
        id.clear();
        str_val.clear();
    };

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            flush(&mut cur_id, &mut cur_str, &mut records, &mut tgt_lang);
            section = Section::None;
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("msgid ") {
            if section == Section::MsgStr {
                flush(&mut cur_id, &mut cur_str, &mut records, &mut tgt_lang);
            }
            section = Section::MsgId;
            cur_id.push_str(&unescape_po_string(rest.trim()));
        } else if let Some(rest) = line.strip_prefix("msgstr ") {
            section = Section::MsgStr;
            cur_str.push_str(&unescape_po_string(rest.trim()));
        } else if line.starts_with('"') {
            let chunk = unescape_po_string(line);
            match section {
                Section::MsgId => cur_id.push_str(&chunk),
                Section::MsgStr => cur_str.push_str(&chunk),
                Section::None => {}
            }
        }
    }
    flush(&mut cur_id, &mut cur_str, &mut records, &mut tgt_lang);

    let mut entry_count = 0usize;
    let mut memory_sentence_count = 0usize;
    for (src, tgt) in records {
        let norm = normalize_lookup_key(&src);
        if norm.is_empty() {
            continue;
        }
        memory
            .entry((src_lang.clone(), tgt_lang.clone()))
            .or_default()
            .push((norm, tgt.clone(), 2.0));
        memory_sentence_count += 1;
        if src.split_whitespace().count() <= 8 {
            insert_entry(
                pairs.entry((src_lang.clone(), tgt_lang.clone())).or_default(),
                &src,
                &tgt,
                1.8,
                PartOfSpeech::Phrase,
                false,
            );
            entry_count += 1;
        }
    }

    if memory_sentence_count == 0 {
        return Err(format!(
            "Gettext PO file {} contained no translated msgid/msgstr entries",
            path.display()
        ));
    }

    let mut pack = TranslationPack {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("gettext")
            .to_owned(),
        path: path.to_path_buf(),
        format: PackFormat::GettextPo,
        pairs,
        memory,
        neural_models: HashMap::new(),
        entry_count,
        memory_sentence_count,
        estimated_bytes: 0,
        file_bytes,
    };
    pack.estimated_bytes = estimate_pack_bytes(&pack);
    Ok(pack)
}

fn unescape_po_string(quoted: &str) -> String {
    let trimmed = quoted.trim();
    let inner = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed);
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_stardict(
    ifo_path: &Path,
    default_src: Option<&str>,
    default_tgt: Option<&str>,
    cap: u64,
) -> Result<TranslationPack, String> {
    let ifo_text = read_utf8_file(ifo_path)?;
    let mut bookname = ifo_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("stardict")
        .to_owned();
    let mut idx_offset_bits = 32usize;
    let mut src_lang = default_src.unwrap_or("en").to_owned();
    let mut tgt_lang = default_tgt.unwrap_or("en").to_owned();

    for line in ifo_text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "bookname" => bookname = v.trim().to_owned(),
                "idxoffsetbits" => {
                    if let Ok(bits) = v.trim().parse::<usize>() {
                        idx_offset_bits = bits;
                    }
                }
                "source_language" => {
                    if let Ok(norm) = normalize_language_tag(v.trim(), false) {
                        src_lang = base_language(&norm);
                    }
                }
                "target_language" => {
                    if let Ok(norm) = normalize_language_tag(v.trim(), false) {
                        tgt_lang = base_language(&norm);
                    }
                }
                _ => {}
            }
        }
    }

    let idx_path = ifo_path.with_extension("idx");
    let dict_path = ifo_path.with_extension("dict");
    if !idx_path.is_file() || !dict_path.is_file() {
        return Err(format!(
            "StarDict {} requires sibling .idx and uncompressed .dict files",
            ifo_path.display()
        ));
    }
    let idx_bytes = fs::read(&idx_path).map_err(|e| format!("Read {}: {e}", idx_path.display()))?;
    let dict_bytes = fs::read(&dict_path).map_err(|e| format!("Read {}: {e}", dict_path.display()))?;
    let total_file_bytes = (ifo_text.len() + idx_bytes.len() + dict_bytes.len()) as u64;
    if total_file_bytes > cap {
        return Err(format!(
            "StarDict {} ({total_file_bytes} bytes) exceeds active memory budget ({cap} bytes)",
            ifo_path.display()
        ));
    }

    let offset_len = if idx_offset_bits == 64 { 8 } else { 4 };
    let mut pairs: HashMap<(String, String), HashMap<String, Vec<LexiconEntry>>> = HashMap::new();
    let mut pos = 0usize;
    let mut entry_count = 0usize;

    while pos < idx_bytes.len() {
        let Some(nul) = idx_bytes[pos..].iter().position(|&b| b == 0) else {
            break;
        };
        let word_bytes = &idx_bytes[pos..pos + nul];
        pos += nul + 1;
        if pos + offset_len + 4 > idx_bytes.len() {
            break;
        }
        let data_offset = if offset_len == 8 {
            u64::from_be_bytes(idx_bytes[pos..pos + 8].try_into().unwrap()) as usize
        } else {
            u32::from_be_bytes(idx_bytes[pos..pos + 4].try_into().unwrap()) as usize
        };
        pos += offset_len;
        let data_size = u32::from_be_bytes(idx_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;

        if data_offset + data_size <= dict_bytes.len() {
            if let (Ok(word), Ok(def)) = (
                std::str::from_utf8(word_bytes),
                std::str::from_utf8(&dict_bytes[data_offset..data_offset + data_size]),
            ) {
                // Take the first concise line/gloss from the dictionary payload.
                let clean_def = def
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .unwrap_or("")
                    .split([';', '|'])
                    .next()
                    .unwrap_or("")
                    .trim();
                if !word.trim().is_empty() && !clean_def.is_empty() {
                    insert_entry(
                        pairs.entry((src_lang.clone(), tgt_lang.clone())).or_default(),
                        word.trim(),
                        clean_def,
                        1.4,
                        PartOfSpeech::Other,
                        false,
                    );
                    entry_count += 1;
                }
            }
        }
    }

    if entry_count == 0 {
        return Err(format!(
            "StarDict {} contained no readable entries",
            ifo_path.display()
        ));
    }

    let mut pack = TranslationPack {
        name: bookname,
        path: ifo_path.to_path_buf(),
        format: PackFormat::StarDict,
        pairs,
        memory: HashMap::new(),
        neural_models: HashMap::new(),
        entry_count,
        memory_sentence_count: 0,
        estimated_bytes: 0,
        file_bytes: total_file_bytes,
    };
    pack.estimated_bytes = estimate_pack_bytes(&pack);
    Ok(pack)
}
