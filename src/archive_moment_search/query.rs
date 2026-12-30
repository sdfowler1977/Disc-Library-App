//! Word postings are per title. Sequence joins never cross a source boundary.
//! Supports structured exact queries, simultaneous (`while`/`during`) and
//! ordered (`then`/`followed by`/`->`) multi-step queries, negation (`not`/`without`),
//! open-vocabulary natural-language semantic scoring, phonetic spoken spotting,
//! and image/video/audio-conditioned multimodal fusion.
use super::{check, semantic, speech, vision, Document, Event, Hit, Options, R};
use std::{collections::HashMap, sync::atomic::AtomicBool};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepJoin {
    /// Strictly increasing start time (`then`, `followed by`, `->`, `→`).
    After,
    /// Temporally overlapping interval (`while`, `during`).
    Overlap,
}

#[derive(Debug)]
struct Clause {
    channel: String,
    words: Vec<String>,
    excluded: Vec<String>,
    phrase: bool,
}

#[derive(Debug)]
pub(super) struct Query {
    steps: Vec<Vec<Clause>>,
    joins: Vec<StepJoin>,
}

/// Optional search-time reference conditioning media decoded once per search.
#[derive(Default)]
pub(super) struct Conditioning {
    pub image: Option<vision::Example>,
    pub video: Option<(String, Vec<vision::VisualFrame>)>,
    pub audio: Option<(String, Vec<speech::AcousticFrame>)>,
}

impl Conditioning {
    pub(super) fn is_empty(&self) -> bool {
        self.image.is_none() && self.video.is_none() && self.audio.is_none()
    }
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn split_negation(raw: Vec<String>, phrase: bool) -> (Vec<String>, Vec<String>) {
    if phrase {
        return (raw, Vec::new());
    }
    let mut positive = Vec::new();
    let mut excluded = Vec::new();
    let mut neg_next = false;
    for w in raw {
        if matches!(w.as_str(), "not" | "without") {
            neg_next = true;
            continue;
        }
        if neg_next {
            excluded.push(w);
            neg_next = false;
        } else {
            positive.push(w);
        }
    }
    (positive, excluded)
}

fn clause(text: &str) -> R<Clause> {
    let (channel, body) = match text.trim().split_once(':') {
        Some((key, body)) if !key.contains('"') => (
            match key.trim() {
                "scene" | "visual" => "visual",
                "ocr" | "text" => "ocr",
                "speech" | "spoken" | "voice" | "audio" => "speech",
                _ => return Err(format!("Unknown moment channel {key}")),
            },
            body.trim(),
        ),
        _ => ("", text.trim()),
    };
    let phrase = body.starts_with('"') && body.ends_with('"');
    let raw_words = words(body);
    if raw_words.is_empty() || body.contains('"') && (!phrase || body.matches('"').count() != 2) {
        return Err("Each query step needs words or a quoted phrase".into());
    }
    let (positive, excluded) = split_negation(raw_words, phrase);
    if positive.is_empty() {
        return Err("Each query step needs at least one positive search term".into());
    }
    Ok(Clause {
        channel: channel.into(),
        words: positive,
        excluded,
        phrase,
    })
}

fn event_has_excluded(excluded: &[String], event: &Event, tokens: &[String]) -> bool {
    if excluded.is_empty() {
        return false;
    }
    let stems: Vec<String> = tokens.iter().map(|t| semantic::stem(t)).collect();
    for neg in excluded {
        let ns = semantic::stem(neg);
        if tokens.iter().any(|t| t == neg) || stems.iter().any(|s| s == &ns) {
            return true;
        }
        for exp in semantic::concept_expansions(neg, &event.channel) {
            if tokens.iter().any(|t| t == *exp) || stems.iter().any(|s| s == *exp) {
                return true;
            }
        }
    }
    false
}

/// Apply single-word visual synonym folding for exact lookup (preserving
/// existing structured visual behavior).
fn visual_synonym(word: &str) -> &str {
    match word {
        "a" | "an" | "the" | "of" | "with" | "in" | "on" | "is" | "at" | "to" | "shows"
        | "showing" | "and" | "very" | "from" | "towards" | "across" => "",
        "shot" | "frame" | "picture" | "screen" | "background" | "view" => "scene",
        "colourful" | "saturated" | "vivid" => "colorful",
        "dim" | "shadowy" => "dark",
        "light" | "sunny" => "bright",
        "monochrome" | "greyscale" | "grayscale" => "monochrome",
        "grey" => "gray",
        "scarlet" | "crimson" => "red",
        "golden" | "gold" => "yellow",
        "violet" => "purple",
        "ocean" | "sea" | "lake" => "water",
        "grass" | "trees" | "forest" | "greenery" => "vegetation",
        "outside" | "outdoors" => "outdoor",
        "circular" | "round" | "ball" => "circle",
        "box" | "rectangular" => "rectangle",
        "moves" | "moving" | "movement" | "action" => "motion",
        "rightward" | "rightwards" => "right",
        "leftward" | "leftwards" => "left",
        "upward" | "upwards" => "up",
        "downward" | "downwards" => "down",
        "stationary" | "static" | "frozen" => "still",
        "cuts" | "transition" | "change" => "cut",
        _ => word,
    }
}

fn clip_event(mut event: Event, opts: &Options) -> Option<Event> {
    if event.end <= opts.start || (opts.end != 0 && event.start >= opts.end) {
        return None;
    }
    event.start = event.start.max(opts.start);
    if opts.end != 0 {
        event.end = event.end.min(opts.end);
    }
    if event.end > event.start {
        Some(event)
    } else {
        None
    }
}

fn conditioning_events(
    doc: &Document,
    cond: &Conditioning,
    opts: &Options,
    cancel: &AtomicBool,
) -> R<Vec<Event>> {
    let mut out = Vec::new();
    if opts.visual {
        if let Some(img) = &cond.image {
            out.extend(vision::match_image_query(
                img,
                &doc.visual_frames,
                doc.duration,
                opts.visual_confidence,
                cancel,
            )?);
        }
        if let Some((name, vframes)) = &cond.video {
            out.extend(vision::match_video_query(
                name,
                vframes,
                &doc.visual_frames,
                doc.duration,
                opts.visual_confidence,
                cancel,
            )?);
        }
    }
    if opts.speech {
        if let Some((name, aframes)) = &cond.audio {
            out.extend(speech::match_audio_query(
                name,
                aframes,
                &doc.acoustic_frames,
                opts.speech_confidence,
                cancel,
            )?);
        }
    }
    Ok(out
        .into_iter()
        .filter_map(|e| clip_event(e, opts))
        .collect())
}

/// Condition-only search when `query` is blank but reference image/video/audio is supplied.
pub(super) fn search_conditioned_only(
    path: &str,
    doc: &Document,
    cond: &Conditioning,
    opts: &Options,
    cancel: &AtomicBool,
) -> R<Vec<Hit>> {
    let events = conditioning_events(doc, cond, opts, cancel)?;
    Ok(events
        .into_iter()
        .map(|event| Hit {
            path: path.to_owned(),
            duration: doc.duration,
            start: event.start,
            end: event.end,
            score: event.confidence,
            events: vec![event],
        })
        .collect())
}

impl Query {
    pub(super) fn parse(input: &str) -> R<Self> {
        let text = format!(
            " {} ",
            input
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        );
        let mut steps = Vec::new();
        let mut joins = Vec::new();
        let mut alternatives = Vec::new();
        let mut quoted = false;
        let mut start = 0;
        let mut i = 0;
        while i < text.len() {
            let tail = &text[i..];
            if tail.starts_with('"') {
                quoted = !quoted;
            }
            let delimiter = [
                (" followed by ", Some(StepJoin::After)),
                (" and then ", Some(StepJoin::After)),
                (" then ", Some(StepJoin::After)),
                (" while ", Some(StepJoin::Overlap)),
                (" during ", Some(StepJoin::Overlap)),
                ("->", Some(StepJoin::After)),
                ("→", Some(StepJoin::After)),
                ("|", None),
            ]
            .into_iter()
            .find(|(sep, _)| !quoted && tail.starts_with(sep));
            if let Some((separator, join)) = delimiter {
                alternatives.push(clause(&text[start..i])?);
                if let Some(j) = join {
                    steps.push(std::mem::take(&mut alternatives));
                    joins.push(j);
                }
                i += separator.len();
                start = i;
            } else {
                i += tail.chars().next().unwrap().len_utf8();
            }
        }
        alternatives.push(clause(&text[start..])?);
        steps.push(alternatives);
        Ok(Self { steps, joins })
    }

    #[cfg(test)]
    pub(super) fn search(
        &self,
        path: &str,
        duration: u64,
        events: &[Event],
        opts: &Options,
        cancel: &AtomicBool,
    ) -> R<Vec<Hit>> {
        let empty_doc = Document {
            stamp: String::new(),
            analysis: String::new(),
            captions: opts.captions,
            duration,
            events: events.to_vec(),
            visual_frames: Vec::new(),
            acoustic_frames: Vec::new(),
        };
        self.search_document(path, &empty_doc, &Conditioning::default(), &[], opts, cancel)
    }

    pub(super) fn search_document(
        &self,
        path: &str,
        doc: &Document,
        cond: &Conditioning,
        ai_terms: &[String],
        opts: &Options,
        cancel: &AtomicBool,
    ) -> R<Vec<Hit>> {
        let mut working_events: Vec<Event> = doc.events.clone();
        // If uncaptioned audio frames exist and speech is enabled, add
        // open-vocabulary phonetic matches for explicit `speech:` clauses that
        // did not match existing transcripts/examples.
        if opts.speech && !doc.acoustic_frames.is_empty() {
            let mut phonetic_phrases: Vec<String> = Vec::new();
            for alts in &self.steps {
                for c in alts {
                    if c.channel == "speech" {
                        let non_cue: Vec<&str> = c
                            .words
                            .iter()
                            .map(String::as_str)
                            .filter(|w| !semantic::is_speech_cue(w) && !semantic::is_stopword(w))
                            .collect();
                        if !non_cue.is_empty() {
                            let phrase = non_cue.join(" ");
                            // Only run phonetic spotting if no transcript/caption/example already
                            // contains all words of this speech clause.
                            let already_present = working_events.iter().any(|e| {
                                e.channel == "speech"
                                    && opts.accepts(e)
                                    && {
                                        let ew = words(&e.text);
                                        non_cue.iter().all(|w| ew.iter().any(|t| t == w))
                                    }
                            });
                            if !already_present && !phonetic_phrases.contains(&phrase) {
                                phonetic_phrases.push(phrase);
                            }
                        }
                    }
                }
            }
            for phrase in phonetic_phrases {
                let hits = speech::match_phonetic_query(
                    &phrase,
                    &doc.acoustic_frames,
                    opts.phonetic_confidence,
                    cancel,
                )?;
                working_events.extend(hits);
            }
            working_events.sort_by(|a, b| {
                a.start
                    .cmp(&b.start)
                    .then_with(|| a.channel.cmp(&b.channel))
                    .then_with(|| a.text.cmp(&b.text))
            });
        }

        let events = &working_events;
        let mut postings: HashMap<String, Vec<usize>> = HashMap::new();
        let mut tokens = Vec::with_capacity(events.len());
        let mut active_indices = Vec::new();
        for (i, event) in events.iter().enumerate() {
            check(cancel)?;
            let terms = words(&event.text);
            if opts.accepts(event)
                && event.end > opts.start
                && (opts.end == 0 || event.start < opts.end)
            {
                active_indices.push(i);
                for word in &terms {
                    let indices = postings.entry(word.clone()).or_default();
                    if indices.last() != Some(&i) {
                        indices.push(i);
                    }
                }
            }
            tokens.push(terms);
        }
        let corpus = semantic::CorpusStats::build(&tokens);

        // Work backwards. Keep the best complete suffix for each anchor, so a
        // locally good match can never hide a later viable step of a sequence.
        let mut suffix: Vec<Hit> = Vec::new();
        for (depth, alternatives) in self.steps.iter().rev().enumerate() {
            let mut candidates = std::collections::BTreeMap::<usize, f64>::new();
            for c in alternatives {
                let has_ocr_cue = c.channel.is_empty() && c.words.iter().any(|w| semantic::is_ocr_cue(w));
                let has_speech_cue = c.channel.is_empty() && c.words.iter().any(|w| semantic::is_speech_cue(w));

                for channel in ["visual", "ocr", "speech"] {
                    if !c.channel.is_empty() && c.channel != channel {
                        continue;
                    }
                    // 1. Exact / visual-synonym fast posting lookup (preserves exact legacy scoring).
                    let terms: Vec<_> = c
                        .words
                        .iter()
                        .map(|word| {
                            if channel == "visual" && !c.phrase {
                                visual_synonym(word)
                            } else {
                                word.as_str()
                            }
                        })
                        .filter(|w| !w.is_empty())
                        .collect();
                    let mut exact_matched = false;
                    if let Some(indices) = terms
                        .iter()
                        .map(|word| postings.get(*word).map_or(&[][..], Vec::as_slice))
                        .min_by_key(|entries| entries.len())
                    {
                        for &i in indices {
                            let event = &events[i];
                            if channel != event.channel
                                || event_has_excluded(&c.excluded, event, &tokens[i])
                            {
                                continue;
                            }
                            let haystack = &tokens[i];
                            let contiguous =
                                haystack.windows(terms.len()).any(|slice| slice == terms);
                            if !contiguous
                                && (c.phrase
                                    || !terms.iter().all(|word| haystack.iter().any(|s| s == word)))
                            {
                                continue;
                            }
                            let ratio = terms.len() as f64 / haystack.len() as f64;
                            let score = event.confidence
                                * (0.65 + 0.2 * f64::from(contiguous) + 0.15 * ratio.min(1.));
                            let value = candidates.entry(i).or_default();
                            *value = value.max(score);
                            exact_matched = true;
                        }
                    }

                    // 2. Open-vocabulary natural-language semantic scoring (non-quoted clauses):
                    // Handles morphological inflections, broader visual/audio/speech ontologies,
                    // cross-modal cues ("sign reading exit", "person speaking in english"),
                    // and optional AI-expanded concepts without loosening quoted phrases or
                    // channel isolation.
                    if !c.phrase && (!exact_matched || c.words.len() >= 2) {
                        // Do not run semantic expansion on single short non-concept tokens in OCR/speech
                        // (e.g. "fir" must not fuzzy-match "first"), unless the word has an ontology entry
                        // or is inflected/multi-word.
                        let allow_semantic = c.words.len() >= 2
                            || !semantic::concept_expansions(&c.words[0], channel).is_empty()
                            || semantic::stem(&c.words[0]) != c.words[0]
                            || !ai_terms.is_empty();
                        if !allow_semantic {
                            continue;
                        }
                        let mut query_bag = c.words.clone();
                        if !ai_terms.is_empty() && c.channel.is_empty() {
                            for t in ai_terms {
                                for w in words(t) {
                                    if !query_bag.contains(&w) {
                                        query_bag.push(w);
                                    }
                                }
                            }
                        }
                        for &i in &active_indices {
                            let event = &events[i];
                            if event.channel != channel
                                || event_has_excluded(&c.excluded, event, &tokens[i])
                            {
                                continue;
                            }
                            // For OCR semantic matching without explicit ocr:, require an OCR cue
                            // word (e.g. "sign reading exit") or stemmed/exact overlap with content.
                            if channel == "ocr" && c.channel.is_empty() && !has_ocr_cue {
                                continue;
                            }
                            // If query clearly names speech cues ("person speaking in english")
                            // let speech channel score naturally; if query has only OCR cues, skip visual.
                            let _ = has_speech_cue;
                            let sem = corpus.semantic_score(&c.words, event, &tokens[i]);
                            let ai_bonus = if !ai_terms.is_empty() && sem < opts.semantic_threshold
                            {
                                corpus.semantic_score(&query_bag, event, &tokens[i]) * 0.85
                            } else {
                                0.0
                            };
                            let score = sem.max(ai_bonus);
                            if score >= opts.semantic_threshold && score > 0.0 {
                                let value = candidates.entry(i).or_default();
                                *value = value.max(score);
                            }
                        }
                    }
                }
            }

            let mut next = Vec::new();
            let join = if depth == 0 {
                StepJoin::After
            } else {
                self.joins[self.steps.len() - 1 - depth]
            };
            let best = RangeBest::new(&suffix);
            for (i, score) in candidates {
                check(cancel)?;
                let Some(event) = clip_event(events[i].clone(), opts) else {
                    continue;
                };
                let mut hit = Hit {
                    path: path.to_owned(),
                    duration: doc.duration,
                    start: event.start,
                    end: event.end,
                    score,
                    events: vec![event],
                };
                if depth != 0 {
                    let chosen: Option<&Hit> = match join {
                        StepJoin::After => {
                            let left = suffix.partition_point(|s| s.start <= hit.start);
                            let right = if opts.gap == 0 {
                                suffix.len()
                            } else {
                                suffix
                                    .partition_point(|s| s.start <= hit.end.saturating_add(opts.gap))
                            };
                            best.get(left, right)
                        }
                        StepJoin::Overlap => {
                            // Simultaneous/overlapping step (`while` / `during`):
                            // find highest-scoring suffix step overlapping `[hit.start, hit.end)`.
                            suffix
                                .iter()
                                .filter(|s| s.start < hit.end && hit.start < s.end)
                                .max_by(|a, b| {
                                    a.score
                                        .total_cmp(&b.score)
                                        .then_with(|| b.start.cmp(&a.start))
                                })
                        }
                    };
                    let Some(tail) = chosen else {
                        continue;
                    };
                    hit.start = hit.start.min(tail.start);
                    hit.end = hit.end.max(tail.end);
                    hit.score += tail.score;
                    hit.events.extend_from_slice(&tail.events);
                }
                next.push(hit);
            }
            if next.is_empty() {
                return Ok(next);
            }
            // Keep `suffix` sorted by `start` for RangeBest binary search on the next step.
            next.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.end.cmp(&b.end)));
            suffix = next;
        }
        for hit in &mut suffix {
            hit.score /= self.steps.len() as f64;
        }

        // Fuse with search-time image/video/audio conditioning when provided.
        if !cond.is_empty() {
            let cond_events = conditioning_events(doc, cond, opts, cancel)?;
            if cond_events.is_empty() {
                return Ok(Vec::new());
            }
            let mut fused = Vec::new();
            for mut hit in suffix {
                // Keep hits that overlap (or sit within max_gap_ms of) a conditioned visual/audio match.
                let matched = cond_events
                    .iter()
                    .filter(|ce| {
                        let gap = opts.gap;
                        ce.start <= hit.end.saturating_add(gap)
                            && hit.start <= ce.end.saturating_add(gap)
                    })
                    .max_by(|a, b| a.confidence.total_cmp(&b.confidence));
                if let Some(ce) = matched {
                    hit.start = hit.start.min(ce.start);
                    hit.end = hit.end.max(ce.end);
                    hit.score = (0.55 * hit.score + 0.45 * ce.confidence).clamp(0.0, 1.0);
                    hit.events.push(ce.clone());
                    hit.events.sort_by_key(|e| e.start);
                    fused.push(hit);
                }
            }
            return Ok(fused);
        }

        Ok(suffix)
    }
}

struct RangeBest<'a>(Vec<Option<&'a Hit>>);

fn better<'a>(a: Option<&'a Hit>, b: Option<&'a Hit>) -> Option<&'a Hit> {
    match (a, b) {
        (Some(x), Some(y)) if x.score > y.score || (x.score == y.score && x.start <= y.start) => a,
        _ => b.or(a),
    }
}

impl<'a> RangeBest<'a> {
    fn new(items: &'a [Hit]) -> Self {
        let n = items.len();
        let mut tree = vec![None; n];
        tree.extend(items.iter().map(Some));
        for i in (1..n).rev() {
            tree[i] = better(tree[i * 2], tree[i * 2 + 1]);
        }
        Self(tree)
    }
    fn get(&self, start: usize, end: usize) -> Option<&'a Hit> {
        let n = self.0.len() / 2;
        let (mut l, mut r) = (start + n, end + n);
        let mut result = None;
        while l < r {
            if l % 2 == 1 {
                result = better(result, self.0[l]);
                l += 1;
            }
            if r % 2 == 1 {
                r -= 1;
                result = better(result, self.0[r]);
            }
            l /= 2;
            r /= 2;
        }
        result
    }
}
