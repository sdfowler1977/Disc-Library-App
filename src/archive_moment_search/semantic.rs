//! Natural-language concept expansion, morphological normalization, BM25
//! semantic scoring, and optional pluggable AI peer integration for
//! open-vocabulary visual indexing and candidate reranking.
use super::{check, Event, Hit, R};
use crate::ai_providers::{self, Capability, Registry, Selection};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::atomic::AtomicBool,
};

/// Truthful summary of optional AI peer availability and usage for one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AiStatus {
    pub mode: String,
    pub status: String,
    pub used: bool,
    pub provider: Option<String>,
    pub reason: Option<String>,
}

impl AiStatus {
    pub fn disabled(mode: &str) -> Self {
        Self {
            mode: mode.to_owned(),
            status: "disabled".into(),
            used: false,
            provider: None,
            reason: Some("AI assist disabled for this request".into()),
        }
    }

    pub fn unavailable(mode: &str, reason: impl Into<String>) -> Self {
        Self {
            mode: mode.to_owned(),
            status: "unavailable".into(),
            used: false,
            provider: None,
            reason: Some(reason.into()),
        }
    }

    pub fn active(mode: &str, provider: impl Into<String>) -> Self {
        Self {
            mode: mode.to_owned(),
            status: "active".into(),
            used: true,
            provider: Some(provider.into()),
            reason: None,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "mode": self.mode,
            "status": self.status,
            "used": self.used,
            "provider": self.provider,
            "reason": self.reason,
        })
    }
}

pub(super) struct PeerContext {
    path: PathBuf,
    registry: Option<Registry>,
    unavailable: Option<String>,
}

impl PeerContext {
    pub(super) fn load(mode: &str) -> Self {
        let path = ai_providers::config_path(&crate::queue::home());
        if mode == "off" {
            return Self {
                path,
                registry: None,
                unavailable: Some("AI assist disabled for this request".into()),
            };
        }
        match Registry::read(&path) {
            Ok(registry) => Self {
                path,
                registry: Some(registry),
                unavailable: None,
            },
            Err(err) => Self {
                path,
                registry: None,
                unavailable: Some(err),
            },
        }
    }

    pub(super) fn vision_provider_fingerprint(&self, mode: &str) -> String {
        if mode == "off" {
            return "off".into();
        }
        let Some(reg) = &self.registry else {
            return "none".into();
        };
        match reg.select(Capability::Vision) {
            Selection::Ready(plan) => format!(
                "vision:{}:{}",
                plan.primary.id,
                plan.primary.model.as_deref().unwrap_or("")
            ),
            Selection::Unavailable { .. } => "none".into(),
        }
    }

    pub(super) fn has_vision(&self, mode: &str) -> bool {
        if mode == "off" {
            return false;
        }
        self.registry
            .as_ref()
            .is_some_and(|reg| matches!(reg.select(Capability::Vision), Selection::Ready(_)))
    }

    pub(super) fn status_for(&self, mode: &str, need: Capability) -> AiStatus {
        if mode == "off" {
            return AiStatus::disabled(mode);
        }
        let Some(reg) = &self.registry else {
            return AiStatus::unavailable(
                mode,
                self.unavailable
                    .clone()
                    .unwrap_or_else(|| "provider not configured".into()),
            );
        };
        match reg.select(need) {
            Selection::Ready(plan) => AiStatus {
                mode: mode.to_owned(),
                status: "ready".into(),
                used: false,
                provider: Some(plan.primary.id),
                reason: None,
            },
            Selection::Unavailable { note, .. } => AiStatus::unavailable(mode, note),
        }
    }

    /// Ask a configured vision peer to describe a representative keyframe for
    /// open-vocabulary visual retrieval. Never fails the indexing run if the
    /// peer is unavailable or refuses; returns deterministic fallback status.
    pub(super) fn describe_frame(
        &self,
        mode: &str,
        width: usize,
        height: usize,
        rgb: &[u8],
        measured_hint: &str,
        cancel: &AtomicBool,
    ) -> R<(Option<(String, f64)>, AiStatus)> {
        check(cancel)?;
        if mode == "off" {
            return Ok((None, AiStatus::disabled(mode)));
        }
        let Some(reg) = &self.registry else {
            return Ok((
                None,
                AiStatus::unavailable(
                    mode,
                    self.unavailable
                        .clone()
                        .unwrap_or_else(|| "provider not configured".into()),
                ),
            ));
        };
        let provider_id = match reg.select(Capability::Vision) {
            Selection::Ready(plan) => plan.primary.id,
            Selection::Unavailable { note, .. } => {
                return Ok((None, AiStatus::unavailable(mode, note)));
            }
        };
        let png = disc_library::png_encoder::from_rgb8(width as u32, height as u32, rgb)?;
        let image = format!("data:image/png;base64,{}", B64.encode(&png));
        let goal = "Describe the visible scene, subjects, objects, actions, setting, attributes, and readable text in this video frame for archive search.";
        let context = format!(
            "Reply with one concise JSON object: {{\"caption\":\"...\",\"objects\":[\"...\"],\"actions\":[\"...\"],\"setting\":\"...\",\"text\":\"...\"}} or plain concise searchable words. Measured visual cues: {measured_hint}"
        );
        match ai_providers::answer_cancellable(
            reg,
            Some(&self.path),
            goal,
            &context,
            Some(&image),
            cancel,
        ) {
            Ok(reply) => {
                let text = flatten_vision_reply(&reply);
                if text.is_empty() {
                    Ok((
                        None,
                        AiStatus::unavailable(mode, "Vision peer returned an empty description"),
                    ))
                } else {
                    Ok((Some((text, 0.95)), AiStatus::active(mode, provider_id)))
                }
            }
            Err(err) => {
                check(cancel)?;
                Ok((None, AiStatus::unavailable(mode, err)))
            }
        }
    }

    /// Ask a configured text peer to expand an open-vocabulary natural-language
    /// query into related searchable concepts. Deterministic retrieval executes
    /// the actual match against indexed observations.
    pub(super) fn expand_query(
        &self,
        mode: &str,
        query: &str,
        cancel: &AtomicBool,
    ) -> R<(Vec<String>, AiStatus)> {
        check(cancel)?;
        if mode == "off" {
            return Ok((Vec::new(), AiStatus::disabled(mode)));
        }
        let Some(reg) = &self.registry else {
            return Ok((
                Vec::new(),
                AiStatus::unavailable(
                    mode,
                    self.unavailable
                        .clone()
                        .unwrap_or_else(|| "provider not configured".into()),
                ),
            ));
        };
        let provider_id = match reg.select(Capability::Text) {
            Selection::Ready(plan) => plan.primary.id,
            Selection::Unavailable { note, .. } => {
                return Ok((Vec::new(), AiStatus::unavailable(mode, note)));
            }
        };
        let goal = "Expand a video archive search query into concise related visual, audio, speech, and text terms.";
        let context = format!(
            "Reply with JSON {{\"terms\":[\"term1\",\"term2\",...]}} containing up to 12 concise lowercase search words or short phrases related to: {query}"
        );
        match ai_providers::answer_cancellable(reg, Some(&self.path), goal, &context, None, cancel)
        {
            Ok(reply) => {
                let terms = parse_terms_reply(&reply);
                Ok((terms, AiStatus::active(mode, provider_id)))
            }
            Err(err) => {
                check(cancel)?;
                Ok((Vec::new(), AiStatus::unavailable(mode, err)))
            }
        }
    }

    /// Ask a configured peer to score the semantic relevance of real measured
    /// candidate hits against a natural-language query. The peer never invents
    /// sources or timestamps; it only scores the measured candidate list.
    pub(super) fn rerank_hits(
        &self,
        mode: &str,
        query: &str,
        hits: &mut [Hit],
        cancel: &AtomicBool,
    ) -> R<AiStatus> {
        check(cancel)?;
        if mode == "off" {
            return Ok(AiStatus::disabled(mode));
        }
        let Some(reg) = &self.registry else {
            return Ok(AiStatus::unavailable(
                mode,
                self.unavailable
                    .clone()
                    .unwrap_or_else(|| "provider not configured".into()),
            ));
        };
        let provider_id = match reg.select(Capability::Text) {
            Selection::Ready(plan) => plan.primary.id,
            Selection::Unavailable { note, .. } => {
                return Ok(AiStatus::unavailable(mode, note));
            }
        };
        if hits.len() < 2 {
            return Ok(AiStatus {
                mode: mode.to_owned(),
                status: "ready".into(),
                used: false,
                provider: Some(provider_id),
                reason: None,
            });
        }
        let top = hits.len().min(24);
        let candidates: Vec<Value> = hits[..top]
            .iter()
            .enumerate()
            .map(|(i, hit)| {
                let summary = hit
                    .events
                    .iter()
                    .map(|e| format!("[{}:{}] {}", e.channel, e.origin, e.text))
                    .collect::<Vec<_>>()
                    .join(" ; ");
                json!({
                    "index": i,
                    "start_ms": hit.start,
                    "end_ms": hit.end,
                    "summary": summary
                })
            })
            .collect();
        let goal = "Score how well each measured video archive moment matches the user's natural-language query.";
        let context = format!(
            "Reply with JSON {{\"scores\":[{{\"index\":0,\"score\":0.92}}]}} with scores in [0,1]. Query: {query}. Candidates: {}",
            Value::Array(candidates)
        );
        match ai_providers::answer_cancellable(reg, Some(&self.path), goal, &context, None, cancel)
        {
            Ok(reply) => {
                let scores = parse_rerank_reply(&reply);
                if scores.is_empty() {
                    return Ok(AiStatus::active(mode, provider_id));
                }
                for (index, ai_score) in scores {
                    if let Some(hit) = hits.get_mut(index) {
                        let clamped = ai_score.clamp(0.0, 1.0);
                        hit.score = (0.55 * clamped + 0.45 * hit.score).clamp(0.0, 1.0);
                    }
                }
                Ok(AiStatus::active(mode, provider_id))
            }
            Err(err) => {
                check(cancel)?;
                Ok(AiStatus::unavailable(mode, err))
            }
        }
    }
}

fn extract_json_object(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end > start {
        serde_json::from_str::<Value>(&trimmed[start..=end]).ok()
    } else {
        None
    }
}

fn flatten_vision_reply(raw: &str) -> String {
    let mut parts = Vec::new();
    if let Some(v) = extract_json_object(raw) {
        for key in ["caption", "setting", "text"] {
            if let Some(s) = v[key].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                parts.push(s.to_owned());
            }
        }
        for key in ["objects", "actions", "attributes", "tags"] {
            if let Some(arr) = v[key].as_array() {
                for item in arr {
                    if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        parts.push(s.to_owned());
                    }
                }
            }
        }
    } else {
        let cleaned = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        if !cleaned.is_empty() {
            parts.push(cleaned);
        }
    }
    parts.join(" ")
}

fn parse_terms_reply(raw: &str) -> Vec<String> {
    let Some(v) = extract_json_object(raw) else {
        return Vec::new();
    };
    let Some(arr) = v["terms"].as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| item.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .take(16)
        .collect()
}

fn parse_rerank_reply(raw: &str) -> Vec<(usize, f64)> {
    let Some(v) = extract_json_object(raw) else {
        return Vec::new();
    };
    let Some(arr) = v["scores"].as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let idx = item["index"].as_u64()? as usize;
            let score = item["score"].as_f64()?;
            if score.is_finite() {
                Some((idx, score))
            } else {
                None
            }
        })
        .collect()
}

/// Deterministic morphological normalizer (Porter-style suffix stripping plus
/// common English irregulars) for natural-language retrieval.
pub(super) fn stem(word: &str) -> String {
    let w = word.to_ascii_lowercase();
    match w.as_str() {
        "speaking" | "speaks" | "spoken" | "spoke" | "speaker" | "speakers" => {
            return "speech".into()
        }
        "talking" | "talks" | "talked" | "talker" => return "voice".into(),
        "singing" | "sings" | "sang" | "sung" | "singer" => return "music".into(),
        "moving" | "moves" | "moved" | "movement" | "movements" => return "motion".into(),
        "panning" | "panned" | "pans" => return "pan".into(),
        "tilting" | "tilted" | "tilts" => return "tilt".into(),
        "zooming" | "zoomed" | "zooms" => return "zoom".into(),
        "fading" | "faded" | "fades" => return "fade".into(),
        "cutting" | "cuts" => return "cut".into(),
        "reading" | "reads" | "written" | "writes" | "writing" | "says" | "saying" => {
            return "text".into()
        }
        "scenery" | "scenes" | "shots" | "frames" | "pictures" | "images" => return "scene".into(),
        "boxes" | "rectangles" | "rectangular" => return "rectangle".into(),
        "squares" => return "square".into(),
        "circles" | "circular" | "round" | "balls" | "ball" => return "circle".into(),
        "triangles" | "triangular" => return "triangle".into(),
        "beaches" => return "beach".into(),
        "skies" => return "sky".into(),
        "waters" | "waves" | "oceans" | "seas" | "lakes" | "rivers" => return "water".into(),
        "trees" | "forests" | "woods" | "plants" | "leaves" | "grass" => return "vegetation".into(),
        "voices" | "dialogues" | "conversations" => return "voice".into(),
        "songs" | "melodies" | "soundtracks" | "musics" => return "music".into(),
        "brighter" | "brightest" | "brightly" => return "bright".into(),
        "darker" | "darkest" | "darkly" | "darkness" => return "dark".into(),
        "quieter" | "quietest" | "quietly" => return "quiet".into(),
        "louder" | "loudest" | "loudly" => return "loud".into(),
        "colors" | "colours" | "colourful" | "colorful" => return "colorful".into(),
        "grey" | "greyscale" | "grayscale" => return "gray".into(),
        _ => {}
    }
    if w.len() <= 3 {
        return w;
    }
    if let Some(base) = w.strip_suffix("ies") {
        if base.len() >= 2 {
            return format!("{base}y");
        }
    }
    for suffix in ["ing", "ed", "es", "ly", "er", "est"] {
        if let Some(base) = w.strip_suffix(suffix) {
            if base.len() >= 3 {
                return base.to_owned();
            }
        }
    }
    if let Some(base) = w.strip_suffix('s') {
        if base.len() >= 3 && !base.ends_with('s') {
            return base.to_owned();
        }
    }
    w
}

/// Natural-language filler words ignored in descriptive queries (never dropped
/// inside quoted phrases or literal single-word OCR/speech queries).
pub(super) fn is_stopword(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "the"
            | "of"
            | "with"
            | "in"
            | "on"
            | "is"
            | "are"
            | "was"
            | "were"
            | "at"
            | "to"
            | "for"
            | "by"
            | "from"
            | "into"
            | "onto"
            | "near"
            | "over"
            | "under"
            | "around"
            | "about"
            | "shows"
            | "showing"
            | "shown"
            | "displaying"
            | "displays"
            | "featuring"
            | "features"
            | "contains"
            | "containing"
            | "and"
            | "very"
            | "really"
            | "quite"
            | "towards"
            | "toward"
            | "across"
            | "moment"
            | "moments"
            | "clip"
            | "clips"
            | "video"
            | "footage"
            | "where"
            | "there"
            | "some"
            | "someone"
            | "person"
            | "people"
            | "man"
            | "woman"
            | "something"
            | "anything"
            | "that"
            | "this"
            | "its"
            | "their"
    )
}

/// Words that signal the user is referring to on-screen text / signage (OCR).
pub(super) fn is_ocr_cue(word: &str) -> bool {
    matches!(
        word,
        "sign"
            | "signs"
            | "signage"
            | "title"
            | "titles"
            | "card"
            | "label"
            | "labels"
            | "banner"
            | "headline"
            | "caption"
            | "subtitle"
            | "reading"
            | "reads"
            | "written"
            | "writing"
            | "text"
            | "word"
            | "words"
            | "lettering"
            | "slate"
            | "credits"
            | "logo"
            | "says"
            | "saying"
    )
}

/// Words that signal the user is referring to spoken audio / dialogue / sound.
pub(super) fn is_speech_cue(word: &str) -> bool {
    matches!(
        word,
        "speech"
            | "spoken"
            | "speak"
            | "speaking"
            | "speaks"
            | "speaker"
            | "voice"
            | "voices"
            | "dialogue"
            | "dialog"
            | "talk"
            | "talking"
            | "talks"
            | "conversation"
            | "narrator"
            | "narration"
            | "announcement"
            | "interview"
            | "audio"
            | "sound"
            | "music"
            | "song"
            | "melody"
            | "singing"
            | "soundtrack"
            | "alarm"
            | "siren"
            | "beep"
            | "tone"
            | "applause"
            | "crowd"
            | "percussion"
            | "bang"
    )
}

/// Semantic concept expansions for open-vocabulary natural-language matching.
/// Visual concepts never cross-contaminate literal speech/OCR channels.
pub(super) fn concept_expansions(word: &str, channel: &str) -> &'static [&'static str] {
    if channel == "visual" {
        match word {
            "shot" | "frame" | "picture" | "screen" | "background" | "view" | "scenery" => {
                &["scene"]
            }
            "colourful" | "saturated" | "vivid" | "vibrant" => &["colorful", "vivid"],
            "dim" | "shadowy" | "gloomy" | "evening" | "midnight" => &["dark", "night"],
            "night" | "nighttime" => &["night", "dark"],
            "light" | "sunny" | "daylight" | "daytime" | "illuminated" => &["bright"],
            "monochrome" | "greyscale" | "grayscale" | "bw" => &["monochrome"],
            "grey" => &["gray"],
            "scarlet" | "crimson" | "ruby" | "maroon" => &["red"],
            "golden" | "gold" | "amber" => &["yellow", "orange", "warm"],
            "violet" | "magenta" | "lavender" => &["purple"],
            "teal" | "turquoise" | "aqua" => &["cyan"],
            "azure" | "cobalt" | "navy" => &["blue"],
            "emerald" | "lime" | "olive" => &["green"],
            "ocean" | "sea" | "lake" | "river" | "coast" | "coastal" | "waves" | "wave"
            | "marine" => &["water", "outdoor", "horizon"],
            "beach" | "shore" | "shoreline" | "sand" | "desert" | "dunes" => {
                &["sand", "beach", "outdoor"]
            }
            "grass" | "trees" | "tree" | "forest" | "woods" | "greenery" | "foliage"
            | "nature" | "park" | "meadow" | "garden" | "jungle" => {
                &["vegetation", "landscape", "outdoor", "green"]
            }
            "sky" | "clouds" | "cloudy" | "heavens" => &["sky", "outdoor", "horizon"],
            "dusk" | "dawn" | "sunrise" | "twilight" => &["sunset", "warm", "orange"],
            "outside" | "outdoors" | "exterior" => &["outdoor"],
            "inside" | "indoors" | "interior" | "room" => &["indoor"],
            "circular" | "round" | "ball" | "sphere" | "disc" | "disk" => &["circle", "ellipse"],
            "box" | "rectangular" | "block" | "panel" | "card" | "sign" => {
                &["rectangle", "square"]
            }
            "moves" | "moving" | "movement" | "action" | "dynamic" => &["motion"],
            "rightward" | "rightwards" => &["right"],
            "leftward" | "leftwards" => &["left"],
            "upward" | "upwards" => &["up"],
            "downward" | "downwards" => &["down"],
            "stationary" | "static" | "frozen" | "calm" | "steady" | "tripod" => &["still"],
            "cuts" | "transition" | "change" | "switch" => &["cut"],
            "panning" | "pan" => &["pan", "motion"],
            "tilting" | "tilt" => &["tilt", "motion"],
            "zooming" | "zoom" => &["zoom", "motion"],
            "fading" | "fade" => &["fade"],
            "architecture" | "building" | "city" | "urban" | "street" | "geometric" => {
                &["structured", "vertical", "horizontal"]
            }
            "busy" | "detailed" | "complex" => &["textured", "cluttered"],
            "clean" | "simple" | "plain" | "empty" => &["minimal", "solid"],
            "warm" | "warmth" => &["warm", "orange", "red", "yellow"],
            "cool" | "cold" | "icy" => &["cool", "blue", "cyan"],
            _ => &[],
        }
    } else if channel == "speech" {
        match word {
            "speaking" | "speak" | "speaks" | "spoken" | "speaker" | "talk" | "talking"
            | "talks" | "conversation" | "narrator" | "narration" | "interview"
            | "announcement" | "dialogue" | "dialog" | "human" => &["speech", "voice", "dialogue"],
            "song" | "melody" | "singing" | "soundtrack" | "instrumental" | "tune"
            | "musical" => &["music", "melody", "song"],
            "siren" | "alarm" | "beep" | "whistle" | "ringing" => &["tone", "alarm", "beep"],
            "bang" | "clap" | "crash" | "explosion" | "drum" | "percussion" => {
                &["percussion", "bang"]
            }
            "crowd" | "applause" | "cheering" | "noise" => &["applause", "crowd"],
            "english" => &["english", "eng"],
            "spanish" => &["spanish", "spa"],
            "french" => &["french", "fra"],
            "german" => &["german", "deu"],
            "italian" => &["italian", "ita"],
            "portuguese" => &["portuguese", "por"],
            "russian" => &["russian", "rus"],
            "japanese" => &["japanese", "jpn"],
            "korean" => &["korean", "kor"],
            "chinese" | "mandarin" => &["chinese", "zho"],
            "arabic" => &["arabic", "ara"],
            "hindi" => &["hindi", "hin"],
            _ => &[],
        }
    } else {
        &[]
    }
}

/// BM25 + semantic concept similarity scorer over an indexed title's events.
pub(super) struct CorpusStats {
    doc_count: usize,
    avg_len: f64,
    df: HashMap<String, usize>,
}

impl CorpusStats {
    pub(super) fn build(tokens: &[Vec<String>]) -> Self {
        let doc_count = tokens.len().max(1);
        let total_len: usize = tokens.iter().map(Vec::len).sum();
        let avg_len = (total_len as f64 / doc_count as f64).max(1.0);
        let mut df: HashMap<String, usize> = HashMap::new();
        for doc in tokens {
            let mut seen = HashSet::<String>::new();
            for term in doc {
                if seen.insert(term.clone()) {
                    *df.entry(term.clone()).or_default() += 1;
                }
                let s = stem(term);
                if s != *term {
                    let key = format!("~{s}");
                    if seen.insert(key.clone()) {
                        *df.entry(key).or_default() += 1;
                    }
                }
            }
        }
        Self {
            doc_count,
            avg_len,
            df,
        }
    }

    fn idf(&self, key: &str) -> f64 {
        let n = self.doc_count as f64;
        let df = self.df.get(key).copied().unwrap_or(0) as f64;
        ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1)
    }

    /// Compute a normalized [0, 1] BM25 + semantic concept coverage score for
    /// a multi-word natural-language query against one event.
    pub(super) fn semantic_score(
        &self,
        query_words: &[String],
        event: &Event,
        event_tokens: &[String],
    ) -> f64 {
        if query_words.is_empty() || event_tokens.is_empty() {
            return 0.0;
        }
        let k1 = 1.2;
        let b = 0.75;
        let dl = event_tokens.len() as f64;
        let event_stems: Vec<String> = event_tokens.iter().map(|t| stem(t)).collect();
        let mut matched_weight = 0.0;
        let mut total_weight = 0.0;
        let mut matched_terms = 0usize;

        for raw in query_words {
            if is_stopword(raw) {
                continue;
            }
            // Cue words like "sign", "reading", "title" act as channel hints for OCR,
            // not required literal text inside the recognized sign itself.
            if event.channel == "ocr" && is_ocr_cue(raw) {
                continue;
            }
            let stemmed = stem(raw);
            let expansions = concept_expansions(raw, &event.channel);
            let stem_expansions = if expansions.is_empty() {
                concept_expansions(&stemmed, &event.channel)
            } else {
                expansions
            };

            let weight = self.idf(raw).min(3.0);
            total_weight += weight;

            // 1. Exact token match (highest fidelity)
            let exact_tf = event_tokens.iter().filter(|t| *t == raw).count() as f64;
            if exact_tf > 0.0 {
                let bm25 = (exact_tf * (k1 + 1.0)) / (exact_tf + k1 * (1.0 - b + b * dl / self.avg_len));
                matched_weight += weight * (bm25 / (k1 + 1.0)).clamp(0.75, 1.0);
                matched_terms += 1;
                continue;
            }

            // 2. Stemmed match
            let stem_tf = event_stems.iter().filter(|s| *s == &stemmed).count() as f64;
            if stem_tf > 0.0 {
                matched_weight += weight * 0.85;
                matched_terms += 1;
                continue;
            }

            // 3. Semantic concept expansion match (visual/speech ontologies)
            if !stem_expansions.is_empty() {
                let hits = stem_expansions
                    .iter()
                    .filter(|cand| {
                        event_tokens.iter().any(|t| t == *cand)
                            || event_stems.iter().any(|s| s == *cand)
                    })
                    .count();
                if hits > 0 {
                    let frac = (hits as f64 / stem_expansions.len() as f64).clamp(0.65, 0.95);
                    matched_weight += weight * frac;
                    matched_terms += 1;
                    continue;
                }
            }
        }

        if total_weight == 0.0 || matched_terms == 0 {
            return 0.0;
        }
        let coverage = (matched_weight / total_weight).clamp(0.0, 1.0);
        // Require at least half the non-stopword concepts to match (or all if 1-2 concepts)
        // unless this is a longer descriptive natural-language query (>= 3 concepts).
        let effective_concepts = query_words
            .iter()
            .filter(|w| !is_stopword(w) && !(event.channel == "ocr" && is_ocr_cue(w)))
            .count();
        if effective_concepts <= 2 && matched_terms < effective_concepts {
            return 0.0;
        }
        if effective_concepts >= 3 && matched_terms * 2 < effective_concepts {
            return 0.0;
        }
        (event.confidence * (0.25 + 0.75 * coverage)).clamp(0.0, 1.0)
    }
}
