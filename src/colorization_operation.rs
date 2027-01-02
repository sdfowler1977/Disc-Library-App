//! File, presentation-timeline, multi-format export, and pluggable AI
//! proposer/critic/refiner handling for video colorization.
use crate::ai_providers::{
    self, Auth, Capability, Endpoint, HttpTransport, ProviderKind, Registry, Selection,
    StdioTransport, Task, Transport,
};
use crate::autopilot::{Advisor, AiRouter, DecisionSource, VerifiedProposal};
use crate::color_scopes::{
    frame_resident_bytes, media, read_source, refuse_existing_destination, reserve_budget,
    stage_picture, still_source, Frame, Staged, VideoSelection, MOVIE_WRITER,
};
use crate::container_recording::{
    AudioTrackSource, ContainerEncodeOptions, ContainerMediaSink, ExtraAudioTrackConfig,
    RecordingAudioCodec, RecordingContainer, RecordingVideoCodec,
};
use crate::video_colorization::{
    analyze_scene, checkpoint, compute_parameter_diff, critique_frame,
    propose_deterministic_settings, refine_deterministic_settings, AcceleratorMode, Colorizer,
    ColorizationCritique, ParameterDiff, Reference, SceneAnalysis, SemanticAnchor, Settings,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::AtomicBool;

type R<T> = Result<T, String>;

fn path<'a>(value: &'a Value, key: &str) -> R<&'a Path> {
    value[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(Path::new)
        .ok_or_else(|| format!("A {key} path is required"))
}

fn index(value: &Value, key: &str) -> R<usize> {
    value[key]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("{key} must be a nonnegative integer within this system's range"))
}

fn opt_index(value: &Value, key: &str, default: usize) -> R<usize> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(_) => index(value, key),
    }
}

fn opt_number(value: &Value, key: &str, default: f64) -> R<f64> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}

fn parse_anchors(value: &Value) -> R<Vec<SemanticAnchor>> {
    let Some(raw) = value.get("semantic_anchors") else {
        return Ok(Vec::new());
    };
    if raw.is_null() {
        return Ok(Vec::new());
    }
    let arr = raw
        .as_array()
        .ok_or("semantic_anchors must be a JSON array")?;
    let mut anchors = Vec::with_capacity(arr.len());
    for entry in arr {
        anchors.push(SemanticAnchor::from_json(entry)?);
    }
    Ok(anchors)
}

fn parse_prompt(value: &Value) -> R<Option<String>> {
    match value.get("prompt") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let text = v.as_str().ok_or("prompt must be text")?.trim();
            if text.is_empty() {
                Ok(None)
            } else {
                Ok(Some(text.chars().take(512).collect()))
            }
        }
    }
}

fn settings(input: &Value) -> R<Settings> {
    let number = |key: &str| input[key].as_f64().ok_or_else(|| format!("Invalid {key}"));
    let accelerator = match input.get("accelerator").and_then(Value::as_str) {
        Some(text) if !text.trim().is_empty() => AcceleratorMode::parse(text)?,
        Some(_) => AcceleratorMode::Auto,
        None if input.get("accelerator").is_none() || input["accelerator"].is_null() => {
            AcceleratorMode::Auto
        }
        None => return Err("Invalid accelerator".into()),
    };
    let settings = Settings {
        saturation: number("saturation")?,
        reference_strength: number("reference_strength")?,
        propagation: number("propagation")?,
        scene_threshold: number("scene_threshold")?,
        tolerance: number("tolerance")?,
        search_radius: index(input, "search_radius")?,
        patch_radius: index(input, "patch_radius")?,
        workers: index(input, "workers")?,
        accelerator,
        semantic_strength: opt_number(input, "semantic_strength", 1.0)?,
        color_temperature: opt_number(input, "color_temperature", 0.0)?,
        refinement_passes: opt_index(input, "refinement_passes", 2)?,
        semantic_anchors: parse_anchors(input)?,
        prompt: parse_prompt(input)?,
    };
    settings.validate()?;
    Ok(settings)
}

fn settings_to_json(s: &Settings) -> Value {
    json!({
        "saturation": s.saturation,
        "reference_strength": s.reference_strength,
        "propagation": s.propagation,
        "scene_threshold": s.scene_threshold,
        "tolerance": s.tolerance,
        "search_radius": s.search_radius,
        "patch_radius": s.patch_radius,
        "workers": s.workers,
        "accelerator": s.accelerator.key(),
        "semantic_strength": s.semantic_strength,
        "color_temperature": s.color_temperature,
        "refinement_passes": s.refinement_passes,
        "semantic_anchors": s.semantic_anchors.iter().map(SemanticAnchor::to_json).collect::<Vec<_>>(),
        "prompt": s.prompt,
    })
}

fn action_of(input: &Value) -> R<&str> {
    match input.get("action") {
        None | Some(Value::Null) => Ok("colorize"),
        Some(v) => match v.as_str().map(str::trim) {
            Some("") | Some("colorize") => Ok("colorize"),
            Some("propose") => Ok("propose"),
            Some("critique") => Ok("critique"),
            Some("refine") => Ok("refine"),
            Some(other) => Err(format!(
                "Unknown video_colorization action '{other}' (expected colorize, propose, critique, or refine)"
            )),
            None => Err("action must be text".into()),
        },
    }
}

fn bitrate_kbps_of(input: &Value) -> R<u32> {
    match input.get("bitrate_kbps") {
        None | Some(Value::Null) => Ok(8000),
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .filter(|&x| x > 0)
                .ok_or("bitrate_kbps must be a positive integer")?;
            Ok(n)
        }
    }
}

fn video_codec_of(input: &Value) -> R<String> {
    match input.get("video_codec") {
        None | Some(Value::Null) => Ok("auto".to_owned()),
        Some(v) => {
            let raw = v
                .as_str()
                .ok_or("video_codec must be text")?
                .trim()
                .to_ascii_lowercase();
            if raw.is_empty() || raw == "auto" || raw == "png" {
                Ok(if raw.is_empty() { "auto".to_owned() } else { raw })
            } else {
                // Validate eagerly via container_recording parser.
                let _ = RecordingVideoCodec::parse(&raw)?;
                Ok(raw)
            }
        }
    }
}

fn ai_assist_of(input: &Value) -> R<bool> {
    match input.get("ai_assist") {
        None | Some(Value::Null) => Ok(false),
        Some(v) => v.as_bool().ok_or_else(|| "ai_assist must be boolean".into()),
    }
}

struct Keyframe<'a> {
    at: usize,
    path: &'a Path,
    frame: usize,
}

struct Timeline<'a> {
    source: &'a Path,
    selection: &'a str,
    keys: Vec<Keyframe<'a>>,
    loaded: Vec<(usize, Reference)>,
    settings: Settings,
    colorizer: Colorizer,
}

impl<'a> Timeline<'a> {
    fn new(input: &'a Value) -> R<Self> {
        let source = path(input, "source")?;
        let settings = settings(input)?;
        let selection = input["reference_selection"]
            .as_str()
            .ok_or("Missing reference_selection")?;
        let mut keys = Vec::new();
        if input.get("reference").is_some() && !input["reference"].is_null() {
            keys.push(Keyframe {
                at: 0,
                path: path(input, "reference")?,
                frame: if input.get("reference_frame").is_some()
                    && !input["reference_frame"].is_null()
                {
                    index(input, "reference_frame")?
                } else {
                    0
                },
            });
        } else if input.get("reference_frame").is_some() && !input["reference_frame"].is_null() {
            return Err("reference_frame requires a reference path".into());
        }
        if let Some(list) = input["references"].as_array() {
            for row in list {
                keys.push(Keyframe {
                    at: index(row, "at")?,
                    path: path(row, "path")?,
                    frame: if row.get("frame").is_some() {
                        index(row, "frame")?
                    } else {
                        0
                    },
                });
            }
        }
        keys.sort_unstable_by_key(|k| k.at);
        if let Some(pair) = keys.windows(2).find(|p| p[0].at == p[1].at) {
            return Err(format!(
                "Multiple references assigned to source frame {}",
                pair[0].at
            ));
        }
        Ok(Self {
            source,
            selection,
            keys,
            loaded: Vec::new(),
            settings: settings.clone(),
            colorizer: Colorizer::new(settings)?,
        })
    }

    fn active(&self, frame: usize) -> Vec<(usize, f64)> {
        if self.keys.is_empty() {
            return Vec::new();
        }
        let next = self.keys.partition_point(|k| k.at <= frame);
        if next == 0 {
            return vec![(0, 1.0)];
        }
        let left = next - 1;
        let from = self.keys[left].at;
        if next == self.keys.len() || from == frame || self.selection == "previous" {
            return vec![(left, 1.0)];
        }
        let to = self.keys[next].at;
        if self.selection == "nearest" {
            return vec![(
                if frame - from <= to - frame {
                    left
                } else {
                    next
                },
                1.0,
            )];
        }
        let t = (frame - from) as f64 / (to - from) as f64;
        vec![(left, 1.0 - t), (next, t)]
    }

    fn process(&mut self, frame: &mut Frame, stop: &AtomicBool) -> R<()> {
        checkpoint(stop)?;
        let ordinal = self.colorizer.stats.frames;
        let active = self.active(ordinal);
        self.loaded
            .retain(|(i, _)| active.iter().any(|(k, _)| k == i));
        for &(i, _) in &active {
            if self.loaded.iter().any(|(k, _)| *k == i) {
                continue;
            }
            let key = &self.keys[i];
            let painted =
                read_source(key.path, VideoSelection::Frame(key.frame), true).map_err(|e| {
                    format!("Reference {} frame {}: {e}", key.path.display(), key.frame)
                })?;
            let _paint = reserve_budget(frame_resident_bytes(&painted.frame))?;
            checkpoint(stop)?;
            let original;
            let anchor = if ordinal == key.at {
                frame as &Frame
            } else {
                original = read_source(self.source, VideoSelection::Frame(key.at), true)
                    .map_err(|e| format!("Reference position {}: {e}", key.at))?;
                &original.frame
            };
            let _anchor = reserve_budget(frame_resident_bytes(anchor))?;
            let reference =
                Reference::new(anchor, &painted.frame, &self.settings, stop).map_err(|e| {
                    format!("Reference {} frame {}: {e}", key.path.display(), key.frame)
                })?;
            self.loaded.push((i, reference));
        }
        let hints: Vec<_> = active
            .iter()
            .map(|&(i, w)| {
                let guide = self
                    .loaded
                    .iter()
                    .find(|(k, _)| *k == i)
                    .expect("loaded active reference");
                (&guide.1, w)
            })
            .collect();
        let locked = active.iter().any(|&(i, _)| self.keys[i].at == ordinal);
        self.colorizer.apply(frame, &hints, locked, stop)
    }
}

// ---------------------------------------------------------------------------
// R13 Pluggable Multi-Provider AI Proposer / Critic / Refiner / Parameter-Diff
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdvisorRole {
    Propose,
    Critique,
    Refine,
}

impl AdvisorRole {
    fn key(self) -> &'static str {
        match self {
            Self::Propose => "propose",
            Self::Critique => "critique",
            Self::Refine => "refine",
        }
    }
}

/// Typed observation fed to the deterministic and optional AI advisor.
/// Carries no host paths or user identity.
pub struct ColorizationObservation {
    role: AdvisorRole,
    current: Settings,
    scene: SceneAnalysis,
    critique: Option<ColorizationCritique>,
    feedback: Option<String>,
    preview_data_url: Option<String>,
}

/// Structured advisor output containing proposed settings, semantic anchors,
/// exact parameter diffs, and optional critic commentary.
#[derive(Clone, Debug)]
pub struct ColorizationProposal {
    pub proposed: Settings,
    pub diff: Vec<ParameterDiff>,
    pub rationale: String,
    pub critic_notes: Vec<String>,
    pub provider_id: Option<String>,
}

/// Feature-level AI advisor implementing the product's `Advisor` contract.
/// Deterministic analysis always runs first; any configured provider refines
/// parameters and semantic anchors within validated bounds without ever
/// executing output directly.
pub struct ColorizationAdvisor;

impl Advisor<ColorizationObservation, ColorizationProposal> for ColorizationAdvisor {
    fn propose_deterministic(obs: &ColorizationObservation) -> ColorizationProposal {
        match obs.role {
            AdvisorRole::Propose => {
                let (proposed, diff) = propose_deterministic_settings(&obs.scene, &obs.current);
                ColorizationProposal {
                    proposed,
                    diff,
                    rationale: format!(
                        "Deterministic multi-scale scene analysis classified '{}' (horizon {:.2}, ambiguity {:.2})",
                        obs.scene.scene_class, obs.scene.estimated_horizon, obs.scene.ambiguity_score
                    ),
                    critic_notes: Vec::new(),
                    provider_id: None,
                }
            }
            AdvisorRole::Critique | AdvisorRole::Refine => {
                let critique = obs.critique.as_ref();
                let (proposed, diff) = match critique {
                    Some(c) => refine_deterministic_settings(
                        c,
                        &obs.scene,
                        &obs.current,
                        obs.feedback.as_deref(),
                    ),
                    None => propose_deterministic_settings(&obs.scene, &obs.current),
                };
                let notes = critique
                    .map(|c| {
                        c.findings
                            .iter()
                            .filter_map(|f| f["message"].as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                ColorizationProposal {
                    proposed,
                    diff,
                    rationale: match obs.role {
                        AdvisorRole::Critique => {
                            "Deterministic quality inspection completed".to_owned()
                        }
                        _ => "Deterministic recursive refinement applied to measured findings"
                            .to_owned(),
                    },
                    critic_notes: notes,
                    provider_id: None,
                }
            }
        }
    }

    fn refine_with_ai(
        obs: &ColorizationObservation,
        baseline: ColorizationProposal,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<ColorizationProposal> {
        let mut task = build_ai_task(obs, &baseline);
        let candidates = select_ai_candidates(ai.registry(), obs.preview_data_url.is_some());
        let candidates = match candidates {
            Ok(list) => list,
            Err(note) => {
                return VerifiedProposal {
                    proposal: baseline,
                    source: DecisionSource::Deterministic,
                    fallback: Some(note),
                };
            }
        };
        let mut last_error = "No configured AI provider answered".to_owned();
        for mut provider in candidates {
            if provider.kind == ProviderKind::Workflow {
                last_error = format!(
                    "Provider {} requires a node graph and cannot answer colorization proposals",
                    provider.id
                );
                continue;
            }
            // Match MCP/ACP task bindings if needed.
            if provider.kind == ProviderKind::Mcp {
                task.tool = Some(
                    provider
                        .model
                        .clone()
                        .unwrap_or_else(|| "video_colorization_advisor".to_owned()),
                );
            } else if provider.kind == ProviderKind::Acp {
                task.session = Some("video-colorization".to_owned());
            }
            // Refresh expired OAuth tokens automatically.
            if let Auth::OAuth(ref token) = provider.auth {
                if token.expired(ai_providers::now()) {
                    let config = ai_providers::config_path(&crate::queue::home());
                    match ai_providers::refresh_token(&provider, token, ai.transport()) {
                        Ok(mut fresh) => {
                            if fresh.refresh.is_none() {
                                fresh.refresh = token.refresh.clone();
                            }
                            let _ = ai_providers::persist_oauth_token(&config, &provider.id, &fresh);
                            provider.auth = Auth::OAuth(fresh);
                        }
                        Err(e) => {
                            last_error = format!("OAuth refresh failed for {}: {e}", provider.id);
                            continue;
                        }
                    }
                }
            }
            match ai.ask(&task, &provider) {
                Ok(reply) => match parse_ai_proposal(&obs.current, &baseline, &reply.text, &provider.id)
                {
                    Ok(refined) => {
                        return VerifiedProposal {
                            proposal: refined,
                            source: DecisionSource::Refined,
                            fallback: None,
                        };
                    }
                    Err(err) => last_error = format!("{}: {err}", provider.id),
                },
                Err(err) => last_error = format!("{}: {err}", provider.id),
            }
        }
        VerifiedProposal {
            proposal: baseline,
            source: DecisionSource::Deterministic,
            fallback: Some(last_error),
        }
    }
}

fn select_ai_candidates(
    registry: &Registry,
    has_image: bool,
) -> Result<Vec<ai_providers::Provider>, String> {
    let needs: &[Capability] = if has_image {
        &[Capability::Vision, Capability::Plan, Capability::Text]
    } else {
        &[Capability::Plan, Capability::Text]
    };
    let mut last_note = "provider not configured".to_owned();
    for &need in needs {
        match registry.select(need) {
            Selection::Ready(plan) => {
                let mut list = Vec::with_capacity(1 + plan.fallback.len());
                list.push(plan.primary);
                list.extend(plan.fallback);
                return Ok(list);
            }
            Selection::Unavailable { note, .. } => last_note = note,
        }
    }
    Err(last_note)
}

fn build_ai_task(obs: &ColorizationObservation, baseline: &ColorizationProposal) -> Task {
    let goal = match obs.role {
        AdvisorRole::Propose => {
            "Act as a colorization proposer. Inspect the scene telemetry (and attached preview if present) \
             and return ONE JSON object with optional keys: saturation (finite and nonnegative), reference_strength (0..1), \
             propagation (0..1), scene_threshold (0..1), tolerance (positive and finite), search_radius (nonnegative integer), \
             patch_radius (nonnegative integer), semantic_strength (0..2), color_temperature (-1..1), \
             refinement_passes (nonnegative integer), semantic_anchors (array of {x,y,radius,red,green,blue,weight,label}), \
             reasons (object mapping field name to short reason), rationale (string). \
             Return JSON only; deterministic execution remains authority."
        }
        AdvisorRole::Critique => {
            "Act as a colorization critic. Inspect the measured quality metrics and scene telemetry \
             and return ONE JSON object with optional keys: critic_notes (array of strings identifying \
             semantic hue issues, gamut clipping, or edge bleed), suggested parameter changes \
             (saturation, tolerance, semantic_strength, color_temperature, refinement_passes, propagation, \
             semantic_anchors), reasons (object), rationale (string). Return JSON only."
        }
        AdvisorRole::Refine => {
            "Act as a colorization refiner. Given the current parameters, measured critique metrics, and \
             optional user feedback, return ONE JSON object refining parameters and semantic_anchors to \
             improve naturalness, edge fidelity, and semantic accuracy. Include reasons (object) and \
             rationale (string). Return JSON only."
        }
    };
    let context = json!({
        "role": obs.role.key(),
        "current_settings": settings_to_json(&obs.current),
        "baseline_proposal": settings_to_json(&baseline.proposed),
        "scene_analysis": obs.scene.to_json(),
        "critique": obs.critique.as_ref().map(ColorizationCritique::to_json),
        "user_feedback": obs.feedback,
    });
    let mut task = Task::new(goal).with_context(&context.to_string());
    if let Some(url) = &obs.preview_data_url {
        task.image = Some(url.clone());
    }
    task
}

fn extract_json_object(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        return Some(trimmed);
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    (end > start).then_some(&trimmed[start..=end])
}

fn parse_ai_proposal(
    current: &Settings,
    baseline: &ColorizationProposal,
    answer: &str,
    provider_id: &str,
) -> R<ColorizationProposal> {
    let body = extract_json_object(answer).ok_or("AI reply contained no JSON object")?;
    let parsed: Value =
        serde_json::from_str(body).map_err(|e| format!("AI reply is not valid JSON: {e}"))?;
    let obj = parsed
        .as_object()
        .ok_or("AI reply root must be a JSON object")?;
    let mut proposed = baseline.proposed.clone();
    let mut reasons = BTreeMap::new();
    if let Some(map) = obj.get("reasons").and_then(Value::as_object) {
        for (k, v) in map {
            if let Some(s) = v.as_str() {
                reasons.insert(k.clone(), s.chars().take(240).collect());
            }
        }
    }

    let set_f64 = |key: &str, target: &mut f64| -> R<()> {
        if let Some(v) = obj.get(key) {
            let n = v
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("AI field '{key}' is not a finite number"))?;
            *target = n;
        }
        Ok(())
    };
    let set_usize = |key: &str, target: &mut usize| -> R<()> {
        if let Some(v) = obj.get(key) {
            let n = v
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| format!("AI field '{key}' is not a whole number"))?;
            *target = n;
        }
        Ok(())
    };

    set_f64("saturation", &mut proposed.saturation)?;
    set_f64("reference_strength", &mut proposed.reference_strength)?;
    set_f64("propagation", &mut proposed.propagation)?;
    set_f64("scene_threshold", &mut proposed.scene_threshold)?;
    set_f64("tolerance", &mut proposed.tolerance)?;
    set_f64("semantic_strength", &mut proposed.semantic_strength)?;
    set_f64("color_temperature", &mut proposed.color_temperature)?;
    set_usize("search_radius", &mut proposed.search_radius)?;
    set_usize("patch_radius", &mut proposed.patch_radius)?;
    set_usize("refinement_passes", &mut proposed.refinement_passes)?;

    if let Some(anchors_val) = obj.get("semantic_anchors") {
        let arr = anchors_val
            .as_array()
            .ok_or("AI field 'semantic_anchors' must be an array")?;
        let mut parsed_anchors = Vec::new();
        parsed_anchors
            .try_reserve_exact(arr.len())
            .map_err(|e| format!("Could not allocate AI semantic anchors: {e}"))?;
        for entry in arr {
            parsed_anchors.push(SemanticAnchor::from_json(entry)?);
        }
        proposed.semantic_anchors = parsed_anchors;
    }

    if let Some(prompt_val) = obj.get("prompt") {
        if prompt_val.is_null() {
            proposed.prompt = None;
        } else if let Some(s) = prompt_val.as_str() {
            let trimmed = s.trim();
            proposed.prompt = (!trimmed.is_empty()).then(|| trimmed.chars().take(512).collect());
        } else {
            return Err("AI field 'prompt' must be text or null".into());
        }
    }

    proposed.validate()?;
    let diff = compute_parameter_diff(current, &proposed, &reasons);
    let rationale = obj
        .get("rationale")
        .and_then(Value::as_str)
        .map(|s| s.chars().take(400).collect())
        .unwrap_or_else(|| format!("AI proposal refined via provider '{provider_id}'"));
    let mut critic_notes = baseline.critic_notes.clone();
    if let Some(notes) = obj.get("critic_notes").and_then(Value::as_array) {
        for note in notes.iter().take(16) {
            if let Some(s) = note.as_str() {
                critic_notes.push(s.chars().take(240).collect());
            }
        }
    }

    Ok(ColorizationProposal {
        proposed,
        diff,
        rationale,
        critic_notes,
        provider_id: Some(provider_id.to_owned()),
    })
}

fn transport_for_registry(registry: &Registry) -> R<Box<dyn Transport>> {
    for need in [Capability::Vision, Capability::Plan, Capability::Text] {
        if let Selection::Ready(plan) = registry.select(need) {
            return Ok(match plan.primary.endpoint {
                Endpoint::Http { .. } => Box::new(HttpTransport),
                Endpoint::Stdio { .. } => Box::new(StdioTransport::new()),
            });
        }
    }
    Ok(Box::new(HttpTransport))
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn frame_preview_data_url(frame: &Frame) -> Option<String> {
    // Downsample to at most 160px on the long edge so AI Vision payloads stay compact.
    let max_side = frame.width.max(frame.height);
    let step = (max_side / 160).max(1);
    let w = frame.width.div_ceil(step).max(1);
    let h = frame.height.div_ceil(step).max(1);
    let mut small = Frame::new(w, h).ok()?;
    small.depth = 8;
    for y in 0..h {
        let sy = (y * step).min(frame.height - 1);
        for x in 0..w {
            let sx = (x * step).min(frame.width - 1);
            let si = sy * frame.width + sx;
            let di = y * w + x;
            small.red[di] = frame.red[si];
            small.green[di] = frame.green[si];
            small.blue[di] = frame.blue[si];
        }
    }
    let png = media::encode_png(&small).ok()?;
    Some(format!("data:image/png;base64,{}", base64_encode(&png)))
}

fn run_advisor(
    obs: &ColorizationObservation,
    ai_assist: bool,
) -> (VerifiedProposal<ColorizationProposal>, &'static str) {
    let baseline = ColorizationAdvisor::propose_deterministic(obs);
    if !ai_assist {
        return (
            VerifiedProposal {
                proposal: baseline,
                source: DecisionSource::Deterministic,
                fallback: Some("AI assist not enabled; deterministic proposal returned".to_owned()),
            },
            "disabled",
        );
    }
    let config = ai_providers::config_path(&crate::queue::home());
    let registry = match Registry::read(&config) {
        Ok(reg) => reg,
        Err(_) => {
            return (
                VerifiedProposal {
                    proposal: baseline,
                    source: DecisionSource::Deterministic,
                    fallback: Some("provider not configured".to_owned()),
                },
                "provider_not_configured",
            );
        }
    };
    if !registry.enabled || registry.providers.is_empty() {
        return (
            VerifiedProposal {
                proposal: baseline,
                source: DecisionSource::Deterministic,
                fallback: Some("provider not configured".to_owned()),
            },
            "provider_not_configured",
        );
    }
    let transport = match transport_for_registry(&registry) {
        Ok(t) => t,
        Err(err) => {
            return (
                VerifiedProposal {
                    proposal: baseline,
                    source: DecisionSource::Deterministic,
                    fallback: Some(err),
                },
                "ai_unavailable",
            );
        }
    };
    let router = AiRouter::new(&registry, transport.as_ref());
    let verified = ColorizationAdvisor::refine_with_ai(obs, baseline, &router);
    let ai_status = match verified.source {
        DecisionSource::Refined => "refined",
        DecisionSource::Deterministic => {
            if verified
                .fallback
                .as_deref()
                .is_some_and(|s| s.to_ascii_lowercase().contains("not configured") || s.to_ascii_lowercase().contains("no provider"))
            {
                "provider_not_configured"
            } else {
                "ai_unavailable"
            }
        }
    };
    (verified, ai_status)
}

fn run_advisor_action(action: &str, input: &Value, stop: &AtomicBool) -> R<Value> {
    checkpoint(stop)?;
    let source_path = path(input, "source")?;
    let current = settings(input)?;
    let ai_assist = ai_assist_of(input)?;
    let feedback = input
        .get("feedback")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    let source = read_source(source_path, VideoSelection::Default, true)?.frame;
    let _mem = reserve_budget(frame_resident_bytes(&source).saturating_mul(3))?;
    checkpoint(stop)?;

    let scene = analyze_scene(&source, &current, stop)?;
    let role = match action {
        "propose" => AdvisorRole::Propose,
        "critique" => AdvisorRole::Critique,
        "refine" => AdvisorRole::Refine,
        _ => unreachable!(),
    };

    // For critique and refine, measure actual colorized frame (or supplied candidate).
    let (before_critique, preview_frame) = if matches!(role, AdvisorRole::Critique | AdvisorRole::Refine)
    {
        let colorized = if let Some(cand_val) = input.get("candidate").filter(|v| !v.is_null()) {
            let cand_path = cand_val
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .map(Path::new)
                .ok_or("candidate must be a nonempty file path")?;
            read_source(cand_path, VideoSelection::Default, true)?.frame
        } else {
            let mut copy = source.clone();
            let mut engine = Colorizer::new(current.clone())?;
            engine.apply(&mut copy, &[], false, stop)?;
            copy
        };
        let critique = critique_frame(&source, &colorized, &scene, &current)?;
        (Some(critique), colorized)
    } else {
        (None, source.clone())
    };

    let obs = ColorizationObservation {
        role,
        current: current.clone(),
        scene: scene.clone(),
        critique: before_critique.clone(),
        feedback: feedback.clone(),
        preview_data_url: if ai_assist {
            frame_preview_data_url(&preview_frame)
        } else {
            None
        },
    };
    let (verified, ai_status) = run_advisor(&obs, ai_assist);

    // For refine, also measure after-metrics deterministically so the user sees
    // verified before vs after quality evidence before accepting!
    let after_critique = if role == AdvisorRole::Refine {
        let mut refined_preview = source.clone();
        let mut engine = Colorizer::new(verified.proposal.proposed.clone())?;
        engine.apply(&mut refined_preview, &[], false, stop)?;
        Some(critique_frame(
            &source,
            &refined_preview,
            &scene,
            &verified.proposal.proposed,
        )?)
    } else {
        None
    };

    Ok(json!({
        "action": action,
        "status": "pending_acceptance",
        "source": source_path,
        "ai_assist": ai_assist,
        "ai_status": ai_status,
        "decision_source": match verified.source {
            DecisionSource::Refined => "ai_refined",
            DecisionSource::Deterministic => "deterministic",
        },
        "provider_id": verified.proposal.provider_id,
        "ai_fallback_reason": verified.fallback,
        "rationale": verified.proposal.rationale,
        "critic_notes": verified.proposal.critic_notes,
        "scene_analysis": scene.to_json(),
        "current_settings": settings_to_json(&current),
        "proposed_settings": settings_to_json(&verified.proposal.proposed),
        "parameter_diff": verified.proposal.diff.iter().map(ParameterDiff::to_json).collect::<Vec<_>>(),
        "metrics": before_critique.as_ref().map(ColorizationCritique::to_json),
        "after_metrics": after_critique.as_ref().map(ColorizationCritique::to_json),
    }))
}

// ---------------------------------------------------------------------------
// Still & Video Multi-Format Export
// ---------------------------------------------------------------------------

fn narrow_16_to_8(v: u16) -> u8 {
    ((u32::from(v) * 255 + 32768) / 65535) as u8
}

fn frame_to_rgba16_interleaved(frame: &Frame) -> Vec<u16> {
    let n = frame.width * frame.height;
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let a = frame.alpha.as_ref().map_or(65535u16, |al| al[i]);
        out.extend_from_slice(&[frame.red[i], frame.green[i], frame.blue[i], a]);
    }
    out
}

fn frame_to_rgb8(frame: &Frame) -> Vec<u8> {
    let n = frame.width * frame.height;
    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        out.push(narrow_16_to_8(frame.red[i]));
        out.push(narrow_16_to_8(frame.green[i]));
        out.push(narrow_16_to_8(frame.blue[i]));
    }
    out
}

fn frame_to_bgra8(frame: &Frame) -> Vec<u8> {
    let n = frame.width * frame.height;
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        out.push(narrow_16_to_8(frame.blue[i]));
        out.push(narrow_16_to_8(frame.green[i]));
        out.push(narrow_16_to_8(frame.red[i]));
        out.push(frame.alpha.as_ref().map_or(255u8, |a| narrow_16_to_8(a[i])));
    }
    out
}

fn frame_to_rgba16_quads(frame: &Frame) -> Vec<[u16; 4]> {
    let n = frame.width * frame.height;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = frame.alpha.as_ref().map_or(65535u16, |al| al[i]);
        out.push([frame.red[i], frame.green[i], frame.blue[i], a]);
    }
    out
}

fn frame_from_precision(
    decoded: crate::footage::PrecisionFrame,
    header: &crate::footage::PrecisionHeader,
) -> R<Frame> {
    let picture = match decoded {
        crate::footage::PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        crate::footage::PrecisionFrame::Rgb16(picture) => picture,
    };
    let width = usize::try_from(picture.width()).map_err(|_| "Picture width exceeds host range")?;
    let height = usize::try_from(picture.height()).map_err(|_| "Picture height exceeds host range")?;
    if width != header.width || height != header.height {
        return Err("Decoded picture geometry changed within the source".into());
    }
    let mut frame = Frame::new(width, height)?;
    for (index, pixel) in picture.pixels().iter().enumerate() {
        frame.red[index] = pixel.r;
        frame.green[index] = pixel.g;
        frame.blue[index] = pixel.b;
    }
    frame.depth = header.bit_depth;
    frame.alpha = picture.alpha().map(<[u16]>::to_vec);
    frame.primaries = Some(header.color.primaries);
    frame.transfer = Some(header.color.transfer_characteristics);
    frame.matrix = Some(header.color.matrix_coefficients);
    Ok(frame)
}

/// Pure-Rust uncompressed true-color TGA (24-bit BGR or 32-bit BGRA, top-down).
fn encode_tga(frame: &Frame) -> R<Vec<u8>> {
    let w = u16::try_from(frame.width).map_err(|_| "Picture width exceeds TGA 16-bit limit")?;
    let h = u16::try_from(frame.height).map_err(|_| "Picture height exceeds TGA 16-bit limit")?;
    let has_alpha = frame.alpha.is_some();
    let bpp = if has_alpha { 32u8 } else { 24u8 };
    let descriptor = 0x20u8 | if has_alpha { 8 } else { 0 }; // top-left origin
    let n = frame.width * frame.height;
    let mut out = Vec::with_capacity(18 + n * usize::from(bpp / 8));
    out.extend_from_slice(&[
        0, // id length
        0, // color map type
        2, // uncompressed true-color
        0, 0, 0, 0, 0, // color map spec
        0, 0, // x origin
        0, 0, // y origin
    ]);
    out.extend_from_slice(&w.to_le_bytes());
    out.extend_from_slice(&h.to_le_bytes());
    out.push(bpp);
    out.push(descriptor);
    for i in 0..n {
        out.push(narrow_16_to_8(frame.blue[i]));
        out.push(narrow_16_to_8(frame.green[i]));
        out.push(narrow_16_to_8(frame.red[i]));
        if let Some(a) = &frame.alpha {
            out.push(narrow_16_to_8(a[i]));
        }
    }
    Ok(out)
}

fn encode_qoi(frame: &Frame) -> R<Vec<u8>> {
    let _w = u32::try_from(frame.width).map_err(|_| "Picture width exceeds QOI limit")?;
    let _h = u32::try_from(frame.height).map_err(|_| "Picture height exceeds QOI limit")?;
    let has_alpha = frame.alpha.is_some();
    let channels = if has_alpha {
        crate::qoi_sequence::ChannelMode::Rgba
    } else {
        crate::qoi_sequence::ChannelMode::Rgb
    };
    let mut enc = crate::qoi_sequence::QoiEncoder::new(
        frame.width,
        frame.height,
        channels,
        crate::qoi_sequence::ColorSpace::Srgb,
    );
    let row_stride = frame.width * 4;
    let mut row = vec![0u8; row_stride];
    for y in 0..frame.height {
        let base = y * frame.width;
        for x in 0..frame.width {
            let off = x * 4;
            row[off] = narrow_16_to_8(frame.red[base + x]);
            row[off + 1] = narrow_16_to_8(frame.green[base + x]);
            row[off + 2] = narrow_16_to_8(frame.blue[base + x]);
            row[off + 3] = frame
                .alpha
                .as_ref()
                .map_or(255u8, |a| narrow_16_to_8(a[base + x]));
        }
        enc.write_row(&row)?;
    }
    Ok(enc.finish())
}

fn stage_still_output(
    output: &Path,
    format: &str,
    frame: &Frame,
    workers: usize,
    stop: &AtomicBool,
) -> R<(Staged, String)> {
    let has_alpha = frame.alpha.is_some();
    match format {
        "png" | "ppm" | "jpg" | "jpeg" => {
            if has_alpha && format != "png" {
                return Err(format!(
                    "An image with alpha cannot be written as {}; choose PNG, TIFF, WebP, BMP, TGA, or QOI",
                    format.to_ascii_uppercase()
                ));
            }
            let (staged, canonical) = stage_picture(output, frame)?;
            Ok((staged, canonical.to_owned()))
        }
        "bmp" => {
            let w = u32::try_from(frame.width).map_err(|_| "Picture width exceeds BMP range")?;
            let h = u32::try_from(frame.height).map_err(|_| "Picture height exceeds BMP range")?;
            let rgb = frame_to_rgb8(frame);
            let alpha_plane = frame
                .alpha
                .as_ref()
                .map(|a| a.iter().map(|&v| narrow_16_to_8(v)).collect::<Vec<u8>>());
            let depth = if has_alpha {
                crate::bmp_sequence::BitDepth::Bgra32
            } else {
                crate::bmp_sequence::BitDepth::Bgr24
            };
            let bytes = crate::bmp_sequence::encode_bmp(
                w,
                h,
                &rgb,
                alpha_plane.as_deref(),
                depth,
                crate::bmp_sequence::RowOrder::BottomUp,
            )?;
            let staged = Staged::new(output, "output", |f| {
                f.write_all(&bytes).map_err(|e| e.to_string())
            })?;
            Ok((staged, "bmp".to_owned()))
        }
        "tif" | "tiff" => {
            let w = u32::try_from(frame.width).map_err(|_| "Picture width exceeds TIFF range")?;
            let h = u32::try_from(frame.height).map_err(|_| "Picture height exceeds TIFF range")?;
            let rgba16 = frame_to_rgba16_interleaved(frame);
            let pixel_format = if has_alpha {
                disc_library::tiff::PixelFormat::Rgba
            } else {
                disc_library::tiff::PixelFormat::Rgb
            };
            let bits = if frame.depth > 8 { 16 } else { 8 };
            let opts = disc_library::tiff::EncodeOptions {
                compression: disc_library::tiff::Compression::Deflate,
                compression_level: 6,
                predictor: true,
                rows_per_strip: 0,
                planar: false,
                big_tiff: false,
                big_endian: false,
                resolution_x: 72.0,
                resolution_y: 72.0,
                resolution_unit: 2,
                channel_bits: None,
                channel_sample_formats: None,
                workers,
            };
            let bytes = disc_library::tiff::encode_with_cancel(
                w,
                h,
                &rgba16,
                has_alpha,
                pixel_format,
                bits,
                disc_library::tiff::SampleFormat::Unsigned,
                &opts,
                Some(stop),
            )?;
            let staged = Staged::new(output, "output", |f| {
                f.write_all(&bytes).map_err(|e| e.to_string())
            })?;
            Ok((staged, "tiff".to_owned()))
        }
        "webp" => {
            let rgb = frame_to_rgb8(frame);
            let alpha_plane = frame
                .alpha
                .as_ref()
                .map(|a| a.iter().map(|&v| narrow_16_to_8(v)).collect::<Vec<u8>>());
            let argb = crate::webp::argb_pixels(&rgb, alpha_plane.as_deref())?;
            let bytes = crate::webp::encode_lossless(&argb, frame.width, frame.height, has_alpha)?;
            let staged = Staged::new(output, "output", |f| {
                f.write_all(&bytes).map_err(|e| e.to_string())
            })?;
            Ok((staged, "webp".to_owned()))
        }
        "tga" => {
            let bytes = encode_tga(frame)?;
            let staged = Staged::new(output, "output", |f| {
                f.write_all(&bytes).map_err(|e| e.to_string())
            })?;
            Ok((staged, "tga".to_owned()))
        }
        "qoi" => {
            let bytes = encode_qoi(frame)?;
            let staged = Staged::new(output, "output", |f| {
                f.write_all(&bytes).map_err(|e| e.to_string())
            })?;
            Ok((staged, "qoi".to_owned()))
        }
        _ => Err(format!(
            "Unsupported image output format '{format}'. Supported image formats: PNG, PPM, JPEG, BMP, TIFF, WebP, TGA, QOI"
        )),
    }
}

fn container_for_video_ext(ext: &str) -> R<RecordingContainer> {
    match ext {
        "mov" => Ok(RecordingContainer::QuickTime),
        "mp4" | "m4v" => Ok(RecordingContainer::Mp4),
        "mkv" => Ok(RecordingContainer::Matroska),
        "webm" => Ok(RecordingContainer::WebM),
        "ts" | "m2ts" => Ok(RecordingContainer::MpegTs),
        "flv" => Ok(RecordingContainer::Flv),
        _ => Err(format!(
            "Unsupported video output format '{ext}'. Supported video formats: MOV, MP4, M4V, MKV, WebM, TS, M2TS, FLV"
        )),
    }
}

fn resolve_video_codec(container: RecordingContainer, requested: &str) -> R<RecordingVideoCodec> {
    let codec = if requested.is_empty() || requested == "auto" {
        match container {
            RecordingContainer::WebM => RecordingVideoCodec::Vp8,
            RecordingContainer::Matroska => RecordingVideoCodec::Ffv1,
            _ => RecordingVideoCodec::H264,
        }
    } else {
        RecordingVideoCodec::parse(requested)?
    };
    codec.validate_for_container(container)?;
    Ok(codec)
}

fn frame_from_rgba8(width: usize, height: usize, rgba: &[u8], keep_alpha: bool) -> R<Frame> {
    let mut frame = Frame::new(width, height)?;
    frame.depth = 8;
    let n = width * height;
    let mut alpha = if keep_alpha { Some(vec![0u16; n]) } else { None };
    for i in 0..n {
        let off = i * 4;
        frame.red[i] = u16::from(rgba[off]) * 257;
        frame.green[i] = u16::from(rgba[off + 1]) * 257;
        frame.blue[i] = u16::from(rgba[off + 2]) * 257;
        if let Some(a) = &mut alpha {
            a[i] = u16::from(rgba[off + 3]) * 257;
        }
    }
    frame.alpha = alpha;
    Ok(frame)
}

pub fn preview(input: &Value) -> R<(Frame, Frame)> {
    preview_cancellable(input, &AtomicBool::new(false))
}

pub fn preview_cancellable(input: &Value, stop: &AtomicBool) -> R<(Frame, Frame)> {
    checkpoint(stop)?;
    let mut timeline = Timeline::new(input)?;
    let source = read_source(timeline.source, VideoSelection::Default, true)?.frame;
    let _memory = reserve_budget(frame_resident_bytes(&source).saturating_mul(2))?;
    checkpoint(stop)?;
    let mut color = source.clone();
    timeline.process(&mut color, stop)?;
    Ok((source, color))
}

pub fn operation(input: &Value, stop: &AtomicBool) -> R<Value> {
    checkpoint(stop)?;
    let action = action_of(input)?;
    if action != "colorize" {
        return run_advisor_action(action, input, stop);
    }

    let mut timeline = Timeline::new(input)?;
    let source = timeline.source;
    let output = crate::color_scopes::required_write_path(input, "output")?;
    let output = output.as_path();
    refuse_existing_destination(output, "output")?;
    let format = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let requested_codec = video_codec_of(input)?;
    let bitrate_kbps = bitrate_kbps_of(input)?;
    let mut resolved_codec = String::new();
    let mut resolved_format = format.clone();
    let mut signal = None;
    let mut process = |picture: &mut Frame| {
        timeline.process(picture, stop)?;
        signal = Some((
            picture.width,
            picture.height,
            picture.depth,
            picture.alpha.is_some(),
        ));
        checkpoint(stop)
    };

    let stage = if still_source(source)? {
        let mut picture = read_source(source, VideoSelection::Default, true)?.frame;
        let _memory = reserve_budget(frame_resident_bytes(&picture))?;
        process(&mut picture)?;
        let (staged, canonical) = stage_still_output(
            output,
            &format,
            &picture,
            timeline.settings.worker_count(),
            stop,
        )?;
        resolved_format = canonical;
        staged
    } else if format == "mov" && matches!(requested_codec.as_str(), "auto" | "png") {
        let writer = MOVIE_WRITER
            .get()
            .ok_or("Movie export requires the video runtime")?;
        resolved_codec = "png".to_owned();
        Staged::new(output, "output", |file| {
            writer(
                source,
                output,
                file,
                true,
                &|| checkpoint(stop).is_err(),
                &mut |mut frame| {
                    let _memory = reserve_budget(frame_resident_bytes(&frame).saturating_mul(6))?;
                    process(&mut frame)?;
                    media::encode_png(&frame)
                },
            )?;
            Ok(())
        })?
    } else {
        let container = container_for_video_ext(&format)?;
        let codec = resolve_video_codec(container, &requested_codec)?;
        resolved_codec = codec.key().to_owned();
        let mut reader = crate::footage::PrecisionVideoReader::open(source, 2)?;
        let header = reader.header().clone();
        if header.width == 0 || header.height == 0 || header.frame_count == 0 {
            return Err("No pictures in source".into());
        }
        let audio_bytes = header.estimated_audio_bytes;
        let _audio_memory = reserve_budget(audio_bytes)?;
        let audio = reader.read_audio_tracks()?;
        let audio_format = audio
            .first()
            .filter(|a| a.sample_rate > 0 && a.channels > 0 && !a.samples.is_empty())
            .map(|a| (a.sample_rate, a.channels));
        let mut encode_opts = ContainerEncodeOptions::basic_default(
            container,
            header.width,
            header.height,
            header.fps,
            bitrate_kbps,
            audio_format,
        );
        encode_opts.primary_audio_name = audio
            .first()
            .map(|track| track.name.clone())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "Sound".into());
        encode_opts.primary_audio_language = audio
            .first()
            .map_or(*b"eng", |track| track.language);
        for (index, track) in audio.iter().enumerate().skip(1) {
            encode_opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
                name: if track.name.is_empty() {
                    format!("Audio {}", index + 1)
                } else {
                    track.name.clone()
                },
                language: track.language,
                sample_rate: track.sample_rate,
                channels: track.channels,
                source: AudioTrackSource::MixBus(format!("source track {}", index + 1)),
            });
        }
        let presentation = header.presentation_ns.clone().filter(|times| {
            times.len() == header.frame_count.saturating_add(1)
                && times.windows(2).all(|pair| pair[1] > pair[0])
        });
        encode_opts.cfr = presentation.is_none();
        encode_opts.video_codec = codec;
        if container == RecordingContainer::Matroska && codec == RecordingVideoCodec::Ffv1 {
            encode_opts.audio_codec = RecordingAudioCodec::Pcm;
        }
        let use_rgba16 = matches!(
            codec,
            RecordingVideoCodec::ProResProxy
                | RecordingVideoCodec::ProResLt
                | RecordingVideoCodec::ProRes422
                | RecordingVideoCodec::ProRes422Hq
                | RecordingVideoCodec::ProRes4444
                | RecordingVideoCodec::ProRes4444Xq
        );
        Staged::new_with_path(output, "output", |staged_path, file| {
            let mut sink = ContainerMediaSink::create_with_file(
                staged_path,
                file.try_clone().map_err(|e| e.to_string())?,
                encode_opts.clone(),
            )?;
            for frame_index in 0..header.frame_count {
                checkpoint(stop)?;
                let decoded = reader.load_frame(frame_index)?;
                let mut frame = frame_from_precision(decoded, &header)?;
                let _memory = reserve_budget(frame_resident_bytes(&frame).saturating_mul(4))?;
                process(&mut frame)?;
                if let Some(times) = &presentation {
                    let pts_us = times[frame_index] / 1_000;
                    let duration_us = times[frame_index + 1]
                        .saturating_sub(times[frame_index])
                        .div_ceil(1_000)
                        .max(1);
                    if use_rgba16 {
                        let quads = frame_to_rgba16_quads(&frame);
                        sink.push_rgba16_vfr(&quads, pts_us, duration_us)?;
                    } else {
                        let bgra = frame_to_bgra8(&frame);
                        sink.push_bgra_vfr(&bgra, pts_us, duration_us)?;
                    }
                } else if use_rgba16 {
                    let quads = frame_to_rgba16_quads(&frame);
                    sink.push_rgba16(&quads)?;
                } else {
                    let bgra = frame_to_bgra8(&frame);
                    sink.push_bgra(&bgra)?;
                }
            }
            if let Some(track) = audio.first() {
                if !track.samples.is_empty() && track.channels > 0 {
                    for chunk in track.samples.chunks(4096 * track.channels) {
                        checkpoint(stop)?;
                        sink.push_audio_exact(chunk)?;
                    }
                }
            }
            for (extra_index, track) in audio.iter().enumerate().skip(1) {
                if track.channels == 0 || track.samples.is_empty() {
                    continue;
                }
                for chunk in track.samples.chunks(4096 * track.channels) {
                    checkpoint(stop)?;
                    sink.push_extra_audio_exact(extra_index - 1, chunk)?;
                }
            }
            checkpoint(stop)?;
            sink.finish()?;
            Ok(())
        })?
    };

    let (width, height, depth, alpha) = signal.ok_or("No pictures in source")?;
    let stats = &timeline.colorizer.stats;
    if let Some(last) = timeline.keys.last().filter(|key| key.at >= stats.frames) {
        return Err(format!(
            "Reference position {} exceeds the source length of {} frames",
            last.at, stats.frames
        ));
    }
    let result = json!({
        "action": "colorize",
        "source": source,
        "output": output,
        "format": resolved_format,
        "video_codec": if resolved_codec.is_empty() { Value::Null } else { json!(resolved_codec) },
        "bitrate_kbps": bitrate_kbps,
        "width": width,
        "height": height,
        "bit_depth": depth,
        "alpha": alpha,
        "frames": stats.frames,
        "workers": timeline.settings.worker_count(),
        "accelerator": timeline.settings.accelerator.key(),
        "execution": stats.execution.to_json(),
        "mode": if timeline.keys.is_empty() { "automatic" } else { "reference" },
        "reference_frames": timeline.keys.iter().map(|key| json!({"at": key.at, "frame": key.frame})).collect::<Vec<_>>(),
        "reference_selection": timeline.selection,
        "reference_strength": timeline.settings.reference_strength,
        "saturation": timeline.settings.saturation,
        "propagation": timeline.settings.propagation,
        "patch_radius": timeline.settings.patch_radius,
        "search_radius": timeline.settings.search_radius,
        "tolerance": timeline.settings.tolerance,
        "scene_threshold": timeline.settings.scene_threshold,
        "semantic_strength": timeline.settings.semantic_strength,
        "color_temperature": timeline.settings.color_temperature,
        "refinement_passes": timeline.settings.refinement_passes,
        "semantic_anchors": timeline.settings.semantic_anchors.iter().map(SemanticAnchor::to_json).collect::<Vec<_>>(),
        "prompt": timeline.settings.prompt,
        "scene_analysis": stats.last_scene.as_ref().map(SceneAnalysis::to_json),
        "scene_cuts": stats.cuts,
        "propagated_pixels": stats.propagated_pixels,
        "max_luma_error": stats.max_luma_error,
    });
    checkpoint(stop)?;
    stage.publish()?;
    Ok(result)
}

/// A JSON document or positional paths followed by named controls. Timeline
/// rows and semantic anchors use the same structured arrays in both forms.
pub fn arguments(args: &[String]) -> R<String> {
    if let [document] = args {
        if document.trim_start().starts_with('{') {
            return Ok(document.clone());
        }
    }
    if args.is_empty() {
        return Err("Use --video-colorization SOURCE OUTPUT [--reference PATH] [--saturation NUMBER] [--accelerator auto|gpu|npu|simd|cpu] [--video-codec CODEC] or --video-colorization --action propose|critique|refine --source SOURCE or a JSON object".into());
    }
    let mut request = serde_json::Map::new();
    let tail = if args[0].starts_with("--") {
        args
    } else if args.len() >= 2 && !args[1].starts_with("--") {
        request.insert("source".into(), json!(args[0]));
        request.insert("output".into(), json!(args[1]));
        &args[2..]
    } else {
        request.insert("source".into(), json!(args[0]));
        &args[1..]
    };
    let mut idx = 0usize;
    while idx < tail.len() {
        let flag = &tail[idx];
        let key = flag
            .strip_prefix("--")
            .ok_or_else(|| format!("Expected a flag, got {flag}"))?
            .replace('-', "_");
        if request.contains_key(&key) {
            return Err(format!("Duplicate field {key}"));
        }
        // Boolean flag `--ai-assist` may be passed with true/false or as a bare switch.
        if key == "ai_assist" {
            if idx + 1 < tail.len() && !tail[idx + 1].starts_with("--") {
                let raw = tail[idx + 1].to_ascii_lowercase();
                let parsed = match raw.as_str() {
                    "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    _ => return Err(format!("Invalid ai_assist value '{}'", tail[idx + 1])),
                };
                request.insert(key, json!(parsed));
                idx += 2;
            } else {
                request.insert(key, json!(true));
                idx += 1;
            }
            continue;
        }
        if idx + 1 >= tail.len() {
            return Err(format!("Missing value for {flag}"));
        }
        let value = &tail[idx + 1];
        idx += 2;
        let parsed = match key.as_str() {
            "action"
            | "source"
            | "output"
            | "reference"
            | "reference_selection"
            | "accelerator"
            | "video_codec"
            | "prompt"
            | "feedback"
            | "candidate" => json!(value),
            "references" => {
                serde_json::from_str(value).map_err(|e| format!("Invalid references: {e}"))?
            }
            "semantic_anchors" => {
                serde_json::from_str(value).map_err(|e| format!("Invalid semantic_anchors: {e}"))?
            }
            "workers"
            | "reference_frame"
            | "search_radius"
            | "patch_radius"
            | "refinement_passes"
            | "bitrate_kbps" => {
                json!(value.parse::<u64>().map_err(|_| format!("Invalid {key}"))?)
            }
            "saturation"
            | "propagation"
            | "reference_strength"
            | "scene_threshold"
            | "tolerance"
            | "semantic_strength"
            | "color_temperature" => json!(value
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("Invalid {key}"))?),
            _ => return Err(format!("Unknown video colorization option {flag}")),
        };
        request.insert(key, parsed);
    }
    Ok(Value::Object(request).to_string())
}
