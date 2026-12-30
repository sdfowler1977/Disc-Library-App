//! Optional provider-backed parameter proposals for speaker analysis.
//! The analyzer remains deterministic and is the only component that executes.

use disc_library::speaker_diarization::{Analysis, Config};
use serde_json::{json, Map, Value};
use std::{path::Path, sync::atomic::AtomicBool};

pub(super) struct Outcome {
    pub updated: Option<Config>,
    pub report: Value,
}

pub(super) fn run(
    config: &Config,
    analysis: &Analysis,
    enabled: bool,
    accepted: bool,
    cancel: Option<&AtomicBool>,
) -> Outcome {
    let provider_path = crate::ai_providers::config_path(&crate::queue::home());
    let registry = match crate::ai_providers::Registry::read(&provider_path) {
        Ok(registry) => registry,
        Err(error) => {
            return unavailable(
                "provider_configuration_invalid",
                format!("AI unavailable: provider configuration could not be read: {error}"),
            )
        }
    };
    evaluate(
        &registry,
        &provider_path,
        config,
        analysis,
        enabled,
        accepted,
        cancel,
    )
}

fn unavailable(status: &str, message: String) -> Outcome {
    Outcome {
        updated: None,
        report: json!({
            "status": status,
            "message": message,
            "proposal": Value::Null,
            "critique": Value::Null,
            "refinement": Value::Null,
            "accepted": false,
            "applied_parameters": Value::Null,
        }),
    }
}

fn evaluate(
    registry: &crate::ai_providers::Registry,
    provider_path: &Path,
    config: &Config,
    analysis: &Analysis,
    enabled: bool,
    accepted: bool,
    cancel: Option<&AtomicBool>,
) -> Outcome {
    if !enabled {
        return unavailable(
            "disabled",
            "AI assistance is disabled for this operation".into(),
        );
    }
    if !registry.enabled || registry.providers.is_empty() {
        return unavailable(
            "provider_not_configured",
            "AI unavailable: provider not configured".into(),
        );
    }
    let selection = registry.select(crate::ai_providers::Capability::Text);
    if !selection.is_ready() {
        let note = match &selection {
            crate::ai_providers::Selection::Unavailable { note, .. } => note.as_str(),
            crate::ai_providers::Selection::Ready(_) => "No text provider is available",
        };
        return unavailable("provider_unavailable", format!("AI unavailable: {note}"));
    }

    let never = AtomicBool::new(false);
    let cancel = cancel.unwrap_or(&never);
    let context = context(config, analysis);
    let proposal = match ask(
        registry,
        provider_path,
        cancel,
        "Propose speaker-diarization parameter changes as one JSON object. You may return only these keys: sensitivity, threshold_db, min_speech_ms, gap_ms, window_ms, cluster_threshold, switch_penalty, speaker_count. Omit unchanged values. Do not return worker counts, commands, file paths, speaker identities, or prose.",
        &context,
    ) {
        Ok(text) => text,
        Err(error) => return unavailable("provider_unavailable", format!("AI unavailable: {error}")),
    };
    let critique = match ask(
        registry,
        provider_path,
        cancel,
        "Critique the proposed parameter changes against the measured deterministic analysis. Identify concrete risks or state that they are consistent. Do not issue commands or new parameters.",
        &format!("{context}\n\nProposal:\n{proposal}"),
    ) {
        Ok(text) => text,
        Err(error) => return unavailable("provider_unavailable", format!("AI unavailable: {error}")),
    };
    let refinement = match ask(
        registry,
        provider_path,
        cancel,
        "Refine the proposal using the critique. Return one JSON object containing only sensitivity, threshold_db, min_speech_ms, gap_ms, window_ms, cluster_threshold, switch_penalty, and speaker_count. Omit unchanged values. Return no prose, worker counts, commands, or file paths.",
        &format!("{context}\n\nProposal:\n{proposal}\n\nCritique:\n{critique}"),
    ) {
        Ok(text) => text,
        Err(error) => return unavailable("provider_unavailable", format!("AI unavailable: {error}")),
    };
    let refined = match parse_parameters(config, &refinement) {
        Ok((updated, parameters)) => (updated, parameters),
        Err(error) => {
            return Outcome {
                updated: None,
                report: json!({
                    "status": "invalid_proposal",
                    "message": error,
                    "proposal": proposal,
                    "critique": critique,
                    "refinement": refinement,
                    "accepted": false,
                    "applied_parameters": Value::Null,
                }),
            }
        }
    };
    let applied = accepted.then_some(refined.0.clone());
    Outcome {
        updated: applied,
        report: json!({
            "status": if accepted { "accepted" } else { "proposal_ready" },
            "message": if accepted {
                "The accepted proposal was validated and will be executed by the deterministic analyzer"
            } else {
                "Review the proposal and accept it explicitly before applying its parameters"
            },
            "proposal": proposal,
            "critique": critique,
            "refinement": refinement,
            "accepted": accepted,
            "applied_parameters": if accepted { refined.1 } else { Value::Null },
        }),
    }
}

fn ask(
    registry: &crate::ai_providers::Registry,
    provider_path: &Path,
    cancel: &AtomicBool,
    goal: &str,
    context: &str,
) -> Result<String, String> {
    crate::ai_providers::answer_cancellable(
        registry,
        Some(provider_path),
        goal,
        context,
        None,
        cancel,
    )
}

fn context(config: &Config, analysis: &Analysis) -> String {
    json!({
        "current_parameters": {
            "sensitivity": config.sensitivity,
            "threshold_db": config.threshold_db,
            "min_speech_ms": config.min_speech_ms,
            "gap_ms": config.gap_ms,
            "window_ms": config.window_ms,
            "cluster_threshold": config.cluster_threshold,
            "switch_penalty": config.switch_penalty,
            "speaker_count": config.speaker_count,
        },
        "measurements": {
            "speaker_count": analysis.speakers,
            "turn_count": analysis.turns.len(),
            "workers_used": analysis.workers_used,
            "activity_db": analysis.activity_db,
        },
    })
    .to_string()
}

fn object_from_text(text: &str) -> Result<Value, String> {
    if let Ok(value) = serde_json::from_str::<Value>(text.trim()) {
        return Ok(value);
    }
    let start = text.find('{').ok_or("The proposal has no JSON object")?;
    let end = text
        .rfind('}')
        .ok_or("The proposal has no complete JSON object")?;
    if end < start {
        return Err("The proposal has no complete JSON object".into());
    }
    serde_json::from_str(&text[start..=end]).map_err(|error| error.to_string())
}

fn parse_parameters(current: &Config, text: &str) -> Result<(Config, Value), String> {
    let value = object_from_text(text)?;
    let object = value
        .as_object()
        .ok_or("The proposal is not a JSON object")?;
    let allowed = [
        "sensitivity",
        "threshold_db",
        "min_speech_ms",
        "gap_ms",
        "window_ms",
        "cluster_threshold",
        "switch_penalty",
        "speaker_count",
    ];
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("The proposal contains unsupported parameter {key}"));
    }
    let mut updated = current.clone();
    let mut applied = Map::new();
    for key in [
        "sensitivity",
        "threshold_db",
        "cluster_threshold",
        "switch_penalty",
    ] {
        if let Some(value) = object.get(key) {
            let number = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| format!("The {key} proposal is not a finite number"))?;
            match key {
                "sensitivity" => updated.sensitivity = number,
                "threshold_db" => updated.threshold_db = number,
                "cluster_threshold" => updated.cluster_threshold = number,
                "switch_penalty" => updated.switch_penalty = number,
                _ => unreachable!(),
            }
            applied.insert(key.to_owned(), json!(number));
        }
    }
    for key in ["min_speech_ms", "gap_ms", "window_ms", "speaker_count"] {
        if let Some(value) = object.get(key) {
            let number = value
                .as_u64()
                .and_then(|number| usize::try_from(number).ok())
                .ok_or_else(|| format!("The {key} proposal is not a nonnegative integer"))?;
            match key {
                "min_speech_ms" => updated.min_speech_ms = number,
                "gap_ms" => updated.gap_ms = number,
                "window_ms" => updated.window_ms = number,
                "speaker_count" => updated.speaker_count = number,
                _ => unreachable!(),
            }
            applied.insert(key.to_owned(), json!(number));
        }
    }
    updated.validate()?;
    Ok((updated, Value::Object(applied)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_providers::{Auth, Endpoint, OAuthSettings, Provider, ProviderKind, Registry};
    use std::{
        io::{BufRead, Read, Write},
        net::TcpListener,
        thread,
    };

    fn analysis() -> Analysis {
        Analysis {
            turns: Vec::new(),
            speakers: 1,
            workers_used: 1,
            activity_db: -34.0,
            execution: Default::default(),
        }
    }

    #[test]
    fn missing_provider_reports_ai_unavailable_without_changing_the_engine() {
        let config = Config::default();
        let outcome = evaluate(
            &Registry::empty(),
            Path::new("bloat/tmp/providers.json"),
            &config,
            &analysis(),
            true,
            true,
            None,
        );
        assert_eq!(outcome.report["status"], "provider_not_configured");
        assert_eq!(
            outcome.report["message"],
            "AI unavailable: provider not configured"
        );
        assert!(outcome.updated.is_none());
    }

    #[test]
    fn provider_proposal_critique_refinement_and_acceptance_stay_parameter_only() {
        let replies = [
            r#"{"sensitivity":0.8,"window_ms":1200}"#,
            "The measured voice activity supports the proposed window.",
            r#"{"sensitivity":0.82,"window_ms":1300}"#,
        ];
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let peer = thread::spawn(move || {
            for reply in replies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut content_length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':') {
                        if name.eq_ignore_ascii_case("content-length") {
                            content_length = value.trim().parse().unwrap();
                        }
                    }
                }
                let mut body = vec![0; content_length];
                reader.read_exact(&mut body).unwrap();
                let response = json!({"choices":[{"message":{"content":reply}}]}).to_string();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response.len(),
                    response
                )
                .unwrap();
                stream.flush().unwrap();
            }
        });
        let registry = Registry {
            enabled: true,
            providers: vec![Provider {
                id: "local-peer".into(),
                kind: ProviderKind::Chat,
                endpoint: Endpoint::Http {
                    url: format!("http://127.0.0.1:{port}"),
                    path: "/v1/chat/completions".into(),
                },
                auth: Auth::None,
                model: Some("local".into()),
                capabilities: vec![crate::ai_providers::Capability::Text],
                priority: 0,
                enabled: true,
                protocols: Vec::new(),
                oauth: OAuthSettings::default(),
            }],
        };
        let current = Config {
            workers: 7,
            ..Config::default()
        };
        let outcome = evaluate(
            &registry,
            Path::new("bloat/tmp/providers.json"),
            &current,
            &analysis(),
            true,
            true,
            None,
        );
        peer.join().unwrap();
        assert_eq!(outcome.report["status"], "accepted");
        assert_eq!(outcome.report["applied_parameters"]["window_ms"], 1300);
        let updated = outcome.updated.unwrap();
        assert_eq!(updated.sensitivity, 0.82);
        assert_eq!(updated.window_ms, 1300);
        assert_eq!(updated.workers, 7);
    }

    #[test]
    fn malformed_or_unbounded_proposals_are_rejected_without_mutating_settings() {
        let current = Config::default();
        for invalid in [
            r#"{"sensitivity":2}"#,
            r#"{"workers":8}"#,
            r#"{"window_ms":0}"#,
            r#"{"speaker_count":-1}"#,
        ] {
            assert!(parse_parameters(&current, invalid).is_err(), "{invalid}");
        }
        assert_eq!(current.sensitivity, Config::default().sensitivity);
    }
}
