use serde_json::{json, Value};

fn closed(properties: Value, required: &[&str]) -> Value {
    json!({"type":"object", "properties":properties, "required":required, "additionalProperties":false})
}

fn action() -> Value {
    json!({"oneOf":[
        closed(json!({"kind":{"const":"switch_scene"},"scene":{"type":"string"}}), &["kind","scene"]),
        closed(json!({"kind":{"const":"toggle_source_mute"}}), &["kind"]),
        closed(json!({"kind":{"const":"flush_replay_buffer"}}), &["kind"]),
        closed(json!({"kind":{"const":"toggle_recording"}}), &["kind"]),
        closed(json!({"kind":{"const":"toggle_streaming"}}), &["kind"]),
        closed(json!({"kind":{"const":"add_chapter_marker"},"label":{"type":"string","minLength":0}}), &["kind"]),
        closed(json!({"kind":{"const":"split_recording"}}), &["kind"]),
        closed(json!({"kind":{"const":"toggle_recording_pause"}}), &["kind"]),
        closed(json!({"kind":{"const":"mute_source"},"source":{"type":"string"}}), &["kind","source"]),
        closed(json!({"kind":{"const":"unmute_source"},"source":{"type":"string"}}), &["kind","source"]),
        closed(json!({"kind":{"const":"push_to_talk"},"source":{"type":"string"}}), &["kind"]),
        closed(json!({"kind":{"const":"push_to_talk_end"},"source":{"type":"string"}}), &["kind"]),
        closed(json!({"kind":{"const":"run_macro"},"name":{"type":"string"}}), &["kind","name"])
    ]})
}

fn macro_definition() -> Value {
    closed(
        json!({
            "name":{"type":"string"},
            "steps":{"type":"array","items":closed(json!({
                "delay_ms":{"type":"integer","minimum":0}, "operation":action()
            }), &["delay_ms","operation"])}
        }),
        &["name", "steps"],
    )
}

fn trigger() -> Value {
    json!({"oneOf":[
        closed(json!({"kind":{"const":"window_title"},"contains":{"type":"string"}}), &["kind","contains"]),
        closed(json!({"kind":{"const":"window_process"},"process":{"type":"string"}}), &["kind","process"]),
        closed(json!({"kind":{"const":"audio_level"},"enter_at":{"type":"number"},"exit_at":{"type":"number"}}), &["kind","enter_at","exit_at"]),
        closed(json!({"kind":{"const":"idle_at_least"},"millis":{"type":"integer","minimum":0}}), &["kind","millis"]),
        closed(json!({"kind":{"const":"scheduled_window"},"start":{"type":"integer","minimum":0},"end":{"type":"integer","minimum":0}}), &["kind","start","end"])
    ]})
}

fn profile() -> Value {
    closed(
        json!({
            "format":{"type":"string","enum":["hotkey-macro-profile","disc-hotkey-macro-profile"]},
            "bindings":{"type":"array","items":closed(json!({"stroke":{"type":"string"},"operation":action()}), &["stroke","operation"])},
            "macros":{"type":"array","items":macro_definition()},
            "rules":{"type":"array","items":closed(json!({
                "id":{"type":"string"},"priority":{"type":"integer"},"scene":{"type":"string"},
                "hold_ms":{"type":"integer","minimum":0},"release_ms":{"type":"integer","minimum":0},
                "trigger":trigger()
            }), &["id","priority","scene","hold_ms","release_ms","trigger"])}
        }),
        &["format", "bindings", "macros", "rules"],
    )
}

/// Extend the operation's direct fields with the precise nested hotkey contract.
/// A string profile is a profile file path; a profile object is the persisted document.
pub(super) fn properties(props: &mut Value) {
    props["source"] = json!({"type":"string"});
    props["source_path"] = json!({"type":"string"});
    props["output"] = json!({"type":"string"});
    props["connection_file"] = json!({"type":"string"});
    props["stroke"] = json!({"type":"string"});
    props["profile"] = json!({"anyOf":[{"type":"string"},profile()]});
    props["bindings"] = json!({"anyOf":[
        {"type":"object","additionalProperties":action()},
        {"type":"array","items":closed(json!({"stroke":{"type":"string"},"operation":action()}), &["stroke","operation"])},
        {"type":"string","contentMediaType":"application/json"}
    ]});
    props["macros"] = json!({"type":"array","items":macro_definition()});
    props["pressed"] = json!({"type":"boolean"});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0});
    props["scene"] = json!({"type":"string"});
    props["endpoint"] = json!({"type":"string"});
    props["name"] = json!({"type":"string"});
    props["duration_seconds"] = json!({"type":"integer","minimum":0});
    props["focused"] = json!({"type":"boolean"});
    props["track"] = json!({"type":"integer","minimum":0});
    props["mute"] = json!({"type":"boolean"});
    props["source_name"] = json!({"type":"string"});
    props["save_path"] = json!({"type":"string"});
    props["persist"] = json!({"type":"boolean"});
    props["source_wav"] = json!({"type":"string"});
    props["resource_mode"] = json!({"type":"string"});
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hotkey_macros::Operation;
    use std::collections::BTreeSet;

    #[test]
    fn nested_contracts_are_closed_and_include_live_context() {
        let mut props = json!({});
        properties(&mut props);
        for key in [
            "source_wav",
            "resource_mode",
            "duration_seconds",
            "scene",
            "endpoint",
            "pressed",
        ] {
            assert!(props.get(key).is_some(), "missing {key}");
        }
        let binding_action = &props["bindings"]["anyOf"][0]["additionalProperties"];
        let variants = binding_action["oneOf"].as_array().unwrap();
        let catalog = Operation::catalog();
        let expected: BTreeSet<_> = catalog.iter().map(Operation::name).collect();
        let mut kinds = BTreeSet::new();
        for variant in variants {
            assert_eq!(variant["additionalProperties"], false);
            let kind = variant["properties"]["kind"]["const"].as_str().unwrap();
            assert!(kinds.insert(kind), "duplicate action {kind}");
        }
        assert_eq!(kinds, expected);
        assert_eq!(
            props["macros"]["items"]["properties"]["steps"]["items"]["additionalProperties"],
            false
        );
        assert_eq!(props["profile"]["anyOf"][1]["additionalProperties"], false);
        assert_eq!(
            props["profile"]["anyOf"][1]["properties"]["rules"]["items"]["properties"]["trigger"]
                ["oneOf"]
                .as_array()
                .unwrap()
                .len(),
            5
        );
    }

    #[test]
    fn catalog_actions_validate_in_bindings_and_macro_steps() {
        for operation in Operation::catalog() {
            let mut action = operation.to_json();
            // Catalog entries use empty placeholders for user-supplied arguments.
            for field in ["scene", "source", "name"] {
                if action[field] == "" {
                    action[field] = json!("main");
                }
            }
            let binding = json!({"stroke":"ctrl+q","operation":action});
            let sequence = json!({"name":"cue","steps":[{"delay_ms":0,"operation":action}]});
            for request in [
                json!({"bindings":{"ctrl+q":action}}),
                json!({"bindings":[binding],"macros":[sequence]}),
                json!({"profile":{
                    "format":"hotkey-macro-profile",
                    "bindings":[binding],"macros":[sequence],"rules":[]
                }}),
            ] {
                super::super::check("hotkey_macros", &request, false)
                    .unwrap_or_else(|error| panic!("{request}: {error}"));
            }
        }
    }

    #[test]
    fn accepts_live_and_nested_profile_forms_and_refuses_nested_typos() {
        let mut props = json!({});
        properties(&mut props);
        let schema = closed(props, &[]);
        let live = json!({
            "stroke":"ctrl+q", "pressed":false,
            "bindings":{"ctrl+q":{"kind":"toggle_source_mute"}},
            "duration_seconds":30,"source_wav":"capture.wav","resource_mode":"standard"
        });
        assert!(super::super::validate(&schema, &live, "hotkey_macros").is_ok());
        let mut typo = live.clone();
        typo["bindings"]["ctrl+q"]["preesed"] = json!(false);
        assert!(super::super::validate(&schema, &typo, "hotkey_macros").is_err());
        let profile_request = json!({"profile":{
            "format":"hotkey-macro-profile",
            "bindings":[{"stroke":"ctrl+q","operation":{"kind":"run_macro","name":"record"}}],
            "macros":[{"name":"record","steps":[{"delay_ms":0,"operation":{"kind":"toggle_recording"}}]}],
            "rules":[{"id":"focus","priority":1,"scene":"main","hold_ms":0,"release_ms":0,
                "trigger":{"kind":"window_title","contains":"Studio"}}]
        },"stroke":"ctrl+q"});
        assert!(super::super::validate(&schema, &profile_request, "hotkey_macros").is_ok());
        let mut typo = profile_request;
        typo["profile"]["rules"][0]["trigger"]["containz"] = json!("Studio");
        assert!(super::super::validate(&schema, &typo, "hotkey_macros").is_err());
    }
}
