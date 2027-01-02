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

