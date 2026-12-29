use crate::capture_studio_widgets::{
    legacy_compat::LEGACY_MACRO_PAD_WIDGET as LEGACY_PAD, CAPTURE_STUDIO_WIDGET as STUDIO,
    MACRO_PAD_WIDGET, PAD_KEY_COMMANDS,
};
use serde_json::{json, Value};

fn closed(properties: Value, required: &[&str]) -> Value {
    json!({"type":"object", "properties": properties, "required": required, "additionalProperties": false})
}

fn command(
    widget: Option<&str>,
    name: &str,
    parameter: Option<Value>,
    fields: Value,
    required: &[&str],
) -> Value {
    let mut props = fields.as_object().cloned().unwrap_or_default();
    props.insert("command".into(), json!({"const":name}));
    if let Some(value) = widget {
        props.insert("widget".into(), json!({"const":value}));
    }
    if let Some(parameter) = parameter {
        props.insert("parameter".into(), parameter);
    }
    let mut required_fields = vec!["command"];
    if widget.is_some() {
        required_fields.push("widget");
    }
    required_fields.extend_from_slice(required);
    closed(Value::Object(props), &required_fields)
}

// Both the widget commands and the state they persist accept the same
// mode spellings as ProductMode::parse, including previously saved aliases.
fn product_mode() -> Value {
    json!({"type":"string","enum":["standard","professional","basic","advanced"]})
}

fn variants(widget: Option<&str>) -> Vec<Value> {
    let mut result = Vec::new();
    let text = json!({"type":"string"});
    let count = json!({"type":"integer", "minimum":0});
    let required_text = [
        ("set_mode", product_mode()),
        ("set_frame_rate", text.clone()),
        ("set_bitrate_kbps", text.clone()),
        ("select_source", text.clone()),
        (
            "select_codec",
            json!({"type":"string","enum":["h264","hevc","av1"]}),
        ),
        (
            "set_constant_frame_rate",
            json!({"type":"string","enum":["on","off"]}),
        ),
        (
            "set_multi_track_audio",
            json!({"type":"string","enum":["on","off"]}),
        ),
        (
            "select_transition",
            json!({"type":"string","enum":["cut","fade","swipe","luma_wipe"]}),
        ),
    ];
    if !matches!(widget, Some(LEGACY_PAD | MACRO_PAD_WIDGET)) {
        for (name, parameter) in required_text {
            result.push(command(
                widget,
                name,
                Some(parameter),
                json!({}),
                &["parameter"],
            ));
        }
        for name in [
            "select_previous_source",
            "select_next_source",
            "rescan_sources",
            "start_capture",
            "stop_capture",
            "stop_stream",
        ] {
            result.push(command(widget, name, None, json!({}), &[]));
        }
        result.push(command(
            widget,
            "start_stream",
            Some(text.clone()),
            json!({"endpoint":text.clone()}),
            &[],
        ));
        result.push(command(
            widget,
            "save_replay_clip",
            Some(text.clone()),
            json!({}),
            &[],
        ));
        result.push(command(
            widget,
            "set_web_page_url",
            Some(json!({"type":"string","minLength":0})),
            json!({"url":{"type":"string","minLength":0}}),
            &[],
        ));
        result.push(command(
            widget,
            "configure_web_page",
            Some(text.clone()),
            json!({
                "name":text.clone(),
                "url":text.clone(),
                "width":count.clone(),
                "height":count.clone(),
                "fps":count.clone(),
                "css":{"type":"string","minLength":0},
                "refresh_ms":count.clone(),
                "transparent":{"type":"boolean"},
                "max_http_bytes":count.clone(),
                "fetch_timeout_ms":count.clone(),
                "max_input_bytes":count.clone(),
                "max_refreshes":count.clone(),
                "max_workers":count.clone(),
                "javascript":{"type":"boolean"},
                "max_js_ops":count.clone(),
                "js_timeout_ms":count.clone(),
                "js_time_advance_ms":count.clone(),
                "max_js_string_bytes":count.clone(),
                "max_js_iterable_items":count.clone()
            }),
            &[],
        ));
    } else {
        // The pad forwards all studio commands it can bind to a key.
        for mut forwarded in variants(None) {
            let name = forwarded["properties"]["command"]["const"]
                .as_str()
                .unwrap();
            if name == "save_replay_clip" || !PAD_KEY_COMMANDS.contains(&name) {
                continue;
            }
            forwarded["properties"]["widget"] = json!({"const":widget});
            forwarded["required"]
                .as_array_mut()
                .unwrap()
                .push(json!("widget"));
            result.push(forwarded);
        }
        for name in ["pause_recording", "split_recording"] {
            result.push(command(widget, name, None, json!({}), &[]));
        }
        for name in ["add_chapter_marker", "push_to_talk"] {
            result.push(command(widget, name, Some(text.clone()), json!({}), &[]));
        }
        for name in ["switch_scene", "mute_source", "unmute_source", "run_macro"] {
            result.push(command(
                widget,
                name,
                Some(text.clone()),
                json!({}),
                &["parameter"],
            ));
        }
        result.push(command(
            widget,
            "set_mode",
            Some(product_mode()),
            json!({}),
            &["parameter"],
        ));
        result.push(command(
            widget,
            "configure_grid",
            None,
            json!({"rows":count,"columns":{"type":"integer","minimum":0}}),
            &["rows", "columns"],
        ));
        result.push(command(
            widget,
            "assign_key",
            None,
            json!({"index":{"type":"integer","minimum":0},"label":text,"runs":{"type":"string"}}),
            &["index", "label", "runs"],
        ));
        result.push(command(
            widget,
            "register_playbook",
            Some(json!({"type":"string"})),
            json!({"name":{"type":"string"}}),
            &[],
        ));
        result.push(command(
            widget,
            "set_clip_window",
            Some(json!({"type":"string"})),
            json!({}),
            &["parameter"],
        ));
        result.push(command(
            widget,
            "press_key",
            Some(json!({"type":"string"})),
            json!({"index":{"type":"integer","minimum":0},"endpoint":{"type":"string"}}),
            &["index"],
        ));
        for name in ["select_playbook", "run_playbook", "save_replay_clip"] {
            let required = if name == "select_playbook" {
                &["parameter"][..]
            } else {
                &[][..]
            };
            result.push(command(
                widget,
                name,
                Some(json!({"type":"string"})),
                json!({"endpoint":{"type":"string"}}),
                required,
            ));
        }
    }
    result
}

/// Refine the public operation contract. Live metrics in a request are a
/// snapshot only; the server derives authoritative values from its runtime.
pub(super) fn properties(props: &mut Value) {
    let source = closed(
        json!({"kind":{"type":"string","enum":["screen","window","game_capture","camera","microphone","media","image","text","browser","sdi","color","web_page"]},"name":{"type":"string"}}),
        &["kind", "name"],
    );
    let studio = closed(
        json!({
            "mode":product_mode(),
            "sources":{"type":"array","items":source},
            "source":{"type":"string"}, "web_page_url":{"type":"string","minLength":0},
            "frame_rate":{"type":"integer"},
            "bitrate_kbps":{"type":"integer"},
            "codec":{"type":"string","enum":["h264","hevc","av1"]},
            "constant_frame_rate":{"type":"boolean"}, "multi_track_audio":{"type":"boolean"},
            "transition":{"type":"string","enum":["cut","fade","swipe","luma_wipe"]}
        }),
        &[],
    );
    let key = closed(
        json!({
            "index":{"type":"integer"}, "label":{"type":"string"},
            "command":{"type":["string","null"]},
            "tally":{"type":["string","null"],"enum":["on_air","preview","off",null]}
        }),
        &["index", "label"],
    );
    let pad = closed(
        json!({
            "mode":product_mode(),
            "rows":{"type":"integer"}, "columns":{"type":"integer"},
            "keys":{"type":"array","items":key},
            "playbooks":{"type":"array","items":{"type":"string"}},
            "selected_playbook":{"type":["string","null"]},
            "clip_window_seconds":{"type":"integer"}
        }),
        &[],
    );
    let mut state_props = serde_json::Map::new();
    state_props.insert(STUDIO.into(), json!({"anyOf":[{"type":"null"},studio]}));
    for id in [MACRO_PAD_WIDGET, LEGACY_PAD] {
        state_props.insert(id.into(), json!({"anyOf":[{"type":"null"},pad]}));
    }
    let state = closed(Value::Object(state_props), &[]);
    let mut commands = variants(None);
    commands.extend(variants(Some(STUDIO)));
    commands.extend(variants(Some(MACRO_PAD_WIDGET)));
    commands.extend(variants(Some(LEGACY_PAD)));
    let object = props
        .as_object_mut()
        .expect("operation properties must be an object");
    object.insert("state".into(), json!({"anyOf":[{"type":"null"},state]}));
    object.insert(
        "commands".into(),
        json!({"anyOf":[{"type":"null"},{"type":"array","items":{"oneOf":commands}}]}),
    );
    object.insert(
        "live".into(),
        closed(
            json!({
                "recording":{"type":"boolean"}, "streaming":{"type":"boolean"},
                "retained_packets":{"type":"integer"}, "retained_bytes":{"type":"integer"}
            }),
            &[],
        ),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_schema_closes_nested_state_and_commands() {
        let mut props = json!({});
        properties(&mut props);
        assert_eq!(props["live"]["additionalProperties"], false);
        let state = &props["state"]["anyOf"][1];
        assert_eq!(state["additionalProperties"], false);
        assert_eq!(
            state["properties"][STUDIO]["anyOf"][1]["additionalProperties"],
            false
        );
        assert_eq!(
            state["properties"][MACRO_PAD_WIDGET]["anyOf"][1]["properties"]["keys"]["items"]
                ["additionalProperties"],
            false
        );
        let commands = props["commands"]["anyOf"][1]["items"]["oneOf"]
            .as_array()
            .unwrap();
        assert!(commands.iter().all(|v| v["additionalProperties"] == false));
        assert!(commands
            .iter()
            .any(|v| v["properties"]["command"]["const"] == "assign_key"
                && v["required"].as_array().unwrap().contains(&json!("runs"))));
        for name in PAD_KEY_COMMANDS {
            assert!(
                commands
                    .iter()
                    .any(|v| v["properties"]["widget"]["const"] == MACRO_PAD_WIDGET
                        && v["properties"]["command"]["const"] == name),
                "{name}"
            );
        }
        assert!(commands
            .iter()
            .any(|v| v["properties"]["command"]["const"] == "start_stream"
                && v["properties"].get("widget").is_none()));
        assert!(commands
            .iter()
            .any(|v| v["properties"]["command"]["const"] == "start_stream"
                && v["properties"]["widget"]["const"] == STUDIO));
        assert!(commands
            .iter()
            .any(|v| v["properties"]["command"]["const"] == "press_key"
                && v["properties"]["widget"]["const"] == MACRO_PAD_WIDGET));
        assert_eq!(props["state"]["anyOf"][0]["type"], "null");
    }

    #[test]
    fn capture_schema_validates_all_eight_pad_studio_commands() {
        for widget in [MACRO_PAD_WIDGET, LEGACY_PAD] {
            for name in ["pause_recording", "split_recording"] {
                super::super::check(
                    "capture_studio_widgets",
                    &json!({"commands": [{"widget": widget, "command": name}]}),
                    false,
                )
                .unwrap_or_else(|e| panic!("{widget} {name} should pass schema: {e}"));
                assert!(
                    super::super::check(
                        "capture_studio_widgets",
                        &json!({"commands": [{"widget": widget, "command": name, "parameter": "extra"}]}),
                        false,
                    )
                    .is_err(),
                    "{widget} {name} must reject unexpected parameter"
                );
            }
            for (name, param) in [
                ("add_chapter_marker", "Chapter One"),
                ("push_to_talk", "1"),
            ] {
                super::super::check(
                    "capture_studio_widgets",
                    &json!({"commands": [{"widget": widget, "command": name}]}),
                    false,
                )
                .unwrap_or_else(|e| panic!("{widget} {name} without parameter should pass: {e}"));
                super::super::check(
                    "capture_studio_widgets",
                    &json!({"commands": [{"widget": widget, "command": name, "parameter": param}]}),
                    false,
                )
                .unwrap_or_else(|e| panic!("{widget} {name} with parameter should pass: {e}"));
                assert!(
                    super::super::check(
                        "capture_studio_widgets",
                        &json!({"commands": [{"widget": widget, "command": name, "parameter": 1}]}),
                        false,
                    )
                    .is_err(),
                    "{widget} {name} must reject non-string parameter"
                );
            }
            for (name, param) in [
                ("switch_scene", "Intro"),
                ("mute_source", "1"),
                ("unmute_source", "1"),
                ("run_macro", "e2e-macro"),
            ] {
                super::super::check(
                    "capture_studio_widgets",
                    &json!({"commands": [{"widget": widget, "command": name, "parameter": param}]}),
                    false,
                )
                .unwrap_or_else(|e| panic!("{widget} {name} with parameter should pass: {e}"));
                assert!(
                    super::super::check(
                        "capture_studio_widgets",
                        &json!({"commands": [{"widget": widget, "command": name}]}),
                        false,
                    )
                    .is_err(),
                    "{widget} {name} must require parameter"
                );
            }
        }
    }
}
