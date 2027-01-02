//! The JSON Schema subset used by the operation catalog. References are
//! local to a product-owned schema, never fetched or read from a request.
use serde_json::Value as V;

pub(crate) fn validate(schema: &V, value: &V, path: &str) -> Result<(), String> {
    check(schema, value, path, schema)
}

fn check(schema: &V, value: &V, path: &str, root: &V) -> Result<(), String> {
    if let Some(reference) = schema["$ref"].as_str() {
        let target = reference
            .strip_prefix('#')
            .and_then(|p| root.pointer(p))
            .ok_or_else(|| format!("Invalid contract reference for {path}"))?;
        return check(target, value, path, root);
    }
    let field = path.split_once('.').map_or(path, |(_, key)| key);
    let invalid = || format!("Invalid {field} ({path})");
    if schema.get("const").is_some_and(|v| v != value)
        || schema["enum"].as_array().is_some_and(|values| {
            !values.contains(value)
                && !(matches!(
                    path,
                    "scene_collections.format" | "scene_collections.export_format"
                ) && value
                    .as_str()
                    .and_then(disc_library::scene_collections::normalize_export_format)
                    .is_some())
        })
    {
        if schema["enum"].is_array() && value.is_string() {
            match path {
                "dvd_remote.action" => return Err(format!("Unknown dvd_remote action {value}")),
                "audio_reverb.action" => {
                    return Err(format!(
                        "Unknown audio_reverb action {value}. It reads render, monitor."
                    ));
                }
                "flanger_effect.action" => {
                    return Err(format!(
                        "Unknown flanger_effect action {value}. It reads render, monitor."
                    ));
                }
                "recording_recovery_prompt.action"
                | "radio_recorder.action"
                | "radio_song_history.action"
                | "podcast_manager.action" => {
                    let op = path.split_once('.').map_or(path, |(op, _)| op);
                    return Err(format!("{op}: unknown action {value}"));
                }
                "radio_recorder.output_format" | "podcast_manager.output_format" => {
                    return Err(format!("Unsupported audio output format {value} ({path})"));
                }
                "conversion_profiles.export_format" => {
                    return Err(format!(
                        "Unknown marker export format {value}; use xml, json, csv or edl ({path})"
                    ));
                }
                "dvd_remote.keymap" | "dvd_remote.window" => {
                    return Err(format!("Unknown {field} mode {value}"));
                }
                _ => {}
            }
            let shown: String = value.to_string().chars().take(80).collect();
            if matches!(path, "hw_encoder_tuning.action" | "hw_encoder_tuning.codec") {
                return Err(format!("Unknown {field} {shown} ({path})"));
            }
            return Err(format!("Invalid {field}: {shown} ({path})"));
        }
        return Err(invalid());
    }
    if let Some(clauses) = schema["allOf"].as_array() {
        for clause in clauses {
            check(clause, value, path, root)?;
        }
    }
    if let Some(forbidden) = schema.get("not").filter(|v| v.is_object()) {
        if check(forbidden, value, path, root).is_ok() {
            if let Some(message) = schema["description"].as_str() {
                return Err(message.to_owned());
            }
            return Err(invalid());
        }
    }
    for kind in ["oneOf", "anyOf"] {
        let Some(choices) = schema[kind].as_array() else {
            continue;
        };
        let mut matches = 0;
        let mut best = None;
        for choice in choices {
            // Prefer the matching discriminator when reporting nested errors.
            let mut score = 0i32;
            if let Some(props) = choice["properties"].as_object() {
                for (key, prop) in props {
                    if let Some(expected) = prop.get("const") {
                        score += if value.get(key) == Some(expected) {
                            10
                        } else {
                            -10
                        };
                    } else if value.get(key).is_some() {
                        score += 1;
                    }
                }
            }
            match check(choice, value, path, root) {
                Ok(()) => {
                    matches += 1;
                    if kind == "anyOf" {
                        break;
                    }
                }
                Err(e) => {
                    if e.contains(&format!("{path}.")) || e.contains(&format!("{path}[")) {
                        score += 2;
                    }
                    if best.as_ref().is_none_or(|(old, _)| score > *old) {
                        best = Some((score, e));
                    }
                }
            }
        }
        if matches == 0 {
            return Err(best.map(|(_, e)| e).unwrap_or_else(invalid));
        }
        if matches > 1 {
            return Err(invalid());
        }
    }
    if let Some(types) = schema["type"].as_array() {
        let mut single = schema.clone();
        single["type"] = types
            .iter()
            .find(|ty| match ty.as_str() {
                Some("string") => value.is_string(),
                Some("object") => value.is_object(),
                Some("array") => value.is_array(),
                Some("integer") => value.is_i64() || value.is_u64(),
                Some("number") => value.is_number(),
                Some("boolean") => value.is_boolean(),
                Some("null") => value.is_null(),
                _ => false,
            })
            .ok_or_else(invalid)?
            .clone();
        return check(&single, value, path, root);
    }
    match schema["type"].as_str() {
        Some("object") => {
            let fields = value.as_object().ok_or_else(invalid)?;
            let properties = &schema["properties"];
            let extra = &schema["additionalProperties"];
            for (key, item) in fields {
                let child = format!("{path}.{key}");
                if let Some(prop) = properties.get(key) {
                    check(prop, item, &child, root)?;
                } else if extra.is_object() {
                    check(extra, item, &child, root)?;
                } else if extra == false {
                    return Err(match path {
                        "crash_safe_recover"
                        | "recording_recovery_prompt"
                        | "hw_encoder_tuning"
                        | "drive_watch"
                        | "drive_health"
                        | "disc_identify" => {
                            format!("{path}: unknown field {key:?}")
                        }
                        "audio_track_splitter"
                        | "recording_pause"
                        | "vhs_restore"
                        | "vhs_calibration"
                        | "legacy_intake" => format!("Unknown {path} field {key:?}"),
                        _ if !path.contains('.') => format!("Unknown {path} field '{key}'"),
                        _ if path.starts_with("restore_presets.preset_data") => {
                            format!("Unknown imported preset field {child}")
                        }
                        _ => format!("Invalid {field}: unknown field {child}"),
                    });
                }
            }
            for key in schema["required"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(V::as_str)
            {
                if !fields.contains_key(key) {
                    if path == "interchange_atoms.timecode" && key == "rate" {
                        return Err(
                            "Missing timecode rate (interchange_atoms.timecode.rate)".into()
                        );
                    }
                    return Err(format!("Missing {key} ({path}.{key})"));
                }
            }
            if path.starts_with("live_private_data_redaction.regions[") {
                if let Some(end_ms) = fields.get("end_ms").and_then(V::as_u64) {
                    let start_ms = fields.get("start_ms").and_then(V::as_u64).unwrap_or(0);
                    if end_ms <= start_ms {
                        return Err(format!(
                            "Invalid end_ms: end_ms ({end_ms}) must be greater than start_ms ({start_ms}) ({path}.end_ms)"
                        ));
                    }
                }
            }
        }
        Some("array") => {
            let array = value.as_array().ok_or_else(invalid)?;
            if schema["minItems"]
                .as_u64()
                .is_some_and(|min| (array.len() as u64) < min)
                || schema["maxItems"]
                    .as_u64()
                    .is_some_and(|max| array.len() as u64 > max)
            {
                return Err(invalid());
            }
            if let Some(items) = schema.get("items") {
                for (i, item) in array.iter().enumerate() {
                    check(items, item, &format!("{path}[{i}]"), root)?;
                }
            }
        }
        Some("null") if value.is_null() => {}
        // This count has no upper bound. Other integer fields still use
        // their existing machine ranges and schema limits.
        Some("integer") if path == "kaleidoscope.segments" => {
            if !value
                .as_number()
                .is_some_and(disc_library::kaleidoscope::is_segment_count)
            {
                return Err(invalid());
            }
        }
        Some(_) if !super::matches_schema_type(schema, value) => {
            if let (Some(text), Some(limit)) = (value.as_str(), schema["maxLength"].as_u64()) {
                if text.len() as u64 > limit {
                    return Err(format!(
                        "Invalid {field}: exceeds maximum length {limit} ({path})"
                    ));
                }
            }
            if value.is_number()
                && (schema["type"] == "number"
                    || (schema["type"] == "integer" && (value.is_i64() || value.is_u64())))
            {
                return Err(format!(
                    "Invalid {field}: {field} {value} is out of range ({path})"
                ));
            }
            return Err(invalid());
        }
        None => {
            if let Some(fields) = value.as_object() {
                for key in schema["required"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(V::as_str)
                {
                    if !fields.contains_key(key) {
                        return Err(format!("Missing {key} ({path}.{key})"));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}
