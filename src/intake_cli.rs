//!
//! The command line and the request the file survey, the legacy survey and
//! the delivery plan share.
//!
//! Each operation names the actions it publishes. The arguments after the
//! action name the paths the action works on and the options it takes, and
//! become the request the operation answers. The same request reaches the
//! operation from the command line, from the served bridge and from the
//! operations panel, so all three read the same files and write the same
//! files.

use std::path::PathBuf;

use serde_json::{json, Value};

/// The product's result.
pub type R<T> = Result<T, String>;

/// The actions each operation publishes on the command line.
pub fn actions(name: &str) -> &'static [&'static str] {
    match name {
        "file_intake" => &["probe", "scan", "fingerprint", "report"],
        "legacy_intake" => &["survey", "demux", "report"],
        "delivery_profiles" => &["list", "plan", "estimate", "space_check", "deliver"],
        _ => &[],
    }
}

/// The action an operation runs when the request names none.
pub fn default_action(name: &str) -> &'static str {
    match name {
        "file_intake" => "scan",
        "legacy_intake" => "survey",
        _ => "list",
    }
}

/// The request a command line's arguments carry for an operation.
///
/// The plain form names the action first, then the paths the action works
/// on: `--file-intake probe clip.mp4`, `--delivery-profiles deliver clip.mp4
/// --output out.mp4 --profile living-room-1080p`. The paths alone keep the
/// action the operation runs by default. An action name is reserved on the
/// command line, so a path that carries one is reached through the JSON
/// form.
pub fn build(name: &str, args: &[String]) -> R<String> {
    if let Some(first) = args.first() {
        if first.trim_start().starts_with('{') {
            if args.len() > 1 {
                return Err(format!(
                    "{name}: a JSON request cannot be combined with extra command line arguments."
                ));
            }
            return Ok(first.clone());
        }
    }
    let mut action = default_action(name).to_owned();
    let mut rest = args;
    if let Some(first) = args.first() {
        if actions(name).contains(&first.as_str()) {
            action = first.clone();
            rest = &args[1..];
        }
    }
    let mut document = json!({"action": action});
    let mut source: Vec<Value> = Vec::new();
    let mut include: Vec<Value> = Vec::new();
    let mut exclude: Vec<Value> = Vec::new();
    let mut index = 0;
    while index < rest.len() {
        let flag = rest[index].as_str();
        let next_value = |index: &mut usize, flag: &str| -> R<String> {
            *index += 1;
            match rest.get(*index) {
                Some(value) if !value.starts_with("--") && !value.trim().is_empty() => {
                    Ok(value.clone())
                }
                _ => Err(format!("{flag} requires a value.")),
            }
        };
        match (name, flag) {
            ("file_intake", "--recursive") => document["recursive"] = json!(true),
            ("file_intake", "--no-recursive") => document["recursive"] = json!(false),
            ("file_intake", "--hidden") => document["hidden"] = json!(true),
            ("file_intake", "--no-hidden") => document["hidden"] = json!(false),
            ("file_intake", "--include") => {
                include.push(json!(next_value(&mut index, flag)?));
            }
            ("file_intake", "--exclude") => {
                exclude.push(json!(next_value(&mut index, flag)?));
            }
            ("file_intake" | "legacy_intake" | "delivery_profiles", "--output") => {
                document["output"] = json!(next_value(&mut index, flag)?);
            }
            ("delivery_profiles", "--profile") => {
                document["profile"] = json!(next_value(&mut index, flag)?);
            }
            ("delivery_profiles", "--reserve-bytes") => {
                let value = next_value(&mut index, flag)?;
                let bytes = value
                    .parse::<u64>()
                    .map_err(|_| "The reserve must be a whole number of bytes.".to_owned())?;
                document["reserve_bytes"] = json!(bytes);
            }
            (_, flag) if flag.starts_with("--") => {
                return Err(format!("{name}: unknown flag {flag}."));
            }
            (_, path) => source.push(json!(path)),
        }
        index += 1;
    }
    if !source.is_empty() {
        document["source"] = json!(source);
    }
    if !include.is_empty() {
        document["include"] = json!(include);
    }
    if !exclude.is_empty() {
        document["exclude"] = json!(exclude);
    }
    Ok(document.to_string())
}

/// Refuse a request that is not a JSON object or that carries an unknown field.
pub fn reject_unknown_fields(x: &Value, operation: &str, allowed: &[&str]) -> R<()> {
    let map = x
        .as_object()
        .ok_or_else(|| format!("{operation}: expected a JSON object."))?;
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("{operation}: unknown field {key:?}."));
        }
    }
    Ok(())
}

/// The action the request named, or the one the operation runs by default.
pub fn action_of(x: &Value, fallback: &str) -> R<String> {
    match x.get("action") {
        None => Ok(fallback.to_owned()),
        Some(Value::String(action)) => Ok(action.clone()),
        Some(_) => Err("The action must be named by a string.".into()),
    }
}

/// The paths the request named.
pub fn sources(x: &Value) -> R<Vec<PathBuf>> {
    match x.get("source") {
        Some(Value::String(path)) if !path.trim().is_empty() => Ok(vec![PathBuf::from(path)]),
        Some(Value::String(_)) => Err("Every source must be named by a non-empty path.".into()),
        Some(Value::Array(paths)) => {
            let mut named = Vec::with_capacity(paths.len());
            for path in paths {
                let Value::String(path) = path else {
                    return Err("Every source must be named by a path.".into());
                };
                if path.trim().is_empty() {
                    return Err("Every source must be named by a non-empty path.".into());
                }
                named.push(PathBuf::from(path));
            }
            if named.is_empty() {
                return Err("Give the file to survey.".into());
            }
            Ok(named)
        }
        Some(_) => Err("The source must be named by a path or a list of paths.".into()),
        None => Err("Give the file to survey.".into()),
    }
}

/// The single path the request named.
pub fn one_source(x: &Value) -> R<PathBuf> {
    let mut named = sources(x)?;
    if named.len() > 1 {
        return Err("This action works on one file at a time.".into());
    }
    Ok(named.remove(0))
}

/// The path the request writes to.
pub fn output_path(x: &Value) -> R<PathBuf> {
    match x.get("output") {
        Some(Value::String(path)) if !path.trim().is_empty() => Ok(PathBuf::from(path)),
        Some(Value::String(_)) => Err("The output path must not be empty.".into()),
        Some(_) => Err("The output must be named by a path.".into()),
        None => Err("Give the file to write.".into()),
    }
}

/// Add the action to a report document.
pub fn with_action(mut document: Value, action: &str) -> Value {
    if let Value::Object(fields) = &mut document {
        fields.insert("action".into(), json!(action));
    }
    document
}
