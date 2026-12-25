//! Shared MCP, HTTP range transfer, authentication and discovery.
#![allow(dead_code)]
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use serde_json::{json, Value as V};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        Arc, Mutex, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};
pub type R<T> = Result<T, String>;
pub trait Io<T> {
    fn s(self) -> R<T>;
}
impl<T, E: std::fmt::Display> Io<T> for Result<T, E> {
    fn s(self) -> R<T> {
        self.map_err(|e| e.to_string())
    }
}
pub const CHUNK: usize = 4 * 1024 * 1024;
const QUEUE: &str = "movie://queue";
const EVENTS: &str = "studio://events";
const DNS: &str = "_disc-library._tcp.local.";
pub const VERSION: &str = "2025-11-25";
/// The agent protocol version the ACP endpoint speaks.
const ACP_VERSION: &str = "1";
static IO: Mutex<()> = Mutex::new(());
/// The product's own engine, registered by the first listener that starts.
/// A local peer is answered in process by this engine; while no listener has
/// started the slot stays empty and every local peer reports that truthfully.
static ENGINE: OnceLock<Arc<dyn App>> = OnceLock::new();
pub fn random() -> String {
    let mut v = [0u8; 32];
    getrandom::fill(&mut v).expect("OS randomness");
    v.iter().map(|x| format!("{x:02x}")).collect()
}
pub fn secret(p: &Path) -> R<String> {
    if !p.exists() {
        let mut o = File::options();
        o.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(p).s()?;
        f.write_all(random().as_bytes()).s()?;
        f.sync_all().s()?;
    }
    let k = fs::read_to_string(p).s()?.trim().to_owned();
    if k.len() != 64 || !k.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Invalid key".into());
    }
    Ok(k)
}
pub fn field<'a>(a: &'a V, k: &str) -> R<&'a str> {
    a[k].as_str()
        .filter(|v| !v.is_empty() && v.len() <= 4096 && !v.chars().any(char::is_control))
        .ok_or_else(|| format!("Provide {k}"))
}
pub fn uid(v: &str) -> R<&str> {
    if v.is_empty() || v.len() > 96 || !v.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
        Err("Invalid ID".into())
    } else {
        Ok(v)
    }
}
pub fn number(a: &V, k: &str) -> R<u64> {
    a[k].as_u64()
        .ok_or_else(|| format!("Provide an unsigned {k}"))
}
pub fn digest(p: &Path) -> R<String> {
    let mut f = File::open(p).s()?;
    let mut h = Sha256::new();
    let mut b = vec![0; 1024 * 1024];
    loop {
        let n = f.read(&mut b).s()?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
pub fn tool(name: &str, desc: &str, spec: &str) -> V {
    let mut props = json!({});
    let mut req = vec![];
    for item in spec.split_whitespace() {
        let (k, kind) = item.split_once(':').unwrap_or((item, "string"));
        if !k.ends_with('?') {
            req.push(k)
        }
        let k = k.trim_end_matches('?');
        props[k] = match kind {
            "n" => json!({"type":"integer","minimum":0}),
            "f" => json!({"type":"number","exclusiveMinimum":0}),
            "b" => json!({"type":"boolean"}),
            _ if kind.contains('|') => {
                json!({"type":"string","enum":kind.split('|').collect::<Vec<_>>()})
            }
            _ => json!({"type":"string","minLength":1}),
        };
    }
    json!({"name":name,"description":desc,"inputSchema":{"type":"object","properties":props,"required":req,"additionalProperties":false}})
}
pub trait App: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn root(&self) -> PathBuf;
    fn queue(&self) -> V;
    fn tools(&self) -> Vec<V>;
    fn tools_for_command(&self, _method: &str, _args: &V) -> Vec<V> {
        self.tools()
    }
    fn dispatch(&self, method: &str, args: &V) -> R<V>;
    fn output(&self, job: &str) -> R<PathBuf>;
    /// Which interoperability endpoints this app serves, in MCP, ACP and A2A
    /// order. The listener checks this per request, so an endpoint that is
    /// switched off refuses its own route and leaves the other routes alone.
    fn endpoints(&self) -> [bool; 3] {
        [true, true, true]
    }
    /// Answer a plain-text goal with the configured AI provider, when this
    /// app has one. The deterministic command path never needs it; an app
    /// without a provider reports the door closed and the caller stays
    /// truthful about it.
    fn ai_answer(&self, goal: &str, context: &str, image: Option<&str>) -> R<String> {
        let _ = (goal, context, image);
        Err("No AI provider is configured".into())
    }
    /// The structured event log of the app's live surfaces. An app without
    /// one answers Null and the event resource stays quiet.
    fn events(&self) -> V {
        V::Null
    }
}
fn catalog(a: &dyn App) -> Vec<V> {
    catalog_with(a.tools())
}
fn catalog_for_command(a: &dyn App, method: &str, args: &V) -> Vec<V> {
    catalog_with(a.tools_for_command(method, args))
}
fn catalog_with(app_tools: Vec<V>) -> Vec<V> {
    let mut t=vec![
 tool("get_capabilities","Negotiate server roles, transfer limits, transports and supported media.",""),
 tool("begin_upload","Reserve an immutable video by byte length and SHA-256. Supply upload_id to resume. Extension excludes the dot.","size:n sha256 extension:mp4|mkv|vob|m2ts|mov|ts|avi|wmv|m4v upload_id?"),
 tool("upload_video","Append a base64 chunk at the exact byte offset, up to 4 MiB decoded. Returns next offset.","upload_id offset:n data"),
 tool("finish_upload","Verify length and SHA-256 before making the video available for processing.","upload_id"),
 tool("download_video","Read a verified job output in resumable base64 chunks. Offset and length are bytes.","job_id offset:n length:n"),
 tool("validate_output","Read the verified output metadata including complete SHA-256, media dimensions and duration.","job_id"),
 tool("list_jobs","List queue records, most recent first. Optional pagination, maximum 100 rows.","offset?:n limit?:n"),
 tool("get_job_status","Get phase, progress, pause state and error information for a job.","job_id"),
 tool("pause_job","Pause a running job at the next processing boundary.","job_id"),
 tool("resume_job","Resume a paused job.","job_id"),
 tool("cancel_job","Stop processing this job without removing the source.","job_id"),
 tool("list_upscalers","Enumerate supported and available processing engines.",""),
 tool("get_movie_info","Probe a finalized uploaded video for duration, codecs, size and geometry.","upload_id"),
 ];
    t.extend(app_tools);
    // Direct RPC fields and the local form share one declaration. File pickers
    // resolve documents locally, so their wire fields carry the contents.
    static FORM: std::sync::OnceLock<V> = std::sync::OnceLock::new();
    let form = FORM.get_or_init(|| serde_json::from_str(
        include_str!("../design/widgets/widget.disc-library.operations.dzv3")
    ).expect("Operations form"));
    for entry in &mut t {
        let name = entry["name"].as_str().unwrap_or_default().to_owned();
        let fields = &form["controls"][&name];
        let props = &mut entry["inputSchema"]["properties"];
        if name == "capture_stop" || name == "render_queue" {
            props["steps"] = json!({"type":"array","items":{"type":"object","required":["operation"]}});
            props["output"] = json!({"type":"string"});
        }
        if name == "audio_gain" { props["gain_db"] = json!({"type":["number","string"]}); }
        if matches!(
            name.as_str(),
            "network_delivery"
                | "memory_budget"
                | "library_catalog"
                | "workload_scheduler"
                | "accel_kernels"
                | "layout_scaling"
                | "restore_presets"
                | "recording_pause"
                | "streaming_outputs"
                | "live_chapter_markers"
                | "scene_collections"
                | "disc_mastering"
                | "whep_studio"
                | "audio_loudness"
                | "audio_mastering"
                | "audio_route"
        ) {
            continue;
        }
        if props.get("input").is_none() { continue; }
        for (key, options) in [("action","actions"), ("role","roles")] {
            if let Some(choices) = fields[options].as_array() {
                props[key] = json!({"type":"string","enum":choices});
            }
        }
        for field in fields["fields"].as_array().into_iter().flatten().filter_map(V::as_str) {
            let mut parts = field.split(':');
            let key = parts.next().unwrap_or_default();
            let kind = parts.next().unwrap_or_default();
            match key {
                "text_file" => props["text"] = json!({"type":"string"}),
                "template_file" => props["template"] = json!({"type":"object"}),
                "bindings_file" => props["bindings"] = json!({"type":"object"}),
                "ignore_suffixes" => props[key] = json!({"type":"array","items":{"type":"string"}}),
                "sources" if name == "legacy_intake" => {
                    props[key] = json!({"type":"array","items":{"type":"string","minLength":1}})
                }
                "shortcut" | "scene" | "preset" => continue,
                _ => props[key] = match kind {
                    "uint" => json!({"type":"integer","minimum":0}),
                    "int" => json!({"type":"integer"}),
                    "float" => json!({"type":"number"}),
                    "bool" => json!({"type":"boolean"}),
                    "secret" => json!({"type":"string","writeOnly":true}),
                    "list" => json!({"type":"array","items":{"type":"object"}}),
                    "choice" => json!({"type":"string","enum":parts.next().unwrap_or_default().split('|').collect::<Vec<_>>()}),
                    _ => json!({"type":"string"}),
                },
            }
        }
        if name == "vhs_calibration" {
            props["delay_limit"] = json!({"type":"integer","minimum":1});
            props["setup"] = json!({"type":"number","minimum":0.0,"maximum":100.0});
        }
        if name == "vhs_restore" {
            props["head_switch"] = json!({"type":["number","string"]});
            props["hum"] = json!({"type":["number","string"]});
            props["motion"] = json!({"type":"number","minimum":1.0,"maximum":40.0});
            for unit_key in ["luma", "chroma", "temporal", "tracking", "hiss"] {
                props[unit_key] = json!({"type":"number","minimum":0.0,"maximum":1.0});
            }
            props["jitter_limit"] = json!({"type":"integer","minimum":1,"maximum":32});
            props["hum_harmonics"] = json!({"type":"integer","minimum":0,"maximum":4});
            props["click_threshold"] = json!({"type":"number","minimum":1.5,"maximum":12.0});
            props["workers"] = json!({"type":"integer","minimum":0,"maximum":256});
        }
    }
    t
}
pub fn input(root: &Path, id: &str) -> R<PathBuf> {
    let dir = root.join("uploads").join(uid(id)?);
    let m: V = serde_json::from_slice(&fs::read(dir.join("meta")).s()?).s()?;
    let p = dir.join(format!("video.{}", uid(field(&m, "extension")?)?));
    if !p.symlink_metadata().s()?.is_file() {
        return Err("Upload is not finalized".into());
    }
    Ok(p)
}
fn reserve(root: &Path, x: &V) -> R<V> {
    let n = number(x, "size")?;
    let sha = field(x, "sha256")?.to_ascii_lowercase();
    if !(1..=128 * 1024 * 1024 * 1024).contains(&n)
        || sha.len() != 64
        || !sha.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("Require SHA-256 and 1 byte to 128 GiB".into());
    }
    let ext = field(x, "extension")?;
    let key = x
        .get("upload_id")
        .and_then(V::as_str)
        .map(String::from)
        .unwrap_or_else(random);
    let dir = root.join("uploads").join(uid(&key)?);
    let meta = json!({"size":n,"sha256":sha,"extension":ext});
    let _guard = IO.lock().unwrap();
    if !x["upload_id"].is_null() {
        let old: V = serde_json::from_slice(&fs::read(dir.join("meta")).s()?).s()?;
        if old != meta {
            return Err("The content identity changed".into());
        }
    } else {
        fs::create_dir_all(root.join("uploads")).s()?;
        fs::create_dir(&dir).s()?;
        fs::write(dir.join("meta"), meta.to_string()).s()?;
        File::create_new(dir.join("part")).s()?;
    }
    let ready = input(root, &key).is_ok();
    let off = if ready {
        n
    } else {
        dir.join("part").metadata().s()?.len()
    };
    Ok(
        json!({"upload_id":key,"offset":off,"size":n,"complete":ready,"chunk_bytes":CHUNK,"put":format!("/video/upload/{key}")}),
    )
}
fn write_part(root: &Path, id: &str, off: u64, b: &[u8]) -> R<V> {
    if b.is_empty() || b.len() > CHUNK {
        return Err("Invalid chunk size".into());
    }
    let _guard = IO.lock().unwrap();
    let d = root.join("uploads").join(uid(id)?);
    let m: V = serde_json::from_slice(&fs::read(d.join("meta")).s()?).s()?;
    let mut f = File::options().append(true).open(d.join("part")).s()?;
    let n = f.metadata().s()?.len();
    if off != n || n + b.len() as u64 > number(&m, "size")? {
        return Err(format!("Expected offset {n}. Check declared length."));
    }
    f.write_all(b).s()?;
    Ok(json!({"offset":n+b.len()as u64}))
}
fn finish(root: &Path, key: &str) -> R<V> {
    let d = root.join("uploads").join(uid(key)?);
    let m: V = serde_json::from_slice(&fs::read(d.join("meta")).s()?).s()?;
    if input(root, key).is_err() {
        let p = d.join("part");
        let f = File::options().append(true).open(&p).s()?;
        if f.metadata().s()?.len() != number(&m, "size")? {
            return Err("Upload incomplete".into());
        }
        f.sync_all().s()?;
        drop(f);
        if digest(&p)? != field(&m, "sha256")? {
            return Err("SHA-256 mismatch. Start a fresh upload.".into());
        }
        fs::rename(
            p,
            d.join(format!("video.{}", uid(field(&m, "extension")?)?)),
        )
        .s()?;
    }
    Ok(json!({"upload_id":key,"complete":true,"sha256":m["sha256"]}))
}
fn chunk(p: &Path, start: u64, len: u64) -> R<(Vec<u8>, u64)> {
    let mut f = File::open(p).s()?;
    let n = f.metadata().s()?.len();
    if start >= n || len == 0 || len > CHUNK as u64 {
        return Err("Range must fit the file and 4 MiB chunk limit".into());
    }
    f.seek(SeekFrom::Start(start)).s()?;
    let mut data = vec![0; len.min(n - start) as usize];
    f.read_exact(&mut data).s()?;
    Ok((data, n))
}
fn matches_schema_type(d: &V, v: &V) -> bool {
    let min_len = d.get("minLength").and_then(V::as_u64).unwrap_or(1) as usize;
    let max_len = d.get("maxLength").and_then(V::as_u64).map(|n| n as usize);
    match d["type"].as_str() {
        Some("string") => v.as_str().is_some_and(|s| {
            s.len() >= min_len
                && max_len.is_none_or(|limit| s.len() <= limit)
                && !s.chars().any(char::is_control)
        }),
        Some("integer") => {
            let min_ok = match d.get("minimum").and_then(V::as_i64) {
                Some(min) if min >= 0 => v.as_u64().is_some_and(|n| n >= min as u64),
                Some(min) => v.as_i64().is_some_and(|n| n >= min) || v.as_u64().is_some(),
                None => v.is_i64() || v.is_u64(),
            };
            let max_ok = match d.get("maximum").and_then(V::as_u64) {
                Some(max) => {
                    v.as_u64().is_some_and(|n| n <= max)
                        || v.as_i64().is_some_and(|n| n >= 0 && (n as u64) <= max)
                }
                None => true,
            };
            min_ok && max_ok
        }
        Some("number") => v.as_f64().is_some_and(|n| {
            n.is_finite()
                && d.get("minimum").and_then(V::as_f64).is_none_or(|min| n >= min)
                && d.get("exclusiveMinimum")
                    .and_then(V::as_f64)
                    .is_none_or(|min| n > min)
                && d.get("maximum").and_then(V::as_f64).is_none_or(|max| n <= max)
                && d.get("exclusiveMaximum")
                    .and_then(V::as_f64)
                    .is_none_or(|max| n < max)
        }),
        Some("boolean") => v.is_boolean(),
        Some("array") => v.as_array().is_some_and(|arr| {
            let min_items_ok = d
                .get("minItems")
                .and_then(V::as_u64)
                .is_none_or(|min| arr.len() >= min as usize);
            let items_ok = match d.get("items") {
                Some(item_schema) if item_schema.is_object() => {
                    arr.iter().all(|elem| matches_schema_prop(item_schema, elem))
                }
                _ => true,
            };
            min_items_ok && items_ok
        }),
        Some("object") => v.as_object().is_some_and(|obj| {
            let req_ok = d
                .get("required")
                .and_then(V::as_array)
                .is_none_or(|reqs| {
                    reqs.iter().all(|r| {
                        r.as_str()
                            .is_some_and(|rk| obj.get(rk).is_some_and(|rv| !rv.is_null()))
                    })
                });
            let props_ok = match d.get("properties").and_then(V::as_object) {
                Some(props) => obj.iter().all(|(k, fv)| {
                    if let Some(prop_schema) = props.get(k) {
                        matches_schema_prop(prop_schema, fv)
                    } else {
                        d.get("additionalProperties") != Some(&V::Bool(false))
                    }
                }),
                None => true,
            };
            req_ok && props_ok
        }),
        None if d["type"].is_array() => d["type"].as_array().is_some_and(|types| {
            types.iter().any(|kind| match kind.as_str() {
                Some("string") => v.as_str().is_some_and(|s| {
                    s.len() >= min_len
                        && max_len.is_none_or(|limit| s.len() <= limit)
                        && !s.chars().any(char::is_control)
                }),
                Some("number") => v.as_f64().is_some_and(f64::is_finite),
                Some("integer") => v.is_i64() || v.is_u64(),
                Some("boolean") => v.is_boolean(),
                Some("array") => v.is_array(),
                Some("object") => v.is_object(),
                Some("null") => v.is_null(),
                _ => false,
            })
        }),
        _ => false,
    }
}
fn matches_schema_prop(d: &V, v: &V) -> bool {
    if let Some(alts) = d.get("oneOf").and_then(V::as_array) {
        return alts.iter().filter(|alt| matches_schema_prop(alt, v)).count() == 1;
    }
    if let Some(alts) = d.get("anyOf").and_then(V::as_array) {
        return alts.iter().any(|alt| matches_schema_prop(alt, v));
    }
    matches_schema_type(d, v)
        && d["enum"]
            .as_array()
            .is_none_or(|choices| choices.contains(v))
}

/// Canonical JSON duplicate-key lexer. Lives in `net` because that is the one
/// module compiled into every crate root (main, node, client); the CLI reaches
/// it through `engine_cli::reject_duplicate_json_keys`.
pub(crate) fn check_no_duplicate_keys(raw: &[u8]) -> Result<(), String> {
    let Ok(text) = std::str::from_utf8(raw) else {
        return Ok(());
    };
    let bytes = text.as_bytes();
    let mut stack: Vec<Option<(std::collections::BTreeSet<String>, bool)>> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'{' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = false;
                }
                stack.push(Some((std::collections::BTreeSet::new(), true)));
                i += 1;
            }
            b'}' => {
                let _ = stack.pop();
                i += 1;
            }
            b'[' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = false;
                }
                stack.push(None);
                i += 1;
            }
            b']' => {
                let _ = stack.pop();
                i += 1;
            }
            b',' => {
                if let Some(Some((_, exp))) = stack.last_mut() {
                    *exp = true;
                }
                i += 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i = (i + 2).min(bytes.len()),
                        b'"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
                if let Some(Some((seen, exp))) = stack.last_mut() {
                    if *exp {
                        *exp = false;
                        if let Ok(decoded) = serde_json::from_str::<String>(&text[start..i]) {
                            if !seen.insert(decoded.clone()) {
                                return Err(format!("Duplicate JSON key {decoded:?}"));
                            }
                        }
                    }
                }
            }
            _ => i += 1,
        }
    }
    Ok(())
}

fn command(a: &dyn App, k: &str, x: &V) -> R<V> {
    let schema_name = match k {
        "settings.get" => "settings_get",
        "settings.set" => "settings_set",
        other => other,
    };
    let t = catalog_for_command(a, k, x)
        .into_iter()
        .find(|t| t["name"] == schema_name)
        .ok_or("Unknown tool")?;
    let schema = &t["inputSchema"];
    let args = x.as_object().ok_or("Expected an argument object")?;
    let wrapped_strict_op = matches!(
        k,
        "network_delivery"
            | "memory_budget"
            | "library_catalog"
            | "workload_scheduler"
            | "accel_kernels"
            | "audio_loudness"
            | "audio_mastering"
            | "audio_route"
    ) && args.contains_key("input");
    if !wrapped_strict_op {
        for r in schema["required"].as_array().unwrap() {
            if x[r.as_str().unwrap()].is_null() {
                return Err(format!("Missing {}", r.as_str().unwrap()));
            }
        }
    }
    for (key, v) in args {
        let d = &schema["properties"][key];
        // File operations accept either their native argument object or a
        // single wrapped input. Their engines validate the operation fields.
        if schema["additionalProperties"] == true {
            if key == "input" && (args.len() != 1 || !(v.is_string() || v.is_object())) {
                return Err("Use either input or direct operation arguments".into());
            }
            continue;
        }
        let strict_vhs_op = matches!(
            k,
            "vhs_calibration" | "vhs_restore" | "legacy_intake"
        );
        if matches!(
            k,
            "network_delivery"
                | "memory_budget"
                | "library_catalog"
                | "workload_scheduler"
                | "accel_kernels"
                | "layout_scaling"
                | "live_chapter_markers"
                | "vhs_calibration"
                | "vhs_restore"
                | "legacy_intake"
                | "restore_presets"
                | "recording_pause"
                | "captions"
                | "streaming_outputs"
                | "scene_collections"
                | "audio_loudness"
                | "audio_mastering"
                | "audio_route"
                | "disc_mastering"
        ) && key == "input"
            && (args.len() != 1 || !(v.is_string() || v.is_object()))
        {
            if args.len() != 1 || !(v.is_string() || v.is_object()) {
                return Err("Use either input or direct operation arguments".into());
            }
            continue;
        }
        if strict_vhs_op && key != "input" {
            if d.is_null() {
                return Err(format!("Unknown {k} field {key:?}"));
            }
            if v.is_null() {
                return Err(format!("{key} must not be null"));
            }
            if v.as_str().is_some_and(|s| s.trim().is_empty()) {
                return Err(format!("{key} must not be empty"));
            }
        } else if d.is_null() {
            return Err(format!("Unknown {k} field '{key}'"));
        }
        let ok = matches_schema_type(d, v);
        let enum_ok = d["enum"].as_array().is_none_or(|choices| {
            choices.contains(v)
                || (k == "scene_collections"
                    && matches!(key.as_str(), "format" | "export_format")
                    && v.as_str()
                        .and_then(disc_library::scene_collections::normalize_export_format)
                        .is_some())
        });
        if !ok || !enum_ok {
            if d["enum"].is_array() {
                let shown: String = v.to_string().chars().take(80).collect();
                return Err(format!("Invalid {key}: {shown}"));
            }
            return Err(format!("Invalid {key}"));
        }
    }
    match k {
        "get_capabilities" => Ok(
            json!({"server":a.name(),"version":VERSION,"max_chunk_bytes":CHUNK,"max_upload_bytes":137438953472u64,"upload":"PUT /video/upload/{upload_id} with Upload-Offset","download":"GET /video/output/{job_id} with Range: bytes=start-end","integrity":"SHA-256","resources":[QUEUE,EVENTS],"protocol_versions":["2025-03-26","2025-06-18",VERSION],"tools":catalog_for_command(a, k, x).iter().map(|v|v["name"].clone()).collect::<Vec<_>>()}),
        ),
        "begin_upload" => reserve(&a.root(), x),
        "upload_video" => write_part(
            &a.root(),
            field(x, "upload_id")?,
            number(x, "offset")?,
            &B64.decode(x["data"].as_str().unwrap()).s()?,
        ),
        "finish_upload" => finish(&a.root(), field(x, "upload_id")?),
        "download_video" => {
            let start = number(x, "offset")?;
            let (b, n) = chunk(
                &a.output(uid(field(x, "job_id")?)?)?,
                start,
                number(x, "length")?,
            )?;
            Ok(
                json!({"data":B64.encode(&b),"offset":start,"next":start+b.len()as u64,"size":n,"eof":start+b.len()as u64==n}),
            )
        }
        "validate_output" => {
            let id = uid(field(x, "job_id")?)?;
            let p = a.output(id)?;
            let mut info = a.dispatch(k, x)?;
            info["sha256"] = json!(digest(&p)?);
            info["size"] = json!(p.metadata().s()?.len());
            info["download"] = json!(format!("/video/output/{id}"));
            Ok(info)
        }
        "list_jobs" => {
            let q = a.queue();
            let items = q.as_array().ok_or("Bad queue")?;
            let start = x["offset"].as_u64().unwrap_or(0) as usize;
            let limit = x["limit"].as_u64().unwrap_or(50).clamp(1, 100) as usize;
            Ok(
                json!({"total":items.len(),"jobs":items.iter().skip(start).take(limit).collect::<Vec<_>>()}),
            )
        }
        "get_job_status" => a
            .queue()
            .as_array()
            .ok_or("Bad queue")?
            .iter()
            .find(|v| v["job_id"] == x["job_id"])
            .cloned()
            .ok_or("Unknown job".into()),
        _ => a.dispatch(k, x),
    }
}
fn rpc(a: &dyn App, b: &V) -> Option<V> {
    let id = &b["id"];
    let err =
        |code: i64, m: &str| json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":m}});
    if b["jsonrpc"] != "2.0" || !b["method"].is_string() {
        return Some(err(-32600, "Invalid JSON-RPC request"));
    }
    if b.get("id").is_none() {
        return None;
    }
    let empty = json!({});
    let p = b.get("params").filter(|value| !value.is_null()).unwrap_or(&empty);
    let value = match b["method"].as_str()? {
        "initialize" => {
            let ver = match p["protocolVersion"].as_str() {
                Some(v @ ("2025-03-26" | "2025-06-18")) => v,
                _ => VERSION,
            };
            json!({"protocolVersion":ver,"capabilities":{"tools":{},"resources":{"subscribe":true}},"serverInfo":{"name":a.name(),"version":VERSION},"instructions":"Call get_capabilities and list_upscalers. Use begin_upload, upload_video and finish_upload before conversion. Poll get_job_status or subscribe to movie://queue. Use validate_output then download_video. Hash-check the download. Subscribe to studio://events for the capture studio event stream."})
        }
        "ping" => json!({}),
        "accelerator.probe"
        | "accelerator.select"
        | "accelerator.bench"
        | "denoise_grain.process"
        | "settings.get"
        | "settings.set"
        | "settings_get"
        | "settings_set" => {
            match command(a, b["method"].as_str().unwrap(), p) {
                Ok(value) => value,
                Err(message) => return Some(err(-32602, &message)),
            }
        }
        "settings.describe" => {
            let Some(map) = p.as_object() else {
                return Some(err(-32602, "Expected JSON object"));
            };
            if let Some(unknown) = map.keys().next() {
                return Some(err(
                    -32602,
                    &format!("Unknown settings.describe field {unknown:?}"),
                ));
            }
            match a.dispatch(b["method"].as_str().unwrap(), p) {
                Ok(value) => value,
                Err(message) => return Some(err(-32602, &message)),
            }
        }
        "tools/list" => json!({"tools":catalog(a)}),
        "resources/list" => {
            json!({"resources":[
                {"uri":QUEUE,"name":"Movie queue","mimeType":"application/json"},
                {"uri":EVENTS,"name":"Studio events","mimeType":"application/json"}
            ]})
        }
        "resources/templates/list" => json!({"resourceTemplates":[]}),
        "resources/read" if p["uri"] == QUEUE => {
            json!({"contents":[{"uri":QUEUE,"mimeType":"application/json","text":a.queue().to_string()}]})
        }
        "resources/read" if p["uri"] == EVENTS => {
            json!({"contents":[{"uri":EVENTS,"mimeType":"application/json","text":a.events().to_string()}]})
        }
        "resources/subscribe" | "resources/unsubscribe"
            if p["uri"] == QUEUE || p["uri"] == EVENTS =>
            json!({}),
        "tools/call" => {
            let args = p.get("arguments").cloned().unwrap_or(json!({}));
            match command(a, p["name"].as_str().unwrap_or(""), &args) {
                Ok(result) => {
                    json!({"content":[{"type":"text","text":result.to_string()}],"structuredContent":result,"isError":false})
                }
                Err(e) => json!({"content":[{"type":"text","text":e}],"isError":true}),
            }
        }
        method if a.tools_for_command(method, p).iter().any(|tool| {
            tool["name"] == method
                && (tool["inputSchema"]["additionalProperties"] == true
                    || matches!(
                        method,
                        "network_delivery"
                            | "memory_budget"
                            | "library_catalog"
                            | "workload_scheduler"
                            | "accel_kernels"
                            | "layout_scaling"
                            | "vhs_calibration"
                            | "vhs_restore"
                            | "legacy_intake"
                            | "restore_presets"
                            | "recording_pause"
                            | "streaming_outputs"
                            | "live_chapter_markers"
                            | "scene_collections"
                            | "audio_loudness"
                            | "audio_mastering"
                            | "audio_route"
                            | "disc_mastering"
                    ))
        }) => match command(a, method, p) {
            Ok(result) => result,
            Err(reason) => return Some(err(-32602, &reason)),
        },
        _ => return Some(err(-32601, "Unknown method or resource")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":value}))
}

/// Answer one peer envelope in process.
///
/// A local peer is answered by the product's own engine: the envelope is the
/// same JSON-RPC request a network MCP client sends, and the engine is the
/// same one that answers a network client. `None` means no engine is
/// registered or the request was a notification.
pub fn in_process(call: &V) -> Option<V> {
    match ENGINE.get() {
        Some(a) => rpc(a.as_ref(), call),
        None => None,
    }
}

/// One ACP session an agent host opened on this surface.
struct AcpSession {
    id: String,
    created: u128,
    cancelled: bool,
}

/// The open ACP sessions, oldest first. The table is bounded so a long-lived
/// surface never grows it without limit.
static SESSIONS: Mutex<Vec<AcpSession>> = Mutex::new(Vec::new());
/// The largest number of sessions one surface keeps open.
const SESSION_LIMIT: usize = 64;

fn millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or_default()
}

/// Open one ACP session and return its identifier.
fn acp_open_session() -> String {
    let id = random();
    let mut sessions = SESSIONS.lock().unwrap();
    while sessions.len() >= SESSION_LIMIT {
        sessions.remove(0);
    }
    sessions.push(AcpSession {
        id: id.clone(),
        created: millis(),
        cancelled: false,
    });
    id
}

/// Report whether a session is cancelled. `None` means the surface has never
/// opened that session.
fn acp_session_cancelled(id: &str) -> Option<bool> {
    SESSIONS
        .lock()
        .unwrap()
        .iter()
        .find(|session| session.id == id)
        .map(|session| session.cancelled)
}

/// Set a session's cancelled state. `false` means the session is unknown.
fn acp_session_set_cancelled(id: &str, cancelled: bool) -> bool {
    if let Some(session) = SESSIONS
        .lock()
        .unwrap()
        .iter_mut()
        .find(|session| session.id == id)
    {
        session.cancelled = cancelled;
        return true;
    }
    false
}

/// Read one JSON-RPC envelope and answer it on an agent endpoint. `None`
/// means the request was a notification, which carries no answer. The
/// envelope rules both agent endpoints share live here; the method tables
/// live in [`acp_method`] and [`a2a_method`].
fn agent_envelope(a: &dyn App, call: &V, acp: bool) -> Option<V> {
    let id = call.get("id")?.clone();
    let wrap = |outcome: Result<V, (i64, String)>| match outcome {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}),
    };
    if call["jsonrpc"] != "2.0" {
        return Some(wrap(Err((-32600, "Invalid Request: the jsonrpc field must be \"2.0\"".into()))));
    }
    let Some(method) = call["method"].as_str() else {
        return Some(wrap(Err((-32600, "Invalid Request: the method field is required".into()))));
    };
    let params = match call.get("params") {
        None => json!({}),
        Some(params) if params.is_object() => params.clone(),
        Some(_) => {
            return Some(wrap(Err((
                -32602,
                "Invalid params: the params field must be a JSON object".into(),
            ))))
        }
    };
    let outcome = if acp {
        acp_method(a, method, &params)
    } else {
        a2a_method(a, method, &params)
    };
    Some(wrap(outcome))
}

/// The ACP method table: session control for a connected agent host.
fn acp_method(a: &dyn App, method: &str, p: &V) -> Result<V, (i64, String)> {
    match method {
        "initialize" => {
            acp_initialize_params(p).map_err(|e| (-32602, e))?;
            Ok(json!({
                "protocolVersion": ACP_VERSION,
                "capabilities": {
                    "sessions": {"create": true, "prompt": true, "cancel": true},
                    "prompt": {"image": true, "resource": true},
                },
                "serverInfo": {"name": a.name(), "version": VERSION},
            }))
        }
        "session/new" => {
            acp_new_session_params(p).map_err(|e| (-32602, e))?;
            Ok(json!({"sessionId": acp_open_session()}))
        }
        "session/prompt" => acp_prompt(a, p),
        "session/cancel" => {
            let id = acp_cancel_params(p).map_err(|e| (-32602, e))?;
            match acp_session_set_cancelled(&id, true) {
                true => Ok(json!({"sessionId": id, "stopReason": "cancelled"})),
                false => Err((-32602, format!("Unknown session {id}"))),
            }
        }
        _ => Err((-32601, format!("Unknown ACP method {method}"))),
    }
}

/// Check the `initialize` parameters of an ACP request.
fn acp_initialize_params(p: &V) -> R<()> {
    let Some(map) = p.as_object() else {
        return Err("Expected a JSON object".into());
    };
    for (key, value) in map {
        match key.as_str() {
            "protocolVersion" => {
                if !value.is_string() {
                    return Err("protocolVersion must be a string".into());
                }
            }
            "clientInfo" => {
                let Some(info) = value.as_object() else {
                    return Err("clientInfo must be a JSON object".into());
                };
                for (field, item) in info {
                    match field.as_str() {
                        "name" | "version" => {
                            if !item.is_string() {
                                return Err(format!("clientInfo.{field} must be a string"));
                            }
                        }
                        other => return Err(format!("Unknown clientInfo field {other:?}")),
                    }
                }
            }
            other => return Err(format!("Unknown initialize field {other:?}")),
        }
    }
    Ok(())
}

/// Check the `session/new` parameters of an ACP request. A session does not
/// relocate the product's root or attach servers, so a supplied value is
/// accepted and stays unused.
fn acp_new_session_params(p: &V) -> R<()> {
    let Some(map) = p.as_object() else {
        return Err("Expected a JSON object".into());
    };
    for (key, value) in map {
        match key.as_str() {
            "cwd" => {
                if !value.is_string() {
                    return Err("cwd must be a string".into());
                }
            }
            "mcpServers" => {
                if !value.is_array() {
                    return Err("mcpServers must be an array".into());
                }
            }
            other => return Err(format!("Unknown session.new field {other:?}")),
        }
    }
    Ok(())
}

/// Check the `session/cancel` parameters and return the session identifier.
fn acp_cancel_params(p: &V) -> R<String> {
    let Some(map) = p.as_object() else {
        return Err("Expected a JSON object".into());
    };
    for key in map.keys() {
        if key != "sessionId" {
            return Err(format!("Unknown session.cancel field {key:?}"));
        }
    }
    Ok(field(p, "sessionId")?.to_owned())
}

/// Run one ACP prompt. The session must be one this surface opened, and a
/// prompt reactivates a cancelled session. The prompt text is either a
/// structured operation command or a plain-text goal.
fn acp_prompt(a: &dyn App, p: &V) -> Result<V, (i64, String)> {
    let map = p
        .as_object()
        .ok_or((-32602, "Expected a JSON object".to_string()))?;
    for (key, value) in map {
        match key.as_str() {
            "sessionId" | "prompt" => {}
            "_meta" => {
                if !value.is_object() {
                    return Err((-32602, "_meta must be a JSON object".into()));
                }
            }
            other => return Err((-32602, format!("Unknown session.prompt field {other:?}"))),
        }
    }
    let session = field(p, "sessionId")
        .map_err(|e| (-32602, e))?
        .to_owned();
    if acp_session_cancelled(&session).is_none() {
        return Err((
            -32602,
            format!("Unknown session {session}. Open one with session/new first"),
        ));
    }
    acp_session_set_cancelled(&session, false);
    let blocks = p["prompt"]
        .as_array()
        .filter(|blocks| !blocks.is_empty())
        .ok_or((-32602, "prompt must be a non-empty array".to_string()))?;
    let mut text = Vec::new();
    let mut context = Vec::new();
    let mut image = None;
    for (i, block) in blocks.iter().enumerate() {
        let obj = block
            .as_object()
            .ok_or((-32602, format!("Prompt block {i} must be a JSON object")))?;
        let kind = obj
            .get("type")
            .and_then(V::as_str)
            .ok_or((-32602, format!("Prompt block {i} needs a type")))?;
        match kind {
            "text" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "type" | "text") {
                        return Err((-32602, format!("Unknown text block field {key:?}")));
                    }
                }
                let value = obj
                    .get("text")
                    .and_then(V::as_str)
                    .filter(|text| !text.is_empty())
                    .ok_or((-32602, "A text block needs text".to_string()))?;
                text.push(value);
            }
            "image" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "type" | "data" | "mimeType") {
                        return Err((-32602, format!("Unknown image block field {key:?}")));
                    }
                }
                let data = obj
                    .get("data")
                    .and_then(V::as_str)
                    .filter(|data| !data.is_empty())
                    .ok_or((-32602, "An image block needs data".to_string()))?;
                image = Some(data.to_owned());
            }
            "resource" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "type" | "resource") {
                        return Err((-32602, format!("Unknown resource block field {key:?}")));
                    }
                }
                let resource = obj
                    .get("resource")
                    .and_then(V::as_object)
                    .ok_or((-32602, "A resource block needs a resource object".to_string()))?;
                let uri = resource.get("uri").and_then(V::as_str).unwrap_or("").trim();
                let detail = resource
                    .get("text")
                    .and_then(V::as_str)
                    .unwrap_or("")
                    .trim();
                if uri.is_empty() && detail.is_empty() {
                    return Err((-32602, "A resource block needs a uri or text".into()));
                }
                let note = [uri, detail]
                    .into_iter()
                    .filter(|part| !part.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                context.push(format!("resource {note}"));
            }
            other => return Err((-32602, format!("Unknown prompt block type {other:?}"))),
        }
    }
    let goal = text.join("\n\n");
    if goal.is_empty() {
        return Err((-32602, "The prompt carries no text".into()));
    }
    let answer = interop_run(a, &goal, &context.join("\n"), image.as_deref())
        .map_err(|e| (-32603, e))?;
    Ok(json!({
        "content": [{"type": "text", "text": answer, "stopReason": "end_turn"}],
        "stopReason": "end_turn",
    }))
}

/// The A2A method table: task exchange with another instance.
fn a2a_method(a: &dyn App, method: &str, p: &V) -> Result<V, (i64, String)> {
    match method {
        "message/send" => a2a_message_send(a, p),
        _ => Err((-32601, format!("Unknown A2A method {method}"))),
    }
}

/// Run one A2A task exchange. The message is validated strictly; its text
/// parts carry the task and the product's engine executes it. The peer file
/// the serve controls manage pairs the two instances, and the bearer key
/// authenticates this exchange.
fn a2a_message_send(a: &dyn App, p: &V) -> Result<V, (i64, String)> {
    let map = p
        .as_object()
        .ok_or((-32602, "Expected a JSON object".to_string()))?;
    for (key, value) in map {
        match key.as_str() {
            "message" => {}
            "metadata" | "configuration" => {
                if !value.is_object() {
                    return Err((-32602, format!("The {key} field must be a JSON object")));
                }
            }
            other => return Err((-32602, format!("Unknown message/send field {other:?}"))),
        }
    }
    let message = p["message"]
        .as_object()
        .ok_or((-32602, "message/send needs a message object".to_string()))?;
    if !matches!(
        message.get("role").and_then(V::as_str),
        Some("user") | Some("agent")
    ) {
        return Err((-32602, "The message role must be user or agent".into()));
    }
    field(&p["message"], "messageId")
        .map_err(|e| (-32602, e))?;
    for (key, value) in message {
        match key.as_str() {
            "role" | "messageId" | "parts" => {}
            "taskId" => {
                if !value.is_string() {
                    return Err((-32602, "taskId must be a string".into()));
                }
            }
            "referenceTaskIds" => {
                let Some(items) = value.as_array() else {
                    return Err((-32602, "referenceTaskIds must be an array".into()));
                };
                if !items.iter().all(|item| item.is_string()) {
                    return Err((-32602, "referenceTaskIds must hold strings".into()));
                }
            }
            "metadata" | "extensions" => {
                if !value.is_object() && !value.is_array() {
                    return Err((-32602, format!("The {key} field must be a JSON object or array")));
                }
            }
            other => return Err((-32602, format!("Unknown message field {other:?}"))),
        }
    }
    let parts = message
        .get("parts")
        .and_then(V::as_array)
        .filter(|parts| !parts.is_empty())
        .ok_or((-32602, "The message needs a non-empty parts array".to_string()))?;
    let mut text = Vec::new();
    let mut context = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let obj = part
            .as_object()
            .ok_or((-32602, format!("Message part {i} must be a JSON object")))?;
        let kind = obj
            .get("kind")
            .and_then(V::as_str)
            .ok_or((-32602, format!("Message part {i} needs a kind")))?;
        match kind {
            "text" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "kind" | "text") {
                        return Err((-32602, format!("Unknown text part field {key:?}")));
                    }
                }
                let value = obj
                    .get("text")
                    .and_then(V::as_str)
                    .filter(|text| !text.is_empty())
                    .ok_or((-32602, "A text part needs text".to_string()))?;
                text.push(value);
            }
            "file" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "kind" | "file") {
                        return Err((-32602, format!("Unknown file part field {key:?}")));
                    }
                }
                let file = obj
                    .get("file")
                    .and_then(V::as_object)
                    .ok_or((-32602, "A file part needs a file object".to_string()))?;
                for key in file.keys() {
                    if !matches!(key.as_str(), "uri" | "bytes" | "name" | "mimeType") {
                        return Err((-32602, format!("Unknown file field {key:?}")));
                    }
                }
                let name = file.get("name").and_then(V::as_str).unwrap_or("").trim();
                let uri = file.get("uri").and_then(V::as_str).unwrap_or("").trim();
                if name.is_empty() && uri.is_empty() {
                    return Err((-32602, "A file part needs a name or a uri".into()));
                }
                context.push(format!(
                    "file {}",
                    if name.is_empty() { uri } else { name }
                ));
            }
            "data" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "kind" | "data") {
                        return Err((-32602, format!("Unknown data part field {key:?}")));
                    }
                }
                let data = obj
                    .get("data")
                    .and_then(V::as_object)
                    .ok_or((-32602, "A data part needs a data object".to_string()))?;
                context.push(format!("data {}", V::Object(data.clone())));
            }
            other => return Err((-32602, format!("Unknown message part kind {other:?}"))),
        }
    }
    let goal = text.join("\n\n");
    if goal.is_empty() {
        return Err((-32602, "The message carries no text".into()));
    }
    let answer = interop_run(a, &goal, &context.join("\n"), None).map_err(|e| (-32603, e))?;
    let context_id = message
        .get("taskId")
        .and_then(V::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    Ok(json!({
        "kind": "task",
        "taskId": random(),
        "contextId": if context_id.is_empty() { random() } else { context_id },
        "status": {
            "state": "completed",
            "message": {
                "role": "agent",
                "messageId": random(),
                "parts": [{"kind": "text", "text": answer}],
            },
        },
        "artifacts": [{"artifactId": random(), "parts": [{"kind": "text", "text": answer}]}],
    }))
}

/// Run one interop task on the product's engine.
///
/// The text is either a structured operation command, which the product's
/// own catalog validates and the deterministic engine executes, or a
/// plain-text goal, which the configured AI provider answers. Attachments
/// travel with the AI path only: a structured command carries JSON.
fn interop_run(a: &dyn App, text: &str, context: &str, image: Option<&str>) -> R<String> {
    let goal = text.trim();
    if let Ok(value) = serde_json::from_str::<V>(goal) {
        if let Some(map) = value.as_object() {
            if let Some(operation) = map.get("operation").and_then(V::as_str) {
                if image.is_some() || !context.is_empty() {
                    return Err(
                        "A structured operation command carries JSON only; attachments are answered by the AI path"
                            .into(),
                    );
                }
                let arguments = map.get("arguments").cloned().unwrap_or_else(|| json!({}));
                if !arguments.is_object() {
                    return Err("The arguments of an operation command must be a JSON object".into());
                }
                return command(a, operation, &arguments).map(|result| result.to_string());
            }
            if goal.starts_with('{') {
                return Err("A JSON command carries {\"operation\": name, \"arguments\": {...}}".into());
            }
        }
    }
    a.ai_answer(goal, context, image)
}

fn reply(s: &mut TcpStream, status: &str, h: &str, b: &[u8]) -> R<()> {
    write!(s,"HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n{h}\r\n",b.len()).s()?;
    s.write_all(b).s()
}
type Subs = Mutex<std::collections::HashSet<String>>;
fn serve(
    mut s: TcpStream,
    a: &dyn App,
    key: &str,
    live: &AtomicBool,
    subscriptions: &Subs,
) -> R<()> {
    s.set_nonblocking(false).s()?;
    s.set_read_timeout(Some(Duration::from_secs(30))).s()?;
    s.set_write_timeout(Some(Duration::from_secs(60))).s()?;
    let mut data = Vec::new();
    let mut buf = [0; 8192];
    let mut headers = [httparse::EMPTY_HEADER; 48];
    let mut req;
    loop {
        let n = s.read(&mut buf).s()?;
        if n == 0 || data.len() > 32768 {
            return Err("Header too long".into());
        }
        data.extend_from_slice(&buf[..n]);
        if data.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    req = httparse::Request::new(&mut headers);
    let httparse::Status::Complete(start) = req.parse(&data).s()? else {
        return Err("Invalid HTTP".into());
    };
    let get = |k: &str| {
        req.headers
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(k))
            .and_then(|v| std::str::from_utf8(v.value).ok())
            .unwrap_or("")
            .trim()
    };
    let addr = s.local_addr().s()?;
    let allowed = get("host") == addr.to_string()
        || addr.ip().is_loopback() && get("host") == format!("localhost:{}", addr.port());
    let actual = get("authorization")
        .strip_prefix("Bearer ")
        .unwrap_or("")
        .as_bytes();
    if !live.load(Relaxed)
        || !allowed
        || !get("origin").is_empty()
        || actual.len() != key.len()
        || actual
            .iter()
            .zip(key.as_bytes())
            .fold(0u8, |x, (a, b)| x | (a ^ b))
            != 0
    {
        return reply(&mut s, "403 Forbidden", "", b"Access denied");
    }
    let len = get("Content-Length").parse::<usize>().unwrap_or(0);
    if len > 6 * 1024 * 1024 || !get("Transfer-Encoding").is_empty() {
        return reply(
            &mut s,
            "413 Payload Too Large",
            "",
            b"Use Content-Length and bounded chunks",
        );
    }
    if get("Expect").eq_ignore_ascii_case("100-continue") {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").s()?
    }
    let mut b = vec![0; len];
    let have = len.min(data.len() - start);
    b[..have].copy_from_slice(&data[start..start + have]);
    s.read_exact(&mut b[have..]).s()?;
    if !live.load(Relaxed) {
        return Err("Listener disabled".into());
    }
    let path = req.path.unwrap_or("");
    let method = req.method.unwrap_or("");
    let json = "Content-Type: application/json\r\n";
    if path == "/mcp" {
        if !a.endpoints()[0] {
            let id = serde_json::from_slice::<V>(&b)
                .ok()
                .and_then(|call| call.get("id").cloned())
                .unwrap_or(V::Null);
            let body = json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"The MCP endpoint is switched off"}});
            return reply(&mut s, "200 OK", json, body.to_string().as_bytes());
        }
        if !matches!(
            get("MCP-Protocol-Version"),
            "" | "2025-03-26" | "2025-06-18" | "2025-11-25"
        ) {
            return reply(&mut s, "400 Bad Request", "", b"Unsupported MCP version");
        }
        let sid = if get("mcp-session-id").is_empty() {
            s.peer_addr().s()?.ip().to_string()
        } else {
            uid(get("mcp-session-id"))?.to_string()
        };
        if method == "DELETE" {
            let prefix = format!("{sid}\u{1}");
            subscriptions.lock().unwrap().retain(|k| !k.starts_with(&prefix));
            return reply(&mut s, "204 No Content", "", b"");
        }
        if method == "GET" && get("accept").contains("text/event-stream") {
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n: connected\n\n").s()?;
            let qkey = format!("{sid}\u{1}{QUEUE}");
            let ekey = format!("{sid}\u{1}{EVENTS}");
            let mut prev_queue = V::Null;
            let mut prev_events = V::Null;
            let mut count = 0;
            while live.load(Relaxed) {
                let (sub_queue, sub_events) = {
                    let subs = subscriptions.lock().unwrap();
                    (subs.contains(&qkey), subs.contains(&ekey))
                };
                let now_queue = if sub_queue { a.queue() } else { V::Null };
                let now_events = if sub_events { a.events() } else { V::Null };
                if !sub_queue {
                    prev_queue = V::Null
                }
                if !sub_events {
                    prev_events = V::Null
                }
                let mut sent = false;
                if sub_queue && now_queue != prev_queue {
                    let msg = json!({"jsonrpc":"2.0","method":"notifications/resources/updated","params":{"uri":QUEUE}});
                    write!(s, "event: message\ndata: {msg}\n\n").s()?;
                    prev_queue = now_queue;
                    sent = true;
                }
                if sub_events && now_events != prev_events {
                    let msg = json!({"jsonrpc":"2.0","method":"notifications/resources/updated","params":{"uri":EVENTS}});
                    write!(s, "event: message\ndata: {msg}\n\n").s()?;
                    prev_events = now_events;
                    sent = true;
                }
                if !sent && count % 20 == 0 {
                    s.write_all(b": heartbeat\n\n").s()?
                }
                count += 1;
                thread::sleep(Duration::from_millis(500))
            }
            return Ok(());
        }
        if method != "POST" {
            return reply(
                &mut s,
                "405 Method Not Allowed",
                "Allow: POST, GET\r\n",
                b"",
            );
        }
        let call = match serde_json::from_slice::<V>(&b) {
            Ok(x) => x,
            Err(_) => return reply(
                &mut s,
                "400 Bad Request",
                json,
                br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}"#,
            ),
        };
        if let Err(dup_err) = check_no_duplicate_keys(&b) {
            let id = call.get("id").cloned().unwrap_or(V::Null);
            let err_payload = if call["method"] == "tools/call" {
                json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":dup_err}],"isError":true}})
            } else {
                json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":dup_err}})
            };
            return reply(&mut s, "200 OK", json, err_payload.to_string().as_bytes());
        }
        let mut reply_headers = json.to_string();
        if call["method"] == "initialize" {
            reply_headers.push_str(&format!("Mcp-Session-Id: {}\r\n", random()))
        }
        if (call["params"]["uri"] == QUEUE || call["params"]["uri"] == EVENTS)
            && call["jsonrpc"] == "2.0"
        {
            let uri = call["params"]["uri"].as_str().unwrap_or(QUEUE);
            match call["method"].as_str() {
                Some("resources/subscribe") => {
                    let mut subs = subscriptions.lock().unwrap();
                    if subs.len() > 1024 {
                        return reply(&mut s, "429 Too Many Requests", "", b"Too many subscribers");
                    }
                    subs.insert(format!("{sid}\u{1}{uri}"));
                }
                Some("resources/unsubscribe") => {
                    subscriptions.lock().unwrap().remove(&format!("{sid}\u{1}{uri}"));
                }
                _ => {}
            }
        }
        return match rpc(a, &call) {
            None => reply(&mut s, "202 Accepted", "", b""),
            Some(x) => reply(&mut s, "200 OK", &reply_headers, x.to_string().as_bytes()),
        };
    }
    if path == "/acp" || path == "/a2a" {
        let acp = path == "/acp";
        let slot = if acp { 1 } else { 2 };
        let name = if acp { "ACP" } else { "A2A" };
        if method != "POST" {
            return reply(&mut s, "405 Method Not Allowed", "Allow: POST\r\n", b"");
        }
        let call = match serde_json::from_slice::<V>(&b) {
            Ok(x) => x,
            Err(_) => return reply(
                &mut s,
                "400 Bad Request",
                json,
                br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}"#,
            ),
        };
        if !a.endpoints()[slot] {
            let id = call.get("id").cloned().unwrap_or(V::Null);
            let body = json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":format!("The {name} endpoint is switched off")}});
            return reply(&mut s, "200 OK", json, body.to_string().as_bytes());
        }
        return match agent_envelope(a, &call, acp) {
            None => reply(&mut s, "202 Accepted", "", b""),
            Some(x) => reply(&mut s, "200 OK", json, x.to_string().as_bytes()),
        };
    }
    let action = (|| -> R<()> {
        if let Some(id) = path
            .strip_prefix("/video/upload/")
            .filter(|_| method == "PUT")
        {
            let v = write_part(&a.root(), id, get("Upload-Offset").parse().s()?, &b)?;
            return reply(&mut s, "200 OK", json, v.to_string().as_bytes());
        }
        if let Some(id) = path
            .strip_prefix("/video/output/")
            .filter(|_| method == "GET")
        {
            let (x, y) = get("Range")
                .strip_prefix("bytes=")
                .and_then(|s| s.split_once('-'))
                .ok_or("Expected range")?;
            let x: u64 = x.parse().s()?;
            let end: u64 = y.parse().s()?;
            let (b, n) = chunk(
                &a.output(uid(id)?)?,
                x,
                end.checked_sub(x)
                    .and_then(|x| x.checked_add(1))
                    .ok_or("Invalid range")?,
            )?;
            return reply(&mut s,"206 Partial Content",&format!("Content-Type: application/octet-stream\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {x}-{}/{n}\r\n",x+b.len()as u64-1),&b);
        }
        reply(&mut s, "404 Not Found", "", b"")
    })();
    if let Err(e) = action {
        reply(&mut s, "409 Conflict", "", e.as_bytes())?
    }
    Ok(())
}
pub struct Server {
    live: Arc<AtomicBool>,
    threads: Vec<thread::JoinHandle<()>>,
    mdns: Option<mdns_sd::ServiceDaemon>,
    fullname: String,
    port: u16,
}
impl Server {
    pub fn port(&self) -> u16 {
        self.port
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.live.store(false, Relaxed);
        if let Some(d) = self.mdns.take() {
            let _ = d.unregister(&self.fullname);
            let _ = d.shutdown();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
pub fn private(ip: Ipv4Addr) -> bool {
    ip.is_loopback() || ip.octets()[0] == 100 && (64..128).contains(&ip.octets()[1])
}
pub fn overlay() -> Option<Ipv4Addr> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("100.100.100.100:53").ok()?;
    if let std::net::IpAddr::V4(ip) = s.local_addr().ok()?.ip() {
        if private(ip) && !ip.is_loopback() {
            return Some(ip);
        }
    }
    None
}
pub fn listen(
    a: Arc<dyn App>,
    key: &str,
    port: u16,
    ip: Option<Ipv4Addr>,
    announce: bool,
) -> R<Server> {
    let live = Arc::new(AtomicBool::new(true));
    let _ = ENGINE.set(a.clone());
    let mut server = Server {
        live: live.clone(),
        threads: vec![],
        mdns: None,
        fullname: String::new(),
        port,
    };
    let mut addresses = vec![Ipv4Addr::LOCALHOST];
    if let Some(i) = ip {
        if !private(i) {
            return Err("Use a Tailscale IP".into());
        }
        if !i.is_loopback() {
            addresses.push(i)
        }
    }
    let subs = Arc::new(Subs::default());
    let count = Arc::new(AtomicUsize::new(0));
    let mut bound_port = port;
    for host in addresses {
        let sock = TcpListener::bind((host, bound_port)).s()?;
        if bound_port == 0 {
            bound_port = sock.local_addr().s()?.port();
        }
        sock.set_nonblocking(true).s()?;
        let subs = subs.clone();
        let a = a.clone();
        let running = live.clone();
        let token = key.to_owned();
        let count = count.clone();
        server.threads.push(thread::spawn(move || {
            while running.load(Relaxed) {
                match sock.accept() {
                    Ok((s, _)) if count.load(Relaxed) < 24 => {
                        let subscribed = subs.clone();
                        let c = count.clone();
                        c.fetch_add(1, Relaxed);
                        let a = a.clone();
                        let k = token.clone();
                        let l = running.clone();
                        thread::spawn(move || {
                            if let Err(e) = serve(s, a.as_ref(), &k, &l, &subscribed) {
                                eprintln!("MCP connection closed: {e}")
                            }
                            c.fetch_sub(1, Relaxed);
                        });
                    }
                    _ => thread::sleep(Duration::from_millis(12)),
                }
            }
        }));
    }
    server.port = bound_port;
    if announce {
        let addr = ip
            .ok_or("Enable Tailscale access to advertise")?
            .to_string();
        let daemon = mdns_sd::ServiceDaemon::new().s()?;
        let title = format!("{}-{}", a.name(), addr.replace('.', "-"));
        let info = mdns_sd::ServiceInfo::new(
            DNS,
            &title,
            &format!("{title}.local."),
            addr.as_str(),
            bound_port,
            &[
                ("path", "/mcp"),
                ("role", a.name()),
                ("auth", "bearer"),
                ("tailnet", addr.as_str()),
            ][..],
        )
        .s()?;
        server.fullname = info.get_fullname().to_owned();
        daemon.register(info).s()?;
        server.mdns = Some(daemon);
    }
    Ok(server)
}
pub fn discover() -> R<V> {
    let d = mdns_sd::ServiceDaemon::new().s()?;
    let receiver = d.browse(DNS).s()?;
    let start = Instant::now();
    let mut list = vec![];
    while start.elapsed().as_secs() < 3 {
        if let Ok(mdns_sd::ServiceEvent::ServiceResolved(v)) =
            receiver.recv_timeout(Duration::from_millis(100))
        {
            if let Some(ip) = v
                .get_property_val_str("tailnet")
                .and_then(|s| s.parse::<Ipv4Addr>().ok())
                .filter(|x| private(*x))
            {
                let entry = json!({"role":v.get_property_val_str("role"),"url":format!("http://{ip}:{}/mcp",v.get_port()),"trusted":false});
                if !list.contains(&entry) {
                    list.push(entry)
                }
            }
        }
    }
    let _ = d.shutdown();
    Ok(json!({"peers":list}))
}
#[derive(Clone)]
pub struct Client {
    pub addr: SocketAddr,
    pub key: String,
    session: Arc<Mutex<String>>,
}
impl Client {
    pub fn load(path: &Path) -> R<Self> {
        let f = fs::read_to_string(path).s()?;
        let mut l = f.lines();
        let addr: SocketAddr = l
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches("http://")
            .trim_end_matches("/mcp")
            .parse()
            .s()?;
        if !matches!(addr.ip(),std::net::IpAddr::V4(ip) if private(ip)) {
            return Err("Only localhost and Tailscale peers are supported".into());
        }
        let key = l.next().unwrap_or("").trim().to_owned();
        if key.len() != 64 || !key.bytes().all(|x| x.is_ascii_hexdigit()) {
            return Err("Invalid pairing token".into());
        }
        Ok(Self {
            addr,
            key,
            session: Default::default(),
        })
    }
    pub fn http(&self, verb: &str, path: &str, headers: &str, b: &[u8]) -> R<Vec<u8>> {
        let mut s = TcpStream::connect_timeout(&self.addr, Duration::from_secs(6)).s()?;
        s.set_read_timeout(Some(Duration::from_secs(1800))).s()?;
        s.set_write_timeout(Some(Duration::from_secs(60))).s()?;
        let scope = self.session.lock().unwrap().clone();
        let session = if scope.is_empty() {
            String::new()
        } else {
            format!("MCP-Session-Id: {scope}\r\nMCP-Protocol-Version: {VERSION}\r\n")
        };
        write!(s,"{verb} {path} HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nAccept: application/json, text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n{session}{headers}\r\n",self.addr,self.key,b.len()).s()?;
        s.write_all(b).s()?;
        let mut v = vec![];
        s.take(8 * 1024 * 1024).read_to_end(&mut v).s()?;
        let mut h = [httparse::EMPTY_HEADER; 32];
        let mut resp = httparse::Response::new(&mut h);
        let httparse::Status::Complete(off) = resp.parse(&v).s()? else {
            return Err("Incomplete HTTP response".into());
        };
        if !matches!(resp.code, Some(200 | 202 | 206)) {
            return Err(format!("Remote returned HTTP {}", resp.code.unwrap_or(0)));
        }
        if let Some(n) = resp
            .headers
            .iter()
            .find(|x| x.name.eq_ignore_ascii_case("Content-Length"))
        {
            if std::str::from_utf8(n.value).s()?.parse::<usize>().s()? != v.len() - off {
                return Err("Short transfer".into());
            }
        }
        if let Some(h) = resp
            .headers
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case("MCP-Session-Id"))
        {
            let id = std::str::from_utf8(h.value).s()?;
            if id.bytes().all(|c| (0x21..=0x7e).contains(&c)) {
                *self.session.lock().unwrap() = id.to_owned()
            }
        }
        Ok(v[off..].to_vec())
    }
    pub fn rpc(&self, method: &str, p: V) -> R<V> {
        let mut m = json!({"jsonrpc":"2.0","method":method,"params":p});
        if !method.starts_with("notifications/") {
            m["id"] = json!(1)
        }
        let b = self.http(
            "POST",
            "/mcp",
            "Content-Type: application/json\r\n",
            m.to_string().as_bytes(),
        )?;
        if b.is_empty() {
            return Ok(V::Null);
        }
        let v: V = serde_json::from_slice(&b).s()?;
        if !v["error"].is_null() {
            return Err(v["error"].to_string());
        }
        Ok(v["result"].clone())
    }
    pub fn call(&self, name: &str, x: V) -> R<V> {
        let r = self.rpc("tools/call", json!({"name":name,"arguments":x}))?;
        if r["isError"] == true {
            return Err(r["content"][0]["text"]
                .as_str()
                .unwrap_or("Worker error")
                .into());
        }
        if !r["structuredContent"].is_null() {
            return Ok(r["structuredContent"].clone());
        }
        serde_json::from_str(
            r["content"][0]["text"]
                .as_str()
                .ok_or("Missing structured result")?,
        )
        .s()
    }
    pub fn negotiate(&self) -> R<V> {
        let hello=self.rpc("initialize",json!({"protocolVersion":VERSION,"capabilities":{},"clientInfo":{"name":"disc-library","version":VERSION}}))?;
        if hello["capabilities"]["tools"].is_null() {
            return Err("Peer has no tools".into());
        }
        self.rpc("notifications/initialized", json!({}))?;
        let t = self.rpc("tools/list", json!({}))?;
        let tools = t["tools"].as_array().ok_or("Missing tools")?;
        for k in [
            "begin_upload",
            "finish_upload",
            "request_upscale",
            "get_job_status",
            "validate_output",
            "download_video",
            "list_upscalers",
        ] {
            if !tools.iter().any(|x| x["name"] == k) {
                return Err(format!("Peer lacks {k}"));
            }
        }
        self.call("list_upscalers", json!({}))
    }
}

// Adapter IDs are host-local. An explicit ID must exist and be available on
// the peer; a class-only preference can use any available device of that class.
pub(crate) fn peer_device<'a>(capabilities: &'a V, requested: &str) -> R<&'a str> {
    if requested == "cpu" {
        return Ok("cpu");
    }
    if requested == "auto" {
        if let Some(entries) = capabilities["devices"].as_array() {
            for class in ["npu", "gpu", "dsp"] {
                if let Some(id) = entries.iter().find(|d| d["available"] == true && d["backend"] == class)
                    .and_then(|d| d["id"].as_str()) { return Ok(id); }
            }
        }
        if let Some(id) = capabilities["optional_devices"].as_array()
            .and_then(|slots| slots.iter().filter_map(V::as_str).find(|id| id.starts_with("cuda:"))) {
            return Ok(id);
        }
        return Ok("cpu");
    }
    if !matches!(
        requested.split(':').next(),
        Some("gpu" | "npu" | "dsp" | "cuda" | "directml" | "dml" | "vulkan")
    ) {
        return Err(format!("Unknown paired worker device {requested}"));
    }
    let explicit = requested.contains(':');
    let raw_class = requested.split(':').next().unwrap_or(requested);
    let class = if matches!(raw_class, "cuda" | "directml" | "dml" | "vulkan") {
        "gpu"
    } else {
        raw_class
    };
    if let Some(entries) = capabilities["devices"].as_array() {
        let eligible = entries
            .iter()
            .filter(|d| {
                d["available"] == true
                    && (d["backend"] == class || d["backend"] == raw_class)
            })
            .filter_map(|d| d["id"].as_str());
        if let Some(id) = eligible.clone().find(|id| *id == requested) {
            return Ok(id);
        }
        if explicit {
            return Err(format!("Paired worker device {requested} is unavailable"));
        }
        return Ok(eligible.into_iter().next().unwrap_or("cpu"));
    }
    if class == "gpu" {
        if let Some(slots) = capabilities["optional_devices"].as_array() {
            let ids = slots
                .iter()
                .filter_map(V::as_str)
                .filter(|id| id.starts_with("cuda:"));
            if let Some(id) = ids.clone().find(|id| *id == requested) {
                return Ok(id);
            }
            if explicit {
                return Err(format!("Paired worker device {requested} is unavailable"));
            }
            return Ok(ids.into_iter().next().unwrap_or("cpu"));
        }
    }
    if explicit {
        Err(format!("Paired worker device {requested} is unavailable"))
    } else {
        Ok("cpu")
    }
}

impl Client {
    pub fn render(
        &self,
        video: &Path,
        out: &Path,
        geometry: (u32, u32),
        engine: &str,
        device: &str,
        quality: Option<(&str,&str)>,
        mut tick: impl FnMut(&str, f32, &str) -> R<()>,
        pause: &AtomicBool,
        stop: &AtomicBool,
    ) -> R<()> {
        let engines = self.negotiate()?;
        let requested = device;
        let device = peer_device(&engines, requested)?;
        if requested != device {
            tick("Negotiating", 0., &format!("Worker mapped {requested} to {device}"))?;
        }
        if !engines["engines"]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == engine))
        {
            return Err(format!("Paired worker lacks {engine}"));
        }
        if let Some((rate,cleanup))=quality {
            for (name,value) in [("bitrate",rate),("cleanup",cleanup)]{
                if !engines[name].as_array().is_some_and(|a|a.iter().any(|v|v==value)){
                    return Err(format!("Paired worker does not support {name} {value}. Update it before sending this movie."))
                }
            }
        }
        let caps = self.call("get_capabilities", json!({})).unwrap_or(V::Null);
        let raw = caps["upload"]
            .as_str()
            .is_some_and(|s| s.starts_with("PUT /video/upload"))
            && caps["download"]
                .as_str()
                .is_some_and(|s| s.starts_with("GET /video/output"));
        let n = video.metadata().s()?.len();
        tick("Sending", 0., "Checking file identity")?;
        let sha = digest(video)?;
        let ext = video
            .extension()
            .and_then(|x| x.to_str())
            .unwrap_or("mp4")
            .to_lowercase();
        let stamp = out.with_extension("transfer");
        let mut rec: V =
            serde_json::from_slice(&fs::read(&stamp).unwrap_or_default()).unwrap_or(json!({}));
        let identity = format!(
            "{}-{sha}-{}-{}-{engine}-{device}-{quality:?}",
            self.addr, geometry.0, geometry.1
        );
        if rec["identity"] != identity {
            rec = json!({"identity":identity})
        }
        let mut params = json!({"size":n,"sha256":sha,"extension":ext});
        if rec["upload_id"].is_string() {
            params["upload_id"] = rec["upload_id"].clone()
        }
        let mut up = self.call("begin_upload", params.clone())?;
        let id = field(&up, "upload_id")?.to_string();
        rec["upload_id"] = json!(id);
        params["upload_id"] = json!(id);
        fs::write(&stamp, rec.to_string()).s()?;
        let mut f = File::open(video).s()?;
        let mut b = vec![0; CHUNK];
        let mut failed = 0;
        while number(&up, "offset")? < n {
            let pos = number(&up, "offset")?;
            tick(
                "Sending",
                pos as f32 / n as f32,
                "Uploading verified chunks",
            )?;
            f.seek(SeekFrom::Start(pos)).s()?;
            let size = (n - pos).min(CHUNK as u64) as usize;
            f.read_exact(&mut b[..size]).s()?;
            if !raw {
                up = self.call(
                    "upload_video",
                    json!({"upload_id":id,"offset":pos,"data":B64.encode(&b[..size])}),
                )?;
                continue;
            }
            match self.http(
                "PUT",
                &format!("/video/upload/{id}"),
                &format!("Upload-Offset: {pos}\r\nContent-Type: application/octet-stream\r\n"),
                &b[..size],
            ) {
                Ok(data) => {
                    up = serde_json::from_slice(&data).s()?;
                    failed = 0
                }
                Err(e) => {
                    failed += 1;
                    if failed > 3 {
                        return Err(e);
                    }
                    thread::sleep(Duration::from_secs(1));
                    up = self.call("begin_upload", params.clone())?
                }
            }
        }
        self.call("finish_upload", json!({"upload_id":id}))?;
        let mut job = rec["job_id"].as_str().unwrap_or("").to_string();
        if job.is_empty() {
            let mut req=json!({"upload_id":id,"width":geometry.0,"height":geometry.1,"engine":engine,"device":device});
            if let Some((rate,cleanup))=quality{req["bitrate"]=json!(rate);req["cleanup"]=json!(cleanup)}
            let result=self.call("request_upscale",req)?;
            job = field(&result, "job_id")?.into();
            rec["job_id"] = json!(job);
            fs::write(&stamp, rec.to_string()).s()?;
        }
        let q = json!({"job_id":job});
        loop {
            if stop.load(Relaxed) {
                let _ = self.call("cancel_job", q.clone());
                return Err("Stopped".into());
            }
            let s = self.call("get_job_status", q.clone())?;
            match s["phase"].as_str() {
                Some("Saved") => break,
                Some("Attention" | "Needs selection" | "Stopped") => {
                    rec["job_id"] = V::Null;
                    fs::write(&stamp, rec.to_string()).s()?;
                    return Err(s["message"].as_str().unwrap_or("Worker failed").into());
                }
                _ => {}
            }
            if pause.load(Relaxed) != s["paused"].as_bool().unwrap_or(false) {
                let _ = self.call(
                    if pause.load(Relaxed) {
                        "pause_job"
                    } else {
                        "resume_job"
                    },
                    q.clone(),
                );
            }
            tick(
                "Waiting",
                s["progress"].as_f64().unwrap_or(0.) as f32,
                &format!(
                    "Worker {}  /  {}",
                    s["phase"].as_str().unwrap_or("pending"),
                    engine
                ),
            )?;
            thread::sleep(Duration::from_millis(600));
        }
        tick("Verifying", 0., "Checking remote result")?;
        let report = self.call("validate_output", q)?;
        let n = number(&report, "size")?;
        let partial = out.with_extension(format!("{job}.part"));
        let mut dest = File::options()
            .create(true)
            .append(true)
            .open(&partial)
            .s()?;
        let mut pos = dest.metadata().s()?.len();
        while pos < n {
            tick(
                "Sending",
                pos as f32 / n as f32,
                "Downloading processed video",
            )?;
            let end = n.min(pos + CHUNK as u64) - 1;
            let b = if raw {
                self.http(
                    "GET",
                    &format!("/video/output/{job}"),
                    &format!("Range: bytes={pos}-{end}\r\n"),
                    &[],
                )?
            } else {
                let v = self.call(
                    "download_video",
                    json!({"job_id":job,"offset":pos,"length":end-pos+1}),
                )?;
                B64.decode(v["data"].as_str().ok_or("Missing data")?).s()?
            };
            if b.len() as u64 != end - pos + 1 {
                return Err("Unexpected result length".into());
            }
            dest.write_all(&b).s()?;
            pos = end + 1;
        }
        dest.sync_all().s()?;
        drop(dest);
        if digest(&partial)? != field(&report, "sha256")? {
            let _ = fs::remove_file(partial);
            return Err("Download digest mismatch".into());
        }
        if out.exists() {
            if digest(out)? != field(&report, "sha256")? {
                return Err("Choose a new output filename".into());
            }
            let _ = fs::remove_file(partial);
        } else {
            fs::rename(partial, out).s()?
        }
        Ok(())
    }
}

#[cfg(test)]
mod checks {
    use super::*;
    #[test]
    fn paired_devices_resolve_against_peer_inventory() {
        let peer = json!({"devices":[
            {"id":"gpu:offline","backend":"gpu","available":false},
            {"id":"gpu:local","backend":"gpu","available":true},
            {"id":"gpu:second","backend":"gpu","available":true},
            {"id":"directml:0","backend":"directml","available":true},
            {"id":"directml:offline","backend":"directml","available":false},
            {"id":"vulkan:0","backend":"vulkan","available":true},
            {"id":"cuda:2","backend":"gpu","available":true},
            {"id":"npu:offline","backend":"npu","available":false},
            {"id":"npu:ready","backend":"npu","available":true}]});
        assert!(peer_device(&peer, "gpu:other").is_err());
        assert_eq!(peer_device(&peer, "gpu:second").unwrap(), "gpu:second");
        assert!(peer_device(&peer, "gpu:offline").is_err());
        assert_eq!(peer_device(&peer, "directml:0").unwrap(), "directml:0");
        assert!(peer_device(&peer, "directml:offline").is_err());
        assert!(peer_device(&peer, "directml:absent").is_err());
        assert_eq!(peer_device(&peer, "vulkan:0").unwrap(), "vulkan:0");
        assert!(peer_device(&peer, "vulkan:absent").is_err());
        assert_eq!(peer_device(&peer, "cuda:2").unwrap(), "cuda:2");
        assert!(peer_device(&peer, "cuda:9").is_err());
        assert!(peer_device(&peer, "npu:absent").is_err());
        assert!(peer_device(&peer, "npu:offline").is_err());
        assert_eq!(peer_device(&peer, "npu:ready").unwrap(), "npu:ready");
        assert_eq!(peer_device(&peer, "cpu").unwrap(), "cpu");
        assert_eq!(peer_device(&peer, "auto").unwrap(), "npu:ready");
        assert_eq!(peer_device(&json!({"devices":[{"id":"gpu:ready","backend":"gpu","available":true}]}), "auto").unwrap(), "gpu:ready");
        assert_eq!(peer_device(&json!({"devices":[{"id":"dsp","backend":"dsp","available":true}]}), "auto").unwrap(), "dsp");
        assert_eq!(peer_device(&json!({"devices":[]}), "auto").unwrap(), "cpu");
        assert_eq!(peer_device(&json!({"optional_devices":["cuda:0"]}), "auto").unwrap(), "cuda:0");
        assert!(peer_device(&peer, "bogus").is_err());
        assert!(peer_device(&peer, "").is_err());
        assert_eq!(peer_device(&peer, "gpu").unwrap(), "gpu:local");
        assert!(peer_device(&json!({"optional_devices":["cuda:0"]}), "gpu:local").is_err());
        assert_eq!(
            peer_device(&json!({"optional_devices":["cuda:0"]}), "cuda:0").unwrap(),
            "cuda:0"
        );
    }
    struct Test(PathBuf);
    impl App for Test {
        fn name(&self) -> &str {
            "test"
        }
        fn root(&self) -> PathBuf {
            self.0.clone()
        }
        fn queue(&self) -> V {
            json!([])
        }
        fn tools(&self) -> Vec<V> {
            vec![]
        }
        fn dispatch(&self, _: &str, _: &V) -> R<V> {
            Err("Rejected".into())
        }
        fn output(&self, id: &str) -> R<PathBuf> {
            input(&self.0, id)
        }
    }
    #[test]
    fn corrupted_and_out_of_order_chunks_are_rejected() {
        let root = std::env::temp_dir().join(random());
        let backend = Test(root.clone());
        let begin = command(
            &backend,
            "begin_upload",
            &json!({"size":4,"sha256":"0".repeat(64),"extension":"mp4"}),
        )
        .unwrap();
        let id = field(&begin, "upload_id").unwrap();
        assert!(input(&root, "../other").is_err());
        assert!(write_part(&root, id, 1, b"x").is_err());
        write_part(&root, id, 0, b"data").unwrap();
        assert!(finish(&root, id).is_err());
        assert!(input(&root, id).is_err());
        assert!(command(
            &backend,
            "begin_upload",
            &json!({"size":4,"sha256":"0".repeat(64),"extension":"exe"})
        )
        .is_err());
        fs::remove_dir_all(root).unwrap()
    }
    #[test]
    fn authenticated_streamable_http() {
        use std::io::{BufRead, BufReader};
        let root = std::env::temp_dir().join(random());
        fs::create_dir(&root).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let key = random();
        let _server = listen(Arc::new(Test(root.clone())), &key, port, None, false).unwrap();
        let file = root.join("test.peer");
        fs::write(&file, format!("127.0.0.1:{port}\n{key}")).unwrap();
        let peer = Client::load(&file).unwrap();
        assert!(peer
            .http("POST", "/mcp", "Origin: https://example.com\r\n", b"{}")
            .is_err());
        let info = peer
            .rpc("initialize", json!({"protocolVersion":"2025-11-25"}))
            .unwrap();
        assert_eq!(info["serverInfo"]["name"], "test");
        assert!(!peer.session.lock().unwrap().is_empty());
        peer.rpc("notifications/initialized", json!({})).unwrap();
        peer.rpc("resources/subscribe", json!({"uri":QUEUE}))
            .unwrap();
        let mut s = TcpStream::connect(peer.addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        write!(s,"GET /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {key}\r\nAccept: text/event-stream\r\nMCP-Session-Id: {}\r\n\r\n",peer.addr,peer.session.lock().unwrap()).unwrap();
        let evt = BufReader::new(s)
            .lines()
            .map_while(Result::ok)
            .find(|l| l.contains("notifications/resources/updated"));
        assert!(evt.is_some());
        peer.rpc("resources/unsubscribe", json!({"uri":QUEUE}))
            .unwrap();
        let data = vec![71u8; CHUNK + 77];
        let hash = format!("{:x}", Sha256::digest(&data));
        let req = json!({"size":data.len(),"sha256":hash,"extension":"mp4"});
        let up = peer.call("begin_upload", req.clone()).unwrap();
        let id = field(&up, "upload_id").unwrap();
        let url = format!("/video/upload/{id}");
        peer.http("PUT", &url, "Upload-Offset: 0\r\n", &data[..CHUNK])
            .unwrap();
        let mut req = req;
        req["upload_id"] = json!(id);
        assert_eq!(peer.call("begin_upload", req).unwrap()["offset"], CHUNK);
        peer.call(
            "upload_video",
            json!({"upload_id":id,"offset":CHUNK,"data":B64.encode(&data[CHUNK..])}),
        )
        .unwrap();
        peer.call("finish_upload", json!({"upload_id":id})).unwrap();
        assert_eq!(
            peer.http(
                "GET",
                &format!("/video/output/{id}"),
                "Range: bytes=4194304-4194380\r\n",
                &[]
            )
            .unwrap(),
            data[CHUNK..]
        );
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn ephemeral_port_zero_binds_atomically_and_answers_rpc() {
        let root = std::env::temp_dir().join(format!("net-port0-{}", random()));
        fs::create_dir(&root).unwrap();
        let key = random();
        let server = listen(Arc::new(Test(root.clone())), &key, 0, None, false).unwrap();
        let bound_port = server.port();
        assert_ne!(bound_port, 0);
        let file = root.join("test.peer");
        fs::write(&file, format!("127.0.0.1:{bound_port}\n{key}")).unwrap();
        let peer = Client::load(&file).unwrap();
        let pong = peer.rpc("ping", json!({})).unwrap();
        assert_eq!(pong, json!({}));
        drop(server);
        fs::remove_dir_all(root).unwrap();
    }
    struct Agent {
        root: PathBuf,
        on: [bool; 3],
    }
    impl App for Agent {
        fn name(&self) -> &str {
            "test"
        }
        fn root(&self) -> PathBuf {
            self.root.clone()
        }
        fn queue(&self) -> V {
            json!([])
        }
        fn tools(&self) -> Vec<V> {
            vec![]
        }
        fn endpoints(&self) -> [bool; 3] {
            self.on
        }
        fn dispatch(&self, _: &str, _: &V) -> R<V> {
            Err("Rejected".into())
        }
        fn output(&self, id: &str) -> R<PathBuf> {
            input(&self.root, id)
        }
    }
    #[test]
    fn acp_methods_answer_and_validate_strictly() {
        let root = std::env::temp_dir().join(random());
        fs::create_dir(&root).unwrap();
        let app = Agent {
            root: root.clone(),
            on: [true; 3],
        };
        let envelope = |method: &str, params: V| {
            agent_envelope(
                &app,
                &json!({"jsonrpc":"2.0","id":7,"method":method,"params":params}),
                true,
            )
        };
        let hello = envelope(
            "initialize",
            json!({"protocolVersion":"1","clientInfo":{"name":"host","version":"1"}}),
        )
        .unwrap();
        assert_eq!(hello["id"], json!(7));
        assert_eq!(hello["result"]["protocolVersion"], ACP_VERSION);
        assert_eq!(hello["result"]["serverInfo"]["name"], "test");
        assert_eq!(hello["result"]["capabilities"]["sessions"]["create"], true);
        assert_eq!(hello["result"]["capabilities"]["prompt"]["image"], true);
        let bad = envelope("initialize", json!({"protocolVersion": 1})).unwrap();
        assert_eq!(bad["error"]["code"], -32602);
        let session = envelope("session/new", json!({"cwd": "/tmp"})).unwrap();
        let id = session["result"]["sessionId"].as_str().unwrap().to_owned();
        assert!(!id.is_empty());
        let structured = json!({"operation":"get_capabilities"});
        let prompt = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":structured.to_string()}]}),
        )
        .unwrap();
        assert_eq!(prompt["result"]["stopReason"], "end_turn");
        assert_eq!(prompt["result"]["content"][0]["stopReason"], "end_turn");
        let answer: V =
            serde_json::from_str(prompt["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(answer["server"], "test");
        let goal = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":"describe the disc"}]}),
        )
        .unwrap();
        assert_eq!(goal["error"]["code"], -32603);
        let unknown = envelope(
            "session/prompt",
            json!({"sessionId":"absent","prompt":[{"type":"text","text":"x"}]}),
        )
        .unwrap();
        assert_eq!(unknown["error"]["code"], -32602);
        assert!(unknown["error"]["message"]
            .as_str()
            .unwrap()
            .contains("session/new"));
        let cancel = envelope("session/cancel", json!({"sessionId": id})).unwrap();
        assert_eq!(cancel["result"]["stopReason"], "cancelled");
        let absent = envelope("session/cancel", json!({"sessionId":"absent"})).unwrap();
        assert_eq!(absent["error"]["code"], -32602);
        let again = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":structured.to_string()}]}),
        )
        .unwrap();
        assert!(again["result"].is_object());
        let notification = agent_envelope(
            &app,
            &json!({"jsonrpc":"2.0","method":"session/new","params":{}}),
            true,
        );
        assert!(notification.is_none());
        let version = agent_envelope(&app, &json!({"jsonrpc":"1.0","id":1,"method":"initialize"}), true).unwrap();
        assert_eq!(version["error"]["code"], -32600);
        let params = agent_envelope(&app, &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":5}), true).unwrap();
        assert_eq!(params["error"]["code"], -32602);
        let unknown_method = envelope("session/bogus", json!({})).unwrap();
        assert_eq!(unknown_method["error"]["code"], -32601);
        let block = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"audio","data":"x"}]}),
        )
        .unwrap();
        assert_eq!(block["error"]["code"], -32602);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn a2a_message_send_runs_tasks_and_validates_messages() {
        let root = std::env::temp_dir().join(random());
        fs::create_dir(&root).unwrap();
        let app = Agent {
            root: root.clone(),
            on: [true; 3],
        };
        let send = |message: V| {
            agent_envelope(
                &app,
                &json!({"jsonrpc":"2.0","id":3,"method":"message/send","params":{"message":message}}),
                false,
            )
            .unwrap()
        };
        let structured = json!({"operation":"get_capabilities"});
        let task = send(json!({"role":"user","messageId":"m-1","parts":[{"kind":"text","text":structured.to_string()}]}));
        assert_eq!(task["result"]["kind"], "task");
        assert_eq!(task["result"]["status"]["state"], "completed");
        assert_eq!(task["result"]["status"]["message"]["role"], "agent");
        assert!(!task["result"]["taskId"].as_str().unwrap().is_empty());
        assert!(!task["result"]["contextId"].as_str().unwrap().is_empty());
        let text = task["result"]["artifacts"][0]["parts"][0]["text"]
            .as_str()
            .unwrap();
        let answer: V = serde_json::from_str(text).unwrap();
        assert_eq!(answer["server"], "test");
        let follow = send(json!({"role":"user","messageId":"m-2","taskId":"ctx-9","parts":[{"kind":"text","text":structured.to_string()}]}));
        assert_eq!(follow["result"]["contextId"], "ctx-9");
        let attached = send(json!({"role":"user","messageId":"m-3","parts":[
            {"kind":"text","text":structured.to_string()},
            {"kind":"data","data":{"size":4}}]}));
        assert_eq!(attached["error"]["code"], -32603);
        let role = send(json!({"role":"system","messageId":"m","parts":[{"kind":"text","text":"x"}]}));
        assert_eq!(role["error"]["code"], -32602);
        let norole = send(json!({"messageId":"m","parts":[{"kind":"text","text":"x"}]}));
        assert_eq!(norole["error"]["code"], -32602);
        let empty = send(json!({"role":"user","messageId":"m","parts":[]}));
        assert_eq!(empty["error"]["code"], -32602);
        let kind = send(json!({"role":"user","messageId":"m","parts":[{"kind":"audio","text":"x"}]}));
        assert_eq!(kind["error"]["code"], -32602);
        let file = send(json!({"role":"user","messageId":"m","parts":[{"kind":"file","file":{"mimeType":"video/mp4"}}]}));
        assert_eq!(file["error"]["code"], -32602);
        let extra = send(json!({"role":"user","messageId":"m","parts":[{"kind":"text","text":"x"}],"extra":1}));
        assert_eq!(extra["error"]["code"], -32602);
        let method = agent_envelope(
            &app,
            &json!({"jsonrpc":"2.0","id":3,"method":"tasks/get","params":{}}),
            false,
        )
        .unwrap();
        assert_eq!(method["error"]["code"], -32601);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn acp_and_a2a_endpoints_serve_over_http_and_refuse_when_switched_off() {
        let root = std::env::temp_dir().join(random());
        fs::create_dir(&root).unwrap();
        let key = random();
        let peer_file = |dir: &Path, port: u16| {
            let file = dir.join(format!("peer-{port}.peer"));
            fs::write(&file, format!("127.0.0.1:{port}\n{key}")).unwrap();
            Client::load(&file).unwrap()
        };
        let server = listen(
            Arc::new(Agent {
                root: root.clone(),
                on: [true, true, true],
            }),
            &key,
            0,
            None,
            false,
        )
        .unwrap();
        let peer = peer_file(&root, server.port());
        let call = |path: &str, method: &str, params: V| -> V {
            let body = peer
                .http(
                    "POST",
                    path,
                    "Content-Type: application/json\r\n",
                    json!({"jsonrpc":"2.0","id":1,"method":method,"params":params})
                        .to_string()
                        .as_bytes(),
                )
                .unwrap();
            serde_json::from_slice(&body).unwrap()
        };
        let hello = call("/acp", "initialize", json!({"protocolVersion":"1"}));
        assert_eq!(hello["result"]["protocolVersion"], ACP_VERSION);
        let session = call("/acp", "session/new", json!({}));
        let id = session["result"]["sessionId"].as_str().unwrap().to_owned();
        let prompt = call(
            "/acp",
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":"{\"operation\":\"list_jobs\"}"}]}),
        );
        assert_eq!(
            serde_json::from_str::<V>(prompt["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap(),
            json!({"total":0,"jobs":[]})
        );
        let task = call(
            "/a2a",
            "message/send",
            json!({"message":{"role":"user","messageId":"m","parts":[{"kind":"text","text":"{\"operation\":\"list_jobs\"}"}]}}),
        );
        assert_eq!(task["result"]["kind"], "task");
        assert_eq!(task["result"]["status"]["state"], "completed");
        let notified = peer
            .http(
                "POST",
                "/acp",
                "Content-Type: application/json\r\n",
                json!({"jsonrpc":"2.0","method":"session/new","params":{}})
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
        assert!(notified.is_empty());
        assert!(peer.http("GET", "/acp", "", &[]).is_err());
        let mcp_only = listen(
            Arc::new(Agent {
                root: root.clone(),
                on: [true, false, false],
            }),
            &key,
            0,
            None,
            false,
        )
        .unwrap();
        let peer = peer_file(&root, mcp_only.port());
        let call = |path: &str, method: &str, params: V| -> V {
            let body = peer
                .http(
                    "POST",
                    path,
                    "Content-Type: application/json\r\n",
                    json!({"jsonrpc":"2.0","id":1,"method":method,"params":params})
                        .to_string()
                        .as_bytes(),
                )
                .unwrap();
            serde_json::from_slice(&body).unwrap()
        };
        assert_eq!(peer.rpc("ping", json!({})).unwrap(), json!({}));
        let acp_off = call("/acp", "initialize", json!({"protocolVersion":"1"}));
        assert_eq!(acp_off["error"]["code"], -32601);
        assert!(acp_off["error"]["message"]
            .as_str()
            .unwrap()
            .contains("The ACP endpoint is switched off"));
        let a2a_off = call(
            "/a2a",
            "message/send",
            json!({"message":{"role":"user","messageId":"m","parts":[{"kind":"text","text":"x"}]}}),
        );
        assert_eq!(a2a_off["error"]["code"], -32601);
        assert!(a2a_off["error"]["message"]
            .as_str()
            .unwrap()
            .contains("The A2A endpoint is switched off"));
        let agent_only = listen(
            Arc::new(Agent {
                root: root.clone(),
                on: [false, true, true],
            }),
            &key,
            0,
            None,
            false,
        )
        .unwrap();
        let peer = peer_file(&root, agent_only.port());
        let mcp_off = peer
            .http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                json!({"jsonrpc":"2.0","id":1,"method":"ping","params":{}})
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
        let mcp_off: V = serde_json::from_slice(&mcp_off).unwrap();
        assert_eq!(mcp_off["error"]["code"], -32601);
        assert!(mcp_off["error"]["message"]
            .as_str()
            .unwrap()
            .contains("The MCP endpoint is switched off"));
        let hello = peer
            .http(
                "POST",
                "/acp",
                "Content-Type: application/json\r\n",
                json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"1"}})
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
        let hello: V = serde_json::from_slice(&hello).unwrap();
        assert_eq!(hello["result"]["protocolVersion"], ACP_VERSION);
        drop(mcp_only);
        drop(agent_only);
        drop(server);
        fs::remove_dir_all(root).unwrap();
    }
}
