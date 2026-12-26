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
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::Relaxed},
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
pub const ACP_VERSION: &str = "1";
pub const A2A_VERSION: &str = "0.3";
pub const ENDPOINT_MCP: u8 = 1 << 0;
pub const ENDPOINT_ACP: u8 = 1 << 1;
pub const ENDPOINT_A2A: u8 = 1 << 2;
const MAX_PROTOCOL_RECORDS: usize = 256;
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
/// Canonical neutral filename for the local server bearer secret.
pub const SERVER_KEY_FILE: &str = "server.key";
/// Bounded legacy migration filename read only when `server.key` does not yet exist.
const LEGACY_SERVER_KEY_FILE: &str = "harness-v2.key";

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

/// Load or create the server bearer secret in `dir`, migrating any existing
/// legacy key file into `server.key` without regenerating or writing the
/// legacy filename.
pub fn server_secret(dir: &Path) -> R<String> {
    let canonical = dir.join(SERVER_KEY_FILE);
    if canonical.exists() {
        return secret(&canonical);
    }
    let legacy = dir.join(LEGACY_SERVER_KEY_FILE);
    if legacy.exists() {
        let existing = secret(&legacy)?;
        let mut o = File::options();
        o.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        if let Ok(mut f) = o.open(&canonical) {
            f.write_all(existing.as_bytes()).s()?;
            f.sync_all().s()?;
        }
        return Ok(existing);
    }
    secret(&canonical)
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
                | "hdr_tone_map"
                | "hdr_gainmap"
                | "hdr_dynamic_meta"
                | "output_projector"
                | "layout_scaling"
                | "restore_presets"
                | "recording_pause"
                | "streaming_outputs"
                | "live_chapter_markers"
                | "scene_collections"
                | "audio_track_splitter"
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
                    "object" => json!({"type":"object"}),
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
            let max_items_ok = d
                .get("maxItems")
                .and_then(V::as_u64)
                .is_none_or(|max| arr.len() <= max as usize);
            let items_ok = match d.get("items") {
                Some(item_schema) if item_schema.is_object() => {
                    arr.iter().all(|elem| matches_schema_prop(item_schema, elem))
                }
                _ => true,
            };
            min_items_ok && max_items_ok && items_ok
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
            // The audio track splitter carries its own `input` field - the
            // audio file it reads - so the envelope rule would refuse the
            // direct form this operation is named by. Every other operation
            // has no `input` field of its own, so `input` there is always
            // the envelope and must stand alone.
            if key == "input"
                && k != "audio_track_splitter"
                && (args.len() != 1 || !(v.is_string() || v.is_object()))
            {
                return Err("Use either input or direct operation arguments".into());
            }
            continue;
        }
        let strict_vhs_op = matches!(
            k,
            "vhs_calibration" | "vhs_restore" | "legacy_intake"
        );
        if k == "audio_track_splitter" && key == "input" {
            let is_envelope = v.is_object()
                || v.as_str()
                    .is_some_and(|s| s.trim_start().starts_with('{'));
            if !(v.is_string() || v.is_object()) || (is_envelope && args.len() != 1) {
                return Err("Use either input or direct operation arguments".into());
            }
        }
        if matches!(
            k,
            "network_delivery"
                | "memory_budget"
                | "library_catalog"
                | "workload_scheduler"
                | "accel_kernels"
                | "hdr_tone_map"
                | "hdr_gainmap"
                | "hdr_dynamic_meta"
                | "output_projector"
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
            json!({"server":a.name(),"version":VERSION,"max_chunk_bytes":CHUNK,"max_upload_bytes":137438953472u64,"upload":"PUT /video/upload/{upload_id} with Upload-Offset","download":"GET /video/output/{job_id} with Range: bytes=start-end","integrity":"SHA-256","resources":[QUEUE,EVENTS],"endpoints":{"mcp":"/mcp","acp":"/acp","a2a":"/a2a","agent_card":"/.well-known/agent-card.json"},"protocol_versions":["2025-03-26","2025-06-18",VERSION],"tools":catalog_for_command(a, k, x).iter().map(|v|v["name"].clone()).collect::<Vec<_>>()}),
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
                            | "hdr_tone_map"
                            | "hdr_gainmap"
                            | "hdr_dynamic_meta"
                            | "output_projector"
                            | "layout_scaling"
                            | "vhs_calibration"
                            | "vhs_restore"
                            | "legacy_intake"
                            | "restore_presets"
                            | "recording_pause"
                            | "streaming_outputs"
                            | "live_chapter_markers"
                            | "scene_collections"
                            | "audio_track_splitter"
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

fn reply(s: &mut TcpStream, status: &str, h: &str, b: &[u8]) -> R<()> {
    write!(s,"HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n{h}\r\n",b.len()).s()?;
    s.write_all(b).s()
}
type Subs = Mutex<std::collections::HashSet<String>>;
type AcpSessions = Mutex<std::collections::BTreeMap<String, usize>>;
type A2aTasks = Mutex<std::collections::BTreeMap<String, V>>;

fn extract_structured_tool_call(value: &V) -> Option<(&str, V)> {
    let obj = value.as_object()?;
    let tool = obj.get("tool")?.as_str()?.trim();
    if tool.is_empty() {
        return None;
    }
    let arguments = obj
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    Some((tool, arguments))
}

fn acp_rpc(a: &dyn App, sessions: &AcpSessions, b: &V) -> Option<V> {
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
    let p = b
        .get("params")
        .filter(|value| !value.is_null())
        .unwrap_or(&empty);
    let value = match b["method"].as_str()? {
        "initialize" => json!({
            "protocolVersion": ACP_VERSION,
            "supportedProtocolVersions": [ACP_VERSION],
            "agentInfo": {"name": a.name(), "version": ACP_VERSION},
            "agentCapabilities": {"sessions": true, "tools": true},
        }),
        "ping" => json!({}),
        "session/new" => {
            let session_id = random();
            let mut guard = sessions.lock().unwrap();
            if guard.len() >= MAX_PROTOCOL_RECORDS {
                if let Some(oldest) = guard.keys().next().cloned() {
                    guard.remove(&oldest);
                }
            }
            guard.insert(session_id.clone(), 0);
            json!({
                "sessionId": session_id,
                "protocolVersion": ACP_VERSION,
            })
        }
        "session/list" => {
            let ids: Vec<String> = sessions.lock().unwrap().keys().cloned().collect();
            json!({
                "sessions": ids,
                "queue": a.queue(),
            })
        }
        "tools/list" => json!({"tools": catalog(a)}),
        "tools/call" => {
            let name = p["name"].as_str().unwrap_or("");
            let arguments = p.get("arguments").cloned().unwrap_or(V::Null);
            match command(a, name, &arguments) {
                Ok(result) => {
                    let text =
                        serde_json::to_string(&result).unwrap_or_else(|_| "{}".to_owned());
                    json!({
                        "content": [{"type": "text", "text": text}],
                        "structuredContent": result,
                    })
                }
                Err(reason) => return Some(err(-32602, &reason)),
            }
        }
        "session/prompt" => {
            let Some(session_id) = p["sessionId"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.chars().any(char::is_control))
            else {
                return Some(err(-32602, "Provide sessionId"));
            };
            let prompt_items = match p.get("prompt") {
                Some(V::Array(items)) if !items.is_empty() => items.clone(),
                Some(V::String(text)) if !text.trim().is_empty() => {
                    vec![json!({"type": "text", "text": text})]
                }
                _ => return Some(err(-32602, "Provide prompt")),
            };
            {
                let mut guard = sessions.lock().unwrap();
                if !guard.contains_key(session_id) && guard.len() >= MAX_PROTOCOL_RECORDS {
                    if let Some(oldest) = guard.keys().next().cloned() {
                        guard.remove(&oldest);
                    }
                }
                *guard.entry(session_id.to_owned()).or_insert(0) += 1;
            }
            let direct_call = extract_structured_tool_call(p).map(|(t, args)| (t.to_owned(), args));
            let prompt_call = direct_call.or_else(|| {
                prompt_items.iter().find_map(|item| {
                    let text = item["text"].as_str()?;
                    let parsed = serde_json::from_str::<V>(text).ok()?;
                    extract_structured_tool_call(&parsed).map(|(t, args)| (t.to_owned(), args))
                })
            });
            if let Some((tool_name, arguments)) = prompt_call {
                match command(a, &tool_name, &arguments) {
                    Ok(result) => json!({
                        "sessionId": session_id,
                        "stopReason": "end_turn",
                        "content": [{"type": "text", "text": result.to_string()}],
                        "structuredContent": result,
                    }),
                    Err(reason) => return Some(err(-32602, &reason)),
                }
            } else {
                let summary = json!({
                    "server": a.name(),
                    "protocol": "acp",
                    "protocolVersion": ACP_VERSION,
                    "sessionId": session_id,
                    "queue": a.queue(),
                });
                json!({
                    "sessionId": session_id,
                    "stopReason": "end_turn",
                    "content": [{"type": "text", "text": summary.to_string()}],
                    "structuredContent": summary,
                })
            }
        }
        "session/cancel" => {
            let Some(session_id) = p["sessionId"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Some(err(-32602, "Provide sessionId"));
            };
            let removed = sessions.lock().unwrap().remove(session_id).is_some();
            if !removed {
                return Some(err(-32602, "Unknown session"));
            }
            json!({"sessionId": session_id, "cancelled": true})
        }
        _ => return Some(err(-32601, "Unknown ACP method")),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": value}))
}

fn a2a_agent_card(a: &dyn App) -> V {
    let skills: Vec<V> = catalog(a)
        .into_iter()
        .map(|entry| {
            json!({
                "id": entry["name"],
                "name": entry["name"],
                "description": entry["description"],
                "inputSchema": entry,
            })
        })
        .collect();
    json!({
        "name": a.name(),
        "protocolVersion": A2A_VERSION,
        "supportedProtocolVersions": [A2A_VERSION, "0.2"],
        "url": "/a2a",
        "capabilities": {
            "streaming": false,
            "pushNotifications": false,
        },
        "defaultInputModes": ["application/json"],
        "defaultOutputModes": ["application/json"],
        "skills": skills,
    })
}

fn a2a_rpc(a: &dyn App, tasks: &A2aTasks, b: &V) -> Option<V> {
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
    let p = b
        .get("params")
        .filter(|value| !value.is_null())
        .unwrap_or(&empty);
    let value = match b["method"].as_str()? {
        "agent/card" => a2a_agent_card(a),
        "ping" => json!({}),
        "message/send" | "tasks/send" => {
            let Some(message) = p.get("message").and_then(V::as_object) else {
                return Some(err(-32602, "Provide message"));
            };
            let Some(parts) = message
                .get("parts")
                .and_then(V::as_array)
                .filter(|parts| !parts.is_empty())
            else {
                return Some(err(-32602, "Provide message parts"));
            };
            let tool_call = parts.iter().find_map(|part| {
                if let Some(data) = part.get("data") {
                    if let Some((t, args)) = extract_structured_tool_call(data) {
                        return Some((t.to_owned(), args));
                    }
                }
                let text = part.get("text").and_then(V::as_str)?;
                let parsed = serde_json::from_str::<V>(text).ok()?;
                extract_structured_tool_call(&parsed).map(|(t, args)| (t.to_owned(), args))
            });
            let (artifact_name, payload) = if let Some((tool_name, arguments)) = tool_call {
                match command(a, &tool_name, &arguments) {
                    Ok(result) => (tool_name, result),
                    Err(reason) => return Some(err(-32602, &reason)),
                }
            } else {
                (
                    "status".to_owned(),
                    json!({
                        "server": a.name(),
                        "protocol": "a2a",
                        "protocolVersion": A2A_VERSION,
                        "queue": a.queue(),
                    }),
                )
            };
            let task_id = random();
            let task = json!({
                "id": task_id,
                "status": {
                    "state": "completed",
                    "message": format!("Completed {artifact_name}"),
                },
                "artifacts": [{
                    "name": artifact_name,
                    "parts": [{"kind": "text", "text": payload.to_string()}],
                }],
            });
            let mut guard = tasks.lock().unwrap();
            if guard.len() >= MAX_PROTOCOL_RECORDS {
                if let Some(oldest) = guard.keys().next().cloned() {
                    guard.remove(&oldest);
                }
            }
            guard.insert(task_id, task.clone());
            task
        }
        "tasks/get" => {
            let Some(task_id) = p["id"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                return Some(err(-32602, "Provide id"));
            };
            let Some(task) = tasks.lock().unwrap().get(task_id).cloned() else {
                return Some(err(-32602, "Unknown task"));
            };
            task
        }
        "tasks/list" => {
            let list: Vec<V> = tasks.lock().unwrap().values().cloned().collect();
            json!({"tasks": list, "queue": a.queue()})
        }
        "tasks/cancel" => {
            let Some(task_id) = p["id"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                return Some(err(-32602, "Provide id"));
            };
            let mut guard = tasks.lock().unwrap();
            let Some(task) = guard.get_mut(task_id) else {
                return Some(err(-32602, "Unknown task"));
            };
            task["status"]["state"] = json!("canceled");
            task["status"]["message"] = json!("Task canceled");
            task.clone()
        }
        _ => return Some(err(-32601, "Unknown A2A method")),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": value}))
}

fn serve(
    mut s: TcpStream,
    a: &dyn App,
    key: &str,
    live: &AtomicBool,
    endpoints: &AtomicU8,
    subscriptions: &Subs,
    acp_sessions: &AcpSessions,
    a2a_tasks: &A2aTasks,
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
    let active_endpoints = endpoints.load(Relaxed);
    if path == "/mcp" {
        if (active_endpoints & ENDPOINT_MCP) == 0 {
            return reply(&mut s, "404 Not Found", "", b"MCP endpoint disabled");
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
    if path == "/acp" {
        if (active_endpoints & ENDPOINT_ACP) == 0 {
            return reply(&mut s, "404 Not Found", "", b"ACP endpoint disabled");
        }
        if method != "POST" {
            return reply(&mut s, "405 Method Not Allowed", "Allow: POST\r\n", b"");
        }
        let call = match serde_json::from_slice::<V>(&b) {
            Ok(x) => x,
            Err(_) => {
                return reply(
                    &mut s,
                    "400 Bad Request",
                    json,
                    br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}"#,
                )
            }
        };
        if let Err(dup_err) = check_no_duplicate_keys(&b) {
            let id = call.get("id").cloned().unwrap_or(V::Null);
            let err_payload =
                json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":dup_err}});
            return reply(&mut s, "200 OK", json, err_payload.to_string().as_bytes());
        }
        return match acp_rpc(a, acp_sessions, &call) {
            None => reply(&mut s, "202 Accepted", "", b""),
            Some(x) => reply(&mut s, "200 OK", json, x.to_string().as_bytes()),
        };
    }
    if path == "/a2a" {
        if (active_endpoints & ENDPOINT_A2A) == 0 {
            return reply(&mut s, "404 Not Found", "", b"A2A endpoint disabled");
        }
        if method != "POST" {
            return reply(&mut s, "405 Method Not Allowed", "Allow: POST\r\n", b"");
        }
        let call = match serde_json::from_slice::<V>(&b) {
            Ok(x) => x,
            Err(_) => {
                return reply(
                    &mut s,
                    "400 Bad Request",
                    json,
                    br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}"#,
                )
            }
        };
        if let Err(dup_err) = check_no_duplicate_keys(&b) {
            let id = call.get("id").cloned().unwrap_or(V::Null);
            let err_payload =
                json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":dup_err}});
            return reply(&mut s, "200 OK", json, err_payload.to_string().as_bytes());
        }
        return match a2a_rpc(a, a2a_tasks, &call) {
            None => reply(&mut s, "202 Accepted", "", b""),
            Some(x) => reply(&mut s, "200 OK", json, x.to_string().as_bytes()),
        };
    }
    if path == "/.well-known/agent-card.json" {
        if (active_endpoints & ENDPOINT_A2A) == 0 {
            return reply(&mut s, "404 Not Found", "", b"A2A endpoint disabled");
        }
        if method != "GET" {
            return reply(&mut s, "405 Method Not Allowed", "Allow: GET\r\n", b"");
        }
        return reply(
            &mut s,
            "200 OK",
            json,
            a2a_agent_card(a).to_string().as_bytes(),
        );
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
    listen_with_endpoints(
        a,
        key,
        port,
        ip,
        announce,
        Arc::new(AtomicU8::new(ENDPOINT_MCP)),
    )
}

pub fn listen_with_endpoints(
    a: Arc<dyn App>,
    key: &str,
    port: u16,
    ip: Option<Ipv4Addr>,
    announce: bool,
    endpoints: Arc<AtomicU8>,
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
            return Err("Use a private network IP".into());
        }
        if !i.is_loopback() {
            addresses.push(i)
        }
    }
    let subs = Arc::new(Subs::default());
    let acp_sessions = Arc::new(AcpSessions::default());
    let a2a_tasks = Arc::new(A2aTasks::default());
    let count = Arc::new(AtomicUsize::new(0));
    let mut bound_port = port;
    for host in addresses {
        let sock = TcpListener::bind((host, bound_port)).s()?;
        if bound_port == 0 {
            bound_port = sock.local_addr().s()?.port();
        }
        sock.set_nonblocking(true).s()?;
        let subs = subs.clone();
        let acp_sessions = acp_sessions.clone();
        let a2a_tasks = a2a_tasks.clone();
        let endpoints = endpoints.clone();
        let a = a.clone();
        let running = live.clone();
        let token = key.to_owned();
        let count = count.clone();
        server.threads.push(thread::spawn(move || {
            while running.load(Relaxed) {
                match sock.accept() {
                    Ok((s, _)) if count.load(Relaxed) < 24 => {
                        let subscribed = subs.clone();
                        let acp_sessions = acp_sessions.clone();
                        let a2a_tasks = a2a_tasks.clone();
                        let endpoints = endpoints.clone();
                        let c = count.clone();
                        c.fetch_add(1, Relaxed);
                        let a = a.clone();
                        let k = token.clone();
                        let l = running.clone();
                        thread::spawn(move || {
                            if let Err(e) = serve(
                                s,
                                a.as_ref(),
                                &k,
                                &l,
                                &endpoints,
                                &subscribed,
                                &acp_sessions,
                                &a2a_tasks,
                            ) {
                                eprintln!("Serve connection closed: {e}")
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
    #[test]
    fn server_secret_uses_neutral_filename_and_migrates_legacy_key() {
        let fresh = std::env::temp_dir().join(format!("net-secret-fresh-{}", random()));
        fs::create_dir(&fresh).unwrap();
        let created = server_secret(&fresh).expect("create neutral server.key");
        assert_eq!(created.len(), 64);
        assert!(fresh.join(SERVER_KEY_FILE).is_file());
        assert!(!fresh.join(LEGACY_SERVER_KEY_FILE).exists());
        assert_eq!(server_secret(&fresh).unwrap(), created);
        fs::remove_dir_all(&fresh).unwrap();

        let migrated = std::env::temp_dir().join(format!("net-secret-migrate-{}", random()));
        fs::create_dir(&migrated).unwrap();
        let existing = random();
        fs::write(migrated.join(LEGACY_SERVER_KEY_FILE), &existing).unwrap();
        let loaded = server_secret(&migrated).expect("migrate legacy key");
        assert_eq!(loaded, existing);
        assert_eq!(
            fs::read_to_string(migrated.join(SERVER_KEY_FILE)).unwrap(),
            existing
        );
        fs::remove_dir_all(&migrated).unwrap();
    }

    #[test]
    fn per_endpoint_http_routing_and_live_mask_gating() {
        let root = std::env::temp_dir().join(format!("net-endpoints-{}", random()));
        fs::create_dir(&root).unwrap();
        let key = random();
        let mask = Arc::new(AtomicU8::new(ENDPOINT_ACP));
        let server = listen_with_endpoints(
            Arc::new(Test(root.clone())),
            &key,
            0,
            None,
            false,
            mask.clone(),
        )
        .unwrap();
        let bound_port = server.port();
        assert_ne!(bound_port, 0);
        let file = root.join("test.peer");
        fs::write(&file, format!("127.0.0.1:{bound_port}\n{key}")).unwrap();
        let peer = Client::load(&file).unwrap();

        // Only ACP is enabled: /mcp, /a2a, and agent-card return 404 while /acp serves JSON-RPC.
        assert!(peer
            .http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            )
            .is_err());
        assert!(peer
            .http("GET", "/.well-known/agent-card.json", "", b"")
            .is_err());
        assert!(peer
            .http(
                "POST",
                "/a2a",
                "Content-Type: application/json\r\n",
                br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            )
            .is_err());

        let acp_init: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/acp",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(acp_init["result"]["protocolVersion"], ACP_VERSION);
        let acp_session: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/acp",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":2,"method":"session/new","params":{}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        let sid = acp_session["result"]["sessionId"].as_str().unwrap().to_owned();
        let acp_prompt: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/acp",
                    "Content-Type: application/json\r\n",
                    json!({
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "session/prompt",
                        "params": {
                            "sessionId": sid,
                            "prompt": [{"type": "text", "text": "{\"tool\":\"get_capabilities\",\"arguments\":{}}"}]
                        }
                    })
                    .to_string()
                    .as_bytes(),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(acp_prompt["result"]["stopReason"], "end_turn");
        assert_eq!(acp_prompt["result"]["structuredContent"]["server"], "test");

        // Enable A2A in place without restarting the listener.
        mask.store(ENDPOINT_ACP | ENDPOINT_A2A, Relaxed);
        let card: V = serde_json::from_slice(
            &peer
                .http("GET", "/.well-known/agent-card.json", "", b"")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(card["name"], "test");
        assert_eq!(card["protocolVersion"], A2A_VERSION);
        assert_eq!(card["url"], "/a2a");

        // Scoped failure on A2A must not break subsequent calls.
        let bad_a2a: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/a2a",
                    "Content-Type: application/json\r\n",
                    json!({
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "message/send",
                        "params": {
                            "message": {
                                "role": "user",
                                "parts": [{"kind": "text", "text": "{\"tool\":\"nonexistent_tool\",\"arguments\":{}}"}]
                            }
                        }
                    })
                    .to_string()
                    .as_bytes(),
                )
                .unwrap(),
        )
        .unwrap();
        assert!(bad_a2a["error"]["code"].is_i64());

        let good_a2a: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/a2a",
                    "Content-Type: application/json\r\n",
                    json!({
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "message/send",
                        "params": {
                            "message": {
                                "role": "user",
                                "parts": [{"kind": "text", "text": "{\"tool\":\"get_capabilities\",\"arguments\":{}}"}]
                            }
                        }
                    })
                    .to_string()
                    .as_bytes(),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(good_a2a["result"]["status"]["state"], "completed");
        let task_id = good_a2a["result"]["id"].as_str().unwrap().to_owned();
        let fetched: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/a2a",
                    "Content-Type: application/json\r\n",
                    json!({"jsonrpc": "2.0", "id": 6, "method": "tasks/get", "params": {"id": task_id}})
                        .to_string()
                        .as_bytes(),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(fetched["result"]["id"], task_id);

        // /mcp is still 404 until ENDPOINT_MCP is turned on in place.
        assert!(peer
            .http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                br#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#,
            )
            .is_err());
        mask.store(ENDPOINT_MCP | ENDPOINT_ACP | ENDPOINT_A2A, Relaxed);
        assert_eq!(peer.rpc("ping", json!({})).unwrap(), json!({}));

        drop(server);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn acp_tools_and_a2a_tasks_send_alias_answer_from_the_shared_catalog() {
        let root = std::env::temp_dir().join(format!("net-merged-interop-{}", random()));
        fs::create_dir(&root).unwrap();
        let key = random();
        let mask = Arc::new(AtomicU8::new(ENDPOINT_MCP | ENDPOINT_ACP | ENDPOINT_A2A));
        let server = listen_with_endpoints(
            Arc::new(Test(root.clone())),
            &key,
            0,
            None,
            false,
            mask.clone(),
        )
        .unwrap();
        let bound_port = server.port();
        let file = root.join("test.peer");
        fs::write(&file, format!("127.0.0.1:{bound_port}\n{key}")).unwrap();
        let peer = Client::load(&file).unwrap();

        let tools: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/acp",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        let names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["name"].as_str().unwrap())
            .collect();
        assert!(
            names.contains(&"get_capabilities") && names.contains(&"list_upscalers"),
            "the ACP tools list must be answered from the shared catalog: {names:?}"
        );

        let called: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/acp",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"get_capabilities","arguments":{}}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            called["result"]["structuredContent"]["server"], "test",
            "tools/call must execute the operation and return its structured result"
        );

        let task: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/a2a",
                    "Content-Type: application/json\r\n",
                    json!({
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tasks/send",
                        "params": {
                            "message": {
                                "role": "user",
                                "parts": [{"kind": "text", "text": "{\"tool\":\"get_capabilities\",\"arguments\":{}}"}]
                            },
                            "configuration": {}
                        }
                    })
                    .to_string()
                    .as_bytes(),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(task["result"]["status"]["state"], "completed");
        assert_eq!(
            task["result"]["artifacts"][0]["name"], "get_capabilities",
            "the tasks/send alias must produce the same task a message/send does"
        );

        let card: V = serde_json::from_slice(
            &peer
                .http("GET", "/.well-known/agent-card.json", "", b"")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(card["name"], "test");
        assert!(
            card["skills"]
                .as_array()
                .unwrap()
                .iter()
                .all(|skill| skill["inputSchema"].is_object()),
            "every advertised skill must carry its input schema"
        );
        assert!(card["defaultInputModes"].is_array());
        assert!(card["defaultOutputModes"].is_array());

        drop(server);
        fs::remove_dir_all(&root).unwrap();
    }
}
