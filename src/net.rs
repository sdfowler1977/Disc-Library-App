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
/// The agent protocol version the ACP endpoint speaks.
pub const ACP_VERSION: &str = "1";
/// Every ACP protocol version this server negotiates.
const ACP_VERSIONS: &[&str] = &["1"];
/// The default A2A protocol version this server speaks.
pub const A2A_VERSION: &str = "0.3";
/// Every A2A protocol version this server negotiates.
const A2A_VERSIONS: &[&str] = &["0.3", "0.2"];
/// Bit for the MCP route in the live endpoint mask.
pub const ENDPOINT_MCP: u8 = 1 << 0;
/// Bit for the ACP route in the live endpoint mask.
pub const ENDPOINT_ACP: u8 = 1 << 1;
/// Bit for the A2A route in the live endpoint mask.
pub const ENDPOINT_A2A: u8 = 1 << 2;
/// A dedicated listener. Never combined with file or interoperability routes.
pub const ENDPOINT_STUDIO: u8 = 1 << 3;
/// The live endpoint mask for the three endpoints, in MCP, ACP and A2A order.
pub fn endpoint_mask(on: [bool; 3]) -> u8 {
    let mut mask = 0u8;
    if on[0] {
        mask |= ENDPOINT_MCP;
    }
    if on[1] {
        mask |= ENDPOINT_ACP;
    }
    if on[2] {
        mask |= ENDPOINT_A2A;
    }
    mask
}
/// The three endpoint switches a live endpoint mask carries, in MCP, ACP and
/// A2A order.
pub fn endpoint_flags(mask: u8) -> [bool; 3] {
    [
        mask & ENDPOINT_MCP != 0,
        mask & ENDPOINT_ACP != 0,
        mask & ENDPOINT_A2A != 0,
    ]
}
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
/// Renamed product state files: a bounded map from each current neutral name
/// to the legacy name kept only so existing user state migrates on first use.
const RENAMED_STATE_FILES: &[(&str, &str)] = &[("harness.key", "harness-v2.key")];
/// Migrate a renamed state file once: when `p` does not exist but a legacy
/// name in the same directory does, rename the legacy file onto `p`.
fn migrate_state_file(p: &Path) {
    for &(name, legacy) in RENAMED_STATE_FILES {
        if p.file_name().and_then(|n| n.to_str()) != Some(name) || p.exists() {
            continue;
        }
        let legacy_path = p.with_file_name(legacy);
        if legacy_path.exists() {
            let _ = fs::rename(&legacy_path, p);
        }
    }
}
pub fn secret(p: &Path) -> R<String> {
    migrate_state_file(p);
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
            "o" => json!({"type":"object"}),
            _ if kind.contains('|') => {
                json!({"type":"string","enum":kind.split('|').collect::<Vec<_>>()})
            }
            _ => json!({"type":"string","minLength":1}),
        };
    }
    json!({"name":name,"description":desc,"inputSchema":{"type":"object","properties":props,"required":req,"additionalProperties":false}})
}
pub trait App: Send + Sync + 'static {
    fn studio_socket(&self, _socket: TcpStream, _nonce: &str, _pending: &[u8], _live: &AtomicBool) -> R<()> {
        Err("Studio control is unavailable".into())
    }
    fn remote_max_command_bytes(&self) -> u64 {
        64 * 1024
    }
    fn studio_connection_limit(&self) -> Option<usize> {
        Some(24)
    }
    fn name(&self) -> &str;
    fn root(&self) -> PathBuf;
    fn queue(&self) -> V;
    fn tools(&self) -> Vec<V>;
    fn tools_for_command(&self, _method: &str, _args: &V) -> Vec<V> {
        self.tools()
    }
    /// Add operation-specific detail to a rejected request without dispatch.
    fn operation_error(&self, _name: &str, _request: &V, error: String) -> String {
        error
    }
    fn dispatch(&self, method: &str, args: &V) -> R<V>;
    /// Cancellable variant of [`App::dispatch`]. Long-running operations such as
    /// `watch_folder_auto_convert` observe `cancel` so MCP
    /// `notifications/cancelled` terminates in-flight tool calls promptly.
    fn dispatch_cancellable(&self, method: &str, args: &V, cancel: &AtomicBool) -> R<V> {
        if cancel.load(Relaxed) {
            return Err("Cancelled".into());
        }
        self.dispatch(method, args)
    }
    /// Streaming variant of [`App::dispatch_cancellable`] that emits
    /// incremental result events before returning the final response object.
    fn dispatch_streaming(
        &self,
        method: &str,
        args: &V,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(&V) -> R<()>,
    ) -> R<V> {
        let result = self.dispatch_cancellable(method, args, cancel)?;
        on_event(&json!({"event": "summary", "payload": result}))?;
        Ok(result)
    }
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
    /// Cancellable variant of [`App::ai_answer`]. Implementors that perform
    /// blocking I/O should observe `cancel` so ACP `session/cancel` and A2A
    /// `tasks/cancel` terminate in-flight work promptly.
    fn ai_answer_cancellable(
        &self,
        goal: &str,
        context: &str,
        image: Option<&str>,
        cancel: &AtomicBool,
    ) -> R<String> {
        if cancel.load(Relaxed) {
            return Err("Cancelled".into());
        }
        self.ai_answer(goal, context, image)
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
    for entry in &mut t {
        if !entry["inputSchema"]["oneOf"].is_array() {
            enrich_tool(entry);
        }
    }
    t
}

pub(crate) const INTERCHANGE_FLAT_PIXEL_ASPECT_FIELDS: &[&str] = &["horizontal", "vertical"];
pub(crate) const INTERCHANGE_FLAT_TIMECODE_FIELDS: &[&str] = &[
    "timecode_rate",
    "timecode_hours",
    "timecode_minutes",
    "timecode_seconds",
    "timecode_frames",
    "timecode_drop_frame",
    "rate",
    "drop_frame",
];

pub(crate) fn interchange_atoms_constraints() -> V {
    let any_of = |keys: &[&str]| -> Vec<V> {
        keys.iter()
            .map(|key| json!({"type":"object","required":[key]}))
            .collect()
    };
    json!([
        {
            "description": "Use either pixel_aspect_ratio or flat spacing fields",
            "not": {
                "type": "object",
                "required": ["pixel_aspect_ratio"],
                "anyOf": any_of(INTERCHANGE_FLAT_PIXEL_ASPECT_FIELDS)
            }
        },
        {
            "description": "Use either timecode or flat timecode fields",
            "not": {
                "type": "object",
                "required": ["timecode"],
                "anyOf": any_of(INTERCHANGE_FLAT_TIMECODE_FIELDS)
            }
        }
    ])
}

pub(crate) fn scene_cut_constraints() -> V {
    let any_of = |keys: &[&str]| -> Vec<V> {
        keys.iter()
            .map(|key| json!({"type":"object","required":[key]}))
            .collect()
    };
    let non_analyze = &["output", "overwrite", "cut_mode", "bitrate_kbps", "stream_copy"];
    let cut_only = &["cut_mode", "bitrate_kbps", "stream_copy"];
    json!([
        {
            "description": "The scene_cut action analyze does not accept output, overwrite, cut_mode, bitrate_kbps, or stream_copy",
            "not": {
                "type": "object",
                "required": ["action"],
                "properties": { "action": { "const": "analyze" } },
                "anyOf": any_of(non_analyze)
            }
        },
        {
            "description": "The scene_cut action export does not accept cut_mode, bitrate_kbps, or stream_copy",
            "not": {
                "type": "object",
                "required": ["action"],
                "properties": { "action": { "const": "export" } },
                "anyOf": any_of(cut_only)
            }
        },
        {
            "description": "The default scene_cut action analyze does not accept output, overwrite, cut_mode, bitrate_kbps, or stream_copy",
            "not": {
                "type": "object",
                "required": ["source"],
                "not": { "type": "object", "required": ["action"] },
                "anyOf": any_of(non_analyze)
            }
        }
    ])
}

pub(crate) fn beat_analysis_constraints() -> V {
    let any_of = |keys: &[&str]| -> Vec<V> {
        keys.iter()
            .map(|key| json!({"type":"object","required":[key]}))
            .collect()
    };
    let non_analyze = &["output", "overwrite", "split_mode", "split_format"];
    let split_only = &["split_mode", "split_format"];
    json!([
        {
            "description": "The beat_analysis action analyze does not accept output, overwrite, split_mode, or split_format",
            "not": {
                "type": "object",
                "required": ["action"],
                "properties": { "action": { "const": "analyze" } },
                "anyOf": any_of(non_analyze)
            }
        },
        {
            "description": "The beat_analysis action export does not accept split_mode or split_format",
            "not": {
                "type": "object",
                "required": ["action"],
                "properties": { "action": { "const": "export" } },
                "anyOf": any_of(split_only)
            }
        },
        {
            "description": "The default beat_analysis action analyze does not accept output, overwrite, split_mode, or split_format",
            "not": {
                "type": "object",
                "required": ["input"],
                "not": { "type": "object", "required": ["action"] },
                "anyOf": any_of(non_analyze)
            }
        }
    ])
}

pub(crate) fn enrich_time_remap_properties(props: &mut V) {
    props["speed"] = json!({"type":"number","exclusiveMinimum":0,
        "description":"Output duration divided by source duration. A speed curve or segment list takes precedence."});
    props["interpolation"] = json!({"type":"string","enum":["motion","blend"]});
    props["direction"] = json!({"type":"string","enum":["forward","reverse"]});
    props["ramp_shape"] = json!({"type":"string","enum":["linear","bezier","ease_in","ease_out","ease_in_out"]});
    props["speed_points"] = json!({"type":"array","minItems":1,
        "description":"Source times start at zero and increase strictly.",
        "items":{"type":"object","additionalProperties":false,
            "required":["at_seconds","speed"],"properties":{
                "at_seconds":{"type":"number","minimum":0},
                "speed":{"type":"number","exclusiveMinimum":0},
                "direction":{"type":"string","enum":["forward","reverse"]},
                "shape":{"type":"string","enum":["linear","bezier","ease_in","ease_out","ease_in_out"]},
                "hold_seconds":{"type":"number","minimum":0},
                "bezier_first":{"type":"number","exclusiveMinimum":0},
                "bezier_second":{"type":"number","exclusiveMinimum":0}
            }}});
    props["segments"] = json!({"type":"array","minItems":1,
        "description":"Explicit timeline segments (play with forward/reverse/ramps, or hold freeze-frames).",
        "items":{"oneOf":[
            {"type":"object","additionalProperties":false,
                "required":["kind","start","end"],"properties":{
                    "kind":{"const":"play"},
                    "start":{"type":"number","minimum":0},
                    "end":{"type":"number","exclusiveMinimum":0},
                    "speed":{"type":"number","exclusiveMinimum":0},
                    "from_speed":{"type":"number","exclusiveMinimum":0},
                    "to_speed":{"type":"number","exclusiveMinimum":0},
                    "direction":{"type":"string","enum":["forward","reverse"]},
                    "shape":{"type":"string","enum":["linear","bezier","ease_in","ease_out","ease_in_out"]},
                    "bezier_first":{"type":"number","exclusiveMinimum":0},
                    "bezier_second":{"type":"number","exclusiveMinimum":0}
                }},
            {"type":"object","additionalProperties":false,
                "required":["kind","at","duration"],"properties":{
                    "kind":{"const":"hold"},
                    "at":{"type":"number","minimum":0},
                    "duration":{"type":"number","exclusiveMinimum":0}
                }}
        ]}});
    for field in ["refinements", "search_radius", "window_radius", "max_bitrate_kbps", "keyframe_interval", "audio_bitrate_kbps", "target_fps_num", "target_fps_den"] {
        props[field] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    }
    props["container"] = json!({"type":"string","enum":["auto","mp4","hybrid_mp4","fmp4","mov","mkv","webm","avi","ts","flv"]});
    props["video_codec"] = json!({"type":"string","enum":["auto","h264","h264_intra","hevc_intra","v210","yuv16","rgba16","vp8"]});
    props["audio_codec"] = json!({"type":"string","enum":["auto","aac","pcm","flac","alac","ac3","vorbis"]});
    props["rate_control"] = json!({"type":"string","enum":["vbr_1pass","vbr","vbr_2pass","cbr","cqp","crf","lossless"]});
    props["qp"] = json!({"type":"integer","minimum":0,"maximum":51});
    props["crf"] = json!({"type":"number","minimum":0,"maximum":51});
    props["passes"] = json!({"type":"integer","enum":[1,2]});
    props["target_fps"] = json!({"type":["number","string","null"],"minLength":0});
    props["cfr"] = json!({"type":"boolean"});
    props["bit_depth"] = json!({"type":["integer","string"],"enum":[0,8,10,12,16,"auto","8","10","12","16"]});
    props["chroma"] = json!({"type":"string","enum":["auto","420","422","444"]});
    props["preserve_alpha"] = json!({"type":"boolean"});
    props["audio_mode"] = json!({"type":"string","enum":["phase","wsola","resample"]});
    props["audio_resync"] = json!({"type":"string","enum":["exact","auto","none"]});
    props["audio_sync_offset_ms"] = json!({"type":"integer"});
    props["audio_sync_max_offset_ms"] = json!({"type":"integer","minimum":0});
    props["audio_resync_horizon_ms"] = json!({"type":"integer","minimum":0});
    props["sync_reference"] = json!({"type":"string","minLength":0});
    props["audio_bit_depth"] = json!({"type":["integer","string"],"enum":[0,16,24,"auto"]});
    props["accelerator"] = json!({"type":"string","enum":["auto","gpu","npu","cpu"]});
}

#[inline(never)]
fn enrich_tool_source_scroll(_name: &str, props: &mut V) {
    // A null bound axis leaves the bound the scroll already
    // carries; only a supplied object replaces it.
    for key in ["bounds_x", "bounds_y"] {
        props[key] = json!({"type":["object","null"]});
    }
}

#[inline(never)]
fn enrich_tool_bonus_extras(_name: &str, props: &mut V) {

                props["titles"] = json!({"type":"array","items":{"type":"integer","minimum":1}});

}

#[inline(never)]
fn enrich_tool_preview_viewport(_name: &str, props: &mut V) {

                for key in ["width", "height"] {
                    props[key] = json!({"type":"integer","minimum":1,"maximum":i32::MAX});
                }
                props["default_fit_mode"] = props["fit"].clone();
                props["show_safe_guides"] = json!({"type":"boolean"});
                props["checkerboard_alpha"] = json!({"type":"boolean"});
                props["zoom_step_percent"] = json!({"type":"integer","minimum":1});
                props["zoom"] = json!({"type":"number","exclusiveMinimum":0});
                props["display_peak_nits"] = json!({"type":"number","minimum":10,"maximum":10000});
                for key in ["split_ratio", "split_compare_ratio"] {
                    props[key] = json!({"type":"number","minimum":0,"maximum":1});
                }
                for key in ["cache_max_frames", "cache_max_bytes"] {
                    props[key] = json!({"type":"integer","minimum":0});
                }
                props["decode_chunk_bytes"] = json!({
                    "anyOf": [
                        {"type":"integer","const":0},
                        {"type":"integer","minimum":disc_library::preview_media_io::MIN_PREVIEW_DECODE_CHUNK_BYTES}
                    ]
                });

}

#[inline(never)]
fn enrich_tool_dvd_remote(_name: &str, props: &mut V) {

                props["button"]["description"] = json!(format!(
                    "A saved alias, one of {}, or extended buttons {}",
                    disc_library::dvd_remote::BUTTONS.join(", "),
                    disc_library::dvd_remote::EXTENDED_BUTTONS.join(", ")
                ));
                for key in ["default_audio_language", "default_subtitle_language"] {
                    props[key]["minLength"] = json!(0);
                }
                props["subtitle"]["description"] = json!("Stream number, or zero for off");
                props["contract_version"]["description"] = json!(format!(
                    "Negotiated remote contract revision ({:?})",
                    disc_library::dvd_remote::SUPPORTED_CONTRACT_VERSIONS
                ));

}

#[inline(never)]
fn enrich_tool_dvd_nav(_name: &str, props: &mut V) {

                props["action"] = json!({"type":"string","enum":[
                    "play","menu_picture","subpicture_png","next_chapter","previous_chapter",
                    "next_angle","previous_angle","next_audio","previous_audio",
                    "next_subtitle","previous_subtitle","subtitles_off","advance","open_menu"
                ]});
                props["packet"] = json!({"type":"string"});
                props["palette"] = json!({"type":"string"});
                props["menu_title"] = json!({"type":"integer","minimum":0});
                props["menu_number"] = json!({"type":"integer","minimum":0});
                props["millis"] = json!({"type":"integer","minimum":0});
                props["button"] = json!({"type":"integer","minimum":0});
                props["state"] = json!({"type":"string","enum":["selected","activated","plain"]});
                props["subtitle"] = json!({"type":["integer","null"]});

}

#[inline(never)]
fn enrich_tool_timeline_edl(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["sources"] = json!({"type":["object","array"]});
                props["text"] = json!({"type":"string","format":"multiline"});

}

#[inline(never)]
fn enrich_tool_teleprompter_overlay(_name: &str, props: &mut V) {
    props["text"] = json!({"type":"string","format":"multiline","minLength":0});
}

#[inline(never)]
fn enrich_tool_nested_sequences(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["sources"] = json!({"type":["object","array"]});
                props["sequences"] = json!({"type":"object"});
                props["changes"] = json!({"type":"object"});
                props["placements"] = json!({"type":"array","items":{"type":"object"}});
                props["root"] = json!({"type":"string"});
                props["preview"] = json!({"type":"string"});
                props["carry_markers"] = json!({"type":"boolean"});
                props["carry_effects"] = json!({"type":"boolean"});
                props["mix_audio"] = json!({"type":"boolean"});
                props["follow_source_length"] = json!({"type":"boolean"});

}

#[inline(never)]
fn enrich_tool_qoi_sequence(_name: &str, props: &mut V) {

                props["sources"] = json!({"type":["object","array"]});
                // An edit decision list spans lines, so the timeline text is
                // a multiline string rather than a single one.
                props["text"] = json!({"type":"string","format":"multiline"});

}

#[inline(never)]
fn enrich_tool_bmp_sequence(_name: &str, props: &mut V) {

                props["bit_depth"] = json!({"type":"integer","enum":[24,32]});
                props["sources"] =
                    json!({"type":"object","additionalProperties":{"type":"string"}});
                props["output"] = json!({"type":"string"});
                props["timeline_text"] = json!({"type":"string","format":"multiline"});

}

#[inline(never)]
fn enrich_tool_farbfeld_sequence(_name: &str, props: &mut V) {

                props["sources"] =
                    json!({"type":"object","additionalProperties":{"type":"string"}});
                props["timeline_text"] = json!({"type":"string","format":"multiline"});

}

#[inline(never)]
fn enrich_tool_dds_sequence(_name: &str, props: &mut V) {

                props["compression"] = json!({
                    "type":"string",
                    "enum":[
                        "uncompressed_rgba",
                        "uncompressed_rgba16",
                        "uncompressed_rgba16f",
                        "bc1",
                        "bc2",
                        "bc3",
                        "bc4",
                        "bc5",
                        "bc6",
                        "bc7"
                    ]
                });
                props["header"] = json!({"type":"string","enum":["classic","dx10"]});
                props["alpha"] =
                    json!({"type":"string","enum":["source","opaque","premultiplied"]});
                props["import_codec"] = json!({
                    "type":"string",
                    "enum":["auto","uncompressed_rgba","prores_4444","prores_4444_xq","h264"]
                });
                props["bitrate_kbps"] = json!({"type":"integer","minimum":0});
                props["read_cache_frames"] = json!({"type":"integer","minimum":0});
                props["memory_budget_mb"] = json!({"type":"integer","minimum":0});
                props["folder"] = json!({"type":"string"});
                props["output"] = json!({"type":"string"});

}

#[inline(never)]
fn enrich_tool_sgi_rgb_sequence(_name: &str, props: &mut V) {

                props["bit_depth"] = json!({"type":"string","enum":["8","16"]});
                props["channels"] = json!({"type":"string","enum":["1","2","3","4"]});
                props["compression"] = json!({"type":"string","enum":["verbatim","rle"]});
                props["resource_mode"] =
                    json!({"type":"string","enum":["auto","standard","performance","yolo"]});
                props["memory_budget_bytes"] = json!({"type":"integer","minimum":0});
                props["frame_digits"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
                props["fps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
                props["denominator"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
                props["frame_step"] = json!({"type":"integer","minimum":1});
                props["sources"] =
                    json!({"type":"object","additionalProperties":{"type":"string"}});
                props["timeline_text"] = json!({"type":"string","format":"multiline"});

}

#[inline(never)]
fn enrich_tool_cineon_sequence_export(_name: &str, props: &mut V) {

                props["sources"] = json!({"type":["object","array"]});
                props["text"] = json!({"type":"string","format":"multiline"});
                props["text_file"] = json!({"type":"string"});

}

#[inline(never)]
fn enrich_tool_video_filters(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["effects"] = json!({"type":"array","items":{"type":"object"}});

}

#[inline(never)]
fn enrich_tool_chroma_key(_name: &str, props: &mut V) {

                // The panel carries the further key colours as one column of
                // text rows, and the wire form is the same list of strings.
                props["key_colors"] =
                    json!({"type":"array","items":{"type":"string","minLength":1}});
                props["bitrate_kbps"] = json!({"type":"integer","minimum":1});

}

#[inline(never)]
fn enrich_tool_capture_playbooks(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["limits"] = json!({"type":"object"});
                props["text"] = json!({"type":"string","format":"multiline"});

}

#[inline(never)]
fn enrich_tool_transport_srt(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["passphrase"] = json!({"type":"string","writeOnly":true,"minLength":0});

}

#[inline(never)]
fn enrich_tool_multicam_sync(name: &str, props: &mut V) {

                if name == "time_remap" {
                    enrich_time_remap_properties(props);
                }
                props["source_path"] = json!({"type":"string"});
                props["media"] = json!({"type":"boolean"});
                props["format"] = json!({"type":"string"});
                props["bitrate_kbps"] = json!({"type":"integer","minimum":0});

}

#[inline(never)]
fn enrich_tool_spherical_video(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["source_projection"] = json!({"type":"string","enum":["auto","equirectangular","half_equirectangular","cubemap","mesh"]});
                props["projection"] = json!({"type":"string","enum":["equirectangular","half_equirectangular","cubemap","mesh"]});
                props["view_keyframes"] = json!({"type":"array","items":{
                    "type":"object",
                    "additionalProperties":false,
                    "properties":{
                        "millis":{"type":"number","minimum":0},
                        "yaw":{"type":"number"},
                        "pitch":{"type":"number"},
                        "roll":{"type":"number"},
                        "fov":{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":180},
                        "easing":{"type":"string","enum":["smooth","hold","linear","bezier"]},
                        "bezier_x1":{"type":"number"},
                        "bezier_y1":{"type":"number"},
                        "bezier_x2":{"type":"number"},
                        "bezier_y2":{"type":"number"}
                    }
                }});

}

#[inline(never)]
fn enrich_tool_studio_audio_mixer(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["media"] = json!({"type":"boolean"});
                props["format"] = json!({"type":"string"});
                props["bitrate_kbps"] = json!({"type":"integer","minimum":0});
                props["minimum_gain_db"] = json!({"type":"number"});
                props["maximum_gain_db"] = json!({"type":"number"});
                props["tracks"] = json!({"type":"array","items":{"type":"object"}});

}

#[inline(never)]
fn enrich_tool_audio_restoration(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["media"] = json!({"type":"boolean"});
                props["format"] = json!({"type":"string"});
                props["bitrate_kbps"] = json!({"type":"integer","minimum":0});
                props["minimum_gain_db"] = json!({"type":"number"});
                props["maximum_gain_db"] = json!({"type":"number"});
                props["track"] = json!({"type":"integer","minimum":0});
                props["downmix"] = json!({"type":"boolean"});

}

#[inline(never)]
fn enrich_tool_hotkey_macros(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["profile"] = json!({"type":["string","object"]});
                props["bindings"] = json!({"type":["object","array","string"]});
                props["focused"] = json!({"type":"boolean"});
                props["pressed"] = json!({"type":"boolean"});
                props["track"] = json!({"type":"integer","minimum":0});
                props["mute"] = json!({"type":"boolean"});
                props["source_name"] = json!({"type":"string"});
                props["save_path"] = json!({"type":"string"});
                props["persist"] = json!({"type":"boolean"});

}

#[inline(never)]
fn enrich_tool_proxy_smartrender(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});

}

#[inline(never)]
fn enrich_tool_timecode_slate(_name: &str, props: &mut V) {

                props["bitrate_kbps"] =
                    json!({"type":"integer","minimum":0,"maximum":u32::MAX});
                props["quality"] = json!({"type":"integer","minimum":0,"maximum":51});
                props["gop"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});

}

#[inline(never)]
fn enrich_tool_interchange_atoms(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["pixel_aspect_ratio"] = json!({"type":"object"});
                props["timecode"] = json!({"type":"object"});
                props["drop_frame"] = json!({"type":"boolean"});
                props["rate"] = json!({"type":["string","number"]});
                props["timecode_rate"] = json!({"type":["string","number"]});
                props["bitrate_kbps"] = json!({"type":"integer","minimum":0});

}

#[inline(never)]
fn enrich_tool_media_organizer(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["extensions"] = json!({"type":["string","array"]});
                props["probe_content"] = json!({"type":"boolean"});
                props["artist"] = json!({"type":"string","minLength":0});
                props["album"] = json!({"type":"string","minLength":0});
                props["track"] = json!({"type":["integer","string"]});
                props["year"] = json!({"type":["integer","string"]});
                props["genre"] = json!({"type":"string","minLength":0});
                props["apply"] = json!({"type":"boolean"});
                props["undo"] = json!({"type":"boolean"});
                props["directory"] = json!({"type":"string"});

}

#[inline(never)]
fn enrich_tool_audio_visualization(_name: &str, props: &mut V) {

                // The title is optional: an empty title falls back to the
                // source file name, so the saved default may carry none.
                props["title"]["minLength"] = json!(0);
                props["fft_size"]["minimum"] = json!(64);
                props["h264_crf"]["maximum"] = json!(51);
                props["audio_track"]["minimum"] = json!(1);

}

#[inline(never)]
fn enrich_tool_capture_studio_widgets(_name: &str, props: &mut V) {

                props["state"] = json!({"type":"object"});
                props["live"] = json!({"type":"object"});

}

#[inline(never)]
fn enrich_tool_motion_graphics(_name: &str, props: &mut V) {

                props["source_path"] = json!({"type":"string"});
                props["title"] = json!({"type":"string","format":"multiline","minLength":0});
                props["keyframes"] = json!({"type":"array","items":{"type":"object"}});
                props["position"] = json!({"type":["object","array"]});
                props["scale"] = json!({"type":["object","array","number"]});
                props["opacity"] = json!({"type":"number"});
                props["degrees"] = json!({"type":"number"});
                props["end_degrees"] = json!({"type":"number"});
                props["easing"] = json!({"type":"string","enum":["linear","ease_in","ease_out","ease_in_out"]});
                props["start_x"] = json!({"type":"number"});
                props["start_y"] = json!({"type":"number"});
                props["end_x"] = json!({"type":"number"});
                props["end_y"] = json!({"type":"number"});
                props["start_opacity"] = json!({"type":"number"});
                props["end_opacity"] = json!({"type":"number"});

}

#[inline(never)]
fn enrich_tool_render_queue(_name: &str, props: &mut V) {

                props["queue"] = json!({"type":"string"});
                props["name"] = json!({"type":"string"});
                props["ids"] = json!({"type":"array","items":{"type":"integer","minimum":0}});
                props["settings"] = json!({"type":"object"});
                props["persistent"] = json!({"type":"boolean"});
                props["preset"] = json!({"type":["string","object"]});
                props["ignore_suffixes"] = json!({"type":["string","array"]});

}

#[inline(never)]
fn enrich_tool_drive_watch(_name: &str, props: &mut V) {

                props["cancel_job"] = json!({"type":"integer","minimum":0});

}

#[inline(never)]
fn enrich_tool_disc_identify(_name: &str, props: &mut V) {

                props["volume_label"] = json!({"type":"string","minLength":0});

}

#[inline(never)]
fn enrich_tool_codec_widgets(_name: &str, props: &mut V) {

                props["stream"] = json!({"type":"string","minLength":0});
                props["codec"] = json!({"type":"string","enum":["auto","h264","hevc","av1"]});
                props["hardware"] = json!({"type":"boolean"});
                props["quality"] = json!({"type":"string","enum":["normal","high","maximum"]});
                props["width"] = json!({"type":"integer","minimum":0});
                props["height"] = json!({"type":"integer","minimum":0});
                props["frame_rate"] = json!({"type":"integer","minimum":0});
                props["bitrate_kbps"] = json!({"type":"integer","minimum":0});

}

#[inline(never)]
fn enrich_tool_vhs_calibration(_name: &str, props: &mut V) {

                props["delay_limit"] = json!({"type":"integer","minimum":1});
                props["setup"] = json!({"type":"number","minimum":0.0,"maximum":100.0});

}

#[inline(never)]
fn enrich_tool_vhs_restore(_name: &str, props: &mut V) {

                props["head_switch"] = json!({"type":["number","string"]});
                props["hum"] = json!({"type":["number","string"]});
                props["motion"] = json!({"type":"number","minimum":1.0,"maximum":40.0});
                for unit_key in ["luma", "chroma", "temporal", "tracking", "hiss", "wow_flutter"] {
                    props[unit_key] = json!({"type":"number","minimum":0.0,"maximum":1.0});
                }
                props["jitter_limit"] = json!({"type":"integer","minimum":1,"maximum":32});
                props["hum_harmonics"] = json!({"type":"integer","minimum":0,"maximum":4});
                props["click_threshold"] = json!({"type":"number","minimum":1.5,"maximum":12.0});
                props["workers"] = json!({"type":"integer","minimum":0,"maximum":256});

}

static ENRICH_TOOL_PATCHERS: &[(&str, fn(&str, &mut V))] = &[
    ("source_scroll", enrich_tool_source_scroll),
    ("bonus_extras", enrich_tool_bonus_extras),
    ("preview_viewport", enrich_tool_preview_viewport),
    ("dvd_remote", enrich_tool_dvd_remote),
    ("dvd_nav", enrich_tool_dvd_nav),
    ("timeline_edl", enrich_tool_timeline_edl),
    ("teleprompter_overlay", enrich_tool_teleprompter_overlay),
    ("nested_sequences", enrich_tool_nested_sequences),
    ("qoi_sequence", enrich_tool_qoi_sequence),
    ("bmp_sequence", enrich_tool_bmp_sequence),
    ("farbfeld_sequence", enrich_tool_farbfeld_sequence),
    ("dds_sequence", enrich_tool_dds_sequence),
    ("sgi_rgb_sequence", enrich_tool_sgi_rgb_sequence),
    ("cineon_sequence_export", enrich_tool_cineon_sequence_export),
    ("video_filters", enrich_tool_video_filters),
    ("chroma_key", enrich_tool_chroma_key),
    ("capture_playbooks", enrich_tool_capture_playbooks),
    ("transport_srt", enrich_tool_transport_srt),
    ("multicam_sync", enrich_tool_multicam_sync),
    ("scene_transitions", enrich_tool_multicam_sync),
    ("time_remap", enrich_tool_multicam_sync),
    ("frame_interpolation", enrich_tool_multicam_sync),
    ("spherical_video", enrich_tool_spherical_video),
    ("studio_audio_mixer", enrich_tool_studio_audio_mixer),
    ("mixer_widgets", enrich_tool_studio_audio_mixer),
    ("audio_restoration", enrich_tool_audio_restoration),
    ("hotkey_macros", enrich_tool_hotkey_macros),
    ("proxy_smartrender", enrich_tool_proxy_smartrender),
    ("keyframe_motion", enrich_tool_proxy_smartrender),
    ("timecode_slate", enrich_tool_timecode_slate),
    ("interchange_atoms", enrich_tool_interchange_atoms),
    ("media_organizer", enrich_tool_media_organizer),
    ("audio_visualization", enrich_tool_audio_visualization),
    ("capture_studio_widgets", enrich_tool_capture_studio_widgets),
    ("motion_graphics", enrich_tool_motion_graphics),
    ("render_queue", enrich_tool_render_queue),
    ("drive_watch", enrich_tool_drive_watch),
    ("disc_identify", enrich_tool_disc_identify),
    ("codec_widgets", enrich_tool_codec_widgets),
    ("vhs_calibration", enrich_tool_vhs_calibration),
    ("vhs_restore", enrich_tool_vhs_restore),
];

pub(crate) fn enrich_tool(entry: &mut V) {
    // Direct RPC fields and the local form share one declaration. File pickers
    // resolve documents locally, so their wire fields carry the contents.
    static FORM: std::sync::OnceLock<V> = std::sync::OnceLock::new();
    let form = FORM.get_or_init(|| serde_json::from_str(
        include_str!("../design/widgets/widget.disc-library.operations.dzv3")
    ).expect("Operations form"));
    {
        let name = entry["name"].as_str().unwrap_or_default().to_owned();
        let fields = &form["controls"][&name];
        let props = &mut entry["inputSchema"]["properties"];
        if name == "capture_stop" || name == "render_queue" {
            props["steps"] = json!({"type":"array","items":{"type":"object","required":["operation"]}});
            props["output"] = json!({"type":"string"});
        }
        if name == "audio_gain" { props["gain_db"] = json!({"type":["number","string"]}); }
        if name == "audio_balance" {
            props["balance"] = json!({"type":["number","string"]});
            props["pan"] = json!({"type":["number","string"]});
            props["smoothing_ms"] = json!({"type":["number","string"]});
        }
        if name == "audio_mono_downmix" {
            props["smoothing_ms"] = json!({"type":["number","string"]});
        }
        if name == "audio_sync_offset" {
            props["sync_offset_ms"] = json!({"type":["number","string"]});
            props["smoothing_ms"] = json!({"type":["number","string"]});
        }
        if name == "audio_source_mix" {
            for k in ["gain_db", "balance", "pan", "sync_offset_ms", "smoothing_ms"] {
                props[k] = json!({"type":["number","string"]});
            }
        }
        if matches!(
            name.as_str(),
            "network_delivery"
                | "memory_budget"
                | "library_catalog"
                | "ab_compare"
                | "workload_scheduler"
                | "accel_kernels"
                | "output_projector"
                | "layout_scaling"
                | "restore_presets"
                | "recording_pause"
                | "delivery_presets"
                | "color_scopes"
                | "caption_burn_in"
                | "clip_color_match"
                | "streaming_outputs"
                | "transport_rist"
                | "stream_health"
                | "conversion_profiles"
                | "jpeg2000"
                | "live_chapter_markers"
                | "ad_breaks"
                | "scene_collections"
                | "scene_cut"
                | "beat_analysis"
                | "audio_track_splitter"
                | "music_video_rip"
                | "intro_credits_markers"
                | "spectral_audio_editor"
                | "audio_fingerprint"
                | "radio_recorder"
                | "radio_song_history"
                | "podcast_manager"
                | "recording_recovery_prompt"
                | "audials_autotag"
                | "disc_mastering"
                | "whep_studio"
                | "sdi_input"
                | "broadcast_capture"
                | "audio_loudness"
                | "audio_mastering"
                | "audio_route"
                | "audio_ducking"
                | "auto_reframe"
                | "speech_boost"
                | "spoken_language"
                | "motion_tracking_masks"
                | "loudness_normalizer"
                | "replay_gain_tagging"
                | "audio_declipping"
                | "audio_phaser"
                | "audio_reverb"
                | "audio_dereverberation"
                | "audio_vibrato"
                | "audio_stereo_widening"
                | "wave64_import"
                | "ircam_audio_import"
                | "surround_upmix"
                | "flanger_effect"
                | "library_export"
                | "media_version_grouping"
                | "library_tag_naming"
                | "portable_device_transfer"
                | "composition_outputs"
                | "library_search"
                | "actor_director_tag_search"
                | "media_metadata"
                | "live_voice_chain"
                | "iso_archive"
                | "premiere_ingest"
                | "per_app_audio"
                | "game_capture"
        ) {
            return;
        }
        if props.get("input").is_none() { return; }
        for (key, options) in [("action","actions"), ("role","roles")] {
            if let Some(choices) = fields[options].as_array() {
                props[key] = json!({"type":"string","enum":choices});
            }
        }
        for field in fields["fields"].as_array().into_iter().flatten().filter_map(V::as_str) {
            let mut parts = field.splitn(3, ':');
            let key = parts.next().unwrap_or_default();
            let kind = parts.next().unwrap_or_default();
            match key {
                "controls" if name == "photo_slideshow" => continue,
                "keyframes" if name == "privacy_pixelation" => continue,
                "images" if name == "photo_slideshow" => {
                    props[key] = json!({"type":"array","minItems":1,"items":{"oneOf":[
                        {"type":"string","minLength":1},
                        {"type":"object","required":["path"],"additionalProperties":false,
                         "properties":{"path":{"type":"string","minLength":1},"duration_ms":{"type":"integer","minimum":1}}}
                    ]}})
                }
                "text_file" => props["text"] = json!({"type":"string"}),
                "template_file" => props["template"] = json!({"type":"object"}),
                "bindings_file" => props["bindings"] = json!({"type":"object"}),
                "ignore_suffixes" => props[key] = json!({"type":"array","items":{"type":"string"}}),
                "sources" if name == "legacy_intake" => {
                    props[key] = json!({"type":"array","items":{"type":"string","minLength":1}})
                }
                "sources" if name == "subtitle_alignment" => {
                    props[key] = json!({"type":"array","items":{"type":"string","minLength":1}})
                }
                _ => props[key] = match kind {
                    "uint" => json!({"type":"integer","minimum":0}),
                    "int" => json!({"type":"integer"}),
                    "float" => json!({"type":"number"}),
                    "bool" => json!({"type":"boolean"}),
                    "secret" => json!({"type":"string","writeOnly":true,"minLength":0}),
                    "object" => json!({"type":"object"}),
                    "list" => json!({"type":"array","items":{"type":"object"}}),
                    "choice" => json!({"type":"string","enum":parts.next().unwrap_or_default().split('|').collect::<Vec<_>>()}),
                    _ => json!({"type":"string"}),
                },
            }
        }
        if let Some(&(_, patch)) = ENRICH_TOOL_PATCHERS.iter().find(|&&(k, _)| k == name.as_str()) {
            patch(&name, props);
        }
        if name == "interchange_atoms" {
            entry["inputSchema"]["allOf"] = interchange_atoms_constraints();
        }
    }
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
    let allow_multiline = d.get("format").and_then(V::as_str) == Some("multiline");
    let string_ok = |s: &str| {
        s.len() >= min_len
            && max_len.is_none_or(|limit| s.len() <= limit)
            && !s
                .chars()
                .any(|c| c.is_control() && !(allow_multiline && matches!(c, '\n' | '\r' | '\t')))
    };
    match d["type"].as_str() {
        Some("string") => v.as_str().is_some_and(string_ok),
        Some("integer") => {
            let min_ok = match d.get("minimum").and_then(V::as_i64) {
                Some(min) if min >= 0 => v.as_u64().is_some_and(|n| n >= min as u64),
                Some(min) => v.as_i64().is_some_and(|n| n >= min) || v.as_u64().is_some(),
                None => v.is_i64() || v.is_u64(),
            };
            let max_ok = match d.get("maximum") {
                Some(max) => {
                    if let Some(max) = max.as_u64() {
                        v.as_u64().is_some_and(|n| n <= max)
                            || v.as_i64().is_some_and(|n| (n as i128) <= i128::from(max))
                    } else if let Some(max) = max.as_i64() {
                        v.as_i64().is_some_and(|n| n <= max)
                    } else {
                        true
                    }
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
                Some("string") => v.as_str().is_some_and(string_ok),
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

#[path = "operation_contract/validation.rs"]
pub(crate) mod validation;

/// The splitter and audiobook reader accept path-valued input. JSON envelopes
/// must stand alone, and the decoded value is never unwrapped recursively.
pub(crate) fn normalize_operation(name: &str, args: &V) -> R<V> {
    let mut request = operation_payload(name, args)?;
    let folded: &[&str] = match name {
        "vhs_restore" => &["field_order", "deinterlace"],
        "vhs_calibration" => &["levels"],
        "library_catalog" | "whep_studio" | "library_search" | "actor_director_tag_search" => &["action"],
        "sdi_input" => &["action", "key_fill_mode", "timecode_source", "timecode_drop_frame", "pixel_format"],
        "per_app_audio" => &["action", "format", "mode", "audio_source", "match_priority", "channel_layout"],
        _ => &[],
    };
    for &key in folded {
        if let Some(text) = request[key].as_str() {
            request[key] = V::String(text.trim().to_ascii_lowercase());
        }
    }
    if name == "hotkey_macros" {
        if let Some(encoded) = request["bindings"].as_str() {
            check_no_duplicate_keys(encoded.as_bytes())?;
            let bindings: V = serde_json::from_str(encoded)
                .map_err(|e| format!("Invalid hotkey_macros.bindings: {e}"))?;
            if !(bindings.is_object() || bindings.is_array()) {
                return Err("Expected an object or array in hotkey_macros.bindings".into());
            }
            request["bindings"] = bindings;
        }
    }
    Ok(request)
}

fn operation_payload(name: &str, args: &V) -> R<V> {
    let object = args.as_object().ok_or("Expected an argument object")?;
    if name == "premiere_ingest" {
        if let Some(req) = object.get("request") {
            if object.len() != 1 {
                return Err("Use either request or direct operation arguments".into());
            }
            let inner = match req {
                V::Object(_) => req.clone(),
                V::String(text) => {
                    check_no_duplicate_keys(text.as_bytes())?;
                    serde_json::from_str::<serde_json::Map<String, V>>(text)
                        .map(V::Object)
                        .map_err(|e| format!("Invalid {name} request: {e}"))?
                }
                _ => return Err("Operation request must be a JSON object or JSON text".into()),
            };
            if inner.get("request").is_some() {
                return Err("Nested request wrappers are not supported".into());
            }
            return Ok(inner);
        }
    }
    let Some(input) = object.get("input") else { return Ok(args.clone()) };
    if matches!(
        name,
        "audio_track_splitter" | "audiobook_hub" | "beat_analysis" | "music_video_rip"
            | "premiere_ingest"
    ) && input
        .as_str()
        .is_some_and(|s| !s.trim_start().starts_with('{'))
    {
        return Ok(args.clone());
    }
    if object.len() != 1 {
        return Err("Use either input or direct operation arguments".into());
    }
    match input {
        V::Object(_) => Ok(input.clone()),
        V::String(text) => {
            if name == "delivery_presets"
                && (text.is_empty()
                    || text
                        .chars()
                        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t')))
            {
                return Err("Invalid input".into());
            }
            check_no_duplicate_keys(text.as_bytes())?;
            serde_json::from_str::<serde_json::Map<String,V>>(text)
                .map(V::Object).map_err(|e| format!("Invalid {name} input: {e}"))
        }
        _ => Err("Operation input must be a JSON object or JSON text".into()),
    }
}

fn command(a: &dyn App, k: &str, x: &V) -> R<V> {
    command_checked_with_cancel(a, k, x, None).map_err(|(_, message)| message)
}

fn command_with_cancel(a: &dyn App, k: &str, x: &V, cancel: Option<&AtomicBool>) -> R<V> {
    command_checked_with_cancel(a, k, x, cancel).map_err(|(_, message)| message)
}

fn command_streaming_with_cancel(
    a: &dyn App,
    k: &str,
    x: &V,
    cancel: &AtomicBool,
    on_event: &mut dyn FnMut(&V) -> R<()>,
) -> Result<V, (i64, String)> {
    let t = catalog_for_command(a, k, x)
        .into_iter()
        .find(|t| t["name"] == k)
        .ok_or((-32602, "Unknown tool".to_owned()))?;
    let schema = &t["inputSchema"];
    let _args = x
        .as_object()
        .ok_or((-32602, "Expected an argument object".to_owned()))?;
    let request = normalize_operation(k, x).map_err(|e| (-32602, e))?;
    let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    let contract = if direct.is_object() { direct } else { schema };
    validation::validate(contract, &request, k)
        .map_err(|e| (-32602, a.operation_error(k, &request, e)))?;
    a.dispatch_streaming(k, &request, cancel, on_event)
        .map_err(|e| (-32602, e))
}

pub(crate) fn command_checked(a: &dyn App, k: &str, x: &V) -> Result<V, (i64, String)> {
    command_checked_with_cancel(a, k, x, None)
}

fn command_checked_with_cancel(
    a: &dyn App,
    k: &str,
    x: &V,
    cancel: Option<&AtomicBool>,
) -> Result<V, (i64, String)> {
    let schema_name = match k {
        "settings.get" => "settings_get",
        "settings.set" => "settings_set",
        "settings.describe" => "settings_describe",
        other => other,
    };
    let t = catalog_for_command(a, k, x)
        .into_iter()
        .find(|t| t["name"] == schema_name)
        .ok_or((-32602, "Unknown tool".to_owned()))?;
    let schema = &t["inputSchema"];
    let args = x
        .as_object()
        .ok_or((-32602, "Expected an argument object".to_owned()))?;
    let is_operation = disc_library::settings_registry::OPERATIONS
        .iter()
        .any(|(name, _, _)| *name == k);
    if is_operation {
        let request = normalize_operation(k, x).map_err(|e| (-32602, e))?;
        let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
        let contract = if direct.is_object() { direct } else { schema };
        validation::validate(contract, &request, k)
            .map_err(|e| (-32602, a.operation_error(k, &request, e)))?;
        let result = match cancel {
            Some(flag) => a.dispatch_cancellable(k, &request, flag),
            None => a.dispatch(k, &request),
        };
        return result.map_err(|e| (-32603, e));
    }
    for r in schema["required"].as_array().unwrap() {
        if x[r.as_str().unwrap()].is_null() {
            return Err((-32602, format!("Missing {}", r.as_str().unwrap())));
        }
    }
    for (key, v) in args {
        let d = &schema["properties"][key];
        if schema["additionalProperties"] == true {
            continue;
        }
        if d.is_null() {
            return Err((-32602, format!("Unknown {k} field '{key}'")));
        }
        let ok = if (k == "delivery_presets"
            && matches!(key.as_str(), "catalog" | "preset" | "overrides" | "input"))
            || (matches!(k, "settings_set" | "settings.set")
                && key == "value"
                && matches!(
                    args.get("key").and_then(V::as_str),
                    Some(
                        "delivery_presets"
                            | "delivery_presets.catalog"
                            | "delivery_presets.overrides"
                    )
                ))
        {
            let min_len = d.get("minLength").and_then(V::as_u64).unwrap_or(1) as usize;
            let max_len = d.get("maxLength").and_then(V::as_u64).map(|n| n as usize);
            let json_text_ok = v.as_str().is_some_and(|s| {
                s.len() >= min_len
                    && max_len.is_none_or(|limit| s.len() <= limit)
                    && !s
                        .chars()
                        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
            });
            json_text_ok || matches_schema_type(d, v)
        } else {
            matches_schema_type(d, v)
        };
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
                return Err((-32602, format!("Invalid {key}: {shown}")));
            }
            return Err((-32602, format!("Invalid {key}")));
        }
    }
    let exec = match k {
        "get_capabilities" => Ok(
            json!({"server":a.name(),"version":VERSION,"max_chunk_bytes":CHUNK,"max_upload_bytes":137438953472u64,"upload":"PUT /video/upload/{upload_id} with Upload-Offset","download":"GET /video/output/{job_id} with Range: bytes=start-end","integrity":"SHA-256","resources":[QUEUE,EVENTS],"protocol_versions":["2025-03-26","2025-06-18",VERSION],"tools":catalog_for_command(a, k, x).iter().map(|v|v["name"].clone()).collect::<Vec<_>>()}),
        ),
        "begin_upload" => reserve(&a.root(), x),
        "upload_video" => write_part(
            &a.root(),
            field(x, "upload_id").map_err(|e| (-32602, e))?,
            number(x, "offset").map_err(|e| (-32602, e))?,
            &B64.decode(x["data"].as_str().unwrap())
                .s()
                .map_err(|e| (-32602, e))?,
        ),
        "finish_upload" => finish(&a.root(), field(x, "upload_id").map_err(|e| (-32602, e))?),
        "download_video" => {
            let start = number(x, "offset").map_err(|e| (-32602, e))?;
            let (b, n) = chunk(
                &a.output(uid(field(x, "job_id").map_err(|e| (-32602, e))?).map_err(|e| (-32602, e))?)
                    .map_err(|e| (-32603, e))?,
                start,
                number(x, "length").map_err(|e| (-32602, e))?,
            )
            .map_err(|e| (-32603, e))?;
            return Ok(
                json!({"data":B64.encode(&b),"offset":start,"next":start+b.len()as u64,"size":n,"eof":start+b.len()as u64==n}),
            );
        }
        "validate_output" => {
            let id = uid(field(x, "job_id").map_err(|e| (-32602, e))?).map_err(|e| (-32602, e))?;
            let p = a.output(id).map_err(|e| (-32603, e))?;
            let mut info = a.dispatch(k, x).map_err(|e| (-32603, e))?;
            info["sha256"] = json!(digest(&p).map_err(|e| (-32603, e))?);
            info["size"] = json!(p.metadata().s().map_err(|e| (-32603, e))?.len());
            info["download"] = json!(format!("/video/output/{id}"));
            return Ok(info);
        }
        "list_jobs" => {
            let q = a.queue();
            let items = q.as_array().ok_or((-32603, "Bad queue".to_owned()))?;
            let start = x["offset"].as_u64().unwrap_or(0) as usize;
            let limit = x["limit"].as_u64().unwrap_or(50).clamp(1, 100) as usize;
            return Ok(
                json!({"total":items.len(),"jobs":items.iter().skip(start).take(limit).collect::<Vec<_>>()}),
            );
        }
        "get_job_status" => {
            return a
                .queue()
                .as_array()
                .ok_or((-32603, "Bad queue".to_owned()))?
                .iter()
                .find(|v| v["job_id"] == x["job_id"])
                .cloned()
                .ok_or((-32602, "Unknown job".to_owned()));
        }
        _ => match cancel {
            Some(flag) => a.dispatch_cancellable(k, x, flag),
            None => a.dispatch(k, x),
        },
    };
    exec.map_err(|message| (-32603, message))
}
pub(crate) fn rpc(a: &dyn App, b: &V) -> Option<V> {
    rpc_with_state(a, None, b)
}
fn rpc_with_state(a: &dyn App, state: Option<&ServerState>, b: &V) -> Option<V> {
    let id = &b["id"];
    let err =
        |code: i64, m: &str| json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":m}});
    if b["jsonrpc"] != "2.0" || !b["method"].is_string() {
        return Some(err(-32600, "Invalid JSON-RPC request"));
    }
    if b["method"] == "notifications/cancelled" {
        if let Some(state) = state {
            if let Some(request_id) = b
                .get("params")
                .and_then(|params| params.get("requestId"))
                .filter(|value| !value.is_null())
            {
                state.mcp_cancel_request(request_id);
            }
        }
        return None;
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
        | "accelerator.decode"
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
        "settings.describe" | "settings_describe" => {
            let Some(map) = p.as_object() else {
                return Some(err(-32602, "Expected JSON object"));
            };
            if let Some(unknown) = map.keys().next() {
                return Some(err(
                    -32602,
                    &format!("Unknown settings.describe field {unknown:?}"),
                ));
            }
            match a.dispatch("settings.describe", p) {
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
            let inflight = state.map(|st| st.mcp_begin_request(id));
            match command_with_cancel(
                a,
                p["name"].as_str().unwrap_or(""),
                &args,
                inflight.as_ref().map(|guard| guard.flag()),
            ) {
                Ok(result) => {
                    // Preserve per-item results when a library batch has scoped I/O failures.
                    let failed = p["name"] == "library_export"
                        && result["errors"].as_array().is_some_and(|errors| !errors.is_empty());
                    json!({"content":[{"type":"text","text":result.to_string()}],"structuredContent":result,"isError":failed})
                }
                Err(e) => json!({"content":[{"type":"text","text":e}],"isError":true}),
            }
        }
        method
            if disc_library::settings_registry::OPERATIONS
                .iter()
                .any(|(name, _, _)| *name == method)
                && a.tools_for_command(method, p)
                    .iter()
                    .any(|tool| tool["name"] == method) =>
        {
            let inflight = state.map(|st| st.mcp_begin_request(id));
            match command_with_cancel(a, method, p, inflight.as_ref().map(|guard| guard.flag())) {
                Ok(result) => result,
                Err(reason) => return Some(err(-32602, &reason)),
            }
        }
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
    last_used: u128,
    cancelled: bool,
    active_turns: Vec<Arc<AtomicBool>>,
}

/// RAII guard guaranteeing an in-flight ACP turn's cancellation token is always
/// unregistered from its session when the turn exits.
struct AcpTurnGuard<'a> {
    state: &'a ServerState,
    session_id: String,
    token: Arc<AtomicBool>,
}

impl Drop for AcpTurnGuard<'_> {
    fn drop(&mut self) {
        self.state.acp_finish_turn(&self.session_id, &self.token);
    }
}

/// One bounded A2A task retained by this server instance.
struct A2aTask {
    id: String,
    context_id: String,
    created: u128,
    state: String,
    status_message: V,
    artifacts: Vec<V>,
    history: Vec<V>,
    cancel: Arc<AtomicBool>,
}

impl A2aTask {
    fn to_json(&self, history_limit: Option<usize>) -> V {
        let history = match history_limit {
            Some(limit) if limit < self.history.len() => {
                self.history[self.history.len() - limit..].to_vec()
            }
            _ => self.history.clone(),
        };
        json!({
            "kind": "task",
            "id": self.id,
            "contextId": self.context_id,
            "status": {
                "state": self.state,
                "message": self.status_message,
            },
            "artifacts": self.artifacts,
            "history": history,
        })
    }
}

/// One in-flight MCP request tracked for `notifications/cancelled`.
struct McpInflight {
    request_id: V,
    cancel: Arc<AtomicBool>,
}

/// RAII guard guaranteeing an in-flight MCP request's cancellation token is
/// always unregistered when the request returns.
struct McpRequestGuard<'a> {
    state: &'a ServerState,
    token: Arc<AtomicBool>,
}

impl McpRequestGuard<'_> {
    fn flag(&self) -> &AtomicBool {
        &self.token
    }
}

impl Drop for McpRequestGuard<'_> {
    fn drop(&mut self) {
        self.state.mcp_finish_request(&self.token);
    }
}

/// Per-server interoperability session and task state. Scoped to one
/// [`Server`] so sessions and tasks never bleed across server instances and
/// are released when the listener drops.
#[derive(Default)]
struct ServerState {
    sessions: Mutex<Vec<AcpSession>>,
    tasks: Mutex<Vec<A2aTask>>,
    mcp_requests: Mutex<Vec<McpInflight>>,
}

/// The largest number of ACP sessions one server keeps open.
const SESSION_LIMIT: usize = 64;
/// Idle lifetime of an ACP session (1 hour).
const SESSION_TTL_MS: u128 = 3_600_000;
/// The largest number of A2A tasks one server retains.
const TASK_LIMIT: usize = 128;
/// Retention lifetime of an A2A task (1 hour).
const TASK_TTL_MS: u128 = 3_600_000;

fn millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or_default()
}

impl ServerState {
    /// Register an in-flight MCP request and return an RAII guard carrying its
    /// cancellation token for `notifications/cancelled`.
    fn mcp_begin_request(&self, request_id: &V) -> McpRequestGuard<'_> {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut inflight = self
            .mcp_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inflight.push(McpInflight {
            request_id: request_id.clone(),
            cancel: cancel.clone(),
        });
        McpRequestGuard {
            state: self,
            token: cancel,
        }
    }

    fn mcp_finish_request(&self, token: &Arc<AtomicBool>) {
        let mut inflight = self
            .mcp_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inflight.retain(|entry| !Arc::ptr_eq(&entry.cancel, token));
    }

    fn mcp_cancel_request(&self, request_id: &V) -> bool {
        let inflight = self
            .mcp_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut matched = false;
        for entry in inflight.iter() {
            if entry.request_id == *request_id {
                entry.cancel.store(true, Relaxed);
                matched = true;
            }
        }
        matched
    }

    fn mcp_cancel_all(&self) {
        let inflight = self
            .mcp_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for entry in inflight.iter() {
            entry.cancel.store(true, Relaxed);
        }
    }

    fn prune_sessions(sessions: &mut Vec<AcpSession>, now: u128) {
        sessions.retain(|session| now.saturating_sub(session.last_used) <= SESSION_TTL_MS);
    }

    fn prune_tasks(tasks: &mut Vec<A2aTask>, now: u128) {
        tasks.retain(|task| {
            task.state == "working" || now.saturating_sub(task.created) <= TASK_TTL_MS
        });
    }

    /// Open one ACP session and return its identifier.
    fn acp_open_session(&self) -> String {
        let now = millis();
        let id = random();
        let mut sessions = self.sessions.lock().unwrap();
        Self::prune_sessions(&mut sessions, now);
        while sessions.len() >= SESSION_LIMIT {
            sessions.remove(0);
        }
        sessions.push(AcpSession {
            id: id.clone(),
            created: now,
            last_used: now,
            cancelled: false,
            active_turns: Vec::new(),
        });
        id
    }

    /// Begin an in-flight ACP prompt turn on an existing session, returning its
    /// live cancellation token. Overlapping turns on the same session each
    /// retain their own token so `session/cancel` cancels every in-flight turn
    /// without clobbering earlier ones. Returns `None` if the session does not
    /// exist or has expired.
    fn acp_begin_turn(&self, id: &str) -> Option<Arc<AtomicBool>> {
        let now = millis();
        let mut sessions = self.sessions.lock().unwrap();
        Self::prune_sessions(&mut sessions, now);
        let session = sessions.iter_mut().find(|session| session.id == id)?;
        session.last_used = now;
        session.cancelled = false;
        let flag = Arc::new(AtomicBool::new(false));
        session.active_turns.push(flag.clone());
        Some(flag)
    }

    /// Clear one active turn reference when a prompt finishes.
    fn acp_finish_turn(&self, id: &str, token: &Arc<AtomicBool>) {
        let mut sessions = self.sessions.lock().unwrap();
        if let Some(session) = sessions.iter_mut().find(|session| session.id == id) {
            session
                .active_turns
                .retain(|active| !Arc::ptr_eq(active, token));
        }
    }

    /// Cancel a session and immediately signal every in-flight prompt turn.
    fn acp_cancel_session(&self, id: &str) -> bool {
        let now = millis();
        let mut sessions = self.sessions.lock().unwrap();
        Self::prune_sessions(&mut sessions, now);
        if let Some(session) = sessions.iter_mut().find(|session| session.id == id) {
            session.cancelled = true;
            session.last_used = now;
            for flag in &session.active_turns {
                flag.store(true, Relaxed);
            }
            return true;
        }
        false
    }

    /// Register a new A2A task in `working` state and return its cancellation token.
    fn a2a_insert_working(
        &self,
        id: String,
        context_id: String,
        user_message: V,
    ) -> Arc<AtomicBool> {
        let now = millis();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut tasks = self.tasks.lock().unwrap();
        Self::prune_tasks(&mut tasks, now);
        while tasks.len() >= TASK_LIMIT {
            if let Some(pos) = tasks.iter().position(|t| t.state != "working") {
                tasks.remove(pos);
            } else {
                tasks.remove(0);
            }
        }
        let status_message = json!({
            "kind": "message",
            "role": "agent",
            "messageId": random(),
            "taskId": id,
            "contextId": context_id,
            "parts": [{"kind": "text", "text": "Working"}],
        });
        tasks.push(A2aTask {
            id,
            context_id,
            created: now,
            state: "working".to_owned(),
            status_message,
            artifacts: Vec::new(),
            history: vec![user_message],
            cancel: cancel.clone(),
        });
        cancel
    }

    /// Look up the contextId associated with an existing task, if any.
    fn a2a_context_for_task(&self, task_id: &str) -> Option<String> {
        let now = millis();
        let mut tasks = self.tasks.lock().unwrap();
        Self::prune_tasks(&mut tasks, now);
        tasks
            .iter()
            .find(|t| t.id == task_id)
            .map(|t| t.context_id.clone())
    }

    /// Complete, fail, or cancel a tracked A2A task and return its authoritative
    /// wire view. Enforces terminal-state immutability inside `self.tasks.lock()`
    /// so a concurrent `tasks/cancel` can never be overwritten to `completed` or
    /// `failed` (nor receive post-cancel artifacts).
    fn a2a_finish_task(
        &self,
        id: &str,
        state: &str,
        text: &str,
        artifact: Option<V>,
    ) -> Option<V> {
        let mut tasks = self.tasks.lock().unwrap();
        let task = tasks.iter_mut().find(|t| t.id == id)?;
        if task.state == "canceled" || task.cancel.load(Relaxed) {
            if task.state != "canceled" {
                task.state = "canceled".to_owned();
                let cancel_msg = json!({
                    "kind": "message",
                    "role": "agent",
                    "messageId": random(),
                    "taskId": task.id,
                    "contextId": task.context_id,
                    "parts": [{"kind": "text", "text": "Task canceled"}],
                });
                task.status_message = cancel_msg.clone();
                task.history.push(cancel_msg);
            }
            return Some(task.to_json(None));
        }
        if matches!(task.state.as_str(), "completed" | "failed") {
            return Some(task.to_json(None));
        }
        task.state = state.to_owned();
        let agent_msg = json!({
            "kind": "message",
            "role": "agent",
            "messageId": random(),
            "taskId": task.id,
            "contextId": task.context_id,
            "parts": [{"kind": "text", "text": text}],
        });
        task.status_message = agent_msg.clone();
        task.history.push(agent_msg);
        if let Some(art) = artifact {
            task.artifacts.push(art);
        }
        Some(task.to_json(None))
    }

    fn a2a_get_task(&self, id: &str, history_limit: Option<usize>) -> Option<V> {
        let now = millis();
        let mut tasks = self.tasks.lock().unwrap();
        Self::prune_tasks(&mut tasks, now);
        tasks
            .iter()
            .find(|t| t.id == id)
            .map(|t| t.to_json(history_limit))
    }

    fn a2a_cancel_task(&self, id: &str) -> Result<V, (i64, String)> {
        let now = millis();
        let mut tasks = self.tasks.lock().unwrap();
        Self::prune_tasks(&mut tasks, now);
        let Some(task) = tasks.iter_mut().find(|t| t.id == id) else {
            return Err((-32001, format!("Task {id} not found")));
        };
        if matches!(task.state.as_str(), "completed" | "failed" | "canceled") {
            return Err((
                -32002,
                format!("Task {id} is not cancelable (state: {})", task.state),
            ));
        }
        task.cancel.store(true, Relaxed);
        task.state = "canceled".to_owned();
        let cancel_msg = json!({
            "kind": "message",
            "role": "agent",
            "messageId": random(),
            "taskId": task.id,
            "contextId": task.context_id,
            "parts": [{"kind": "text", "text": "Task canceled"}],
        });
        task.status_message = cancel_msg.clone();
        task.history.push(cancel_msg);
        Ok(task.to_json(None))
    }
}

/// Negotiate an A2A protocol version from a header or parameter string.
fn negotiate_a2a_version(requested: &str) -> R<&'static str> {
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        return Ok(A2A_VERSION);
    }
    if trimmed == "0.3" || trimmed.starts_with("0.3.") {
        return Ok("0.3");
    }
    if trimmed == "0.2" || trimmed.starts_with("0.2.") {
        return Ok("0.2");
    }
    Err(format!(
        "Unsupported A2A protocol version {trimmed:?}; supported versions: {:?}",
        A2A_VERSIONS
    ))
}

/// Build the A2A Agent Card document describing this server's capabilities.
fn a2a_agent_card(a: &dyn App, host: Option<&str>, version: &str) -> V {
    // The card names the operations this agent answers as skills, so a peer
    // reads the catalogue from the card itself.
    let mut skills: Vec<V> = catalog(a)
        .into_iter()
        .map(|entry| {
            json!({
                "id": entry["name"],
                "name": entry["name"],
                "description": entry["description"],
            })
        })
        .collect();
    skills.push(json!({
        "id": "media-operations",
        "name": "Media operations",
        "description": "Execute schema-validated local media, capture, restoration, and mastering operations.",
        "tags": ["media", "capture", "restoration", "mastering"],
    }));
    skills.push(json!({
        "id": "ai-assistance",
        "name": "Optional AI assistance",
        "description": "Answer plain-text and vision requests when an optional AI provider is configured.",
        "tags": ["text", "vision"],
    }));
    json!({
        "name": a.name(),
        "description": "Local-first disc, capture, restoration, and media mastering engine.",
        "url": host
            .map(|host| format!("http://{host}/a2a"))
            .unwrap_or_else(|| "/a2a".to_owned()),
        "version": VERSION,
        "protocolVersion": version,
        "supportedVersions": A2A_VERSIONS,
        "supportedProtocolVersions": A2A_VERSIONS,
        "capabilities": {
            "streaming": true,
            "pushNotifications": false,
            "stateTransitionHistory": true,
        },
        "defaultInputModes": ["text/plain", "application/json", "image/png", "image/jpeg"],
        "defaultOutputModes": ["text/plain", "application/json"],
        "skills": skills,
    })
}

/// Read one JSON-RPC envelope and answer it on an agent endpoint. `None`
/// means the request was a notification, which executes side effects (such as
/// ACP `session/cancel`) and carries no response payload.
fn agent_envelope(a: &dyn App, state: &ServerState, call: &V, acp: bool) -> Option<V> {
    let id = call.get("id").cloned();
    let wrap = |id: V, outcome: Result<V, (i64, String)>| match outcome {
        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
        Err((code, message)) => {
            json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
        }
    };
    if call["jsonrpc"] != "2.0" {
        return id.map(|id| {
            wrap(
                id,
                Err((
                    -32600,
                    "Invalid Request: the jsonrpc field must be \"2.0\"".into(),
                )),
            )
        });
    }
    let Some(method) = call["method"].as_str() else {
        return id.map(|id| {
            wrap(
                id,
                Err((-32600, "Invalid Request: the method field is required".into())),
            )
        });
    };
    let params = match call.get("params") {
        None => json!({}),
        Some(params) if params.is_object() => params.clone(),
        Some(_) => {
            return id.map(|id| {
                wrap(
                    id,
                    Err((
                        -32602,
                        "Invalid params: the params field must be a JSON object".into(),
                    )),
                )
            })
        }
    };
    let outcome = if acp {
        acp_method(a, state, method, &params)
    } else {
        a2a_method(a, state, method, &params)
    };
    id.map(|id| wrap(id, outcome))
}

/// The ACP method table: session control for a connected agent host.
fn acp_method(
    a: &dyn App,
    state: &ServerState,
    method: &str,
    p: &V,
) -> Result<V, (i64, String)> {
    match method {
        "initialize" => {
            let negotiated = acp_initialize_params(p).map_err(|e| (-32602, e))?;
            Ok(json!({
                "protocolVersion": negotiated,
                "supportedProtocolVersions": ACP_VERSIONS,
                "capabilities": {
                    "sessions": {"create": true, "prompt": true, "cancel": true},
                    "prompt": {"image": true, "resource": true},
                },
                "serverInfo": {"name": a.name(), "version": VERSION},
            }))
        }
        "notifications/initialized" | "notifications/cancelled" => Ok(json!({})),
        "session/new" => {
            acp_new_session_params(p).map_err(|e| (-32602, e))?;
            Ok(json!({"sessionId": state.acp_open_session()}))
        }
        "session/prompt" => acp_prompt(a, state, p),
        "session/cancel" => {
            let id = acp_cancel_params(p).map_err(|e| (-32602, e))?;
            match state.acp_cancel_session(&id) {
                true => Ok(json!({"sessionId": id, "stopReason": "cancelled"})),
                false => Err((-32602, format!("Unknown session {id}"))),
            }
        }
        _ => Err((-32601, format!("Unknown ACP method {method}"))),
    }
}

/// Check the `initialize` parameters of an ACP request and negotiate the
/// protocol version truthfully.
fn acp_initialize_params(p: &V) -> R<&'static str> {
    let Some(map) = p.as_object() else {
        return Err("Expected a JSON object".into());
    };
    let mut negotiated = ACP_VERSION;
    for (key, value) in map {
        match key.as_str() {
            "protocolVersion" => {
                let Some(ver) = value.as_str() else {
                    return Err("protocolVersion must be a string".into());
                };
                if let Some(&matched) = ACP_VERSIONS.iter().find(|&&v| v == ver) {
                    negotiated = matched;
                } else {
                    return Err(format!(
                        "Unsupported ACP protocolVersion {ver:?}; supported versions: {:?}",
                        ACP_VERSIONS
                    ));
                }
            }
            "clientCapabilities" => {
                if !value.is_object() {
                    return Err("clientCapabilities must be a JSON object".into());
                }
            }
            "clientInfo" => {
                let Some(info) = value.as_object() else {
                    return Err("clientInfo must be a JSON object".into());
                };
                for (field, item) in info {
                    match field.as_str() {
                        "name" | "version" | "title" => {
                            if !item.is_string() {
                                return Err(format!("clientInfo.{field} must be a string"));
                            }
                        }
                        other => return Err(format!("Unknown clientInfo field {other:?}")),
                    }
                }
            }
            "_meta" => {
                if !value.is_object() {
                    return Err("_meta must be a JSON object".into());
                }
            }
            other => return Err(format!("Unknown initialize field {other:?}")),
        }
    }
    Ok(negotiated)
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
            "_meta" => {
                if !value.is_object() {
                    return Err("_meta must be a JSON object".into());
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
    for (key, value) in map {
        match key.as_str() {
            "sessionId" => {}
            "_meta" => {
                if !value.is_object() {
                    return Err("_meta must be a JSON object".into());
                }
            }
            other => return Err(format!("Unknown session.cancel field {other:?}")),
        }
    }
    Ok(field(p, "sessionId")?.to_owned())
}

/// Run one ACP prompt. The session must be one this surface opened, and a
/// prompt reactivates a cancelled session while installing a live cancellation
/// token that `session/cancel` trips immediately.
fn acp_prompt(a: &dyn App, state: &ServerState, p: &V) -> Result<V, (i64, String)> {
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
                for (key, value) in obj {
                    match key.as_str() {
                        "type" | "text" => {}
                        "annotations" | "_meta" => {
                            if !value.is_object() {
                                return Err((
                                    -32602,
                                    format!("text block {key} must be a JSON object"),
                                ));
                            }
                        }
                        other => return Err((-32602, format!("Unknown text block field {other:?}"))),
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
                for (key, value) in obj {
                    match key.as_str() {
                        "type" | "data" => {}
                        "mimeType" => {
                            let Some(mime) = value.as_str().filter(|s| {
                                !s.is_empty()
                                    && s.starts_with("image/")
                                    && !s.chars().any(char::is_control)
                            }) else {
                                return Err((
                                    -32602,
                                    "image.mimeType must be a valid image/* MIME type string".into(),
                                ));
                            };
                            let _ = mime;
                        }
                        "uri" => {
                            if value.as_str().is_none_or(|s| s.is_empty() || s.chars().any(char::is_control)) {
                                return Err((-32602, "image.uri must be a non-empty string".into()));
                            }
                        }
                        "_meta" => {
                            if !value.is_object() {
                                return Err((-32602, "image._meta must be a JSON object".into()));
                            }
                        }
                        other => {
                            return Err((-32602, format!("Unknown image block field {other:?}")))
                        }
                    }
                }
                let data = obj
                    .get("data")
                    .and_then(V::as_str)
                    .filter(|data| !data.is_empty())
                    .ok_or((-32602, "An image block needs data".to_string()))?;
                let formatted = if data.starts_with("data:") {
                    data.to_owned()
                } else if let Some(mime) = obj.get("mimeType").and_then(V::as_str) {
                    format!("data:{mime};base64,{data}")
                } else {
                    data.to_owned()
                };
                image = Some(formatted);
            }
            "resource" => {
                for (key, value) in obj {
                    match key.as_str() {
                        "type" | "resource" => {}
                        "_meta" => {
                            if !value.is_object() {
                                return Err((-32602, "resource._meta must be a JSON object".into()));
                            }
                        }
                        other => {
                            return Err((-32602, format!("Unknown resource block field {other:?}")))
                        }
                    }
                }
                let resource = obj
                    .get("resource")
                    .and_then(V::as_object)
                    .ok_or((-32602, "A resource block needs a resource object".to_string()))?;
                for (rkey, rval) in resource {
                    match rkey.as_str() {
                        "uri" | "text" | "blob" | "mimeType" => {
                            if !rval.is_string() {
                                return Err((
                                    -32602,
                                    format!("resource.{rkey} must be a string"),
                                ));
                            }
                        }
                        "_meta" => {
                            if !rval.is_object() {
                                return Err((-32602, "resource._meta must be a JSON object".into()));
                            }
                        }
                        other => {
                            return Err((-32602, format!("Unknown resource field {other:?}")))
                        }
                    }
                }
                let uri = resource.get("uri").and_then(V::as_str).unwrap_or("").trim();
                let detail = resource
                    .get("text")
                    .and_then(V::as_str)
                    .unwrap_or("")
                    .trim();
                let blob = resource
                    .get("blob")
                    .and_then(V::as_str)
                    .unwrap_or("")
                    .trim();
                if uri.is_empty() && detail.is_empty() && blob.is_empty() {
                    return Err((-32602, "A resource block needs a uri, text, or blob".into()));
                }
                let note = [uri, detail]
                    .into_iter()
                    .filter(|part| !part.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                if !note.is_empty() {
                    context.push(format!("resource {note}"));
                } else {
                    context.push(format!("resource blob ({} chars)", blob.len()));
                }
            }
            other => return Err((-32602, format!("Unknown prompt block type {other:?}"))),
        }
    }
    let goal = text.join("\n\n");
    if goal.is_empty() {
        return Err((-32602, "The prompt carries no text".into()));
    }
    let Some(turn_cancel) = state.acp_begin_turn(&session) else {
        return Err((
            -32602,
            format!("Unknown session {session}. Open one with session/new first"),
        ));
    };
    let _turn_guard = AcpTurnGuard {
        state,
        session_id: session.clone(),
        token: turn_cancel.clone(),
    };
    let run = interop_run(a, &goal, &context.join("\n"), image.as_deref(), &turn_cancel);
    drop(_turn_guard);
    if turn_cancel.load(Relaxed) {
        return Ok(json!({
            "content": [],
            "stopReason": "cancelled",
        }));
    }
    let answer = run?;
    Ok(json!({
        "content": [{"type": "text", "text": answer, "stopReason": "end_turn"}],
        "stopReason": "end_turn",
    }))
}

/// The A2A method table: task exchange with another instance.
fn a2a_method(
    a: &dyn App,
    state: &ServerState,
    method: &str,
    p: &V,
) -> Result<V, (i64, String)> {
    match method {
        "agent/card" => Ok(a2a_agent_card(a, None, A2A_VERSION)),
        "ping" => Ok(json!({})),
        "message/send" => a2a_message_send(a, state, p),
        "tasks/get" => a2a_tasks_get(state, p),
        "tasks/cancel" => a2a_tasks_cancel(state, p),
        _ => Err((-32601, format!("Unknown A2A method {method}"))),
    }
}

/// Parsed and strictly validated A2A `message/send` or `message/stream` input.
struct ParsedA2aSend {
    goal: String,
    context: String,
    image: Option<String>,
    context_id: String,
    user_message: V,
}

fn parse_a2a_send_params(state: &ServerState, p: &V) -> Result<ParsedA2aSend, (i64, String)> {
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
    field(&p["message"], "messageId").map_err(|e| (-32602, e))?;
    for (key, value) in message {
        match key.as_str() {
            "role" | "messageId" | "parts" => {}
            "kind" => {
                if value.as_str() != Some("message") {
                    return Err((-32602, "message.kind must be \"message\"".into()));
                }
            }
            "contextId" => {
                if value
                    .as_str()
                    .is_none_or(|s| s.trim().is_empty() || s.chars().any(char::is_control))
                {
                    return Err((-32602, "contextId must be a non-empty string".into()));
                }
            }
            "taskId" => {
                if value
                    .as_str()
                    .is_none_or(|s| s.trim().is_empty() || s.chars().any(char::is_control))
                {
                    return Err((-32602, "taskId must be a non-empty string".into()));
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
            "metadata" => {
                if !value.is_object() {
                    return Err((-32602, "The metadata field must be a JSON object".into()));
                }
            }
            "extensions" => {
                if !value.is_object() && !value.is_array() {
                    return Err((
                        -32602,
                        "The extensions field must be a JSON object or array".into(),
                    ));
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
    let mut image = None;
    for (i, part) in parts.iter().enumerate() {
        let obj = part
            .as_object()
            .ok_or((-32602, format!("Message part {i} must be a JSON object")))?;
        let kind = obj
            .get("kind")
            .and_then(V::as_str)
            .ok_or((-32602, format!("Message part {i} needs a kind")))?;
        if let Some(meta) = obj.get("metadata") {
            if !meta.is_object() {
                return Err((-32602, format!("Message part {i} metadata must be a JSON object")));
            }
        }
        match kind {
            "text" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "kind" | "text" | "metadata") {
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
                    if !matches!(key.as_str(), "kind" | "file" | "metadata") {
                        return Err((-32602, format!("Unknown file part field {key:?}")));
                    }
                }
                let file = obj
                    .get("file")
                    .and_then(V::as_object)
                    .ok_or((-32602, "A file part needs a file object".to_string()))?;
                for (fkey, fval) in file {
                    if !matches!(fkey.as_str(), "uri" | "bytes" | "name" | "mimeType") {
                        return Err((-32602, format!("Unknown file field {fkey:?}")));
                    }
                    if !fval.is_string() {
                        return Err((-32602, format!("file.{fkey} must be a string")));
                    }
                }
                let name = file.get("name").and_then(V::as_str).unwrap_or("").trim();
                let uri = file.get("uri").and_then(V::as_str).unwrap_or("").trim();
                let bytes = file.get("bytes").and_then(V::as_str).unwrap_or("").trim();
                let mime = file.get("mimeType").and_then(V::as_str).unwrap_or("").trim();
                if name.is_empty() && uri.is_empty() && bytes.is_empty() {
                    return Err((-32602, "A file part needs a name, uri, or inline bytes".into()));
                }
                if !bytes.is_empty() {
                    let decoded = B64
                        .decode(bytes)
                        .map_err(|_| (-32602, "file.bytes must be valid base64".to_string()))?;
                    if mime.starts_with("image/") {
                        image = Some(format!("data:{mime};base64,{bytes}"));
                    } else if mime.starts_with("text/") || mime == "application/json" {
                        let label = if !name.is_empty() {
                            name
                        } else if !uri.is_empty() {
                            uri
                        } else {
                            mime
                        };
                        let preview = String::from_utf8_lossy(&decoded[..decoded.len().min(4096)]);
                        context.push(format!("file {label}: {preview}"));
                    } else {
                        let label = if !name.is_empty() {
                            name
                        } else if !uri.is_empty() {
                            uri
                        } else if !mime.is_empty() {
                            mime
                        } else {
                            "inline"
                        };
                        context.push(format!("file {label} ({} bytes)", decoded.len()));
                    }
                } else {
                    context.push(format!(
                        "file {}",
                        if name.is_empty() { uri } else { name }
                    ));
                }
            }
            "data" => {
                for key in obj.keys() {
                    if !matches!(key.as_str(), "kind" | "data" | "metadata") {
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
    let explicit_context = message
        .get("contextId")
        .and_then(V::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let task_ref = message
        .get("taskId")
        .and_then(V::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let context_id = explicit_context
        .map(String::from)
        .or_else(|| task_ref.and_then(|tid| state.a2a_context_for_task(tid)))
        .or_else(|| task_ref.map(String::from))
        .unwrap_or_else(random);
    Ok(ParsedA2aSend {
        goal,
        context: context.join("\n"),
        image,
        context_id,
        user_message: p["message"].clone(),
    })
}

/// Run one A2A task exchange. The message is validated strictly; its text
/// parts carry the task and the product's engine executes it. Completed and
/// in-flight tasks are retained in bounded per-server storage for `tasks/get`
/// and `tasks/cancel`.
fn a2a_message_send(a: &dyn App, state: &ServerState, p: &V) -> Result<V, (i64, String)> {
    let parsed = parse_a2a_send_params(state, p)?;
    let task_id = random();
    let cancel = state.a2a_insert_working(
        task_id.clone(),
        parsed.context_id.clone(),
        parsed.user_message,
    );
    match interop_run(a, &parsed.goal, &parsed.context, parsed.image.as_deref(), &cancel) {
        Ok(answer) => {
            let artifact = json!({
                "artifactId": random(),
                "parts": [{"kind": "text", "text": answer}],
            });
            let task = state
                .a2a_finish_task(&task_id, "completed", &answer, Some(artifact))
                .unwrap_or_else(|| {
                    let final_state = if cancel.load(Relaxed) {
                        "canceled"
                    } else {
                        "completed"
                    };
                    json!({"kind":"task","id":task_id,"contextId":parsed.context_id,"status":{"state":final_state},"artifacts":[]})
                });
            Ok(task)
        }
        Err((code, message)) => {
            let finalized = state.a2a_finish_task(&task_id, "failed", &message, None);
            if let Some(task) = finalized {
                if task["status"]["state"] == "canceled" {
                    return Ok(task);
                }
            } else if cancel.load(Relaxed) {
                return Ok(json!({"kind":"task","id":task_id,"contextId":parsed.context_id,"status":{"state":"canceled"},"artifacts":[]}));
            }
            Err((code, message))
        }
    }
}

fn a2a_tasks_get(state: &ServerState, p: &V) -> Result<V, (i64, String)> {
    let map = p
        .as_object()
        .ok_or((-32602, "Expected a JSON object".to_string()))?;
    let mut history_limit = None;
    for (key, value) in map {
        match key.as_str() {
            "id" => {}
            "historyLength" => {
                let Some(n) = value.as_u64() else {
                    return Err((-32602, "historyLength must be a non-negative integer".into()));
                };
                history_limit = Some(n as usize);
            }
            "metadata" => {
                if !value.is_object() {
                    return Err((-32602, "metadata must be a JSON object".into()));
                }
            }
            other => return Err((-32602, format!("Unknown tasks/get field {other:?}"))),
        }
    }
    let id = field(p, "id").map_err(|e| (-32602, e))?;
    state
        .a2a_get_task(id, history_limit)
        .ok_or((-32001, format!("Task {id} not found")))
}

fn a2a_tasks_cancel(state: &ServerState, p: &V) -> Result<V, (i64, String)> {
    let map = p
        .as_object()
        .ok_or((-32602, "Expected a JSON object".to_string()))?;
    for (key, value) in map {
        match key.as_str() {
            "id" => {}
            "metadata" => {
                if !value.is_object() {
                    return Err((-32602, "metadata must be a JSON object".into()));
                }
            }
            other => return Err((-32602, format!("Unknown tasks/cancel field {other:?}"))),
        }
    }
    let id = field(p, "id").map_err(|e| (-32602, e))?;
    state.a2a_cancel_task(id)
}

thread_local! {
    static OPERATION_STOP: std::cell::RefCell<Option<Arc<AtomicBool>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn operation_token() -> Option<Arc<AtomicBool>> {
    OPERATION_STOP.with(|slot| slot.borrow().clone())
}

pub(crate) fn operation_cancelled() -> bool {
    OPERATION_STOP.with(|slot| slot.borrow().as_ref().is_some_and(|stop| stop.load(Relaxed)))
}

// The token follows only this synchronous dispatch. Never leak cancellation
// to a later request on the same server thread, including after unwinding.
pub(crate) fn with_operation_token<T>(token: &Arc<AtomicBool>, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OPERATION_STOP.with(|slot| slot.replace(self.0.take()));
        }
    }
    let _restore = Restore(OPERATION_STOP.with(|slot| slot.replace(Some(token.clone()))));
    run()
}

/// Run one interop task on the product's engine.
///
/// The text is either a structured operation command, which the product's
/// own catalog validates and the deterministic engine executes, or a
/// plain-text goal, which the configured AI provider answers. Attachments
/// travel with the AI path only: a structured command carries JSON.
fn interop_run(
    a: &dyn App,
    text: &str,
    context: &str,
    image: Option<&str>,
    cancel: &Arc<AtomicBool>,
) -> Result<String, (i64, String)> {
    if cancel.load(Relaxed) {
        return Err((-32603, "Cancelled".into()));
    }
    let goal = text.trim();
    if goal.starts_with('{') {
        check_no_duplicate_keys(goal.as_bytes()).map_err(|e| (-32602, e))?;
    }
    if let Ok(value) = serde_json::from_str::<V>(goal) {
        if let Some(map) = value.as_object() {
            if let Some(op_val) = map.get("operation") {
                let Some(operation) = op_val.as_str().filter(|s| !s.is_empty()) else {
                    return Err((
                        -32602,
                        "The operation field of a command must be a non-empty string".into(),
                    ));
                };
                for key in map.keys() {
                    if !matches!(key.as_str(), "operation" | "arguments") {
                        return Err((
                            -32602,
                            format!("Unknown operation command field {key:?}"),
                        ));
                    }
                }
                if image.is_some() || !context.is_empty() {
                    return Err((
                        -32602,
                        "A structured operation command carries JSON only; attachments are answered by the AI path"
                            .into(),
                    ));
                }
                let arguments = map.get("arguments").cloned().unwrap_or_else(|| json!({}));
                if !arguments.is_object() {
                    return Err((
                        -32602,
                        "The arguments of an operation command must be a JSON object".into(),
                    ));
                }
                return with_operation_token(cancel, || command_checked(a, operation, &arguments))
                    .map(|result| result.to_string());
            }
            if goal.starts_with('{') {
                return Err((
                    -32602,
                    "A JSON command carries {\"operation\": name, \"arguments\": {...}}".into(),
                ));
            }
        }
    }
    a.ai_answer_cancellable(goal, context, image, cancel)
        .map_err(|e| (-32603, e))
}

fn reply(s: &mut TcpStream, status: &str, h: &str, b: &[u8]) -> R<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n{h}\r\n",
        b.len()
    );
    let mut frame = Vec::with_capacity(header.len() + b.len());
    frame.extend_from_slice(header.as_bytes());
    frame.extend_from_slice(b);
    s.write_all(&frame).s()?;
    let _ = s.flush();
    // RFC 7230 §6.6 graceful teardown: send FIN first and wait briefly for the
    // peer to drain and close before closesocket(), avoiding Windows loopback
    // WSAECONNRESET (10054) races under concurrent RPC traffic.
    let _ = s.shutdown(std::net::Shutdown::Write);
    let _ = s.set_read_timeout(Some(Duration::from_millis(50)));
    let mut drain = [0u8; 64];
    while matches!(s.read(&mut drain), Ok(n) if n > 0) {}
    Ok(())
}
type Subs = Mutex<std::collections::HashSet<String>>;

// A library scan or a folder of NFO documents may exceed a transfer chunk.
// Grow only as bytes arrive. Never allocate from a peer's length alone.
fn read_rpc_bytes(mut reader: impl Read, prefix: &[u8]) -> R<Vec<u8>> {
    let mut budget = disc_library::parse_budget::ParseBudget::system();
    let mut bytes = Vec::new();
    budget.reserve(&mut bytes, prefix.len())?;
    bytes.extend_from_slice(prefix);
    let mut buffer = [0u8; 16384];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => return Ok(bytes),
            Ok(n) => {
                budget.reserve(&mut bytes, n)?;
                bytes.extend_from_slice(&buffer[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// Whether an endpoint is served right now.
///
/// The app's own switch and the live listener mask must both have the endpoint
/// on, so a route stops answering the moment either side switches it off.
fn endpoint_served(a: &dyn App, endpoints: &AtomicU8, slot: usize) -> bool {
    a.endpoints()[slot] && endpoint_flags(endpoints.load(Relaxed))[slot]
}
fn serve(
    mut s: TcpStream,
    a: &dyn App,
    key: &str,
    live: &AtomicBool,
    subscriptions: &Subs,
    state: &ServerState,
    endpoints: &AtomicU8,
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
    if endpoints.load(Relaxed) == ENDPOINT_STUDIO {
        if !addr.ip().is_loopback() || !s.peer_addr().s()?.ip().is_loopback()
            || req.path != Some("/studio")
        {
            return reply(&mut s, "403 Forbidden", "", b"Local Studio control only");
        }
        let nonce = get("Sec-WebSocket-Key");
        if req.method != Some("GET") || req.version != Some(1)
            || !get("Upgrade").eq_ignore_ascii_case("websocket")
            || !get("Connection").split(',').any(|t| t.trim().eq_ignore_ascii_case("upgrade"))
            || get("Sec-WebSocket-Version") != "13"
            || !B64.decode(nonce).is_ok_and(|bytes| bytes.len() == 16)
            || !matches!(get("Content-Length"), "" | "0") || !get("Transfer-Encoding").is_empty()
            || ["Host", "Authorization", "Sec-WebSocket-Key", "Sec-WebSocket-Version", "Upgrade"]
                .iter().any(|k| req.headers.iter().filter(|h| h.name.eq_ignore_ascii_case(k)).count() != 1)
            || req.headers.iter().any(|h| h.name.eq_ignore_ascii_case("Origin"))
        {
            return reply(&mut s, "400 Bad Request", "Sec-WebSocket-Version: 13\r\n", b"Invalid WebSocket upgrade");
        }
        return a.studio_socket(s, nonce, &data[start..], live);
    }
    let len = get("Content-Length").parse::<usize>().unwrap_or(0);
    let rpc_body = matches!(
        req.path,
        Some("/mcp" | "/acp" | "/a2a" | "/stream/actor_director_tag_search")
    ) && req.method == Some("POST");
    if (!rpc_body && len > 6 * 1024 * 1024) || !get("Transfer-Encoding").is_empty() {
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
    let have = len.min(data.len() - start);
    let b = if rpc_body {
        if disc_library::parse_budget::ParseBudget::system().check(len).is_err() {
            return reply(&mut s, "413 Payload Too Large", "", b"Request exceeds available memory");
        }
        let body = read_rpc_bytes((&mut s).take((len - have) as u64), &data[start..start + have])?;
        if body.len() != len {
            return Err("Incomplete request body".into());
        }
        body
    } else {
        let mut body = vec![0; len];
        body[..have].copy_from_slice(&data[start..start + have]);
        s.read_exact(&mut body[have..]).s()?;
        body
    };
    if !live.load(Relaxed) {
        return Err("Listener disabled".into());
    }
    let path = req.path.unwrap_or("");
    let method = req.method.unwrap_or("");
    let json = "Content-Type: application/json\r\n";
    if path == "/.well-known/agent-card.json" || path == "/.well-known/agent.json" {
        if method != "GET" {
            return reply(&mut s, "405 Method Not Allowed", "Allow: GET\r\n", b"");
        }
        if !endpoint_served(a, endpoints, 2) {
            return reply(
                &mut s,
                "404 Not Found",
                json,
                br#"{"error":"The A2A endpoint is switched off"}"#,
            );
        }
        let requested_ver = {
            let v = get("A2A-Version");
            if v.is_empty() { get("X-A2A-Version") } else { v }
        };
        let negotiated = match negotiate_a2a_version(requested_ver) {
            Ok(v) => v,
            Err(msg) => {
                let body = json!({"error": msg});
                return reply(&mut s, "400 Bad Request", json, body.to_string().as_bytes());
            }
        };
        let host_hdr = get("host");
        let card = a2a_agent_card(a, Some(host_hdr), negotiated);
        let extra = format!("{json}A2A-Version: {negotiated}\r\n");
        return reply(&mut s, "200 OK", &extra, card.to_string().as_bytes());
    }
    if path == "/mcp" {
        if !endpoint_served(a, endpoints, 0) {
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
            while live.load(Relaxed) && endpoint_served(a, endpoints, 0) {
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
        let accept = get("accept");
        if accept.contains("text/event-stream")
            && !accept.contains("application/json")
            && call["jsonrpc"] == "2.0"
        {
            let stream_target = if call["method"] == "tools/call"
                && call["params"]["name"] == "actor_director_tag_search"
            {
                Some((
                    true,
                    call["params"]
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| json!({})),
                ))
            } else if call["method"] == "actor_director_tag_search" {
                Some((
                    false,
                    call.get("params").cloned().unwrap_or_else(|| json!({})),
                ))
            } else {
                None
            };
            if let Some((is_tool_call, args)) = stream_target {
                let id = call.get("id").cloned().unwrap_or(V::Null);
                let inflight = state.mcp_begin_request(&id);
                write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n"
                )
                .s()?;
                let outcome = command_streaming_with_cancel(
                    a,
                    "actor_director_tag_search",
                    &args,
                    inflight.flag(),
                    &mut |event| {
                        let note = json!({
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": event,
                        });
                        write!(s, "event: message\ndata: {note}\n\n").s()?;
                        s.flush().s()?;
                        Ok(())
                    },
                );
                let final_msg = match outcome {
                    Ok(result) if is_tool_call => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{"type": "text", "text": result.to_string()}],
                            "structuredContent": result,
                            "isError": false
                        }
                    }),
                    Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                    Err((_, message)) if is_tool_call => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{"type": "text", "text": message}],
                            "isError": true
                        }
                    }),
                    Err((code, message)) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": {"code": code, "message": message}
                    }),
                };
                write!(s, "event: message\ndata: {final_msg}\n\n").s()?;
                s.flush().s()?;
                return Ok(());
            }
        }
        return match rpc_with_state(a, Some(state), &call) {
            None => reply(&mut s, "202 Accepted", "", b""),
            Some(x) => reply(&mut s, "200 OK", &reply_headers, x.to_string().as_bytes()),
        };
    }
    if path == "/stream/actor_director_tag_search" {
        if !endpoint_served(a, endpoints, 0) {
            return reply(
                &mut s,
                "404 Not Found",
                json,
                br#"{"error":"The MCP endpoint is switched off"}"#,
            );
        }
        if method != "POST" {
            return reply(&mut s, "405 Method Not Allowed", "Allow: POST\r\n", b"");
        }
        let params = match serde_json::from_slice::<V>(&b) {
            Ok(x) => x,
            Err(_) => {
                return reply(
                    &mut s,
                    "400 Bad Request",
                    json,
                    br#"{"error":"Invalid JSON request body"}"#,
                )
            }
        };
        if let Err(dup_err) = check_no_duplicate_keys(&b) {
            return reply(
                &mut s,
                "400 Bad Request",
                json,
                json!({"error": dup_err}).to_string().as_bytes(),
            );
        }
        let sse = get("accept").contains("text/event-stream");
        let cancel = AtomicBool::new(false);
        let content_type = if sse {
            "text/event-stream"
        } else {
            "application/x-ndjson"
        };
        let mut started = false;
        let run = command_streaming_with_cancel(
            a,
            "actor_director_tag_search",
            &params,
            &cancel,
            &mut |event| {
                if !started {
                    write!(
                        s,
                        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n"
                    )
                    .s()?;
                    started = true;
                }
                if sse {
                    let ev_name = event["event"].as_str().unwrap_or("message");
                    write!(s, "event: {ev_name}\ndata: {event}\n\n").s()?;
                } else {
                    writeln!(s, "{event}").s()?;
                }
                s.flush().s()?;
                Ok(())
            },
        );
        if let Err((_, message)) = run {
            if !started {
                return reply(
                    &mut s,
                    "400 Bad Request",
                    json,
                    json!({"error": message}).to_string().as_bytes(),
                );
            }
            let err_event = json!({"event": "error", "error": message});
            if sse {
                let _ = write!(s, "event: error\ndata: {err_event}\n\n");
            } else {
                let _ = writeln!(s, "{err_event}");
            }
            let _ = s.flush();
        }
        return Ok(());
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
        if !endpoint_served(a, endpoints, slot) {
            let id = call.get("id").cloned().unwrap_or(V::Null);
            let body = json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":format!("The {name} endpoint is switched off")}});
            return reply(&mut s, "200 OK", json, body.to_string().as_bytes());
        }
        if let Err(dup_err) = check_no_duplicate_keys(&b) {
            let id = call.get("id").cloned().unwrap_or(V::Null);
            let body = json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":dup_err}});
            return reply(&mut s, "200 OK", json, body.to_string().as_bytes());
        }
        let mut resp_headers = json.to_string();
        if !acp {
            let requested_ver = {
                let v = get("A2A-Version");
                if v.is_empty() { get("X-A2A-Version") } else { v }
            };
            let negotiated = match negotiate_a2a_version(requested_ver) {
                Ok(v) => v,
                Err(msg) => {
                    let id = call.get("id").cloned().unwrap_or(V::Null);
                    let body = json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":msg}});
                    return reply(&mut s, "400 Bad Request", json, body.to_string().as_bytes());
                }
            };
            resp_headers.push_str(&format!("A2A-Version: {negotiated}\r\n"));
            if call["jsonrpc"] == "2.0" && call["method"] == "message/stream" {
                let id = call.get("id").cloned().unwrap_or(V::Null);
                let empty = json!({});
                let params = match call.get("params") {
                    None => &empty,
                    Some(p) if p.is_object() => p,
                    Some(_) => {
                        let body = json!({"jsonrpc":"2.0","id":id,"error":{"code":-32602,"message":"Invalid params: the params field must be a JSON object"}});
                        return reply(&mut s, "200 OK", &resp_headers, body.to_string().as_bytes());
                    }
                };
                let parsed = match parse_a2a_send_params(state, params) {
                    Ok(parsed) => parsed,
                    Err((code, message)) => {
                        let body = json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}});
                        return reply(&mut s, "200 OK", &resp_headers, body.to_string().as_bytes());
                    }
                };
                let task_id = random();
                let cancel = state.a2a_insert_working(
                    task_id.clone(),
                    parsed.context_id.clone(),
                    parsed.user_message,
                );
                write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-store\r\nA2A-Version: {negotiated}\r\n\r\n"
                )
                .s()?;
                let working_evt = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "kind": "status-update",
                        "taskId": task_id,
                        "contextId": parsed.context_id,
                        "status": {"state": "working"},
                        "final": false,
                    }
                });
                write!(s, "data: {working_evt}\n\n").s()?;
                let _ = s.flush();
                match interop_run(a, &parsed.goal, &parsed.context, parsed.image.as_deref(), &cancel) {
                    Ok(answer) => {
                        let artifact = json!({
                            "artifactId": random(),
                            "parts": [{"kind": "text", "text": answer}],
                        });
                        let finalized = state.a2a_finish_task(
                            &task_id,
                            "completed",
                            &answer,
                            Some(artifact.clone()),
                        );
                        let was_canceled = finalized
                            .as_ref()
                            .is_some_and(|t| t["status"]["state"] == "canceled")
                            || cancel.load(Relaxed);
                        if was_canceled {
                            let cancel_evt = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "kind": "status-update",
                                    "taskId": task_id,
                                    "contextId": parsed.context_id,
                                    "status": {"state": "canceled"},
                                    "final": true,
                                }
                            });
                            write!(s, "data: {cancel_evt}\n\n").s()?;
                        } else {
                            let art_evt = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "kind": "artifact-update",
                                    "taskId": task_id,
                                    "contextId": parsed.context_id,
                                    "artifact": artifact,
                                }
                            });
                            write!(s, "data: {art_evt}\n\n").s()?;
                            let done_evt = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "kind": "status-update",
                                    "taskId": task_id,
                                    "contextId": parsed.context_id,
                                    "status": {
                                        "state": "completed",
                                        "message": {
                                            "kind": "message",
                                            "role": "agent",
                                            "messageId": random(),
                                            "taskId": task_id,
                                            "contextId": parsed.context_id,
                                            "parts": [{"kind": "text", "text": answer}],
                                        }
                                    },
                                    "final": true,
                                }
                            });
                            write!(s, "data: {done_evt}\n\n").s()?;
                        }
                    }
                    Err((code, message)) => {
                        let finalized = state.a2a_finish_task(&task_id, "failed", &message, None);
                        let was_canceled = finalized
                            .as_ref()
                            .is_some_and(|t| t["status"]["state"] == "canceled")
                            || cancel.load(Relaxed);
                        if was_canceled {
                            let cancel_evt = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "kind": "status-update",
                                    "taskId": task_id,
                                    "contextId": parsed.context_id,
                                    "status": {"state": "canceled"},
                                    "final": true,
                                }
                            });
                            write!(s, "data: {cancel_evt}\n\n").s()?;
                        } else {
                            let err_evt = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "error": {"code": code, "message": message},
                            });
                            write!(s, "data: {err_evt}\n\n").s()?;
                        }
                    }
                }
                return Ok(());
            }
        }
        return match agent_envelope(a, state, &call, acp) {
            None => reply(&mut s, "202 Accepted", "", b""),
            Some(x) => reply(&mut s, "200 OK", &resp_headers, x.to_string().as_bytes()),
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
    state: Arc<ServerState>,
    threads: Vec<thread::JoinHandle<()>>,
    mdns: Option<mdns_sd::ServiceDaemon>,
    fullname: String,
    port: u16,
    /// Live per-endpoint mask shared with the owner, so the served routes can
    /// be switched on and off without rebinding the socket.
    endpoints: Arc<AtomicU8>,
    /// The mDNS announcement this listener keeps, so the advertised endpoint
    /// paths can be refreshed when the endpoint set changes.
    announcement: Option<Announcement>,
}
/// The mDNS announcement a running listener keeps.
#[derive(Clone)]
struct Announcement {
    title: String,
    addr: String,
    role: String,
}
impl Server {
    pub fn port(&self) -> u16 {
        self.port
    }
    /// Refresh the mDNS announcement so the advertised endpoint paths match the
    /// endpoints this listener now serves.
    pub fn reannounce(&mut self) {
        let Some(announce) = self.announcement.clone() else {
            return;
        };
        let Some(daemon) = self.mdns.as_ref() else {
            return;
        };
        let on = endpoint_flags(self.endpoints.load(Relaxed));
        let Ok(info) = service_info(
            &announce.title,
            &announce.addr,
            self.port,
            &announce.role,
            on,
        ) else {
            return;
        };
        let _ = daemon.unregister(&self.fullname);
        self.fullname = info.get_fullname().to_owned();
        let _ = daemon.register(info);
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.live.store(false, Relaxed);
        self.state.mcp_cancel_all();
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
/// The mDNS service record a listener advertises for the endpoints it serves.
///
/// The record carries the primary endpoint path and the full list of served
/// paths, so a peer that discovers the service learns every route the
/// listener answers.
fn service_info(
    title: &str,
    addr: &str,
    port: u16,
    role: &str,
    on: [bool; 3],
) -> R<mdns_sd::ServiceInfo> {
    let mut enabled_paths = Vec::new();
    if on[0] {
        enabled_paths.push("/mcp");
    }
    if on[1] {
        enabled_paths.push("/acp");
    }
    if on[2] {
        enabled_paths.push("/a2a");
    }
    let primary_path = enabled_paths.first().copied().unwrap_or("/");
    let joined_paths = enabled_paths.join(",");
    mdns_sd::ServiceInfo::new(
        DNS,
        title,
        &format!("{title}.local."),
        addr,
        port,
        &[
            ("path", primary_path),
            ("paths", joined_paths.as_str()),
            ("role", role),
            ("auth", "bearer"),
            ("tailnet", addr),
        ][..],
    )
    .s()
}
pub fn listen(
    a: Arc<dyn App>,
    key: &str,
    port: u16,
    ip: Option<Ipv4Addr>,
    announce: bool,
) -> R<Server> {
    let endpoints = Arc::new(AtomicU8::new(endpoint_mask(a.endpoints())));
    listen_with_endpoints(a, key, port, ip, announce, endpoints)
}
/// Start the listener with a live endpoint mask the owner can change while the
/// socket stays bound.
pub fn listen_with_endpoints(
    a: Arc<dyn App>,
    key: &str,
    port: u16,
    ip: Option<Ipv4Addr>,
    announce: bool,
    endpoints: Arc<AtomicU8>,
) -> R<Server> {
    let live = Arc::new(AtomicBool::new(true));
    let server_state = Arc::new(ServerState::default());
    if endpoints.load(Relaxed) == ENDPOINT_STUDIO {
        if ip.is_some() || announce || key.is_empty() {
            return Err("Studio control requires a private key and a loopback listener".into());
        }
    } else {
        let _ = ENGINE.set(a.clone());
    }
    let mut server = Server {
        live: live.clone(),
        state: server_state.clone(),
        threads: vec![],
        mdns: None,
        fullname: String::new(),
        port,
        endpoints: endpoints.clone(),
        announcement: None,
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
    disc_os_ffi::fs::ensure_system_env();
    let mut bound_port = port;
    for host in addresses {
        let sock = TcpListener::bind((host, bound_port)).s()?;
        if bound_port == 0 {
            bound_port = sock.local_addr().s()?.port();
        }
        sock.set_nonblocking(true).s()?;
        let subs = subs.clone();
        let state = server_state.clone();
        let a = a.clone();
        let running = live.clone();
        let token = key.to_owned();
        let count = count.clone();
        let endpoints = endpoints.clone();
        server.threads.push(thread::spawn(move || {
            while running.load(Relaxed) {
                match sock.accept() {
                    Ok((mut s, _)) => {
                        let limit = if endpoints.load(Relaxed) == ENDPOINT_STUDIO {
                            a.studio_connection_limit()
                        } else {
                            Some(24)
                        };
                        if limit.is_some_and(|max| count.load(Relaxed) >= max) {
                            // A busy peer must not occupy the accept loop while
                            // draining its request or waiting for a response.
                            let _ = s.set_nonblocking(true);
                            let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
                            continue;
                        }
                        let subscribed = subs.clone();
                        let st = state.clone();
                        struct Connection(Arc<AtomicUsize>);
                        impl Drop for Connection {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Relaxed);
                            }
                        }
                        count.fetch_add(1, Relaxed);
                        let connection = Connection(count.clone());
                        let a = a.clone();
                        let k = token.clone();
                        let l = running.clone();
                        let e = endpoints.clone();
                        if let Err(error) = thread::Builder::new().spawn(move || {
                            let _connection = connection;
                            if let Err(e) = serve(s, a.as_ref(), &k, &l, &subscribed, &st, &e) {
                                eprintln!("Serve connection closed: {e}")
                            }
                        }) {
                            eprintln!("Could not start connection: {error}");
                        }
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
        let on = endpoint_flags(endpoints.load(Relaxed));
        let info = service_info(&title, &addr, bound_port, a.name(), on)?;
        server.fullname = info.get_fullname().to_owned();
        daemon.register(info).s()?;
        server.mdns = Some(daemon);
        server.announcement = Some(Announcement {
            title,
            addr,
            role: a.name().to_owned(),
        });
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
                let path = v.get_property_val_str("path").unwrap_or("/mcp");
                let entry = json!({"role":v.get_property_val_str("role"),"url":format!("http://{ip}:{}{path}",v.get_port()),"trusted":false});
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
        let mut v = if matches!(path, "/mcp" | "/acp" | "/a2a") {
            read_rpc_bytes(s, &[])?
        } else {
            let mut bytes = Vec::new();
            s.take(8 * 1024 * 1024).read_to_end(&mut bytes).s()?;
            bytes
        };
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
        v.drain(..off);
        Ok(v)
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
    fn secret_migrates_a_legacy_renamed_state_file_once() {
        let root = std::env::temp_dir().join(format!("net-migrate-{}", random()));
        fs::create_dir(&root).unwrap();
        let legacy = root.join("harness-v2.key");
        let current = root.join("harness.key");
        let key = random();
        fs::write(&legacy, &key).unwrap();
        assert_eq!(secret(&current).unwrap(), key);
        assert!(current.exists());
        assert!(!legacy.exists());
        // Second use keeps the migrated file and never recreates the legacy name.
        assert_eq!(secret(&current).unwrap(), key);
        assert!(!legacy.exists());
        fs::remove_dir_all(root).unwrap();
    }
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
        let state = ServerState::default();
        let envelope = |method: &str, params: V| {
            agent_envelope(
                &app,
                &state,
                &json!({"jsonrpc":"2.0","id":7,"method":method,"params":params}),
                true,
            )
        };
        let hello = envelope(
            "initialize",
            json!({
                "protocolVersion": "1",
                "clientCapabilities": {"fs": {"readTextFile": true}},
                "clientInfo": {"name": "host", "version": "1"}
            }),
        )
        .unwrap();
        assert_eq!(hello["id"], json!(7));
        assert_eq!(hello["result"]["protocolVersion"], ACP_VERSION);
        assert_eq!(hello["result"]["supportedProtocolVersions"], json!(["1"]));
        assert_eq!(hello["result"]["serverInfo"]["name"], "test");
        assert_eq!(hello["result"]["capabilities"]["sessions"]["create"], true);
        assert_eq!(hello["result"]["capabilities"]["prompt"]["image"], true);
        let bad = envelope("initialize", json!({"protocolVersion": 1})).unwrap();
        assert_eq!(bad["error"]["code"], -32602);
        let unsupported_ver = envelope("initialize", json!({"protocolVersion": "999"})).unwrap();
        assert_eq!(unsupported_ver["error"]["code"], -32602);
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
        // Unknown top-level keys on structured operation commands must be rejected with -32602.
        let bogus_key = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":"{\"operation\":\"get_capabilities\",\"args\":{\"bogus\":1}}"}]}),
        )
        .unwrap();
        assert_eq!(bogus_key["error"]["code"], -32602);
        // Schema validation errors inside structured operations must return -32602 (not -32603).
        let bad_args = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":"{\"operation\":\"begin_upload\",\"arguments\":{\"size\":-1}}"}]}),
        )
        .unwrap();
        assert_eq!(bad_args["error"]["code"], -32602);
        // Non-string image.mimeType and unknown resource fields must be rejected with -32602.
        let bad_mime = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":"describe"},{"type":"image","data":"AAAA","mimeType":123}]}),
        )
        .unwrap();
        assert_eq!(bad_mime["error"]["code"], -32602);
        let bad_resource = envelope(
            "session/prompt",
            json!({"sessionId": id, "prompt":[{"type":"text","text":"describe"},{"type":"resource","resource":{"uri":"file:///x","extra":1}}]}),
        )
        .unwrap();
        assert_eq!(bad_resource["error"]["code"], -32602);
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
        // Spec-compliant JSON-RPC notification (no id) must execute cancellation and return None.
        let cancel_notif = agent_envelope(
            &app,
            &state,
            &json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId": id}}),
            true,
        );
        assert!(cancel_notif.is_none());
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
            &state,
            &json!({"jsonrpc":"2.0","method":"session/new","params":{}}),
            true,
        );
        assert!(notification.is_none());
        let version = agent_envelope(&app, &state, &json!({"jsonrpc":"1.0","id":1,"method":"initialize"}), true).unwrap();
        assert_eq!(version["error"]["code"], -32600);
        let params = agent_envelope(&app, &state, &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":5}), true).unwrap();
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
        let state = ServerState::default();
        let send = |message: V| {
            agent_envelope(
                &app,
                &state,
                &json!({"jsonrpc":"2.0","id":3,"method":"message/send","params":{"message":message}}),
                false,
            )
            .unwrap()
        };
        let structured = json!({"operation":"get_capabilities"});
        let task = send(json!({
            "kind": "message",
            "role": "user",
            "messageId": "m-1",
            "contextId": "ctx-spec",
            "parts": [{"kind": "text", "text": structured.to_string(), "metadata": {"source": "test"}}]
        }));
        assert_eq!(task["result"]["kind"], "task");
        assert_eq!(task["result"]["status"]["state"], "completed");
        assert_eq!(task["result"]["status"]["message"]["role"], "agent");
        let task_id = task["result"]["id"].as_str().unwrap().to_owned();
        assert!(!task_id.is_empty());
        assert_eq!(task["result"]["contextId"], "ctx-spec");
        let text = task["result"]["artifacts"][0]["parts"][0]["text"]
            .as_str()
            .unwrap();
        let answer: V = serde_json::from_str(text).unwrap();
        assert_eq!(answer["server"], "test");
        // tasks/get returns the stored completed task; tasks/cancel refuses already-completed task with -32002.
        let fetched = agent_envelope(
            &app,
            &state,
            &json!({"jsonrpc":"2.0","id":4,"method":"tasks/get","params":{"id": task_id, "historyLength": 1}}),
            false,
        )
        .unwrap();
        assert_eq!(fetched["result"]["id"], task_id);
        assert_eq!(fetched["result"]["history"].as_array().unwrap().len(), 1);
        let cancel_done = agent_envelope(
            &app,
            &state,
            &json!({"jsonrpc":"2.0","id":5,"method":"tasks/cancel","params":{"id": task_id}}),
            false,
        )
        .unwrap();
        assert_eq!(cancel_done["error"]["code"], -32002);
        let missing_task = agent_envelope(
            &app,
            &state,
            &json!({"jsonrpc":"2.0","id":6,"method":"tasks/get","params":{"id": "does-not-exist"}}),
            false,
        )
        .unwrap();
        assert_eq!(missing_task["error"]["code"], -32001);
        let follow = send(json!({"role":"user","messageId":"m-2","taskId":"ctx-9","parts":[{"kind":"text","text":structured.to_string()}]}));
        assert_eq!(follow["result"]["contextId"], "ctx-9");
        let attached = send(json!({"role":"user","messageId":"m-3","parts":[
            {"kind":"text","text":structured.to_string()},
            {"kind":"data","data":{"size":4}}]}));
        assert_eq!(attached["error"]["code"], -32602);
        // Inline file.bytes without name/uri is accepted (fails at AI path with -32603, not -32602); invalid base64 fails -32602.
        let inline_file = send(json!({"role":"user","messageId":"m-4","parts":[
            {"kind":"text","text":"inspect"},
            {"kind":"file","file":{"bytes": B64.encode(b"hello"), "mimeType": "text/plain"}}]}));
        assert_eq!(inline_file["error"]["code"], -32603);
        let bad_b64 = send(json!({"role":"user","messageId":"m-5","parts":[
            {"kind":"text","text":"inspect"},
            {"kind":"file","file":{"bytes": "!!!not-base64!!!", "mimeType": "image/png"}}]}));
        assert_eq!(bad_b64["error"]["code"], -32602);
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
            &state,
            &json!({"jsonrpc":"2.0","id":3,"method":"tasks/bogus","params":{}}),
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
        // Agent card discovery endpoints answer with valid A2A card.
        for card_path in ["/.well-known/agent-card.json", "/.well-known/agent.json"] {
            let card_bytes = peer.http("GET", card_path, "", &[]).unwrap();
            let card: V = serde_json::from_slice(&card_bytes).unwrap();
            assert_eq!(card["name"], "test");
            assert_eq!(card["protocolVersion"], "0.3");
            assert_eq!(card["supportedVersions"], json!(["0.3", "0.2"]));
        }
        // Unsupported A2A version header is rejected.
        assert!(peer
            .http(
                "POST",
                "/a2a",
                "Content-Type: application/json\r\nA2A-Version: 9.9\r\n",
                json!({"jsonrpc":"2.0","id":1,"method":"tasks/get","params":{"id":"x"}})
                    .to_string()
                    .as_bytes(),
            )
            .is_err());
        // Duplicate JSON keys are rejected on /acp and /a2a.
        for ep in ["/acp", "/a2a"] {
            let dup = peer
                .http(
                    "POST",
                    ep,
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":1,"method":"initialize","method":"initialize","params":{}}"#,
                )
                .unwrap();
            let dup: V = serde_json::from_slice(&dup).unwrap();
            assert_eq!(dup["error"]["code"], -32602);
        }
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
            json!({"message":{"kind":"message","role":"user","messageId":"m","parts":[{"kind":"text","text":"{\"operation\":\"list_jobs\"}"}]}}),
        );
        assert_eq!(task["result"]["kind"], "task");
        assert_eq!(task["result"]["status"]["state"], "completed");
        let task_id = task["result"]["id"].as_str().unwrap().to_owned();
        let fetched = call("/a2a", "tasks/get", json!({"id": task_id}));
        assert_eq!(fetched["result"]["id"], task_id);
        let stream_bytes = peer
            .http(
                "POST",
                "/a2a",
                "Content-Type: application/json\r\nA2A-Version: 0.3\r\n",
                json!({"jsonrpc":"2.0","id":9,"method":"message/stream","params":{"message":{"kind":"message","role":"user","messageId":"m-s","parts":[{"kind":"text","text":"{\"operation\":\"list_jobs\"}"}]}}})
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
        let stream_text = String::from_utf8(stream_bytes).unwrap();
        assert!(stream_text.contains("\"status-update\""));
        assert!(stream_text.contains("\"artifact-update\""));
        assert!(stream_text.contains("\"completed\""));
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
        // Agent card returns 404 when A2A is off.
        assert!(peer.http("GET", "/.well-known/agent-card.json", "", &[]).is_err());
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

    #[test]
    fn the_live_endpoint_mask_switches_routes_without_rebinding() {
        let root = std::env::temp_dir().join(random());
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

        // Only ACP is served: the other routes refuse their own request and
        // leave the served route alone.
        let mcp_off: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/mcp",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(mcp_off["error"]["code"], -32601);
        assert!(mcp_off["error"]["message"]
            .as_str()
            .unwrap()
            .contains("The MCP endpoint is switched off"));
        let a2a_off: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/a2a",
                    "Content-Type: application/json\r\n",
                    br#"{"jsonrpc":"2.0","id":1,"method":"tasks/get","params":{"id":"x"}}"#,
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(a2a_off["error"]["code"], -32601);
        assert!(a2a_off["error"]["message"]
            .as_str()
            .unwrap()
            .contains("The A2A endpoint is switched off"));
        // The A2A agent card belongs to the A2A route, so it stays hidden.
        assert!(peer.http("GET", "/.well-known/agent-card.json", "", &[]).is_err());
        // The served route answers normally.
        let acp: V = serde_json::from_slice(
            &peer
                .http(
                    "POST",
                    "/acp",
                    "Content-Type: application/json\r\n",
                    json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"1"}})
                        .to_string()
                        .as_bytes(),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(acp["result"]["protocolVersion"], ACP_VERSION);

        // Switching A2A on in place serves the route without a rebind: the
        // listener keeps the same port.
        mask.store(ENDPOINT_ACP | ENDPOINT_A2A, Relaxed);
        let card: V = serde_json::from_slice(
            &peer
                .http("GET", "/.well-known/agent-card.json", "", &[])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(card["name"], "test");
        assert_eq!(card["protocolVersion"], A2A_VERSION);
        assert_eq!(server.port(), bound_port);

        // Switching MCP on in place serves the MCP route too.
        mask.store(ENDPOINT_MCP | ENDPOINT_ACP | ENDPOINT_A2A, Relaxed);
        assert_eq!(peer.rpc("ping", json!({})).unwrap(), json!({}));
        assert_eq!(server.port(), bound_port);

        drop(server);
        fs::remove_dir_all(root).unwrap();
    }

    struct SlowCancelAgent {
        root: PathBuf,
        started: Arc<AtomicBool>,
        mcp_on: Arc<AtomicBool>,
    }
    impl App for SlowCancelAgent {
        fn name(&self) -> &str {
            "slow-test"
        }
        fn root(&self) -> PathBuf {
            self.root.clone()
        }
        fn queue(&self) -> V {
            json!([])
        }
        fn tools(&self) -> Vec<V> {
            vec![tool("slow_watch", "Slow cancellable test tool.", "")]
        }
        fn endpoints(&self) -> [bool; 3] {
            [self.mcp_on.load(Relaxed), true, true]
        }
        fn dispatch(&self, _: &str, _: &V) -> R<V> {
            Err("Rejected".into())
        }
        fn dispatch_cancellable(&self, method: &str, _: &V, cancel: &AtomicBool) -> R<V> {
            if method != "slow_watch" {
                return Err("Rejected".into());
            }
            self.started.store(true, Relaxed);
            let deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < deadline {
                if cancel.load(Relaxed) {
                    return Ok(json!({"stopped": true, "cancelled": true}));
                }
                thread::sleep(Duration::from_millis(15));
            }
            Ok(json!({"stopped": false, "cancelled": false}))
        }
        fn output(&self, id: &str) -> R<PathBuf> {
            input(&self.root, id)
        }
        fn ai_answer_cancellable(
            &self,
            _goal: &str,
            _context: &str,
            _image: Option<&str>,
            cancel: &AtomicBool,
        ) -> R<String> {
            self.started.store(true, Relaxed);
            let deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < deadline {
                if cancel.load(Relaxed) {
                    return Err("Cancelled".into());
                }
                thread::sleep(Duration::from_millis(20));
            }
            Ok("finished".into())
        }
    }

    #[test]
    fn acp_cancel_notification_aborts_inflight_prompt_and_mcp_sse_stops_when_mcp_disabled() {
        let root = std::env::temp_dir().join(random());
        fs::create_dir(&root).unwrap();
        let key = random();
        let started = Arc::new(AtomicBool::new(false));
        let mcp_on = Arc::new(AtomicBool::new(true));
        let server = listen(
            Arc::new(SlowCancelAgent {
                root: root.clone(),
                started: started.clone(),
                mcp_on: mcp_on.clone(),
            }),
            &key,
            0,
            None,
            false,
        )
        .unwrap();
        let port = server.port();
        let peer_path = root.join("slow.peer");
        fs::write(&peer_path, format!("127.0.0.1:{port}\n{key}")).unwrap();
        let peer = Client::load(&peer_path).unwrap();

        // 1. Open ACP session, launch slow prompt, send JSON-RPC notification session/cancel.
        let sid_raw = peer
            .http(
                "POST",
                "/acp",
                "Content-Type: application/json\r\n",
                br#"{"jsonrpc":"2.0","id":1,"method":"session/new","params":{}}"#,
            )
            .unwrap();
        let sid = serde_json::from_slice::<V>(&sid_raw).unwrap()["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_owned();
        let prompt_peer = peer.clone();
        let prompt_sid = sid.clone();
        let handle = thread::spawn(move || {
            let body = json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/prompt",
                "params": {"sessionId": prompt_sid, "prompt": [{"type": "text", "text": "slow question"}]}
            });
            let resp = prompt_peer
                .http("POST", "/acp", "Content-Type: application/json\r\n", body.to_string().as_bytes())
                .unwrap();
            serde_json::from_slice::<V>(&resp).unwrap()
        });
        let wait_start = Instant::now();
        while !started.load(Relaxed) && wait_start.elapsed() < Duration::from_secs(3) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(started.load(Relaxed), "in-flight ACP prompt should start");
        let cancel_notif = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {"sessionId": sid}
        });
        let cancel_reply = peer
            .http("POST", "/acp", "Content-Type: application/json\r\n", cancel_notif.to_string().as_bytes())
            .unwrap();
        assert!(cancel_reply.is_empty(), "notification returns 202 empty body");
        let prompt_reply = handle.join().unwrap();
        assert_eq!(prompt_reply["result"]["stopReason"], "cancelled", "{prompt_reply}");

        // 2. Open MCP SSE stream, then switch MCP off while ACP/A2A stay on; stream must terminate promptly.
        let mut sse = TcpStream::connect(("127.0.0.1", port)).unwrap();
        sse.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        write!(
            sse,
            "GET /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nAccept: text/event-stream\r\n\r\n"
        )
        .unwrap();
        let mut head = [0u8; 256];
        let n = sse.read(&mut head).unwrap();
        assert!(String::from_utf8_lossy(&head[..n]).contains("text/event-stream"));
        mcp_on.store(false, Relaxed);
        let mut rest = Vec::new();
        let t0 = Instant::now();
        sse.read_to_end(&mut rest).unwrap();
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "MCP SSE stream must terminate promptly when MCP is switched off"
        );
        drop(server);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a2a_finish_task_never_overwrites_canceled_terminal_state() {
        let state = ServerState::default();
        let task_id = "task-toctou".to_owned();
        let cancel_flag = state.a2a_insert_working(
            task_id.clone(),
            "ctx-1".to_owned(),
            json!({"kind":"message","role":"user","messageId":"m1","parts":[{"kind":"text","text":"work"}]}),
        );
        assert!(!cancel_flag.load(Relaxed));

        // Simulate tasks/cancel racing right before a2a_finish_task acquires the lock.
        let canceled = state.a2a_cancel_task(&task_id).expect("cancel working task");
        assert_eq!(canceled["status"]["state"], "canceled");
        assert!(cancel_flag.load(Relaxed));

        // Even if the worker finishes with an answer + artifact or an error right
        // afterwards, terminal-state immutability inside the lock must keep the
        // task strictly `canceled` with zero artifacts.
        let after_complete = state
            .a2a_finish_task(
                &task_id,
                "completed",
                "late answer",
                Some(json!({"artifactId":"a1","parts":[{"kind":"text","text":"late answer"}]})),
            )
            .expect("task retained");
        assert_eq!(after_complete["status"]["state"], "canceled");
        assert_eq!(after_complete["artifacts"].as_array().unwrap().len(), 0);

        let after_fail = state
            .a2a_finish_task(&task_id, "failed", "late error", None)
            .expect("task retained");
        assert_eq!(after_fail["status"]["state"], "canceled");

        let fetched = state.a2a_get_task(&task_id, None).expect("get task");
        assert_eq!(fetched["status"]["state"], "canceled");
        assert_eq!(fetched["artifacts"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn acp_concurrent_turns_all_cancel_without_clobbering() {
        let state = ServerState::default();
        let sid = state.acp_open_session();
        let turn1 = state.acp_begin_turn(&sid).expect("turn 1 starts");
        let turn2 = state.acp_begin_turn(&sid).expect("turn 2 overlaps turn 1");
        assert!(!turn1.load(Relaxed));
        assert!(!turn2.load(Relaxed));

        assert!(state.acp_cancel_session(&sid));
        assert!(turn1.load(Relaxed), "first overlapping turn must not be clobbered");
        assert!(turn2.load(Relaxed), "second overlapping turn must also cancel");

        state.acp_finish_turn(&sid, &turn1);
        state.acp_finish_turn(&sid, &turn2);
        // Subsequent turn starts fresh and can still be cancelled independently.
        let turn3 = state.acp_begin_turn(&sid).expect("turn 3 starts");
        assert!(!turn3.load(Relaxed));
        assert!(state.acp_cancel_session(&sid));
        assert!(turn3.load(Relaxed));
        state.acp_finish_turn(&sid, &turn3);
    }

    #[test]
    fn music_video_rip_mcp_accepts_flat_and_wrapped_requests() {
        struct RipApp(PathBuf);
        impl App for RipApp {
            fn name(&self) -> &str {
                "rip-test"
            }
            fn root(&self) -> PathBuf {
                self.0.clone()
            }
            fn queue(&self) -> V {
                json!([])
            }
            fn tools(&self) -> Vec<V> {
                vec![json!({
                    "name": "music_video_rip",
                    "description": "Music video rip",
                    "inputSchema": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "action": {"type": "string", "enum": ["status", "detect", "rip", "identify", "lyrics"]},
                            "input": {"type": ["string", "object"], "minLength": 1},
                            "output_dir": {"type": "string", "minLength": 1},
                            "container": {"type": "string", "enum": ["source", "mp4", "mkv"]},
                            "min_clip_ms": {"type": "integer", "minimum": 0}
                        },
                        "required": []
                    }
                })]
            }
            fn dispatch(&self, k: &str, x: &V) -> R<V> {
                Ok(json!({"dispatched": k, "args": x}))
            }
            fn output(&self, id: &str) -> R<PathBuf> {
                input(&self.0, id)
            }
        }

        let root = std::env::temp_dir().join(random());
        fs::create_dir_all(&root).unwrap();
        let app = RipApp(root.clone());

        // Catalog must preserve the strict input schema (string or object).
        let listed = catalog(&app);
        let rip_tool = listed
            .iter()
            .find(|t| t["name"] == "music_video_rip")
            .expect("music_video_rip tool listed");
        assert_eq!(
            rip_tool["inputSchema"]["properties"]["input"]["type"],
            json!(["string", "object"])
        );

        // Flat direct rip request advertised by bridge.rs must be accepted.
        let flat = command_checked(
            &app,
            "music_video_rip",
            &json!({
                "action": "rip",
                "input": "/media/capture.mkv",
                "output_dir": "/media/out",
                "container": "mkv",
                "min_clip_ms": 3000
            }),
        )
        .expect("flat music_video_rip request must succeed");
        assert_eq!(flat["dispatched"], "music_video_rip");
        assert_eq!(flat["args"]["input"], "/media/capture.mkv");
        assert_eq!(flat["args"]["container"], "mkv");

        // Flat request with only `input` string path must also succeed.
        let flat_only_input = command_checked(
            &app,
            "music_video_rip",
            &json!({"input": "/media/capture.mp4"}),
        )
        .expect("flat input-only request must succeed");
        assert_eq!(flat_only_input["args"]["input"], "/media/capture.mp4");

        // Wrapped JSON object envelope must remain accepted and normalize cleanly.
        let wrapped_obj = command_checked(
            &app,
            "music_video_rip",
            &json!({"input": {"action": "status"}}),
        )
        .expect("wrapped object request must succeed");
        assert_eq!(wrapped_obj["args"]["action"], "status");

        // Wrapped JSON string envelope must remain accepted and normalize cleanly.
        let wrapped_str = command_checked(
            &app,
            "music_video_rip",
            &json!({"input": "{\"action\":\"status\"}"}),
        )
        .expect("wrapped string request must succeed");
        assert_eq!(wrapped_str["args"]["action"], "status");

        // Mixing an envelope with direct fields must be rejected.
        let mixed_obj = command_checked(
            &app,
            "music_video_rip",
            &json!({"input": {"action": "status"}, "container": "mkv"}),
        )
        .expect_err("mixed object envelope and direct args must be rejected");
        assert_eq!(mixed_obj.0, -32602);
        let mixed_str = command_checked(
            &app,
            "music_video_rip",
            &json!({"input": "{\"action\":\"status\"}", "container": "mkv"}),
        )
        .expect_err("mixed string envelope and direct args must be rejected");
        assert_eq!(mixed_str.0, -32602);

        // Unknown fields on flat request must still be rejected.
        let bogus = command_checked(
            &app,
            "music_video_rip",
            &json!({"action": "rip", "input": "/media/capture.mp4", "bogus": 1}),
        )
        .expect_err("unknown field must be rejected");
        assert_eq!(bogus.0, -32602);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn mcp_cancel_notification_aborts_inflight_tool_call() {
        let root = std::env::temp_dir().join(random());
        fs::create_dir(&root).unwrap();
        let key = random();
        let started = Arc::new(AtomicBool::new(false));
        let mcp_on = Arc::new(AtomicBool::new(true));
        let server = listen(
            Arc::new(SlowCancelAgent {
                root: root.clone(),
                started: started.clone(),
                mcp_on,
            }),
            &key,
            0,
            None,
            false,
        )
        .unwrap();
        let port = server.port();
        let peer_path = root.join("mcp-cancel.peer");
        fs::write(&peer_path, format!("127.0.0.1:{port}\n{key}")).unwrap();
        let peer = Client::load(&peer_path).unwrap();

        let call_peer = peer.clone();
        let handle = thread::spawn(move || {
            let body = json!({
                "jsonrpc": "2.0",
                "id": 77,
                "method": "tools/call",
                "params": {"name": "slow_watch", "arguments": {}}
            });
            let raw = call_peer
                .http(
                    "POST",
                    "/mcp",
                    "Content-Type: application/json\r\n",
                    body.to_string().as_bytes(),
                )
                .unwrap();
            serde_json::from_slice::<V>(&raw).unwrap()
        });

        let wait = Instant::now();
        while !started.load(Relaxed) && wait.elapsed() < Duration::from_secs(3) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(started.load(Relaxed), "in-flight MCP tool call should start");

        let cancel_notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 77, "reason": "user requested stop"}
        });
        let reply = peer
            .http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                cancel_notif.to_string().as_bytes(),
            )
            .unwrap();
        assert!(reply.is_empty(), "notifications/cancelled returns 202 empty body");

        let response = handle.join().unwrap();
        assert_eq!(
            response["result"]["structuredContent"]["cancelled"],
            json!(true),
            "{response}"
        );
        assert_eq!(
            response["result"]["structuredContent"]["stopped"],
            json!(true),
            "{response}"
        );
        drop(server);
        fs::remove_dir_all(root).unwrap();
    }

    struct PanickingToolAgent {
        root: PathBuf,
    }
    impl App for PanickingToolAgent {
        fn name(&self) -> &str {
            "panic-test"
        }
        fn root(&self) -> PathBuf {
            self.root.clone()
        }
        fn queue(&self) -> V {
            json!([])
        }
        fn tools(&self) -> Vec<V> {
            vec![
                tool("boom", "Tool that panics on purpose.", ""),
                tool("healthy", "Healthy unrelated tool.", ""),
            ]
        }
        fn dispatch(&self, method: &str, _: &V) -> R<V> {
            match method {
                "boom" => panic!("deliberate scoped handler panic"),
                "healthy" => Ok(json!({"status": "ok"})),
                _ => Err("Rejected".into()),
            }
        }
        fn output(&self, id: &str) -> R<PathBuf> {
            input(&self.root, id)
        }
    }

    #[test]
    fn panicking_rpc_handler_releases_connection_count() {
        let root = std::env::temp_dir().join(random());
        fs::create_dir(&root).unwrap();
        let key = random();
        let server = listen(
            Arc::new(PanickingToolAgent { root: root.clone() }),
            &key,
            0,
            None,
            false,
        )
        .unwrap();
        let port = server.port();
        let peer_path = root.join("panic.peer");
        fs::write(&peer_path, format!("127.0.0.1:{port}\n{key}")).unwrap();
        let peer = Client::load(&peer_path).unwrap();

        // Trigger more panics than the 24-connection ceiling. Each panicking
        // connection thread must release its slot on unwind.
        let panic_body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "boom", "arguments": {}}
        })
        .to_string();
        for _ in 0..28 {
            let _ = peer.http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                panic_body.as_bytes(),
            );
        }

        // Wait briefly for the last unwinding thread to drop its Connection guard.
        thread::sleep(Duration::from_millis(50));

        // Unrelated RPC methods and healthy tools must still respond cleanly.
        let list_body = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        })
        .to_string();
        let list_raw = peer
            .http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                list_body.as_bytes(),
            )
            .expect("tools/list must still answer after 28 handler panics");
        let list_json: V = serde_json::from_slice(&list_raw).unwrap();
        assert!(
            list_json["result"]["tools"]
                .as_array()
                .is_some_and(|tools| tools.iter().any(|t| t["name"] == "healthy")),
            "expected healthy tool in tools/list: {list_json}"
        );

        let healthy_body = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "healthy", "arguments": {}}
        })
        .to_string();
        let healthy_raw = peer
            .http(
                "POST",
                "/mcp",
                "Content-Type: application/json\r\n",
                healthy_body.as_bytes(),
            )
            .expect("healthy tool must still execute after 28 handler panics");
        let healthy_json: V = serde_json::from_slice(&healthy_raw).unwrap();
        assert_eq!(
            healthy_json["result"]["structuredContent"]["status"],
            json!("ok"),
            "{healthy_json}"
        );

        drop(server);
        fs::remove_dir_all(root).unwrap();
    }
}
