//! Pure-Rust Optical Disc Burn & Mastering engine.
//!
//! Covers:
//! - ISO 9660 (ECMA-119) + UDF 2.50 / UDF 1.02 (ECMA-167 / OSTA UDF) bridge image authoring & multi-session append
//! - DVD-Video (`VIDEO_TS/VIDEO_TS.IFO`, `VTS_01_0.IFO`, `VTS_01_1.VOB`, chapter menu `VIDEO_TS.VOB`) authoring
//! - Blu-ray (`BDMV/index.bdmv`, `MovieObject.bdmv`, `PLAYLIST/`, `CLIPINF/`, `STREAM/`, `BACKUP/`) authoring
//! - Audio CD-DA (Red Book `.cue` + raw 16-bit 44.1 kHz stereo PCM `.bin` + `.cdt` CD-Text packs) mastering
//! - Independent byte-level verification and SHA-256 checksumming
//! - Real OS optical burner device discovery and SCSI MMC-6 write dispatch via `disc_os_ffi::optical_burn`

pub mod aac_dec;
pub mod bdmv_author;
pub mod burner;
pub mod cdda;
pub mod dvd_author;
pub mod flac;
pub mod iso_udf;
pub mod mp3_cd;
pub mod mp3_dec;
pub(crate) mod mp3_tables;
pub mod verify;

use bdmv_author::{author_bdmv_disc, BdmvAuthorSpec, BdmvChapterSpec};
use burner::{burn_cdda_image, burn_disc_image, burner_to_json, list_burners};
use cdda::{
    master_audio_cdda, reject_output_source_collision, reject_path_traversal,
    validate_directory_output_path, validate_new_iso_path, CddaMasterSpec, CddaTrackSpec,
    DEFAULT_PREGAP_FRAMES, MAX_CDDA_DISC_FRAMES,
};
use disc_os_ffi::optical_burn::OpticalWriteParams;
use dvd_author::{author_dvd_video, DvdAspect, DvdAuthorSpec, DvdChapterSpec};
use iso_udf::{
    append_iso_session, sanitize_volume_label, verify_iso_image, write_iso_image, DiscFilesystem,
    ImageInputEntry, ImagePayload, IsoImageReceipt, IsoImageSpec,
};
use mp3_cd::{
    author_mp3_cd, select_mpeg1_l3_bitrate_index, validate_mp3_cd_output_path, Mp3CdAuthorSpec,
    Mp3CdTrackSpec,
};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use verify::verify_optical_output;

/// Live progress snapshot emitted during mastering, verification, or burning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MasteringProgress {
    pub stage: String,
    pub done: u64,
    pub total: u64,
    pub detail: String,
}

/// Resolve the active R16 [`MemoryPolicy`] from `crate::memory_budget::shared_policy()`.
pub fn active_memory_policy() -> crate::media_pipeline::types::MemoryPolicy {
    match crate::memory_budget::shared_config().mode {
        crate::memory_budget::ResourceMode::Standard => {
            crate::media_pipeline::types::MemoryPolicy::Standard
        }
        crate::memory_budget::ResourceMode::Performance => {
            crate::media_pipeline::types::MemoryPolicy::Performance
        }
        crate::memory_budget::ResourceMode::Yolo => {
            crate::media_pipeline::types::MemoryPolicy::Yolo
        }
    }
}

/// Discover the host [`ComputeTopology`] under the live R16 resource mode and R20
/// accelerator policy (accelerators enabled by default with deterministic multicore CPU fallback
/// unless explicitly disabled via `DISC_LIBRARY_DISABLE_ACCELERATORS=1`).
pub fn active_compute_topology() -> crate::media_pipeline::compute::ComputeTopology {
    let policy = active_memory_policy();
    let accelerators_enabled = !std::env::var("DISC_LIBRARY_DISABLE_ACCELERATORS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    crate::media_pipeline::compute::ComputeTopology::discover(policy, accelerators_enabled)
}

/// Compute a bounded frame-batch count for streaming video mastering pipelines so
/// Standard mode stays far below R16's 50% (16 GB on 32 GB hosts) resident RAM ceiling,
/// Performance mode scales up proportionally, and YOLO mode lifts software batch caps.
pub fn active_streaming_frame_batch_len(width: u16, height: u16, workers: usize) -> usize {
    let frame_bytes = (usize::from(width.max(16)) * usize::from(height.max(16)) * 3 / 2).max(1);
    let policy = crate::memory_budget::shared_system_policy();
    let ceiling = policy.system_ceiling();
    let min_batch = workers.clamp(1, 32);
    match policy.mode {
        crate::memory_budget::ResourceMode::Standard => {
            // Keep transient frame batch buffers <= min(128 MiB, ceiling / 64), ensuring
            // even 1080p Blu-ray mastering stays comfortably under ~256 MiB resident RAM.
            let budget_bytes = (ceiling / 64).clamp(16 << 20, 128 << 20) as usize;
            (budget_bytes / frame_bytes).clamp(min_batch.min(8), 64)
        }
        crate::memory_budget::ResourceMode::Performance => {
            let budget_bytes = (ceiling / 16).clamp(64 << 20, 512 << 20) as usize;
            (budget_bytes / frame_bytes).clamp(min_batch, 192)
        }
        crate::memory_budget::ResourceMode::Yolo => {
            // Software batch budget lifted in YOLO mode; chunk in large parallel waves
            // while still streaming I/O cleanly to disk.
            workers.saturating_mul(16).clamp(64, 512)
        }
    }
}

const ALLOWED_FIELDS: &[&str] = &[
    "action",
    "filesystem",
    "write_speed",
    "verify_after_burn",
    "finalize_disc",
    "output_dir",
    "source",
    "source_audio",
    "sources",
    "output",
    "image",
    "path",
    "iso_output",
    "volume_label",
    "menu_title",
    "disc_title",
    "album_title",
    "album_performer",
    "songwriter",
    "genre",
    "date",
    "catalog",
    "aspect",
    "audio_language",
    "include_menu",
    "write_cdtext_binary",
    "mp3_bitrate_kbps",
    "write_playlist",
    "chapters",
    "tracks",
    "device",
    "start_lba",
];

fn reject_unknown_fields(obj: &Map<String, Value>) -> Result<(), String> {
    for key in obj.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown disc_mastering field: {key:?}"));
        }
    }
    Ok(())
}

fn reject_unknown_subfields(
    obj: &Map<String, Value>,
    allowed: &[&str],
    context: &str,
) -> Result<(), String> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("Unknown field {key:?} in {context}"));
        }
    }
    Ok(())
}

fn opt_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(format!("Field {key:?} must be a string")),
    }
}

fn opt_bool(obj: &Map<String, Value>, key: &str, default: bool) -> Result<bool, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("Field {key:?} must be a boolean")),
    }
}

fn opt_u32(obj: &Map<String, Value>, key: &str, default: u32) -> Result<u32, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| format!("Field {key:?} must be a non-negative integer"))?;
            u32::try_from(n).map_err(|_| {
                format!(
                    "Field {key:?} ({n}) exceeds maximum 32-bit unsigned integer ({})",
                    u32::MAX
                )
            })
        }
    }
}

/// Strictly validate persisted `disc_mastering` `operation_defaults` JSON across
/// `--settings-set`, MCP `settings_set`, dotted `settings.set`, and `studio.json` loads.
/// Rejects request-specific action/path/media fields and out-of-range or mistyped preferences.
pub fn validate_disc_mastering_defaults(obj: &Map<String, Value>) -> Result<(), String> {
    const REQUEST_ONLY_FIELDS: &[&str] = &[
        "action",
        "source",
        "source_audio",
        "sources",
        "output",
        "image",
        "path",
        "iso_output",
        "output_dir",
        "device",
        "tracks",
        "chapters",
        "start_lba",
    ];
    for &field in REQUEST_ONLY_FIELDS {
        if obj.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    reject_unknown_fields(obj)?;
    for (k, v) in obj {
        if v.is_null() {
            return Err(format!(
                "Saved disc_mastering default field {k:?} must not be null"
            ));
        }
    }

    if let Some(fs_str) = opt_str(obj, "filesystem")? {
        let _ = DiscFilesystem::parse(fs_str)?;
    }
    let _ = opt_u32(obj, "write_speed", 0)?;
    let _ = opt_bool(obj, "verify_after_burn", true)?;
    let _ = opt_bool(obj, "finalize_disc", true)?;
    let _ = opt_bool(obj, "include_menu", true)?;
    let _ = opt_bool(obj, "write_cdtext_binary", true)?;
    let _ = opt_bool(obj, "write_playlist", true)?;
    let br = opt_u32(obj, "mp3_bitrate_kbps", 192)?;
    let _ = select_mpeg1_l3_bitrate_index(br)?;
    if let Some(asp) = opt_str(obj, "aspect")? {
        let _ = DvdAspect::parse(asp)?;
    }
    for text_key in [
        "volume_label",
        "menu_title",
        "disc_title",
        "album_title",
        "album_performer",
        "songwriter",
        "genre",
        "date",
        "catalog",
        "audio_language",
    ] {
        let _ = opt_str(obj, text_key)?;
    }
    Ok(())
}

fn non_blank_opt_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, String> {
    match obj.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("Field {key:?} must be a non-empty string path")),
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.as_str())),
        Some(Value::String(_)) => Err(format!("Field {key:?} must not be blank")),
        Some(_) => Err(format!("Field {key:?} must be a string")),
    }
}

fn resolve_output_path(
    obj: &Map<String, Value>,
    default_filename: &str,
    required_ext: Option<&str>,
) -> Result<PathBuf, String> {
    let explicit = non_blank_opt_str(obj, "output")?;
    let raw_output_dir = opt_str(obj, "output_dir")?;
    if let Some(d) = raw_output_dir {
        if !d.is_empty() && d.trim().is_empty() {
            return Err("Field \"output_dir\" must not be whitespace-only".to_owned());
        }
    }
    let output_dir = raw_output_dir.filter(|s| !s.trim().is_empty());

    if let Some(dir) = output_dir {
        reject_path_traversal(Path::new(dir), "output_dir")?;
    }

    let path = match (explicit, output_dir) {
        (Some(p), _) => {
            let pb = PathBuf::from(p);
            reject_path_traversal(&pb, "output")?;
            pb
        }
        (None, Some(dir)) => {
            let pb = Path::new(dir).join(default_filename);
            reject_path_traversal(&pb, "output")?;
            pb
        }
        (None, None) => {
            return Err(
                "Provide an \"output\" path or configure \"burn.output_dir\" in settings"
                    .to_owned(),
            );
        }
    };

    if let Some(ext) = required_ext {
        let matches = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case(ext));
        if !matches {
            return Err(format!(
                "Output path {} must use the .{ext} extension",
                path.display()
            ));
        }
    }
    Ok(path)
}

fn collect_directory_entries(
    root: &Path,
    prefix: &str,
    out: &mut Vec<ImageInputEntry>,
) -> Result<(), String> {
    let mut children: Vec<PathBuf> = fs::read_dir(root)
        .map_err(|e| format!("Cannot read directory {}: {e}", root.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    children.sort();
    if children.is_empty() && !prefix.is_empty() {
        out.push(ImageInputEntry {
            disc_path: prefix.to_owned(),
            payload: ImagePayload::EmptyDir,
        });
        return Ok(());
    }
    for p in children {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("Invalid UTF-8 file name under {}", root.display()))?;
        let disc_path = if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}/{name}")
        };
        if p.is_dir() {
            collect_directory_entries(&p, &disc_path, out)?;
        } else if p.is_file() {
            out.push(ImageInputEntry {
                disc_path,
                payload: ImagePayload::File(p),
            });
        }
    }
    Ok(())
}

fn parse_iso_entries(obj: &Map<String, Value>) -> Result<(Vec<ImageInputEntry>, Vec<PathBuf>), String> {
    let mut entries = Vec::new();
    let mut raw_sources = Vec::new();
    if let Some(val) = obj.get("sources") {
        let arr = val
            .as_array()
            .ok_or("\"sources\" must be an array of file paths or {source, disc_path} objects")?;
        for (idx, item) in arr.iter().enumerate() {
            match item {
                Value::String(s) => {
                    let p = PathBuf::from(s);
                    reject_path_traversal(&p, "source")?;
                    raw_sources.push(p.clone());
                    if p.is_dir() {
                        collect_directory_entries(&p, "", &mut entries)?;
                    } else if p.is_file() {
                        let name = p
                            .file_name()
                            .and_then(|x| x.to_str())
                            .ok_or_else(|| format!("Source entry {idx} lacks a file name"))?
                            .to_owned();
                        entries.push(ImageInputEntry {
                            disc_path: name,
                            payload: ImagePayload::File(p),
                        });
                    } else {
                        return Err(format!("Source path does not exist: {}", p.display()));
                    }
                }
                Value::Object(m) => {
                    reject_unknown_subfields(m, &["source", "disc_path"], "sources entry")?;
                    let src_str = opt_str(m, "source")?
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| format!("sources[{idx}] requires \"source\" path"))?;
                    let p = PathBuf::from(src_str);
                    reject_path_traversal(&p, "source")?;
                    raw_sources.push(p.clone());
                    let disc_path = opt_str(m, "disc_path")?.filter(|s| !s.trim().is_empty());
                    if let Some(dp) = disc_path {
                        if dp.split(['/', '\\']).any(|seg| seg == "..") {
                            return Err(format!(
                                "sources[{idx}].disc_path {dp:?} must not contain '..' traversal"
                            ));
                        }
                    }
                    if p.is_dir() {
                        collect_directory_entries(&p, disc_path.unwrap_or(""), &mut entries)?;
                    } else if p.is_file() {
                        let target = match disc_path {
                            Some(dp) => dp.to_owned(),
                            None => p
                                .file_name()
                                .and_then(|x| x.to_str())
                                .ok_or("Source file lacks a name")?
                                .to_owned(),
                        };
                        entries.push(ImageInputEntry {
                            disc_path: target,
                            payload: ImagePayload::File(p),
                        });
                    } else {
                        return Err(format!("Source path does not exist: {}", p.display()));
                    }
                }
                _ => {
                    return Err(format!(
                        "sources[{idx}] must be a path string or {{source, disc_path}} object"
                    ));
                }
            }
        }
    }
    if let Some(src_str) = opt_str(obj, "source")?.filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(src_str);
        reject_path_traversal(&p, "source")?;
        raw_sources.push(p.clone());
        if p.is_dir() {
            collect_directory_entries(&p, "", &mut entries)?;
        } else if p.is_file() {
            let name = p
                .file_name()
                .and_then(|x| x.to_str())
                .ok_or("Source path lacks a file name")?
                .to_owned();
            entries.push(ImageInputEntry {
                disc_path: name,
                payload: ImagePayload::File(p),
            });
        } else {
            return Err(format!("Source path does not exist: {}", p.display()));
        }
    }
    if entries.is_empty() {
        return Err("Provide \"source\" or non-empty \"sources\" to master an optical image".to_owned());
    }
    Ok((entries, raw_sources))
}

fn parse_chapters(obj: &Map<String, Value>) -> Result<Vec<(u64, String)>, String> {
    let Some(val) = obj.get("chapters") else {
        return Ok(Vec::new());
    };
    let arr = val
        .as_array()
        .ok_or("\"chapters\" must be an array of {start_ms, title} objects")?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let m = item
            .as_object()
            .ok_or_else(|| format!("chapters[{idx}] must be an object"))?;
        reject_unknown_subfields(m, &["start_ms", "title"], "chapters entry")?;
        let start_ms = match m.get("start_ms") {
            None | Some(Value::Null) => (idx as u64) * 5000,
            Some(v) => v.as_u64().ok_or_else(|| {
                format!("chapters[{idx}].start_ms must be a non-negative integer")
            })?,
        };
        let title = opt_str(m, "title")?
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Chapter {}", idx + 1));
        out.push((start_ms, title));
    }
    Ok(out)
}

fn iso_receipt_to_json(receipt: &IsoImageReceipt, verified: bool) -> Value {
    json!({
        "output": receipt.output_path.display().to_string(),
        "format": "iso",
        "volume_label": receipt.volume_label,
        "filesystem": receipt.filesystem,
        "total_sectors": receipt.total_sectors,
        "total_bytes": receipt.total_bytes,
        "file_count": receipt.file_count,
        "directory_count": receipt.directory_count,
        "session_count": receipt.session_count,
        "finalized": receipt.finalized,
        "sha256": receipt.image_sha256,
        "verified": verified,
        "files": receipt.files.iter().map(|f| json!({
            "disc_path": f.disc_path,
            "iso_path": f.iso_path,
            "lba": f.lba,
            "size_bytes": f.size_bytes,
            "sha256": f.sha256,
            "session": f.session,
        })).collect::<Vec<_>>(),
    })
}

/// Strict MCP `tools/list` `inputSchema.properties` map matching runtime validation.
pub fn mcp_input_properties() -> Value {
    let mut props = Map::new();
    props.insert("input".into(), json!({"type": ["object", "string"]}));
    props.insert(
        "action".into(),
        json!({
            "type": "string",
            "enum": [
                "list_burners",
                "master_iso",
                "append_session",
                "author_dvd",
                "author_bdmv",
                "author_cdda",
                "author_mp3_cd",
                "verify",
                "burn_disc",
                "burn_audio_cd"
            ]
        }),
    );
    props.insert(
        "filesystem".into(),
        json!({
            "type": "string",
            "enum": DiscFilesystem::ALIASES,
        }),
    );
    props.insert(
        "write_speed".into(),
        json!({"type": "integer", "minimum": 0, "maximum": 4_294_967_295u64}),
    );
    for bkey in [
        "verify_after_burn",
        "finalize_disc",
        "include_menu",
        "write_cdtext_binary",
        "write_playlist",
    ] {
        props.insert(bkey.into(), json!({"type": "boolean"}));
    }
    for skey in [
        "output_dir",
        "source",
        "source_audio",
        "output",
        "image",
        "path",
        "iso_output",
        "volume_label",
        "menu_title",
        "disc_title",
        "album_title",
        "album_performer",
        "songwriter",
        "genre",
        "date",
        "catalog",
        "audio_language",
        "device",
    ] {
        props.insert(skey.into(), json!({"type": "string"}));
    }
    props.insert(
        "aspect".into(),
        json!({"type": "string", "enum": ["16:9", "16x9", "4:3", "4x3"]}),
    );
    props.insert(
        "mp3_bitrate_kbps".into(),
        json!({
            "type": "integer",
            "enum": [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
        }),
    );
    props.insert(
        "sources".into(),
        json!({
            "type": "array",
            "items": {
                "oneOf": [
                    {"type": "string"},
                    {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["source"],
                        "properties": {
                            "source": {"type": "string"},
                            "disc_path": {"type": "string"}
                        }
                    }
                ]
            }
        }),
    );
    props.insert(
        "chapters".into(),
        json!({
            "type": "array",
            "maxItems": 999,
            "items": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "start_ms": {"type": "integer", "minimum": 0},
                    "title": {"type": "string"}
                }
            }
        }),
    );
    props.insert(
        "tracks".into(),
        json!({
            "type": "array",
            "maxItems": 999,
            "items": {
                "oneOf": [
                    {"type": "string"},
                    {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["source"],
                        "properties": {
                            "source": {"type": "string"},
                            "title": {"type": "string"},
                            "performer": {"type": "string"},
                            "songwriter": {"type": "string"},
                            "isrc": {"type": "string"},
                            "pregap_frames": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 449_999
                            }
                        }
                    }
                ]
            }
        }),
    );
    props.insert(
        "start_lba".into(),
        json!({"type": ["integer", "null"], "minimum": 0, "maximum": 4_294_967_295u64}),
    );
    Value::Object(props)
}

/// Execute a `disc_mastering` JSON operation without progress reporting.
pub fn operation(input: &Value) -> Result<Value, String> {
    operation_with_progress(input, &mut |_| {})
}

/// Execute a `disc_mastering` JSON operation with real live stage & byte progress callbacks.
pub fn operation_with_progress(
    input: &Value,
    on_progress: &mut dyn FnMut(MasteringProgress),
) -> Result<Value, String> {
    let outcome = mastering_job(input, on_progress);
    if matches!(
        input["action"].as_str(),
        Some("master_iso" | "append_session" | "author_dvd" | "author_bdmv" |
             "author_cdda" | "author_mp3_cd" | "verify" | "burn_disc" | "burn_audio_cd")
    ) {
        disc_library::job_notifications::disc(input, &outcome);
    }
    outcome
}

fn mastering_job(
    input: &Value,
    on_progress: &mut dyn FnMut(MasteringProgress),
) -> Result<Value, String> {
    let obj = input
        .as_object()
        .ok_or("disc_mastering request must be a JSON object")?;
    reject_unknown_fields(obj)?;

    let action = opt_str(obj, "action")?
        .filter(|s| !s.trim().is_empty())
        .ok_or(
            "Provide \"action\": list_burners, master_iso, append_session, author_dvd, author_bdmv, author_cdda, author_mp3_cd, verify, burn_disc, or burn_audio_cd",
        )?;

    let filesystem_str = opt_str(obj, "filesystem")?.unwrap_or("iso9660_udf");
    let filesystem = DiscFilesystem::parse(filesystem_str)?;
    let write_speed = opt_u32(obj, "write_speed", 0)?;
    let mp3_bitrate_kbps = opt_u32(obj, "mp3_bitrate_kbps", 192)?;
    let _ = select_mpeg1_l3_bitrate_index(mp3_bitrate_kbps)?;
    let verify_after = opt_bool(obj, "verify_after_burn", true)?;
    let finalize = opt_bool(obj, "finalize_disc", true)?;

    let mut report = |stage: &str, done: u64, total: u64| {
        on_progress(MasteringProgress {
            stage: stage.to_owned(),
            done,
            total,
            detail: format!("{stage}: {done}/{total}"),
        });
    };

    match action {
        "list_burners" => {
            report("scanning_burners", 0, 1);
            let burners = list_burners();
            report("scanning_burners", 1, 1);
            let writable_count = burners
                .iter()
                .filter(|b| {
                    b.accessible
                        && b.tray_state == disc_os_ffi::optical_burn::DriveTrayState::DiscPresent
                        && b.disc_status.is_writable()
                })
                .count();
            Ok(json!({
                "action": "list_burners",
                "count": burners.len(),
                "writable_count": writable_count,
                "burners": burners.iter().map(burner_to_json).collect::<Vec<_>>(),
            }))
        }

        "master_iso" => {
            let label = opt_str(obj, "volume_label")?.unwrap_or("OPTICAL_DISC");
            let default_name = format!("{}.iso", sanitize_volume_label(label));
            let output_path = resolve_output_path(obj, &default_name, Some("iso"))?;
            let (entries, raw_sources) = parse_iso_entries(obj)?;
            for raw_src in &raw_sources {
                reject_output_source_collision(&output_path, raw_src, "Output path")?;
            }
            validate_new_iso_path(&output_path, "Output path")?;
            let spec = IsoImageSpec {
                volume_label: label.to_owned(),
                filesystem,
                entries,
                finalize,
            };
            let receipt = write_iso_image(&spec, &output_path, &mut report)?;
            let verified = if verify_after {
                report("verifying_iso", 0, 1);
                let v = verify_iso_image(&output_path)?;
                report("verifying_iso", 1, 1);
                v.verified
            } else {
                false
            };
            let mut resp = iso_receipt_to_json(&receipt, verified);
            resp["action"] = json!("master_iso");
            Ok(resp)
        }

        "append_session" => {
            let img_str = opt_str(obj, "image")?
                .or(opt_str(obj, "output")?)
                .filter(|s| !s.trim().is_empty())
                .ok_or("append_session requires \"image\" (or \"output\") pointing to an existing .iso")?;
            let img_path = PathBuf::from(img_str);
            reject_path_traversal(&img_path, "image")?;
            if !img_path.is_file() {
                return Err(format!(
                    "Existing ISO image does not exist: {}",
                    img_path.display()
                ));
            }
            let (entries, raw_sources) = parse_iso_entries(obj)?;
            for raw_src in &raw_sources {
                reject_output_source_collision(&img_path, raw_src, "Output image")?;
            }
            let vol_override = opt_str(obj, "volume_label")?.filter(|s| !s.trim().is_empty());
            let receipt =
                append_iso_session(&img_path, &entries, vol_override, finalize, &mut report)?;
            let verified = if verify_after {
                report("verifying_session", 0, 1);
                let v = verify_iso_image(&img_path)?;
                report("verifying_session", 1, 1);
                v.verified
            } else {
                false
            };
            let mut resp = iso_receipt_to_json(&receipt, verified);
            resp["action"] = json!("append_session");
            Ok(resp)
        }

        "author_dvd" => {
            let source_str = opt_str(obj, "source")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("author_dvd requires \"source\" video file path")?;
            let source_audio = non_blank_opt_str(obj, "source_audio")?.map(PathBuf::from);
            let label = opt_str(obj, "volume_label")?.unwrap_or("DVD_VIDEO");
            let menu_title = opt_str(obj, "menu_title")?.unwrap_or(label);
            let aspect = DvdAspect::parse(opt_str(obj, "aspect")?.unwrap_or("16:9"))?;
            let audio_language = opt_str(obj, "audio_language")?.unwrap_or("en").to_owned();
            let include_menu = opt_bool(obj, "include_menu", true)?;
            let iso_output = non_blank_opt_str(obj, "iso_output")?.map(PathBuf::from);
            if let Some(ref iso) = iso_output {
                validate_new_iso_path(iso, "iso_output")?;
            }
            let chapters: Vec<DvdChapterSpec> = parse_chapters(obj)?
                .into_iter()
                .map(|(start_ms, title)| DvdChapterSpec { start_ms, title })
                .collect();
            let default_dir = format!("{}_DVD", sanitize_volume_label(label));
            let output_dir = resolve_output_path(obj, &default_dir, None)?;
            validate_directory_output_path(&output_dir, "author_dvd")?;
            let dvd_fs = if obj.get("filesystem").is_none() {
                DiscFilesystem::Iso9660Udf102
            } else {
                filesystem
            };
            let spec = DvdAuthorSpec {
                source_video: PathBuf::from(source_str),
                source_audio,
                volume_label: label.to_owned(),
                menu_title: menu_title.to_owned(),
                aspect,
                audio_language,
                chapters,
                include_menu,
                iso_output,
                filesystem: dvd_fs,
                finalize,
            };
            let receipt = author_dvd_video(&spec, &output_dir, &mut report)?;
            let verified = if verify_after {
                verify::verify_optical_output(&output_dir)?.to_json()["verified"]
                    .as_bool()
                    .unwrap_or(false)
            } else {
                false
            };
            Ok(json!({
                "action": "author_dvd",
                "format": "dvd_video",
                "output": receipt.output_dir.display().to_string(),
                "video_ts": receipt.video_ts_dir.display().to_string(),
                "volume_label": receipt.volume_label,
                "menu_title": receipt.menu_title,
                "aspect": receipt.aspect,
                "width": receipt.width,
                "height": receipt.height,
                "audio_coding": receipt.audio_coding,
                "total_vob_sectors": receipt.total_vob_sectors,
                "duration_ms": receipt.duration_ms,
                "verified": verified,
                "chapters": receipt.chapters.iter().map(|c| json!({
                    "chapter": c.chapter_number,
                    "title": c.title,
                    "cell_id": c.cell_id,
                    "first_sector": c.first_sector,
                    "last_sector": c.last_sector,
                    "start_ms": c.start_ms,
                    "duration_ms": c.duration_ms,
                })).collect::<Vec<_>>(),
                "file_sha256": receipt.file_sha256,
                "iso": receipt.iso_receipt.as_ref().map(|r| iso_receipt_to_json(r, verified)),
            }))
        }

        "author_bdmv" => {
            let source_str = opt_str(obj, "source")?
                .filter(|s| !s.trim().is_empty())
                .ok_or("author_bdmv requires \"source\" video file path")?;
            let source_audio = non_blank_opt_str(obj, "source_audio")?.map(PathBuf::from);
            let label = opt_str(obj, "volume_label")?.unwrap_or("BDMV_DISC");
            let disc_title = opt_str(obj, "disc_title")?
                .or(opt_str(obj, "menu_title")?)
                .unwrap_or(label);
            let audio_language = opt_str(obj, "audio_language")?.unwrap_or("eng").to_owned();
            let iso_output = non_blank_opt_str(obj, "iso_output")?.map(PathBuf::from);
            if let Some(ref iso) = iso_output {
                validate_new_iso_path(iso, "iso_output")?;
            }
            let chapters: Vec<BdmvChapterSpec> = parse_chapters(obj)?
                .into_iter()
                .map(|(start_ms, title)| BdmvChapterSpec { start_ms, title })
                .collect();
            let default_dir = format!("{}_BDMV", sanitize_volume_label(label));
            let output_dir = resolve_output_path(obj, &default_dir, None)?;
            validate_directory_output_path(&output_dir, "author_bdmv")?;
            let bd_fs = if obj.get("filesystem").is_none() {
                DiscFilesystem::Udf250
            } else {
                filesystem
            };
            let spec = BdmvAuthorSpec {
                source_video: PathBuf::from(source_str),
                source_audio,
                volume_label: label.to_owned(),
                disc_title: disc_title.to_owned(),
                audio_language,
                chapters,
                iso_output,
                filesystem: bd_fs,
                finalize,
            };
            let receipt = author_bdmv_disc(&spec, &output_dir, &mut report)?;
            let verified = if verify_after {
                verify::verify_optical_output(&output_dir)?.to_json()["verified"]
                    .as_bool()
                    .unwrap_or(false)
            } else {
                false
            };
            Ok(json!({
                "action": "author_bdmv",
                "format": "bdmv",
                "output": receipt.output_dir.display().to_string(),
                "bdmv": receipt.bdmv_dir.display().to_string(),
                "volume_label": receipt.volume_label,
                "disc_title": receipt.disc_title,
                "width": receipt.width,
                "height": receipt.height,
                "video_coding": receipt.video_coding,
                "audio_coding": receipt.audio_coding,
                "m2ts_packet_count": receipt.m2ts_packet_count,
                "m2ts_bytes": receipt.m2ts_bytes,
                "duration_ms": receipt.duration_ms,
                "verified": verified,
                "chapters": receipt.chapters.iter().map(|c| json!({
                    "chapter": c.chapter_number,
                    "title": c.title,
                    "time_45k": c.time_45k,
                    "start_ms": c.start_ms,
                    "source_packet": c.source_packet,
                })).collect::<Vec<_>>(),
                "file_sha256": receipt.file_sha256,
                "iso": receipt.iso_receipt.as_ref().map(|r| iso_receipt_to_json(r, verified)),
            }))
        }

        "author_cdda" => {
            let album_title = opt_str(obj, "album_title")?
                .or(opt_str(obj, "volume_label")?)
                .unwrap_or("Audio CD");
            let album_performer = opt_str(obj, "album_performer")?.unwrap_or("Various");
            let songwriter = opt_str(obj, "songwriter")?.map(str::to_owned);
            let genre = opt_str(obj, "genre")?.map(str::to_owned);
            let date = opt_str(obj, "date")?.map(str::to_owned);
            let catalog = opt_str(obj, "catalog")?.map(str::to_owned);
            let write_cdtext_binary = opt_bool(obj, "write_cdtext_binary", true)?;

            let mut tracks = Vec::new();
            if let Some(arr_val) = obj.get("tracks") {
                let arr = arr_val
                    .as_array()
                    .ok_or("\"tracks\" must be an array of audio track entries")?;
                for (idx, item) in arr.iter().enumerate() {
                    match item {
                        Value::String(s) => {
                            let p = PathBuf::from(s);
                            let default_title = p
                                .file_stem()
                                .and_then(|x| x.to_str())
                                .unwrap_or("Track")
                                .to_owned();
                            tracks.push(CddaTrackSpec {
                                source_path: p,
                                title: default_title,
                                performer: album_performer.to_owned(),
                                songwriter: None,
                                isrc: None,
                                pregap_frames: if idx == 0 { DEFAULT_PREGAP_FRAMES } else { 0 },
                            });
                        }
                        Value::Object(m) => {
                            reject_unknown_subfields(
                                m,
                                &[
                                    "source",
                                    "title",
                                    "performer",
                                    "songwriter",
                                    "isrc",
                                    "pregap_frames",
                                ],
                                "tracks entry",
                            )?;
                            let src = opt_str(m, "source")?
                                .filter(|s| !s.trim().is_empty())
                                .ok_or_else(|| format!("tracks[{idx}] requires \"source\" path"))?;
                            let p = PathBuf::from(src);
                            let title = opt_str(m, "title")?
                                .filter(|s| !s.trim().is_empty())
                                .map(str::to_owned)
                                .unwrap_or_else(|| {
                                    p.file_stem()
                                        .and_then(|x| x.to_str())
                                        .unwrap_or("Track")
                                        .to_owned()
                                });
                            let performer = opt_str(m, "performer")?
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or(album_performer)
                                .to_owned();
                            let songwriter = opt_str(m, "songwriter")?.map(str::to_owned);
                            let isrc = opt_str(m, "isrc")?.map(str::to_owned);
                            let pregap_frames = match m.get("pregap_frames") {
                                None | Some(Value::Null) => {
                                    if idx == 0 {
                                        DEFAULT_PREGAP_FRAMES
                                    } else {
                                        0
                                    }
                                }
                                Some(v) => {
                                    let pf = v.as_u64().ok_or_else(|| {
                                        format!(
                                            "tracks[{idx}].pregap_frames must be a non-negative integer"
                                        )
                                    })?;
                                    if pf > MAX_CDDA_DISC_FRAMES {
                                        return Err(format!(
                                            "tracks[{idx}].pregap_frames ({pf}) exceeds Red Book CD-DA maximum ({MAX_CDDA_DISC_FRAMES} frames)"
                                        ));
                                    }
                                    pf
                                }
                            };
                            tracks.push(CddaTrackSpec {
                                source_path: p,
                                title,
                                performer,
                                songwriter,
                                isrc,
                                pregap_frames,
                            });
                        }
                        _ => {
                            return Err(format!(
                                "tracks[{idx}] must be a path string or track object"
                            ));
                        }
                    }
                }
            }
            if tracks.is_empty() {
                if let Some(src) = opt_str(obj, "source")?.filter(|s| !s.trim().is_empty()) {
                    let p = PathBuf::from(src);
                    let title = p
                        .file_stem()
                        .and_then(|x| x.to_str())
                        .unwrap_or("Track 1")
                        .to_owned();
                    tracks.push(CddaTrackSpec {
                        source_path: p,
                        title,
                        performer: album_performer.to_owned(),
                        songwriter: None,
                        isrc: None,
                        pregap_frames: DEFAULT_PREGAP_FRAMES,
                    });
                }
            }
            if tracks.is_empty() {
                return Err("author_cdda requires \"tracks\" or \"source\" audio path".to_owned());
            }

            let default_cue = format!("{}.cue", sanitize_volume_label(album_title));
            let cue_path = resolve_output_path(obj, &default_cue, Some("cue"))?;
            let spec = CddaMasterSpec {
                album_title: album_title.to_owned(),
                album_performer: album_performer.to_owned(),
                songwriter,
                genre,
                date,
                catalog,
                tracks,
                write_cdtext_binary,
            };
            let receipt = master_audio_cdda(&spec, &cue_path, &mut report)?;
            let verified = if verify_after {
                verify::verify_optical_output(&receipt.cue_path)?.to_json()["verified"]
                    .as_bool()
                    .unwrap_or(false)
            } else {
                false
            };
            Ok(json!({
                "action": "author_cdda",
                "format": "audio_cd",
                "output": receipt.cue_path.display().to_string(),
                "cue_path": receipt.cue_path.display().to_string(),
                "bin_path": receipt.bin_path.display().to_string(),
                "cdt_path": receipt.cdt_path.as_ref().map(|p| p.display().to_string()),
                "album_title": receipt.album_title,
                "album_performer": receipt.album_performer,
                "total_frames": receipt.total_frames,
                "total_bytes": receipt.total_bytes,
                "duration_ms": receipt.duration_ms,
                "bin_sha256": receipt.bin_sha256,
                "cue_sha256": receipt.cue_sha256,
                "cdt_sha256": receipt.cdt_sha256,
                "verified": verified,
                "tracks": receipt.tracks.iter().map(|t| json!({
                    "track": t.track_number,
                    "title": t.title,
                    "performer": t.performer,
                    "start_frame": t.start_frame,
                    "index01": t.index01_msf,
                    "pregap_frames": t.pregap_frames,
                    "frame_count": t.frame_count,
                    "byte_len": t.byte_len,
                    "duration_ms": t.duration_ms,
                    "sha256": t.sha256,
                    "peak_sample": t.peak_sample,
                })).collect::<Vec<_>>(),
            }))
        }

        "author_mp3_cd" => {
            let label = opt_str(obj, "volume_label")?
                .or(opt_str(obj, "album_title")?)
                .unwrap_or("MP3_CD");
            let album_title = opt_str(obj, "album_title")?.unwrap_or(label);
            let album_performer = opt_str(obj, "album_performer")?.unwrap_or("Various");
            let genre = opt_str(obj, "genre")?.map(str::to_owned);
            let date = opt_str(obj, "date")?.map(str::to_owned);
            let bitrate_kbps = mp3_bitrate_kbps;
            let write_playlist = opt_bool(obj, "write_playlist", true)?;
            let iso_output = non_blank_opt_str(obj, "iso_output")?.map(PathBuf::from);
            if let Some(ref iso) = iso_output {
                validate_new_iso_path(iso, "iso_output")?;
            }

            let default_iso = format!("{}_MP3.iso", sanitize_volume_label(label));
            let output_path = resolve_output_path(obj, &default_iso, None)?;
            let _ = validate_mp3_cd_output_path(&output_path)?;

            let mut tracks = Vec::new();
            if let Some(arr_val) = obj.get("tracks") {
                let arr = arr_val
                    .as_array()
                    .ok_or("\"tracks\" must be an array of audio track entries")?;
                for (idx, item) in arr.iter().enumerate() {
                    match item {
                        Value::String(s) => {
                            let p = PathBuf::from(s);
                            let default_title = p
                                .file_stem()
                                .and_then(|x| x.to_str())
                                .unwrap_or("Track")
                                .to_owned();
                            tracks.push(Mp3CdTrackSpec {
                                source_path: p,
                                title: default_title,
                                performer: album_performer.to_owned(),
                            });
                        }
                        Value::Object(m) => {
                            reject_unknown_subfields(
                                m,
                                &[
                                    "source",
                                    "title",
                                    "performer",
                                    "songwriter",
                                    "isrc",
                                    "pregap_frames",
                                ],
                                "tracks entry",
                            )?;
                            let src = opt_str(m, "source")?
                                .filter(|s| !s.trim().is_empty())
                                .ok_or_else(|| format!("tracks[{idx}] requires \"source\" path"))?;
                            let p = PathBuf::from(src);
                            let title = opt_str(m, "title")?
                                .filter(|s| !s.trim().is_empty())
                                .map(str::to_owned)
                                .unwrap_or_else(|| {
                                    p.file_stem()
                                        .and_then(|x| x.to_str())
                                        .unwrap_or("Track")
                                        .to_owned()
                                });
                            let performer = opt_str(m, "performer")?
                                .filter(|s| !s.trim().is_empty())
                                .unwrap_or(album_performer)
                                .to_owned();
                            let _ = opt_str(m, "songwriter")?;
                            let _ = opt_str(m, "isrc")?;
                            if let Some(v) = m.get("pregap_frames") {
                                if !v.is_null() {
                                    let pf = v.as_u64().ok_or_else(|| {
                                        format!(
                                            "tracks[{idx}].pregap_frames must be a non-negative integer"
                                        )
                                    })?;
                                    if pf > MAX_CDDA_DISC_FRAMES {
                                        return Err(format!(
                                            "tracks[{idx}].pregap_frames ({pf}) exceeds Red Book CD-DA maximum ({MAX_CDDA_DISC_FRAMES} frames)"
                                        ));
                                    }
                                }
                            }
                            tracks.push(Mp3CdTrackSpec {
                                source_path: p,
                                title,
                                performer,
                            });
                        }
                        _ => {
                            return Err(format!(
                                "tracks[{idx}] must be a path string or track object"
                            ));
                        }
                    }
                }
            }
            if tracks.is_empty() {
                if let Some(src) = opt_str(obj, "source")?.filter(|s| !s.trim().is_empty()) {
                    let p = PathBuf::from(src);
                    let title = p
                        .file_stem()
                        .and_then(|x| x.to_str())
                        .unwrap_or("Track 1")
                        .to_owned();
                    tracks.push(Mp3CdTrackSpec {
                        source_path: p,
                        title,
                        performer: album_performer.to_owned(),
                    });
                }
            }
            if tracks.is_empty() {
                return Err("author_mp3_cd requires \"tracks\" or \"source\" audio path".to_owned());
            }
            let spec = Mp3CdAuthorSpec {
                volume_label: label.to_owned(),
                album_title: album_title.to_owned(),
                album_performer: album_performer.to_owned(),
                genre,
                date,
                bitrate_kbps,
                write_playlist,
                tracks,
                filesystem,
                finalize,
                iso_output,
            };
            let receipt = author_mp3_cd(&spec, &output_path, &mut report)?;
            let verified = if verify_after {
                if let Some(ref iso_r) = receipt.iso_receipt {
                    verify_iso_image(&iso_r.output_path)?.verified
                } else {
                    true
                }
            } else {
                false
            };
            Ok(json!({
                "action": "author_mp3_cd",
                "format": "mp3_cd",
                "output": receipt.output_path.display().to_string(),
                "volume_label": receipt.volume_label,
                "album_title": receipt.album_title,
                "album_performer": receipt.album_performer,
                "bitrate_kbps": receipt.bitrate_kbps,
                "track_count": receipt.track_count,
                "total_bytes": receipt.total_bytes,
                "duration_ms": receipt.duration_ms,
                "playlist_written": receipt.playlist_written,
                "verified": verified,
                "tracks": receipt.tracks.iter().map(|t| json!({
                    "track": t.track_number,
                    "disc_path": t.disc_path,
                    "title": t.title,
                    "performer": t.performer,
                    "source_kind": t.source_kind,
                    "bitrate_kbps": t.bitrate_kbps,
                    "sample_rate": t.sample_rate,
                    "frame_count": t.frame_count,
                    "duration_ms": t.duration_ms,
                    "byte_len": t.byte_len,
                    "sha256": t.sha256,
                })).collect::<Vec<_>>(),
                "file_sha256": receipt.file_sha256,
                "iso": receipt.iso_receipt.as_ref().map(|r| iso_receipt_to_json(r, verified)),
            }))
        }

        "verify" => {
            let target = opt_str(obj, "path")?
                .or(opt_str(obj, "image")?)
                .or(opt_str(obj, "source")?)
                .or(opt_str(obj, "output")?)
                .filter(|s| !s.trim().is_empty())
                .ok_or("verify requires \"path\" (or \"image\" / \"source\")")?;
            report("verifying", 0, 1);
            let verified = verify_optical_output(Path::new(target))?;
            report("verifying", 1, 1);
            let mut resp = verified.to_json();
            resp["action"] = json!("verify");
            Ok(resp)
        }

        "burn_disc" => {
            let img_str = opt_str(obj, "image")?
                .or(opt_str(obj, "source")?)
                .filter(|s| !s.trim().is_empty())
                .ok_or("burn_disc requires \"image\" (or \"source\") pointing to a verified .iso")?;
            let device = opt_str(obj, "device")?
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from);
            let start_lba = match obj.get("start_lba") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .ok_or("start_lba must be a 32-bit unsigned integer")?,
                ),
            };
            let params = OpticalWriteParams {
                write_speed_x: write_speed,
                finalize,
                verify_after_burn: verify_after,
                start_lba,
            };
            let (receipt, sha) = burn_disc_image(
                Path::new(img_str),
                device.as_deref(),
                params,
                &mut report,
            )?;
            Ok(json!({
                "action": "burn_disc",
                "device": receipt.device_path.display().to_string(),
                "profile": receipt.profile_name,
                "start_lba": receipt.start_lba,
                "sectors_written": receipt.sectors_written,
                "bytes_written": receipt.bytes_written,
                "finalized": receipt.finalized,
                "verified": receipt.verified,
                "verified_sectors": receipt.verified_sectors,
                "cdtext_written": receipt.cdtext_written,
                "image_sha256": sha,
            }))
        }

        "burn_audio_cd" => {
            let cue_str = opt_str(obj, "image")?
                .or(opt_str(obj, "source")?)
                .or(opt_str(obj, "path")?)
                .filter(|s| !s.trim().is_empty())
                .ok_or("burn_audio_cd requires \"image\" (or \"source\") pointing to a verified Audio CD .cue sheet")?;
            let cue_path = Path::new(cue_str);
            let is_cue = cue_path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("cue"));
            if !is_cue {
                return Err(format!(
                    "burn_audio_cd expects a .cue Audio CD sheet (got {}); use burn_disc for .iso data/video images",
                    cue_path.display()
                ));
            }
            let device = opt_str(obj, "device")?
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from);
            let params = OpticalWriteParams {
                write_speed_x: write_speed,
                finalize,
                verify_after_burn: verify_after,
                start_lba: None,
            };
            let (receipt, sha, track_count) =
                burn_cdda_image(cue_path, device.as_deref(), params, &mut report)?;
            Ok(json!({
                "action": "burn_audio_cd",
                "format": "audio_cd",
                "track_count": track_count,
                "device": receipt.device_path.display().to_string(),
                "profile": receipt.profile_name,
                "start_lba": receipt.start_lba,
                "sectors_written": receipt.sectors_written,
                "bytes_written": receipt.bytes_written,
                "finalized": receipt.finalized,
                "verified": receipt.verified,
                "verified_sectors": receipt.verified_sectors,
                "cdtext_written": receipt.cdtext_written,
                "image_sha256": sha,
            }))
        }

        other => Err(format!(
            "Unsupported disc_mastering action {other:?}; expected list_burners, master_iso, append_session, author_dvd, author_bdmv, author_cdda, author_mp3_cd, verify, burn_disc, or burn_audio_cd"
        )),
    }
}
