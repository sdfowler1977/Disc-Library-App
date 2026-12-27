//! End-to-end MXF OP1a container operation (`mxf_container`) for CLI, RPC/MCP,
//! and native GUI Operations surfaces.
//!
//! Actions:
//! - `inspect`: streaming parse of KLV, Partitions, RIP, Header Metadata,
//!   Timecode, Tracks, Index Table Segments, and cleanliness status.
//! - `wrap`: streaming, multicore wrap/remux/encode of media inputs (plus
//!   optional multiple audio track files and runtime-configured audio layout)
//!   into a SMPTE ST 377-1 / ST 378 MXF OP1a container preserving source video
//!   and audio precision with zero provenance metadata.
//! - `seek`: O(1) index-table seeking by frame, keyframe, SMPTE 12M timecode,
//!   or millisecond timestamp, with optional in-house frame decode and PNG/PPM
//!   preview export.
//! - `unwrap`: extract video stream and/or individual or all multi-track audio
//!   streams (preserving 16/24/32-bit WAV precision) with optional frame range.
//! - `validate`: streaming SMPTE ST 377-1 / ST 378 structural and zero-provenance audit.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::disc::R;
use crate::media_pipeline::{
    aac_lc, ac3, color, h264, hevc, mkv, mp2, mp4, mpeg2,
    mxf::{
        self, IndexMode, MxfAudioCodec, MxfAudioTrackSpec, MxfBatchPlan, MxfColorSpace,
        MxfEncodeOptions, MxfNativeVideoFrame, MxfPcmChunkSource, MxfReader,
        MxfStreamingAudioTrack, MxfVideoCodec, MxfVideoTrackSpec, MxfWriter, MxfWriterConfig,
        Rational, SmpteTimecode,
    },
    prores,
    source::{self, SourceKind},
};
use crate::memory_budget::ResourceMode;
use crate::settings_registry::Origin;

pub const ACTIONS: [&str; 5] = ["inspect", "wrap", "seek", "unwrap", "validate"];

const ALL_FIELDS: &[&str] = &[
    "action",
    "source",
    "output",
    "video_codec",
    "audio_codec",
    "audio_tracks",
    "audio_sources",
    "sample_rate",
    "channels",
    "bitrate_kbps",
    "kag_size",
    "index_mode",
    "body_partition_interval_frames",
    "include_system_item",
    "write_rip",
    "timecode_start",
    "timecode_drop_frame",
    "colour",
    "title",
    "batch_frames",
    "workers",
    "resource_mode",
    "frame",
    "timecode",
    "timestamp_ms",
    "keyframe_only",
    "decode",
    "preview_output",
    "audio_track",
    "extract_video",
    "extract_audio_dir",
    "start_frame",
    "frame_count",
];

pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "inspect" | "validate" => Ok(&["action", "source"]),
        "seek" => Ok(&[
            "action",
            "source",
            "frame",
            "timecode",
            "timestamp_ms",
            "keyframe_only",
            "decode",
            "preview_output",
        ]),
        "unwrap" => Ok(&[
            "action",
            "source",
            "output",
            "extract_video",
            "extract_audio_dir",
            "audio_track",
            "start_frame",
            "frame_count",
        ]),
        "wrap" => Ok(&[
            "action",
            "source",
            "output",
            "video_codec",
            "audio_codec",
            "audio_tracks",
            "audio_sources",
            "sample_rate",
            "channels",
            "bitrate_kbps",
            "kag_size",
            "index_mode",
            "body_partition_interval_frames",
            "include_system_item",
            "write_rip",
            "timecode_start",
            "timecode_drop_frame",
            "colour",
            "title",
            "batch_frames",
            "workers",
            "resource_mode",
        ]),
        other => Err(format!(
            "Unknown mxf_container action {other:?} (expected inspect, wrap, seek, unwrap, or validate)"
        )),
    }
}

pub fn validate_defaults(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or_else(|| "mxf_container defaults must be a JSON object".to_owned())?;
    for key in map.keys() {
        if !ALL_FIELDS.contains(&key.as_str()) {
            return Err(format!("mxf_container: unknown setting field {key:?}"));
        }
    }
    validate_common_options(map)
}

pub fn validate_request(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or_else(|| "mxf_container: expected a JSON object".to_owned())?;
    let action = map
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("inspect");
    let allowed = allowed_fields_for_action(action)?;
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "mxf_container ({action}): unsupported field {key:?}"
            ));
        }
    }
    validate_common_options(map)
}

fn validate_common_options(map: &Map<String, Value>) -> R<()> {
    if let Some(vc) = map.get("video_codec").and_then(Value::as_str) {
        if !vc.trim().is_empty() && !vc.eq_ignore_ascii_case("copy") {
            MxfVideoCodec::parse(vc)?;
        }
    }
    if let Some(ac) = map.get("audio_codec").and_then(Value::as_str) {
        if !ac.trim().is_empty() && !ac.eq_ignore_ascii_case("copy") {
            MxfAudioCodec::parse(ac)?;
        }
    }
    if let Some(im) = map.get("index_mode").and_then(Value::as_str) {
        if !im.trim().is_empty() {
            IndexMode::parse(im)?;
        }
    }
    if let Some(cs) = map.get("colour").and_then(Value::as_str) {
        if !cs.trim().is_empty() {
            MxfColorSpace::parse(cs)?;
        }
    }
    if let Some(tc) = map.get("timecode_start").and_then(Value::as_str) {
        if !tc.trim().is_empty() {
            SmpteTimecode::parse(tc)?;
        }
    }
    if let Some(tc) = map.get("timecode").and_then(Value::as_str) {
        if !tc.trim().is_empty() {
            SmpteTimecode::parse(tc)?;
        }
    }
    if let Some(kag) = map.get("kag_size").and_then(Value::as_u64) {
        if kag == 0 {
            return Err("kag_size must be at least 1".into());
        }
    }
    if let Some(sr) = map.get("sample_rate").and_then(Value::as_u64) {
        if sr == 0 {
            return Err("sample_rate must be at least 1 Hz".into());
        }
    }
    if let Some(ch) = map.get("channels").and_then(Value::as_u64) {
        if ch == 0 {
            return Err("channels must be at least 1".into());
        }
    }
    if let Some(rm) = map.get("resource_mode").and_then(Value::as_str) {
        let trimmed = rm.trim();
        if !trimmed.is_empty()
            && !trimmed.eq_ignore_ascii_case("auto")
            && ResourceMode::parse_strict(trimmed).is_none()
        {
            return Err(format!(
                "Invalid resource_mode {rm:?} (expected auto, standard, performance, or yolo)"
            ));
        }
    }
    Ok(())
}

/// Dispatch the `mxf_container` operation.
pub fn operation(input: &Value) -> R<Value> {
    validate_request(input)?;
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("inspect");
    match action {
        "inspect" => op_inspect(input),
        "wrap" => op_wrap(input),
        "seek" => op_seek(input),
        "unwrap" => op_unwrap(input),
        "validate" => op_validate(input),
        other => Err(format!("Unsupported mxf_container action {other:?}")),
    }
}

fn require_source(input: &Value) -> R<PathBuf> {
    let raw = input
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "mxf_container requires a source file path".to_owned())?;
    let path = PathBuf::from(raw);
    if !path.is_file() {
        return Err(format!("Source file does not exist: {}", path.display()));
    }
    Ok(path)
}

fn op_inspect(input: &Value) -> R<Value> {
    let source = require_source(input)?;
    let mut reader = MxfReader::open(&source)?;
    let report = reader.validate_streaming();
    let meta = reader.metadata();
    let edit_rate = reader.edit_rate();

    let partitions: Vec<Value> = reader
        .partitions()
        .iter()
        .map(|p| {
            json!({
                "kind": format!("{:?}", p.kind),
                "status": format!("{:?}", p.status),
                "file_offset": p.file_offset,
                "kag_size": p.kag_size,
                "this_partition": p.this_partition,
                "previous_partition": p.previous_partition,
                "footer_partition": p.footer_partition,
                "header_byte_count": p.header_byte_count,
                "index_byte_count": p.index_byte_count,
                "index_sid": p.index_sid,
                "body_offset": p.body_offset,
                "body_sid": p.body_sid,
            })
        })
        .collect();

    let video_json = meta.video.as_ref().map(|v| {
        json!({
            "track_id": v.track_id,
            "track_number": format!("0x{:08x}", v.track_number),
            "track_name": v.track_name,
            "codec": v.codec.map(|c| c.key()).unwrap_or("unknown"),
            "coding_ul": v.coding_ul.to_hex(),
            "width": v.width,
            "height": v.height,
            "edit_rate": [v.edit_rate.num, v.edit_rate.den],
            "aspect_ratio": [v.aspect_ratio.num, v.aspect_ratio.den],
            "interlaced": v.interlaced,
            "component_depth": v.component_depth,
            "horiz_subsampling": v.horiz_subsampling,
            "vert_subsampling": v.vert_subsampling,
            "colour": v.color_space.key(),
            "duration": v.duration,
        })
    });

    let audio_json: Vec<Value> = meta
        .audio_tracks
        .iter()
        .enumerate()
        .map(|(i, a)| {
            json!({
                "track_index": i,
                "track_id": a.track_id,
                "track_number": format!("0x{:08x}", a.track_number),
                "track_name": a.track_name,
                "codec": a.codec.key(),
                "compression_ul": a.compression_ul.to_hex(),
                "sample_rate": a.sample_rate,
                "channels": a.channels,
                "bits_per_sample": a.bits_per_sample,
                "duration": a.duration,
            })
        })
        .collect();

    let index_json: Vec<Value> = reader
        .index_segments()
        .iter()
        .map(|s| {
            json!({
                "is_cbr": s.is_cbr(),
                "start_position": s.index_start_position,
                "duration": s.index_duration,
                "edit_unit_byte_count": s.edit_unit_byte_count,
                "index_sid": s.index_sid,
                "body_sid": s.body_sid,
                "slice_count": s.slice_count,
                "delta_entry_count": s.delta_entries.len(),
                "index_entry_count": s.index_entries.len(),
            })
        })
        .collect();

    Ok(json!({
        "action": "inspect",
        "source": source.display().to_string(),
        "file_bytes": reader.file_len(),
        "operational_pattern": meta.operational_pattern.to_hex(),
        "is_op1a": mxf::is_op1a_ul(meta.operational_pattern),
        "title": meta.title,
        "edit_rate": [edit_rate.num, edit_rate.den],
        "edit_units": reader.edit_unit_count(),
        "duration_seconds": reader.duration_seconds(),
        "start_timecode": reader.start_timecode().format(),
        "timecode_drop_frame": reader.start_timecode().drop_frame,
        "timecode_base": meta.timecode_base,
        "primer_entries": meta.primer_entries,
        "partitions": partitions,
        "rip_entries": reader.rip().len(),
        "video": video_json,
        "audio_tracks": audio_json,
        "index_segments": index_json,
        "validation": {
            "valid": report.is_valid(),
            "valid_klv": report.valid_klv,
            "is_op1a": report.is_op1a,
            "has_header_partition": report.has_header_partition,
            "has_footer_partition": report.has_footer_partition,
            "has_rip": report.has_rip,
            "has_index_table": report.has_index_table,
            "clean_metadata": report.clean_metadata,
            "findings": report.findings,
        }
    }))
}

fn op_validate(input: &Value) -> R<Value> {
    let source = require_source(input)?;
    let mut reader = MxfReader::open(&source)?;
    let report = reader.validate_streaming();
    let audit = crate::output_audit::audit_file(&source)?;
    let mut findings = report.findings.clone();
    for f in &audit.findings {
        if !findings.contains(f) {
            findings.push(f.clone());
        }
    }
    Ok(json!({
        "action": "validate",
        "source": source.display().to_string(),
        "valid": report.is_valid() && audit.clean,
        "clean": audit.clean && report.clean_metadata,
        "container": audit.container,
        "bytes": audit.bytes,
        "digest": audit.digest,
        "valid_klv": report.valid_klv,
        "is_op1a": report.is_op1a,
        "has_header_partition": report.has_header_partition,
        "has_footer_partition": report.has_footer_partition,
        "has_rip": report.has_rip,
        "has_index_table": report.has_index_table,
        "partition_count": report.partition_count,
        "index_segment_count": report.index_segment_count,
        "indexed_edit_units": report.indexed_edit_units,
        "clean_metadata": report.clean_metadata,
        "findings": findings,
    }))
}

fn op_seek(input: &Value) -> R<Value> {
    let source = require_source(input)?;
    let mut reader = MxfReader::open(&source)?;
    let keyframe_only = input
        .get("keyframe_only")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let decode_flag = input
        .get("decode")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let preview_output = input
        .get("preview_output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let loc = if let Some(tc_raw) = input
        .get("timecode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let tc = SmpteTimecode::parse(tc_raw)?;
        let res = reader.seek_timecode(tc)?;
        if keyframe_only {
            reader.seek_keyframe(res.resolved_edit_unit)?
        } else {
            res
        }
    } else if let Some(ms) = input.get("timestamp_ms").and_then(Value::as_u64) {
        let res = reader.seek_ms(ms)?;
        if keyframe_only {
            reader.seek_keyframe(res.resolved_edit_unit)?
        } else {
            res
        }
    } else {
        let frame = input.get("frame").and_then(Value::as_u64).unwrap_or(0);
        if keyframe_only {
            reader.seek_keyframe(frame)?
        } else {
            reader.seek_frame(frame)?
        }
    };

    let cp = reader.read_content_package(loc.resolved_edit_unit)?;
    let audio_track_bytes: Vec<usize> = cp.audio.iter().map(Vec::len).collect();

    let mut decoded_info = Value::Null;
    if decode_flag || preview_output.is_some() {
        let frame = reader.decode_video_frame(loc.resolved_edit_unit)?;
        let mean_luma = if frame.y.is_empty() {
            0.0
        } else {
            frame.y.iter().map(|&b| f64::from(b)).sum::<f64>() / frame.y.len() as f64
        };
        let mut saved_preview = None;
        if let Some(out_path) = &preview_output {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("Create preview directory: {e}"))?;
                }
            }
            write_decoded_frame_image(&frame, out_path)?;
            saved_preview = Some(out_path.display().to_string());
        }
        decoded_info = json!({
            "width": frame.width,
            "height": frame.height,
            "bit_depth": frame.bit_depth,
            "chroma_422": frame.chroma_422,
            "mean_luma": mean_luma,
            "preview_output": saved_preview,
        });
    }

    Ok(json!({
        "action": "seek",
        "source": source.display().to_string(),
        "requested_edit_unit": loc.requested_edit_unit,
        "resolved_edit_unit": loc.resolved_edit_unit,
        "keyframe_edit_unit": loc.keyframe_edit_unit,
        "file_offset": loc.file_offset,
        "stream_offset": loc.stream_offset,
        "partition_index": loc.partition_index,
        "flags": loc.flags,
        "random_access": (loc.flags & 0x80) != 0,
        "timecode": loc.timecode.format(),
        "system_item_timecode": cp.timecode.map(|t| t.format()),
        "via_index_table": loc.via_index_table,
        "cbr_index": loc.cbr_index,
        "video_bytes": cp.video.as_ref().map_or(0, Vec::len),
        "audio_track_bytes": audio_track_bytes,
        "decoded": decoded_info,
    }))
}

fn op_unwrap(input: &Value) -> R<Value> {
    let source = require_source(input)?;
    let mut reader = MxfReader::open(&source)?;
    let meta = reader.metadata().clone();
    let total = reader.edit_unit_count();
    let start_frame = input
        .get("start_frame")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if total > 0 && start_frame >= total {
        return Err(format!(
            "start_frame {start_frame} out of range (MXF has {total} edit units)"
        ));
    }
    let frame_count = input
        .get("frame_count")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| total.saturating_sub(start_frame));
    let end_frame = start_frame.saturating_add(frame_count).min(total);

    let extract_video_path = input
        .get("extract_video")
        .and_then(Value::as_str)
        .or_else(|| input.get("output").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let extract_audio_dir = input
        .get("extract_audio_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let selected_audio_track = input
        .get("audio_track")
        .and_then(Value::as_u64)
        .map(|v| v as usize);

    if extract_video_path.is_none() && extract_audio_dir.is_none() {
        return Err("mxf_container unwrap requires output/extract_video or extract_audio_dir".into());
    }

    let mut video_bytes_written = 0u64;
    let mut video_frames_written = 0u64;
    let mut video_out_str: Option<String> = None;

    if let Some(vpath) = extract_video_path {
        if let Some(parent) = vpath.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("Create output folder: {e}"))?;
            }
        }
        let ext = vpath
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "mp4" | "mov" | "mkv") {
            let mut req = crate::file_convert::ConvertRequest::new(source.clone(), vpath.clone());
            req.lossless = false;
            crate::file_convert::convert_file(&req, |_| Ok(()))?;
            video_bytes_written = fs::metadata(&vpath).map(|m| m.len()).unwrap_or(0);
            video_frames_written = end_frame.saturating_sub(start_frame);
            video_out_str = Some(vpath.display().to_string());
        } else if ext == "wav" {
            let ti = selected_audio_track.unwrap_or(0);
            let decoded = reader.decode_audio_track(ti, start_frame, Some(end_frame - start_frame))?;
            write_wav_pcm_native(
                &vpath,
                decoded.sample_rate,
                decoded.channels as u16,
                decoded.bits_per_sample,
                &decoded.pcm_full_i32,
            )?;
            video_bytes_written = fs::metadata(&vpath).map(|m| m.len()).unwrap_or(0);
            video_out_str = Some(vpath.display().to_string());
        } else {
            let mut vf = File::create(&vpath)
                .map_err(|e| format!("Create {}: {e}", vpath.display()))?;
            for eu in start_frame..end_frame {
                let cp = reader.read_content_package(eu)?;
                if let Some(vb) = cp.video {
                    vf.write_all(&vb).map_err(|e| format!("Write video essence: {e}"))?;
                    video_bytes_written += vb.len() as u64;
                    video_frames_written += 1;
                }
            }
            vf.flush().map_err(|e| format!("Flush video essence: {e}"))?;
            video_out_str = Some(vpath.display().to_string());
        }
    }

    let mut extracted_audio_files = Vec::new();
    if let Some(adir) = extract_audio_dir {
        fs::create_dir_all(&adir).map_err(|e| format!("Create audio extract dir: {e}"))?;
        let indices: Vec<usize> = match selected_audio_track {
            Some(idx) => vec![idx],
            None => (0..meta.audio_tracks.len()).collect(),
        };
        for ti in indices {
            let decoded =
                reader.decode_audio_track(ti, start_frame, Some(end_frame - start_frame))?;
            let fname = format!("track_{:02}.wav", ti + 1);
            let out_wav = adir.join(fname);
            write_wav_pcm_native(
                &out_wav,
                decoded.sample_rate,
                decoded.channels as u16,
                decoded.bits_per_sample,
                &decoded.pcm_full_i32,
            )?;
            extracted_audio_files.push(json!({
                "track_index": ti,
                "track_name": decoded.track_name,
                "path": out_wav.display().to_string(),
                "sample_rate": decoded.sample_rate,
                "channels": decoded.channels,
                "bits_per_sample": decoded.bits_per_sample,
                "samples_per_channel": decoded.pcm_full_i32.len() / decoded.channels.max(1) as usize,
            }));
        }
    }

    Ok(json!({
        "action": "unwrap",
        "source": source.display().to_string(),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "video_output": video_out_str,
        "video_frames_written": video_frames_written,
        "video_bytes_written": video_bytes_written,
        "audio_outputs": extracted_audio_files,
    }))
}

#[derive(Clone, Debug)]
struct AudioLayoutPolicy {
    /// Explicit track count override (`Some(0)` strips audio, `Some(n)` enforces exact `n` tracks).
    target_track_count: Option<usize>,
    /// Explicit sample rate override (Hz), or `None` to preserve source rate (falling back to default).
    target_sample_rate: Option<u32>,
    /// Explicit channels-per-track override, or `None` to preserve source channels.
    target_channels: Option<u32>,
    /// Default sample rate for padded/generated tracks when not explicitly overridden.
    default_sample_rate: u32,
    /// Default channel count for padded/generated tracks when not explicitly overridden.
    default_channels: u32,
}

/// Streaming full-precision PCM audio track ready for layout conformance and MXF encoding.
struct OpenedAudioStream {
    name: String,
    codec: MxfAudioCodec,
    sample_rate: u32,
    channels: u32,
    source: Box<dyn MxfPcmChunkSource>,
}

fn read_non_default_setting_u64(
    settings: &crate::settings_registry::SettingsRegistry,
    key: &str,
) -> Option<u64> {
    let (val, origin) = settings.get_with_origin(key).ok()?;
    if origin == Origin::BuiltInDefault {
        return None;
    }
    val.as_int().and_then(|v| u64::try_from(v).ok())
}

fn op_wrap(input: &Value) -> R<Value> {
    let source = require_source(input)?;
    let output_raw = input
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "mxf_container wrap requires an output .mxf path".to_owned())?;
    let output = PathBuf::from(output_raw);
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create output folder: {e}"))?;
        }
    }

    let settings = crate::engine_cli::runtime_settings().unwrap_or_default();
    let cfg_video_codec = input
        .get("video_codec")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| settings.get_text("mxf.video_codec").ok())
        .unwrap_or_else(|| "prores_422".to_owned());
    let cfg_audio_codec = input
        .get("audio_codec")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| settings.get_text("mxf.audio_codec").ok())
        .unwrap_or_else(|| "pcm24".to_owned());
    let kag_size = input
        .get("kag_size")
        .and_then(Value::as_u64)
        .or_else(|| settings.get_int("mxf.kag_size").ok().and_then(|v| u64::try_from(v).ok()))
        .unwrap_or(512)
        .max(1) as u32;
    let index_mode_str = input
        .get("index_mode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| settings.get_text("mxf.index_mode").ok())
        .unwrap_or_else(|| "auto".to_owned());
    let index_mode = IndexMode::parse(&index_mode_str)?;
    let body_interval = input
        .get("body_partition_interval_frames")
        .and_then(Value::as_u64)
        .or_else(|| {
            settings
                .get_int("mxf.body_partition_interval_frames")
                .ok()
                .and_then(|v| u64::try_from(v).ok())
        })
        .unwrap_or(0) as u32;
    let include_system_item = input
        .get("include_system_item")
        .and_then(Value::as_bool)
        .or_else(|| settings.get_bool("mxf.include_system_item").ok())
        .unwrap_or(true);
    let write_rip = input
        .get("write_rip")
        .and_then(Value::as_bool)
        .or_else(|| settings.get_bool("mxf.write_rip").ok())
        .unwrap_or(true);
    let bitrate_kbps = input
        .get("bitrate_kbps")
        .and_then(Value::as_u64)
        .or_else(|| {
            settings
                .get_int("mxf.video_bitrate_kbps")
                .ok()
                .and_then(|v| u64::try_from(v).ok())
        })
        .unwrap_or(50_000) as u32;
    let tc_str = input
        .get("timecode_start")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| settings.get_text("mxf.timecode_start").ok())
        .unwrap_or_else(|| "01:00:00:00".to_owned());
    let mut start_tc = SmpteTimecode::parse(&tc_str)?;
    if let Some(df) = input
        .get("timecode_drop_frame")
        .and_then(Value::as_bool)
        .or_else(|| settings.get_bool("mxf.timecode_drop_frame").ok())
    {
        if df {
            start_tc.drop_frame = true;
        }
    }
    let colour_str = input
        .get("colour")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| settings.get_text("mxf.transfer_characteristic").ok())
        .unwrap_or_else(|| "bt709".to_owned());
    let color_space = MxfColorSpace::parse(&colour_str)?;
    let title = input
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();

    let requested_batch_frames = input
        .get("batch_frames")
        .and_then(Value::as_u64)
        .or_else(|| {
            settings
                .get_int("mxf.batch_frames")
                .ok()
                .and_then(|v| u64::try_from(v).ok())
        })
        .and_then(|v| (v > 0).then_some(v as usize));
    let requested_workers = input
        .get("workers")
        .and_then(Value::as_u64)
        .or_else(|| {
            settings
                .get_int("mxf.workers")
                .ok()
                .and_then(|v| u64::try_from(v).ok())
        })
        .and_then(|v| (v > 0).then_some(v as usize));
    let requested_resource_mode = input
        .get("resource_mode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(|s| {
            ResourceMode::parse_strict(s).ok_or_else(|| {
                format!(
                    "Invalid resource_mode {s:?} (expected auto, standard, performance, or yolo)"
                )
            })
        })
        .transpose()?;
    let encode_options = MxfEncodeOptions {
        resource_mode: requested_resource_mode,
        batch_frames: requested_batch_frames,
        workers: requested_workers,
    };

    // Wire mxf.audio_tracks, mxf.audio_sample_rate_hz, mxf.audio_channels_per_track
    // and corresponding request fields audio_tracks, sample_rate, channels.
    let target_track_count = input
        .get("audio_tracks")
        .and_then(Value::as_u64)
        .or_else(|| read_non_default_setting_u64(&settings, "mxf.audio_tracks"))
        .map(|v| v as usize);
    let target_sample_rate = input
        .get("sample_rate")
        .and_then(Value::as_u64)
        .or_else(|| read_non_default_setting_u64(&settings, "mxf.audio_sample_rate_hz"))
        .map(|v| v.max(1) as u32);
    let target_channels = input
        .get("channels")
        .and_then(Value::as_u64)
        .or_else(|| read_non_default_setting_u64(&settings, "mxf.audio_channels_per_track"))
        .map(|v| v.max(1) as u32);
    let default_sample_rate = settings
        .get_int("mxf.audio_sample_rate_hz")
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(48_000)
        .max(1);
    let default_channels = settings
        .get_int("mxf.audio_channels_per_track")
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(2)
        .max(1);
    let audio_layout = AudioLayoutPolicy {
        target_track_count,
        target_sample_rate,
        target_channels,
        default_sample_rate,
        default_channels,
    };

    let copy_audio = cfg_audio_codec.eq_ignore_ascii_case("copy");
    let default_audio_codec = if copy_audio {
        MxfAudioCodec::Pcm24Le
    } else {
        MxfAudioCodec::parse(&cfg_audio_codec)?
    };

    // Open optional external multi-track audio sources as streaming readers at full precision.
    let mut extra_audio_streams: Vec<OpenedAudioStream> = Vec::new();
    if let Some(arr) = input.get("audio_sources").and_then(Value::as_array) {
        for (idx, item) in arr.iter().enumerate() {
            let apath = item
                .get("path")
                .and_then(Value::as_str)
                .or_else(|| item.as_str())
                .ok_or_else(|| format!("audio_sources[{idx}] requires a path"))?;
            let (sr, ch, stream_src) = open_audio_file_stream(Path::new(apath))?;
            let tname = item
                .get("track_name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("Sound {}", idx + 1));
            let tcodec = item
                .get("codec")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(MxfAudioCodec::parse)
                .transpose()?
                .unwrap_or(default_audio_codec);
            extra_audio_streams.push(OpenedAudioStream {
                name: tname,
                codec: tcodec,
                sample_rate: sr,
                channels: ch,
                source: stream_src,
            });
        }
    }

    let copy_video = cfg_video_codec.eq_ignore_ascii_case("copy");
    let target_vcodec = if copy_video {
        None
    } else {
        Some(MxfVideoCodec::parse(&cfg_video_codec)?)
    };

    let src_kind = source::detect(&source)?;

    // Fast path: lossless copy wrap of H.264/HEVC/ProRes/FFV1 MP4 video while
    // honoring audio_codec (copy OR streaming transcode to pcm24/pcm16/mp2/ac3/etc.),
    // audio layout (audio_tracks/sample_rate/channels), audio_sources, and
    // stripping all non-playback metadata (H.264/HEVC SEI and AAC ID_FIL!).
    if copy_video && src_kind == SourceKind::Mp4 {
        let (sum, plan) = wrap_mp4_copy_video_to_mxf(
            &source,
            &output,
            &title,
            color_space,
            start_tc,
            kag_size,
            index_mode,
            body_interval,
            include_system_item,
            write_rip,
            copy_audio,
            default_audio_codec,
            &audio_layout,
            extra_audio_streams,
            encode_options,
        )?;
        return build_wrap_response(&source, &output, sum, plan);
    }

    // Streaming multicore transcode preserving native bit depth (10-bit ProRes/HEVC,
    // 4:2:2 chroma, 24/32-bit PCM) without buffering full video or audio tracks in memory.
    let vcodec = target_vcodec.unwrap_or(MxfVideoCodec::ProRes422);
    let (summary, plan) = transcode_source_streaming_to_mxf(
        &source,
        src_kind,
        &output,
        vcodec,
        bitrate_kbps,
        color_space,
        start_tc,
        kag_size,
        index_mode,
        body_interval,
        include_system_item,
        write_rip,
        &title,
        default_audio_codec,
        &audio_layout,
        extra_audio_streams,
        encode_options,
    )?;

    build_wrap_response(&source, &output, summary, plan)
}

fn build_wrap_response(
    source: &Path,
    output: &Path,
    summary: mxf::MxfWriteSummary,
    plan: MxfBatchPlan,
) -> R<Value> {
    let mut reader = MxfReader::open(output)?;
    let report = reader.validate_streaming();
    let audio_track_details: Vec<Value> = reader
        .metadata()
        .audio_tracks
        .iter()
        .map(|a| {
            json!({
                "track_name": a.track_name,
                "codec": a.codec.key(),
                "sample_rate": a.sample_rate,
                "channels": a.channels,
                "bits_per_sample": a.bits_per_sample,
            })
        })
        .collect();
    Ok(json!({
        "action": "wrap",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "edit_units": summary.edit_units,
        "total_bytes": summary.total_bytes,
        "partition_count": summary.partition_count,
        "index_cbr": summary.index_cbr,
        "has_rip": summary.has_rip,
        "footer_partition_offset": summary.footer_partition_offset,
        "start_timecode": reader.start_timecode().format(),
        "video_codec": reader.metadata().video.as_ref().and_then(|v| v.codec).map(|c| c.key()),
        "audio_tracks": reader.metadata().audio_tracks.len(),
        "audio_track_details": audio_track_details,
        "resource_mode": plan.mode.key(),
        "batch_frames": plan.batch_frames,
        "workers": plan.workers,
        "uncapped_yolo": plan.uncapped_yolo,
        "valid": report.is_valid(),
        "clean_metadata": report.clean_metadata,
        "findings": report.findings,
    }))
}

/// Infinite zero-sample PCM producer for padded silent audio tracks (O(1) RAM).
struct SilenceAudioStreamSource {
    channels: usize,
}

impl MxfPcmChunkSource for SilenceAudioStreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let frames = max_frames.max(1);
        Ok(vec![0i32; frames * self.channels])
    }
}

/// Streaming channel remapper and sliding-window linear resampler over full-scale
/// signed 32-bit PCM so layout conformance operates in O(1 chunk) memory.
struct ConformingAudioStreamSource {
    inner: Box<dyn MxfPcmChunkSource>,
    src_ch: usize,
    dst_ch: usize,
    src_sr: u32,
    dst_sr: u32,
    buf: VecDeque<i32>,
    base_src_frame: u64,
    total_src_frames: u64,
    out_frame_cursor: u64,
    eof: bool,
}

impl ConformingAudioStreamSource {
    fn new(
        inner: Box<dyn MxfPcmChunkSource>,
        src_ch: u32,
        dst_ch: u32,
        src_sr: u32,
        dst_sr: u32,
    ) -> Self {
        Self {
            inner,
            src_ch: src_ch.max(1) as usize,
            dst_ch: dst_ch.max(1) as usize,
            src_sr: src_sr.max(1),
            dst_sr: dst_sr.max(1),
            buf: VecDeque::new(),
            base_src_frame: 0,
            total_src_frames: 0,
            out_frame_cursor: 0,
            eof: false,
        }
    }

    fn pull_remapped_chunk(&mut self, frames: usize) -> R<bool> {
        let raw = self.inner.pull_interleaved_i32(frames.max(512))?;
        if raw.is_empty() {
            self.eof = true;
            return Ok(false);
        }
        let remapped = if self.src_ch == self.dst_ch {
            raw
        } else {
            remap_pcm_channels_i32(&raw, self.src_ch, self.dst_ch)
        };
        let got_frames = (remapped.len() / self.dst_ch) as u64;
        self.total_src_frames += got_frames;
        self.buf.extend(remapped);
        Ok(got_frames > 0)
    }
}

impl MxfPcmChunkSource for ConformingAudioStreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let want = max_frames.max(1);
        if self.src_sr == self.dst_sr {
            let raw = self.inner.pull_interleaved_i32(want)?;
            if raw.is_empty() {
                return Ok(Vec::new());
            }
            if self.src_ch == self.dst_ch {
                return Ok(raw);
            }
            return Ok(remap_pcm_channels_i32(&raw, self.src_ch, self.dst_ch));
        }

        let ratio = f64::from(self.src_sr) / f64::from(self.dst_sr);
        let ch = self.dst_ch;
        let mut out = Vec::with_capacity(want.min(4096) * ch);
        for _ in 0..want {
            let pos = self.out_frame_cursor as f64 * ratio;
            let i0 = pos.floor() as u64;
            let i1 = i0 + 1;
            let frac = pos - i0 as f64;

            while !self.eof && self.total_src_frames <= i1 {
                if !self.pull_remapped_chunk(1024)? {
                    break;
                }
            }
            if self.eof {
                if self.total_src_frames == 0 {
                    break;
                }
                let dst_total = ((u128::from(self.total_src_frames) * u128::from(self.dst_sr)
                    + u128::from(self.src_sr / 2))
                    / u128::from(self.src_sr))
                .max(1) as u64;
                if self.out_frame_cursor >= dst_total {
                    break;
                }
            }

            let max_idx = self.total_src_frames.saturating_sub(1);
            let c0 = i0.min(max_idx);
            let c1 = i1.min(max_idx);

            while self.base_src_frame < c0 && self.buf.len() >= ch {
                self.buf.drain(..ch);
                self.base_src_frame += 1;
            }
            let off0 = (c0.saturating_sub(self.base_src_frame) as usize) * ch;
            let off1 = (c1.saturating_sub(self.base_src_frame) as usize) * ch;
            if off0 + ch > self.buf.len() || off1 + ch > self.buf.len() {
                break;
            }
            for c in 0..ch {
                let s0 = f64::from(self.buf[off0 + c]);
                let s1 = f64::from(self.buf[off1 + c]);
                let v = (s0 + (s1 - s0) * frac)
                    .round()
                    .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
                out.push(v);
            }
            self.out_frame_cursor += 1;
        }
        Ok(out)
    }
}

/// Apply runtime `audio_tracks`, `sample_rate`, and `channels` layout policy to
/// streaming full-precision PCM sources without loading whole tracks in memory.
fn conform_audio_streams(
    mut tracks: Vec<OpenedAudioStream>,
    default_codec: MxfAudioCodec,
    layout: &AudioLayoutPolicy,
) -> R<Vec<(MxfAudioTrackSpec, MxfStreamingAudioTrack)>> {
    if let Some(target_n) = layout.target_track_count {
        if target_n == 0 {
            return Ok(Vec::new());
        }
        tracks.truncate(target_n);
    }

    let mut out = Vec::with_capacity(
        layout
            .target_track_count
            .unwrap_or(tracks.len())
            .max(tracks.len()),
    );
    for trk in tracks {
        let dst_ch = layout.target_channels.unwrap_or(trk.channels).max(1);
        let dst_sr = layout.target_sample_rate.unwrap_or(trk.sample_rate).max(1);
        let source: Box<dyn MxfPcmChunkSource> =
            if dst_ch == trk.channels && dst_sr == trk.sample_rate {
                trk.source
            } else {
                Box::new(ConformingAudioStreamSource::new(
                    trk.source,
                    trk.channels,
                    dst_ch,
                    trk.sample_rate,
                    dst_sr,
                ))
            };
        out.push(MxfStreamingAudioTrack::from_stream_source(
            trk.name,
            trk.codec,
            dst_sr,
            dst_ch,
            source,
        )?);
    }

    if let Some(target_n) = layout.target_track_count {
        let pad_sr = layout.target_sample_rate.unwrap_or(layout.default_sample_rate);
        let pad_ch = layout.target_channels.unwrap_or(layout.default_channels);
        while out.len() < target_n {
            let idx = out.len() + 1;
            let silence = Box::new(SilenceAudioStreamSource {
                channels: pad_ch.max(1) as usize,
            });
            out.push(MxfStreamingAudioTrack::from_stream_source(
                format!("Sound {idx}"),
                default_codec,
                pad_sr,
                pad_ch,
                silence,
            )?);
        }
    }

    Ok(out)
}

/// Deterministic channel remapping (downmix / upmix) on full-scale signed 32-bit PCM.
fn remap_pcm_channels_i32(samples: &[i32], src_ch: usize, dst_ch: usize) -> Vec<i32> {
    if src_ch == 0 || dst_ch == 0 || src_ch == dst_ch {
        return samples.to_vec();
    }
    let frames = samples.len() / src_ch;
    let mut out = Vec::with_capacity(frames * dst_ch);
    for f in 0..frames {
        let base = f * src_ch;
        if dst_ch == 1 {
            let sum: i64 = samples[base..base + src_ch].iter().map(|&s| i64::from(s)).sum();
            out.push((sum / src_ch as i64).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
        } else if src_ch == 1 {
            let s = samples[base];
            for _ in 0..dst_ch {
                out.push(s);
            }
        } else {
            for c in 0..dst_ch {
                if c < src_ch {
                    out.push(samples[base + c]);
                } else {
                    out.push(samples[base + (c % src_ch)]);
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mp4PcmFormat {
    U8,
    S16Le,
    S16Be,
    S24Le,
    S24Be,
    S32Le,
    S32Be,
    F32Le,
    F32Be,
}

impl Mp4PcmFormat {
    fn from_track(track: &mp4::Mp4Track) -> Option<Self> {
        match track.codec.as_str() {
            "raw " => Some(Self::U8),
            "sowt" => Some(Self::S16Le),
            "twos" => Some(Self::S16Be),
            "in24" => Some(if track.pcm_little_endian {
                Self::S24Le
            } else {
                Self::S24Be
            }),
            "in32" => Some(if track.pcm_little_endian {
                Self::S32Le
            } else {
                Self::S32Be
            }),
            "fl32" => Some(if track.pcm_little_endian {
                Self::F32Le
            } else {
                Self::F32Be
            }),
            "lpcm" => {
                let bits = if track.pcm_bits_per_sample > 0 {
                    track.pcm_bits_per_sample
                } else {
                    16
                };
                match (bits, track.pcm_little_endian, track.pcm_is_float) {
                    (8, _, false) => Some(Self::U8),
                    (16, true, false) => Some(Self::S16Le),
                    (16, false, false) => Some(Self::S16Be),
                    (24, true, false) => Some(Self::S24Le),
                    (24, false, false) => Some(Self::S24Be),
                    (32, true, false) => Some(Self::S32Le),
                    (32, false, false) => Some(Self::S32Be),
                    (32, true, true) => Some(Self::F32Le),
                    (32, false, true) => Some(Self::F32Be),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::S16Le | Self::S16Be => 2,
            Self::S24Le | Self::S24Be => 3,
            Self::S32Le | Self::S32Be | Self::F32Le | Self::F32Be => 4,
        }
    }

    fn decode_into_i32(self, pending: &mut Vec<u8>, out: &mut VecDeque<i32>) {
        let bps = self.bytes_per_sample();
        let valid = (pending.len() / bps) * bps;
        if valid == 0 {
            return;
        }
        match self {
            Self::U8 => {
                for &b in &pending[..valid] {
                    out.push_back((i32::from(b) - 128) << 24);
                }
            }
            Self::S16Le => {
                for c in pending[..valid].chunks_exact(2) {
                    out.push_back(i32::from(i16::from_le_bytes([c[0], c[1]])) << 16);
                }
            }
            Self::S16Be => {
                for c in pending[..valid].chunks_exact(2) {
                    out.push_back(i32::from(i16::from_be_bytes([c[0], c[1]])) << 16);
                }
            }
            Self::S24Le => {
                for c in pending[..valid].chunks_exact(3) {
                    let sign = if (c[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                    let v24 = i32::from_le_bytes([c[0], c[1], c[2], sign]);
                    out.push_back(v24 << 8);
                }
            }
            Self::S24Be => {
                for c in pending[..valid].chunks_exact(3) {
                    let sign = if (c[0] & 0x80) != 0 { 0xFF } else { 0x00 };
                    let v24 = i32::from_be_bytes([sign, c[0], c[1], c[2]]);
                    out.push_back(v24 << 8);
                }
            }
            Self::S32Le => {
                for c in pending[..valid].chunks_exact(4) {
                    out.push_back(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            Self::S32Be => {
                for c in pending[..valid].chunks_exact(4) {
                    out.push_back(i32::from_be_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            Self::F32Le => {
                for c in pending[..valid].chunks_exact(4) {
                    let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0);
                    out.push_back((f64::from(s) * 2_147_483_647.0).round() as i32);
                }
            }
            Self::F32Be => {
                for c in pending[..valid].chunks_exact(4) {
                    let s = f32::from_be_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0);
                    out.push_back((f64::from(s) * 2_147_483_647.0).round() as i32);
                }
            }
        }
        pending.drain(..valid);
    }
}

/// Return the exact MXF audio codec when an MP4 audio track can be byte-copied
/// directly into MXF OP1a without re-encoding or mislabeling bytes.
pub(crate) fn mp4_track_direct_mxf_copy_codec(track: &mp4::Mp4Track) -> Option<MxfAudioCodec> {
    if track.is_ac3 {
        return Some(MxfAudioCodec::Ac3);
    }
    match track.codec.as_str() {
        "mp4a" => Some(MxfAudioCodec::Aac),
        ".mp2" => Some(MxfAudioCodec::Mp2),
        "sowt" => Some(MxfAudioCodec::Pcm16Le),
        "twos" => Some(MxfAudioCodec::Pcm16Be),
        "in24" => Some(if track.pcm_little_endian {
            MxfAudioCodec::Pcm24Le
        } else {
            MxfAudioCodec::Pcm24Be
        }),
        "in32" if track.pcm_little_endian => Some(MxfAudioCodec::Pcm32Le),
        "lpcm" if !track.pcm_is_float => {
            let bits = if track.pcm_bits_per_sample > 0 {
                track.pcm_bits_per_sample
            } else {
                16
            };
            match (bits, track.pcm_little_endian) {
                (16, true) => Some(MxfAudioCodec::Pcm16Le),
                (16, false) => Some(MxfAudioCodec::Pcm16Be),
                (24, true) => Some(MxfAudioCodec::Pcm24Le),
                (24, false) => Some(MxfAudioCodec::Pcm24Be),
                (32, true) => Some(MxfAudioCodec::Pcm32Le),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Preferred lossless MXF PCM codec when decoding a supported MP4 audio track
/// that cannot be raw-copied directly into MXF.
pub(crate) fn mp4_track_preferred_mxf_pcm_codec(track: &mp4::Mp4Track) -> MxfAudioCodec {
    match track.codec.as_str() {
        "in32" | "fl32" => MxfAudioCodec::Pcm32Le,
        "lpcm" if track.pcm_bits_per_sample >= 32 => MxfAudioCodec::Pcm32Le,
        "alac" | "fLaC" | "in24" => MxfAudioCodec::Pcm24Le,
        "lpcm" if track.pcm_bits_per_sample >= 24 => MxfAudioCodec::Pcm24Le,
        _ => MxfAudioCodec::Pcm16Le,
    }
}

/// Read contiguous MP4 samples starting at `*cursor` into one buffer up to
/// `target_bytes`, avoiding per-frame seeks on 1-frame-per-sample PCM tracks.
fn read_mp4_contiguous_pcm_chunk(
    file: &mut File,
    track: &mp4::Mp4Track,
    cursor: &mut usize,
    target_bytes: usize,
) -> R<Vec<u8>> {
    let total = track.sizes.len();
    if *cursor >= total {
        return Ok(Vec::new());
    }
    let start_off = *track
        .offsets
        .get(*cursor)
        .ok_or_else(|| "MP4 sample offset out of range".to_owned())?;
    let mut byte_len = usize::try_from(track.sizes[*cursor]).unwrap_or(0);
    *cursor += 1;
    let max_bytes = target_bytes.saturating_mul(2).max(64 * 1024);
    while *cursor < total && byte_len < target_bytes {
        let Some(&next_off) = track.offsets.get(*cursor) else {
            break;
        };
        if next_off != start_off.saturating_add(byte_len as u64) {
            break;
        }
        let sz = usize::try_from(track.sizes[*cursor]).unwrap_or(0);
        if byte_len.saturating_add(sz) > max_bytes {
            break;
        }
        byte_len += sz;
        *cursor += 1;
    }
    let mut buf = vec![0u8; byte_len];
    if byte_len > 0 {
        file.seek(SeekFrom::Start(start_off))
            .map_err(|e| format!("Cannot seek to MP4 audio sample: {e}"))?;
        file.read_exact(&mut buf)
            .map_err(|e| format!("Cannot read MP4 audio sample: {e}"))?;
    }
    Ok(buf)
}

/// Read MP4 samples in `start_idx..end_idx`, coalescing contiguous runs into
/// single file reads for fast streaming copy of PCM and compressed tracks.
pub(crate) fn read_mp4_sample_range(
    file: &mut File,
    track: &mp4::Mp4Track,
    start_idx: usize,
    end_idx: usize,
    strip_aac_fill: bool,
) -> R<Vec<u8>> {
    if start_idx >= end_idx {
        return Ok(Vec::new());
    }
    if strip_aac_fill {
        let mut out = Vec::new();
        for ai in start_idx..end_idx {
            let s = mp4::read_sample(file, track, ai)?;
            out.extend_from_slice(&aac_lc::strip_aac_non_playback_fill(&s));
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    let mut idx = start_idx;
    while idx < end_idx {
        let start_off = *track
            .offsets
            .get(idx)
            .ok_or_else(|| "MP4 sample offset out of range".to_owned())?;
        let mut run_len = usize::try_from(track.sizes[idx]).unwrap_or(0);
        idx += 1;
        while idx < end_idx {
            let Some(&next_off) = track.offsets.get(idx) else {
                break;
            };
            if next_off != start_off.saturating_add(run_len as u64) {
                break;
            }
            run_len = run_len.saturating_add(usize::try_from(track.sizes[idx]).unwrap_or(0));
            idx += 1;
        }
        if run_len > 0 {
            let prev_len = out.len();
            out.resize(prev_len + run_len, 0);
            file.seek(SeekFrom::Start(start_off))
                .map_err(|e| format!("Cannot seek to MP4 audio sample: {e}"))?;
            file.read_exact(&mut out[prev_len..])
                .map_err(|e| format!("Cannot read MP4 audio sample: {e}"))?;
        }
    }
    Ok(out)
}

enum Mp4AudioCodecDecoder {
    Ac3 {
        decoder: Box<ac3::Ac3StreamDecoder>,
        pending_bytes: Vec<u8>,
    },
    Aac {
        decoder: Box<aac_lc::AacLcStreamDecoder>,
    },
    Mp2 {
        decoder: Box<mp2::Mp2Decoder>,
        pending_bytes: Vec<u8>,
    },
    Mp3Buffered(VecDeque<i32>),
    Alac {
        decoder: Box<disc_library::audio_codecs::alac::AlacStreamDecoder>,
    },
    Flac {
        header: Vec<u8>,
    },
    Pcm {
        format: Mp4PcmFormat,
        pending_bytes: Vec<u8>,
    },
}

/// Streaming MP4 audio track decoder reading bounded samples/chunks via
/// `mp4::read_sample` so MP4 audio tracks never load into memory at once and
/// unsupported codecs fail cleanly instead of being silently dropped.
pub(crate) struct Mp4AudioStreamSource {
    file: File,
    track: mp4::Mp4Track,
    sample_cursor: usize,
    sample_rate: u32,
    channels: usize,
    decoder: Mp4AudioCodecDecoder,
    pcm_queue: VecDeque<i32>,
}

impl Mp4AudioStreamSource {
    pub(crate) fn open(source: &Path, track: mp4::Mp4Track) -> R<Self> {
        let mut channels = usize::from(track.channels.max(1));
        let mut sample_rate = track.sample_rate.max(8_000);
        let mut file = File::open(source).map_err(|e| format!("Open MP4 audio: {e}"))?;
        let decoder = if track.is_ac3 {
            Mp4AudioCodecDecoder::Ac3 {
                decoder: Box::new(ac3::Ac3StreamDecoder::new()),
                pending_bytes: Vec::new(),
            }
        } else if track.codec == "mp4a" {
            Mp4AudioCodecDecoder::Aac {
                decoder: Box::new(aac_lc::AacLcStreamDecoder::new(channels, sample_rate)?),
            }
        } else if track.codec == ".mp2" {
            Mp4AudioCodecDecoder::Mp2 {
                decoder: Box::new(mp2::Mp2Decoder::new()),
                pending_bytes: Vec::new(),
            }
        } else if track.codec == ".mp3" {
            let raw = read_mp4_sample_range(&mut file, &track, 0, track.sizes.len(), false)?;
            let decoded = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&raw)?;
            sample_rate = decoded.sample_rate.max(8_000);
            channels = decoded.channels.max(1);
            let q: VecDeque<i32> = decoded
                .samples
                .into_iter()
                .map(|s| (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
                .collect();
            Mp4AudioCodecDecoder::Mp3Buffered(q)
        } else if track.codec == "alac" {
            let dec = disc_library::audio_codecs::alac::AlacStreamDecoder::new(&track.alac_cookie)?;
            sample_rate = dec.sample_rate().max(8_000);
            channels = dec.channels().max(1);
            Mp4AudioCodecDecoder::Alac {
                decoder: Box::new(dec),
            }
        } else if track.codec == "fLaC" {
            if track.flac_dfla.len() < 42 {
                return Err("MP4 FLAC audio track is missing dfLa STREAMINFO metadata".into());
            }
            let mut header = Vec::with_capacity(4 + track.flac_dfla.len() - 4);
            header.extend_from_slice(b"fLaC");
            header.extend_from_slice(&track.flac_dfla[4..]);
            Mp4AudioCodecDecoder::Flac { header }
        } else if let Some(format) = Mp4PcmFormat::from_track(&track) {
            if track.sample_rate == 0 || track.channels == 0 {
                return Err(format!(
                    "MP4 PCM audio track ({}) has invalid sample rate ({}) or channels ({})",
                    track.codec, track.sample_rate, track.channels
                ));
            }
            Mp4AudioCodecDecoder::Pcm {
                format,
                pending_bytes: Vec::new(),
            }
        } else {
            return Err(format!(
                "Unsupported MP4 audio codec {:?}; cannot preserve audio track in MXF",
                track.codec
            ));
        };
        Ok(Self {
            file,
            track,
            sample_cursor: 0,
            sample_rate,
            channels,
            decoder,
            pcm_queue: VecDeque::new(),
        })
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub(crate) fn channels(&self) -> usize {
        self.channels
    }
}

impl MxfPcmChunkSource for Mp4AudioStreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let need_samples = max_frames.max(1) * self.channels;
        if let Mp4AudioCodecDecoder::Mp3Buffered(buf) = &mut self.decoder {
            let take = need_samples.min(buf.len());
            return Ok(buf.drain(..take).collect());
        }
        while self.pcm_queue.len() < need_samples && self.sample_cursor < self.track.sizes.len() {
            match &mut self.decoder {
                Mp4AudioCodecDecoder::Pcm {
                    format,
                    pending_bytes,
                } => {
                    let missing_samples = need_samples - self.pcm_queue.len();
                    let target_bytes = missing_samples.saturating_mul(format.bytes_per_sample());
                    let chunk = read_mp4_contiguous_pcm_chunk(
                        &mut self.file,
                        &self.track,
                        &mut self.sample_cursor,
                        target_bytes,
                    )?;
                    if chunk.is_empty() {
                        break;
                    }
                    pending_bytes.extend_from_slice(&chunk);
                    format.decode_into_i32(pending_bytes, &mut self.pcm_queue);
                }
                Mp4AudioCodecDecoder::Ac3 {
                    decoder,
                    pending_bytes,
                } => {
                    let sample = mp4::read_sample(&mut self.file, &self.track, self.sample_cursor)?;
                    self.sample_cursor += 1;
                    pending_bytes.extend_from_slice(&sample);
                    let split = ac3::split_syncframes(pending_bytes);
                    let mut decoded = Vec::new();
                    let consumed = split.consumed;
                    for frame in &split.frames {
                        decoder.decode_frames_full_i32(frame, &mut decoded)?;
                    }
                    pending_bytes.drain(..consumed);
                    self.pcm_queue.extend(decoded);
                }
                Mp4AudioCodecDecoder::Aac { decoder } => {
                    let sample = mp4::read_sample(&mut self.file, &self.track, self.sample_cursor)?;
                    self.sample_cursor += 1;
                    let mut floats = Vec::new();
                    decoder.decode_frame(&sample, &mut floats)?;
                    self.pcm_queue.extend(floats.into_iter().map(|s| {
                        (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                    }));
                }
                Mp4AudioCodecDecoder::Mp2 {
                    decoder,
                    pending_bytes,
                } => {
                    let sample = mp4::read_sample(&mut self.file, &self.track, self.sample_cursor)?;
                    self.sample_cursor += 1;
                    pending_bytes.extend_from_slice(&sample);
                    let split = mp2::split_syncframes(pending_bytes);
                    let mut floats = Vec::new();
                    let consumed = split.consumed;
                    for frame in &split.frames {
                        decoder.decode_frame(frame, &mut floats)?;
                    }
                    pending_bytes.drain(..consumed);
                    self.pcm_queue.extend(floats.into_iter().map(|s| {
                        (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                    }));
                }
                Mp4AudioCodecDecoder::Alac { decoder } => {
                    let sample = mp4::read_sample(&mut self.file, &self.track, self.sample_cursor)?;
                    self.sample_cursor += 1;
                    let mut floats = Vec::new();
                    decoder.decode_packet(&sample, &mut floats)?;
                    self.pcm_queue.extend(floats.into_iter().map(|s| {
                        (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                    }));
                }
                Mp4AudioCodecDecoder::Flac { header } => {
                    let sample = mp4::read_sample(&mut self.file, &self.track, self.sample_cursor)?;
                    self.sample_cursor += 1;
                    if !sample.is_empty() {
                        let decoded = disc_library::audio_codecs::flac::decode_flac_packets(
                            header,
                            std::slice::from_ref(&sample),
                        )?;
                        self.pcm_queue.extend(decoded.samples.into_iter().map(|s| {
                            (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                        }));
                    }
                }
                Mp4AudioCodecDecoder::Mp3Buffered(_) => unreachable!(),
            }
        }
        let take = need_samples.min(self.pcm_queue.len());
        Ok(self.pcm_queue.drain(..take).collect())
    }
}

/// Open all MP4 audio tracks (up to `max_tracks`) as streaming decoders without
/// silently dropping any unsupported track.
fn open_mp4_audio_streams(
    source: &Path,
    tracks: &[mp4::Mp4Track],
    target_audio_codec: MxfAudioCodec,
    max_tracks: Option<usize>,
) -> R<Vec<OpenedAudioStream>> {
    if max_tracks == Some(0) {
        return Ok(Vec::new());
    }
    let mut audio_out = Vec::new();
    for (idx, at) in tracks.iter().filter(|t| t.is_audio()).enumerate() {
        if let Some(limit) = max_tracks {
            if audio_out.len() >= limit {
                break;
            }
        }
        let stream = Mp4AudioStreamSource::open(source, at.clone())?;
        let sr = stream.sample_rate();
        let ch = stream.channels() as u32;
        audio_out.push(OpenedAudioStream {
            name: format!("Sound {}", idx + 1),
            codec: target_audio_codec,
            sample_rate: sr,
            channels: ch,
            source: Box::new(stream),
        });
    }
    Ok(audio_out)
}

enum MxfAudioTrackDecoder {
    Pcm(MxfAudioCodec),
    Ac3 {
        decoder: Box<ac3::Ac3StreamDecoder>,
        pending_bytes: Vec<u8>,
    },
    Aac {
        decoder: Box<aac_lc::AacLcStreamDecoder>,
    },
    Mp2 {
        decoder: Box<mp2::Mp2Decoder>,
        pending_bytes: Vec<u8>,
    },
    FlacBuffered(VecDeque<i32>),
}

/// Streaming MXF source audio reader decoding one content package at a time
/// without loading full tracks into memory.
struct MxfAudioStreamSource {
    reader: MxfReader,
    track_index: usize,
    channels: usize,
    eu_cursor: u64,
    total_eu: u64,
    decoder: MxfAudioTrackDecoder,
    pcm_queue: VecDeque<i32>,
}

impl MxfAudioStreamSource {
    fn open(source: &Path, track_index: usize) -> R<Self> {
        let mut reader = MxfReader::open(source)?;
        let trk = reader
            .metadata()
            .audio_tracks
            .get(track_index)
            .cloned()
            .ok_or_else(|| format!("MXF audio track {track_index} out of range"))?;
        let total_eu = reader.edit_unit_count();
        let channels = trk.channels.max(1) as usize;
        let decoder = match trk.codec {
            c if c.is_pcm() => MxfAudioTrackDecoder::Pcm(c),
            MxfAudioCodec::Ac3 => MxfAudioTrackDecoder::Ac3 {
                decoder: Box::new(ac3::Ac3StreamDecoder::new()),
                pending_bytes: Vec::new(),
            },
            MxfAudioCodec::Aac => MxfAudioTrackDecoder::Aac {
                decoder: Box::new(aac_lc::AacLcStreamDecoder::new(
                    channels,
                    trk.sample_rate.max(8_000),
                )?),
            },
            MxfAudioCodec::Mp2 => MxfAudioTrackDecoder::Mp2 {
                decoder: Box::new(mp2::Mp2Decoder::new()),
                pending_bytes: Vec::new(),
            },
            MxfAudioCodec::Flac => {
                let decoded = reader.decode_audio_track(track_index, 0, None)?;
                MxfAudioTrackDecoder::FlacBuffered(decoded.pcm_full_i32.into())
            }
            other => return Err(format!("Unsupported MXF source audio codec {:?}", other)),
        };
        Ok(Self {
            reader,
            track_index,
            channels,
            eu_cursor: 0,
            total_eu,
            decoder,
            pcm_queue: VecDeque::new(),
        })
    }
}

impl MxfPcmChunkSource for MxfAudioStreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let need_samples = max_frames.max(1) * self.channels;
        if let MxfAudioTrackDecoder::FlacBuffered(buf) = &mut self.decoder {
            let take = need_samples.min(buf.len());
            return Ok(buf.drain(..take).collect());
        }
        while self.pcm_queue.len() < need_samples && self.eu_cursor < self.total_eu {
            let cp = self.reader.read_content_package(self.eu_cursor)?;
            self.eu_cursor += 1;
            let Some(pkt) = cp.audio.get(self.track_index) else {
                continue;
            };
            if pkt.is_empty() {
                continue;
            }
            match &mut self.decoder {
                MxfAudioTrackDecoder::Pcm(codec) => {
                    let (_, _, full_i32) = mxf::decode_pcm_bytes_full(*codec, pkt)?;
                    self.pcm_queue.extend(full_i32);
                }
                MxfAudioTrackDecoder::Ac3 {
                    decoder,
                    pending_bytes,
                } => {
                    pending_bytes.extend_from_slice(pkt);
                    let split = ac3::split_syncframes(pending_bytes);
                    let mut decoded = Vec::new();
                    let consumed = split.consumed;
                    for frame in &split.frames {
                        decoder.decode_frames_full_i32(frame, &mut decoded)?;
                    }
                    pending_bytes.drain(..consumed);
                    self.pcm_queue.extend(decoded);
                }
                MxfAudioTrackDecoder::Aac { decoder } => {
                    let mut floats = Vec::new();
                    decoder.decode_frame(pkt, &mut floats)?;
                    self.pcm_queue.extend(floats.into_iter().map(|s| {
                        (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                    }));
                }
                MxfAudioTrackDecoder::Mp2 {
                    decoder,
                    pending_bytes,
                } => {
                    pending_bytes.extend_from_slice(pkt);
                    let split = mp2::split_syncframes(pending_bytes);
                    let mut floats = Vec::new();
                    let consumed = split.consumed;
                    for frame in &split.frames {
                        decoder.decode_frame(frame, &mut floats)?;
                    }
                    pending_bytes.drain(..consumed);
                    self.pcm_queue.extend(floats.into_iter().map(|s| {
                        (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                    }));
                }
                MxfAudioTrackDecoder::FlacBuffered(_) => unreachable!(),
            }
        }
        let take = need_samples.min(self.pcm_queue.len());
        Ok(self.pcm_queue.drain(..take).collect())
    }
}

enum MkvAudioTrackDecoder {
    Ac3 {
        decoder: Box<ac3::Ac3StreamDecoder>,
        pending_bytes: Vec<u8>,
    },
    Aac {
        decoder: Box<aac_lc::AacLcStreamDecoder>,
    },
    Mp2 {
        decoder: Box<mp2::Mp2Decoder>,
        pending_bytes: Vec<u8>,
    },
    Mp3Buffered(VecDeque<i32>),
    Flac {
        header: Vec<u8>,
    },
    Pcm(MxfAudioCodec),
}

/// Streaming Matroska audio track decoder backed by `mkv::MkvStreamReader`.
struct MkvAudioStreamSource {
    reader: mkv::MkvStreamReader,
    track_number: u64,
    channels: usize,
    decoder: MkvAudioTrackDecoder,
    pcm_queue: VecDeque<i32>,
    eof: bool,
}

impl MkvAudioStreamSource {
    fn open(source: &Path, track: &mkv::MkvDemuxTrack) -> R<Self> {
        let channels = usize::from(track.channels.max(1));
        let sample_rate = track.sample_rate.max(8_000);
        let mut reader = mkv::MkvStreamReader::open(source)?;
        let decoder = match track.codec_id.as_str() {
            "A_AC3" => MkvAudioTrackDecoder::Ac3 {
                decoder: Box::new(ac3::Ac3StreamDecoder::new()),
                pending_bytes: Vec::new(),
            },
            "A_AAC" => MkvAudioTrackDecoder::Aac {
                decoder: Box::new(aac_lc::AacLcStreamDecoder::new(channels, sample_rate)?),
            },
            "A_MPEG/L2" => MkvAudioTrackDecoder::Mp2 {
                decoder: Box::new(mp2::Mp2Decoder::new()),
                pending_bytes: Vec::new(),
            },
            "A_MPEG/L3" => {
                let mut raw = Vec::new();
                while let Some(blk) = reader.next_block_for_track(track.track_number)? {
                    raw.extend_from_slice(&blk.data);
                }
                let decoded = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&raw)?;
                let q: VecDeque<i32> = decoded
                    .samples
                    .into_iter()
                    .map(|s| (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
                    .collect();
                MkvAudioTrackDecoder::Mp3Buffered(q)
            }
            "A_FLAC" => {
                if track.codec_private.len() < 34 {
                    return Err("Matroska A_FLAC track is missing STREAMINFO codec private".into());
                }
                MkvAudioTrackDecoder::Flac {
                    header: track.codec_private.clone(),
                }
            }
            "A_PCM/INT/LIT" => MkvAudioTrackDecoder::Pcm(MxfAudioCodec::Pcm16Le),
            "A_PCM/INT/BIG" => MkvAudioTrackDecoder::Pcm(MxfAudioCodec::Pcm16Be),
            other => {
                return Err(format!(
                    "Unsupported Matroska audio codec {other:?}; cannot preserve audio track in MXF"
                ));
            }
        };
        Ok(Self {
            reader,
            track_number: track.track_number,
            channels,
            decoder,
            pcm_queue: VecDeque::new(),
            eof: false,
        })
    }
}

impl MxfPcmChunkSource for MkvAudioStreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let need_samples = max_frames.max(1) * self.channels;
        if let MkvAudioTrackDecoder::Mp3Buffered(buf) = &mut self.decoder {
            let take = need_samples.min(buf.len());
            return Ok(buf.drain(..take).collect());
        }
        while self.pcm_queue.len() < need_samples && !self.eof {
            let Some(blk) = self.reader.next_block_for_track(self.track_number)? else {
                self.eof = true;
                break;
            };
            match &mut self.decoder {
                MkvAudioTrackDecoder::Ac3 {
                    decoder,
                    pending_bytes,
                } => {
                    pending_bytes.extend_from_slice(&blk.data);
                    let split = ac3::split_syncframes(pending_bytes);
                    let mut decoded = Vec::new();
                    let consumed = split.consumed;
                    for frame in &split.frames {
                        decoder.decode_frames_full_i32(frame, &mut decoded)?;
                    }
                    pending_bytes.drain(..consumed);
                    self.pcm_queue.extend(decoded);
                }
                MkvAudioTrackDecoder::Aac { decoder } => {
                    let mut floats = Vec::new();
                    decoder.decode_frame(&blk.data, &mut floats)?;
                    self.pcm_queue.extend(floats.into_iter().map(|s| {
                        (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                    }));
                }
                MkvAudioTrackDecoder::Mp2 {
                    decoder,
                    pending_bytes,
                } => {
                    pending_bytes.extend_from_slice(&blk.data);
                    let split = mp2::split_syncframes(pending_bytes);
                    let mut floats = Vec::new();
                    let consumed = split.consumed;
                    for frame in &split.frames {
                        decoder.decode_frame(frame, &mut floats)?;
                    }
                    pending_bytes.drain(..consumed);
                    self.pcm_queue.extend(floats.into_iter().map(|s| {
                        (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                    }));
                }
                MkvAudioTrackDecoder::Flac { header } => {
                    if !blk.data.is_empty() {
                        let decoded = disc_library::audio_codecs::flac::decode_flac_packets(
                            header,
                            std::slice::from_ref(&blk.data),
                        )?;
                        self.pcm_queue.extend(decoded.samples.into_iter().map(|s| {
                            (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                        }));
                    }
                }
                MkvAudioTrackDecoder::Pcm(codec) => {
                    let (_, _, full_i32) = mxf::decode_pcm_bytes_full(*codec, &blk.data)?;
                    self.pcm_queue.extend(full_i32);
                }
                MkvAudioTrackDecoder::Mp3Buffered(_) => unreachable!(),
            }
        }
        let take = need_samples.min(self.pcm_queue.len());
        Ok(self.pcm_queue.drain(..take).collect())
    }
}

#[allow(clippy::too_many_arguments)]
fn wrap_mp4_copy_video_to_mxf(
    source: &Path,
    output: &Path,
    title: &str,
    color_space: MxfColorSpace,
    start_tc: SmpteTimecode,
    kag_size: u32,
    index_mode: IndexMode,
    body_interval: u32,
    include_system_item: bool,
    write_rip: bool,
    copy_audio: bool,
    target_audio_codec: MxfAudioCodec,
    audio_layout: &AudioLayoutPolicy,
    extra_audio_streams: Vec<OpenedAudioStream>,
    encode_options: MxfEncodeOptions,
) -> R<(mxf::MxfWriteSummary, MxfBatchPlan)> {
    let tracks = mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("MP4 source has no video track")?;
    let edit_rate = if video.timescale > 0 && video.sample_delta > 0 {
        Rational::new(video.timescale as i32, video.sample_delta as i32).normalized()
    } else {
        Rational::new(25, 1)
    };
    let vcodec = match video.codec.as_str() {
        "avc1" | "avc3" => MxfVideoCodec::H264,
        "hvc1" | "hev1" => MxfVideoCodec::Hevc,
        "apco" => MxfVideoCodec::ProResProxy,
        "apcs" => MxfVideoCodec::ProResLt,
        "apcn" => MxfVideoCodec::ProRes422,
        "apch" => MxfVideoCodec::ProRes422Hq,
        "FFV1" => MxfVideoCodec::Ffv1,
        other => return Err(format!("Unsupported MP4 codec {other:?} for lossless MXF copy")),
    };
    let mut vspec = MxfVideoTrackSpec::new(vcodec, video.width, video.height, edit_rate);
    vspec.color_space = color_space;
    vspec.codec_private = video.avcc_record.clone();

    let total_v = video.sizes.len().max(1);
    let policy = mxf::resolve_mxf_budget_policy(encode_options.resource_mode);
    let plan = mxf::compute_mxf_batch_plan(
        &policy,
        video.width,
        video.height,
        8,
        Some(total_v),
        encode_options.batch_frames,
        encode_options.workers,
    );
    let src_audio_tracks: Vec<&mp4::Mp4Track> = tracks.iter().filter(|t| t.is_audio()).collect();

    // Pure audio copy is used ONLY when explicitly requested (`audio_codec == "copy"`),
    // every kept source track has a direct byte-compatible MXF essence codec,
    // no extra audio sources are added, no sample-rate/channel conversion is required,
    // and requested track count does not require padding new tracks.
    let keep_count = audio_layout
        .target_track_count
        .unwrap_or(src_audio_tracks.len())
        .min(src_audio_tracks.len());
    let all_direct_copy = src_audio_tracks[..keep_count]
        .iter()
        .all(|at| mp4_track_direct_mxf_copy_codec(at).is_some());
    let can_stream_copy_audio = copy_audio
        && all_direct_copy
        && extra_audio_streams.is_empty()
        && audio_layout.target_sample_rate.is_none()
        && audio_layout.target_channels.is_none()
        && audio_layout
            .target_track_count
            .is_none_or(|n| n <= src_audio_tracks.len());

    let mut file = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;

    if can_stream_copy_audio {
        let kept = &src_audio_tracks[..keep_count];
        let mut audio_specs = Vec::with_capacity(kept.len());
        let mut audio_cursors = vec![0usize; kept.len()];
        for (idx, at) in kept.iter().enumerate() {
            let acodec = mp4_track_direct_mxf_copy_codec(at).ok_or_else(|| {
                format!(
                    "Unsupported MP4 audio codec {:?} for direct MXF stream copy",
                    at.codec
                )
            })?;
            let mut spec = mxf::MxfAudioTrackSpec::new(
                format!("Sound {}", idx + 1),
                acodec,
                at.sample_rate.max(8_000),
                u32::from(at.channels.max(1)),
            );
            if acodec == MxfAudioCodec::Aac {
                spec.codec_private = at.audio_specific_config.to_vec();
            }
            audio_specs.push(spec);
        }

        let mut writer = MxfWriter::create(
            output,
            MxfWriterConfig {
                title: title.to_owned(),
                video: Some(vspec),
                audio_tracks: audio_specs,
                start_timecode: start_tc,
                kag_size,
                index_mode,
                body_partition_interval_frames: body_interval,
                include_system_item,
                write_rip,
            },
        )?;

        for vi in 0..video.sizes.len() {
            let raw = mp4::read_sample(&mut file, video, vi)?;
            let kf =
                video.sync_samples.is_empty() || video.sync_samples.contains(&((vi + 1) as u32));
            let payload = if matches!(vcodec, MxfVideoCodec::H264 | MxfVideoCodec::AvcIntra) {
                mxf::avcc_to_annexb_clean(&raw, Some(&video.avcc_record), kf)
            } else if vcodec == MxfVideoCodec::Hevc {
                hevc::hvcc_to_annexb_clean(&raw, Some(&video.avcc_record), kf)
            } else {
                raw
            };

            // Stream audio packets belonging to edit unit `vi`, stripping AAC ID_FIL encoder metadata!
            let mut ap_owned = Vec::with_capacity(kept.len());
            for (ti, at) in kept.iter().enumerate() {
                let total_a = at.sizes.len();
                let start_ai = audio_cursors[ti];
                let mut end_ai = start_ai;
                while end_ai < total_a {
                    let target_eu = ((end_ai * total_v) / total_a.max(1)).min(total_v - 1);
                    if target_eu > vi {
                        break;
                    }
                    end_ai += 1;
                }
                let pkt = read_mp4_sample_range(
                    &mut file,
                    at,
                    start_ai,
                    end_ai,
                    at.codec == "mp4a",
                )?;
                audio_cursors[ti] = end_ai;
                ap_owned.push(pkt);
            }
            let ap_refs: Vec<&[u8]> = ap_owned.iter().map(Vec::as_slice).collect();
            writer.write_content_package(Some(&payload), &ap_refs, kf)?;
        }

        return Ok((writer.finish()?, plan));
    }

    // Video lossless copy + streaming audio transcode/layout conformance honoring `audio_codec`!
    let mut source_audio = open_mp4_audio_streams(
        source,
        &tracks,
        target_audio_codec,
        audio_layout.target_track_count,
    )?;
    source_audio.extend(extra_audio_streams);
    let conformed = conform_audio_streams(source_audio, target_audio_codec, audio_layout)?;

    let mut audio_specs = Vec::with_capacity(conformed.len());
    let mut audio_streams = Vec::with_capacity(conformed.len());
    for (spec, stream) in conformed {
        audio_specs.push(spec);
        audio_streams.push(stream);
    }

    let mut writer = MxfWriter::create(
        output,
        MxfWriterConfig {
            title: title.to_owned(),
            video: Some(vspec),
            audio_tracks: audio_specs,
            start_timecode: start_tc,
            kag_size,
            index_mode,
            body_partition_interval_frames: body_interval,
            include_system_item,
            write_rip,
        },
    )?;

    let last_vi = video.sizes.len().saturating_sub(1);
    for vi in 0..video.sizes.len() {
        let raw = mp4::read_sample(&mut file, video, vi)?;
        let kf = video.sync_samples.is_empty() || video.sync_samples.contains(&((vi + 1) as u32));
        let payload = if matches!(vcodec, MxfVideoCodec::H264 | MxfVideoCodec::AvcIntra) {
            mxf::avcc_to_annexb_clean(&raw, Some(&video.avcc_record), kf)
        } else if vcodec == MxfVideoCodec::Hevc {
            hevc::hvcc_to_annexb_clean(&raw, Some(&video.avcc_record), kf)
        } else {
            raw
        };
        let is_last = vi == last_vi;
        let mut ap_owned = Vec::with_capacity(audio_streams.len());
        for st in &mut audio_streams {
            let mut bytes = st.next_edit_unit_bytes(vi as u64, edit_rate)?;
            if is_last {
                bytes.extend_from_slice(&st.flush_remaining_bytes()?);
            }
            ap_owned.push(bytes);
        }
        let ap_refs: Vec<&[u8]> = ap_owned.iter().map(Vec::as_slice).collect();
        writer.write_content_package(Some(&payload), &ap_refs, kf)?;
    }

    Ok((writer.finish()?, plan))
}

/// Probe MPEG-2 sequence header by streaming bounded chunks from disk without
/// loading the entire elementary stream into memory.
fn probe_mpeg2_sequence_header_streaming(source: &Path) -> R<mpeg2::SequenceInfo> {
    let mut file = File::open(source).map_err(|e| format!("Open MPEG-2 ES: {e}"))?;
    let mut probe = Vec::with_capacity(64 * 1024);
    let mut chunk = [0u8; 16 * 1024];
    const MAX_PROBE_BYTES: usize = 512 * 1024;
    while probe.len() < MAX_PROBE_BYTES {
        let n = file
            .read(&mut chunk)
            .map_err(|e| format!("Probe MPEG-2 ES header: {e}"))?;
        if n == 0 {
            break;
        }
        probe.extend_from_slice(&chunk[..n]);
        if let Some(seq) = mpeg2::find_sequence_header(&probe) {
            return Ok(seq);
        }
    }
    mpeg2::find_sequence_header(&probe).ok_or_else(|| "MPEG-2 stream has no sequence header".into())
}

/// Streaming, multicore transcode of MXF, MP4, MKV, or MPEG-2 ES into MXF OP1a
/// preserving native bit depth (10-bit ProRes/HEVC, 4:2:2 chroma, 24/32-bit PCM)
/// and runtime memory-mode-governed batching without loading entire assets or
/// tracks into memory.
#[allow(clippy::too_many_arguments)]
fn transcode_source_streaming_to_mxf(
    source: &Path,
    kind: SourceKind,
    output: &Path,
    vcodec: MxfVideoCodec,
    bitrate_kbps: u32,
    color_space: MxfColorSpace,
    start_tc: SmpteTimecode,
    kag_size: u32,
    index_mode: IndexMode,
    body_interval: u32,
    include_system_item: bool,
    write_rip: bool,
    title: &str,
    target_audio_codec: MxfAudioCodec,
    audio_layout: &AudioLayoutPolicy,
    extra_audio_streams: Vec<OpenedAudioStream>,
    encode_options: MxfEncodeOptions,
) -> R<(mxf::MxfWriteSummary, MxfBatchPlan)> {
    let workers = encode_options
        .workers
        .filter(|&w| w > 0)
        .unwrap_or_else(crate::memory_budget::host_cpu_cores)
        .max(1);

    match kind {
        SourceKind::Mxf => {
            let mut reader = MxfReader::open(source)?;
            let meta = reader.metadata().clone();
            let vid = meta.video.clone().ok_or("MXF source has no video track")?;
            let total = reader.edit_unit_count() as usize;
            let edit_rate = reader.edit_rate();
            let input_depth = (vid.component_depth as u8).max(8);

            // Stream source MXF audio tracks at full 32-bit precision without buffering full tracks!
            let max_src_tracks = audio_layout.target_track_count;
            let mut source_audio = Vec::new();
            for (ti, atrk) in meta.audio_tracks.iter().enumerate() {
                if max_src_tracks.is_some_and(|lim| source_audio.len() >= lim) {
                    break;
                }
                let st = MxfAudioStreamSource::open(source, ti)?;
                source_audio.push(OpenedAudioStream {
                    name: atrk.track_name.clone(),
                    codec: target_audio_codec,
                    sample_rate: atrk.sample_rate,
                    channels: atrk.channels,
                    source: Box::new(st),
                });
            }
            source_audio.extend(extra_audio_streams);
            let audio_streams =
                conform_audio_streams(source_audio, target_audio_codec, audio_layout)?;

            let is_intra_src = vid.codec.is_some_and(MxfVideoCodec::is_all_intra);
            let src_path = source.to_path_buf();

            mxf::encode_streaming_to_mxf_with_plan(
                output,
                vid.width,
                vid.height,
                edit_rate,
                vcodec,
                bitrate_kbps,
                color_space,
                start_tc,
                kag_size,
                index_mode,
                body_interval,
                include_system_item,
                write_rip,
                title,
                Some(total),
                input_depth,
                encode_options,
                |start, count| {
                    if is_intra_src && workers > 1 && count >= 2 {
                        let mut out: Vec<R<MxfNativeVideoFrame>> = (0..count)
                            .map(|_| Err("uninitialized".into()))
                            .collect();
                        let eff_w = workers.min(count);
                        let chunk = count.div_ceil(eff_w);
                        std::thread::scope(|scope| {
                            let mut handles = Vec::new();
                            for (ci, slot_chunk) in out.chunks_mut(chunk).enumerate() {
                                let base = start + ci * chunk;
                                let p = &src_path;
                                handles.push(scope.spawn(move || {
                                    let mut local_r = match MxfReader::open(p) {
                                        Ok(r) => r,
                                        Err(e) => {
                                            for s in slot_chunk {
                                                *s = Err(e.clone());
                                            }
                                            return;
                                        }
                                    };
                                    for (li, s) in slot_chunk.iter_mut().enumerate() {
                                        *s = local_r
                                            .decode_video_frame((base + li) as u64)
                                            .map(|f| f.native);
                                    }
                                }));
                            }
                            for h in handles {
                                let _ = h.join();
                            }
                        });
                        out.into_iter().collect()
                    } else {
                        let mut batch = Vec::with_capacity(count.min(256));
                        for eu in start..start + count {
                            batch.push(reader.decode_video_frame(eu as u64)?.native);
                        }
                        Ok(batch)
                    }
                },
                audio_streams,
            )
        }
        SourceKind::Mp4 => {
            let tracks = mp4::read_tracks(source)?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .cloned()
                .ok_or("MP4 source has no video track")?;
            let edit_rate = if video.timescale > 0 && video.sample_delta > 0 {
                Rational::new(video.timescale as i32, video.sample_delta as i32).normalized()
            } else {
                Rational::new(25, 1)
            };
            let total = video.sizes.len();
            let input_depth = if matches!(video.codec.as_str(), "apco" | "apcs" | "apcn" | "apch") {
                10
            } else {
                8
            };

            let mut source_audio = open_mp4_audio_streams(
                source,
                &tracks,
                target_audio_codec,
                audio_layout.target_track_count,
            )?;
            source_audio.extend(extra_audio_streams);
            let audio_streams =
                conform_audio_streams(source_audio, target_audio_codec, audio_layout)?;

            let src_path = source.to_path_buf();

            if matches!(video.codec.as_str(), "avc1" | "avc3") {
                let mut stream_file = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;
                let mut stream_dec = h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                let mut decoded_cursor = 0usize;

                mxf::encode_streaming_to_mxf_with_plan(
                    output,
                    video.width,
                    video.height,
                    edit_rate,
                    vcodec,
                    bitrate_kbps,
                    color_space,
                    start_tc,
                    kag_size,
                    index_mode,
                    body_interval,
                    include_system_item,
                    write_rip,
                    title,
                    Some(total),
                    8,
                    encode_options,
                    |start, count| {
                        let kf_starts: Vec<usize> = video
                            .sync_samples
                            .iter()
                            .filter_map(|&s| {
                                let idx = s.saturating_sub(1) as usize;
                                (idx >= start && idx < start + count).then_some(idx)
                            })
                            .collect();
                        if workers > 1 && kf_starts.len() >= 2 && kf_starts[0] == start {
                            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(kf_starts.len());
                            for (i, &ks) in kf_starts.iter().enumerate() {
                                let ke = kf_starts.get(i + 1).copied().unwrap_or(start + count);
                                spans.push((ks, ke));
                            }
                            let mut span_results: Vec<R<Vec<MxfNativeVideoFrame>>> =
                                vec![Ok(Vec::new()); spans.len()];
                            std::thread::scope(|scope| {
                                let mut handles = Vec::new();
                                for &(ks, ke) in &spans {
                                    let p = &src_path;
                                    let v = &video;
                                    handles.push(scope.spawn(move || -> R<Vec<MxfNativeVideoFrame>> {
                                        let mut f =
                                            File::open(p).map_err(|e| format!("Open MP4: {e}"))?;
                                        let mut d =
                                            h264::BaselineH264Decoder::from_avcc(&v.avcc_record)?;
                                        let mut out = Vec::with_capacity(ke - ks);
                                        for i in ks..ke {
                                            let s = mp4::read_sample(&mut f, v, i)?;
                                            let fr = d.decode_avcc_sample(&s)?;
                                            out.push(MxfNativeVideoFrame::Yuv420p8 {
                                                width: fr.width,
                                                height: fr.height,
                                                y: fr.y,
                                                u: fr.u,
                                                v: fr.v,
                                            });
                                        }
                                        Ok(out)
                                    }));
                                }
                                for (slot, h) in span_results.iter_mut().zip(handles) {
                                    *slot = match h.join() {
                                        Ok(res) => res,
                                        Err(_) => Err("MP4 H.264 decode worker panicked".to_owned()),
                                    };
                                }
                            });
                            let mut batch = Vec::with_capacity(count.min(256));
                            for part in span_results {
                                batch.extend(part?);
                            }
                            decoded_cursor = start + count;
                            return Ok(batch);
                        }

                        if decoded_cursor != start {
                            let prev_kf = video
                                .sync_samples
                                .iter()
                                .filter_map(|&s| {
                                    let idx = s.saturating_sub(1) as usize;
                                    (idx <= start).then_some(idx)
                                })
                                .max()
                                .unwrap_or(0);
                            stream_dec = h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                            for i in prev_kf..start {
                                let s = mp4::read_sample(&mut stream_file, &video, i)?;
                                let _ = stream_dec.decode_avcc_sample(&s)?;
                            }
                            decoded_cursor = start;
                        }

                        let mut batch = Vec::with_capacity(count.min(256));
                        for i in start..start + count {
                            let s = mp4::read_sample(&mut stream_file, &video, i)?;
                            let f = stream_dec.decode_avcc_sample(&s)?;
                            batch.push(MxfNativeVideoFrame::Yuv420p8 {
                                width: f.width,
                                height: f.height,
                                y: f.y,
                                u: f.u,
                                v: f.v,
                            });
                        }
                        decoded_cursor = start + count;
                        Ok(batch)
                    },
                    audio_streams,
                )
            } else if matches!(video.codec.as_str(), "apco" | "apcs" | "apcn" | "apch") {
                mxf::encode_streaming_to_mxf_with_plan(
                    output,
                    video.width,
                    video.height,
                    edit_rate,
                    vcodec,
                    bitrate_kbps,
                    color_space,
                    start_tc,
                    kag_size,
                    index_mode,
                    body_interval,
                    include_system_item,
                    write_rip,
                    title,
                    Some(total),
                    input_depth,
                    encode_options,
                    |start, count| {
                        let mut raw_samples = Vec::with_capacity(count.min(256));
                        let mut f = File::open(&src_path).map_err(|e| format!("Open MP4: {e}"))?;
                        for i in start..start + count {
                            raw_samples.push(mp4::read_sample(&mut f, &video, i)?);
                        }
                        let mut decoded: Vec<R<MxfNativeVideoFrame>> = (0..count)
                            .map(|_| Err("uninitialized".into()))
                            .collect();
                        let eff_w = workers.min(count).max(1);
                        let chunk = count.div_ceil(eff_w);
                        std::thread::scope(|scope| {
                            let mut handles = Vec::new();
                            for (ci, out_chunk) in decoded.chunks_mut(chunk).enumerate() {
                                let base = ci * chunk;
                                let in_chunk = &raw_samples[base..base + out_chunk.len()];
                                handles.push(scope.spawn(move || {
                                    for (slot, raw) in out_chunk.iter_mut().zip(in_chunk.iter()) {
                                        *slot = prores::decode_prores_frame(raw).map(|pf| {
                                            MxfNativeVideoFrame::Yuv422p10 {
                                                width: pf.width,
                                                height: pf.height,
                                                y10: pf.y10,
                                                u10: pf.cb10,
                                                v10: pf.cr10,
                                            }
                                        });
                                    }
                                }));
                            }
                            for h in handles {
                                let _ = h.join();
                            }
                        });
                        decoded.into_iter().collect()
                    },
                    audio_streams,
                )
            } else if matches!(video.codec.as_str(), "hvc1" | "hev1") {
                // True incremental O(DPB) streaming MP4 HEVC decoder preserving native
                // 8-bit or 10-bit depth without buffering the compressed stream or
                // decoded pictures for the whole asset in memory!
                enum HevcMp4Streamer {
                    Hvcc(Box<hevc::dec::HvccStreamDecoder>),
                    AnnexB(Box<hevc::dec::AnnexBStreamDecoder>),
                }
                let mut stream_file = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;
                let mut streamer = if !video.avcc_record.is_empty() {
                    HevcMp4Streamer::Hvcc(Box::new(hevc::dec::HvccStreamDecoder::from_hvcc(
                        &video.avcc_record,
                    )?))
                } else {
                    HevcMp4Streamer::AnnexB(Box::new(hevc::dec::AnnexBStreamDecoder::new()))
                };
                let probed_depth = match &streamer {
                    HevcMp4Streamer::Hvcc(d) => d.bit_depth().unwrap_or(8),
                    HevcMp4Streamer::AnnexB(d) => d.bit_depth().unwrap_or(8),
                };
                let mut next_sample_idx = 0usize;
                let mut pending: VecDeque<hevc::dec::DecodedHevcNativeFrame> = VecDeque::new();
                let mut flushed = false;

                mxf::encode_streaming_to_mxf_with_plan(
                    output,
                    video.width,
                    video.height,
                    edit_rate,
                    vcodec,
                    bitrate_kbps,
                    color_space,
                    start_tc,
                    kag_size,
                    index_mode,
                    body_interval,
                    include_system_item,
                    write_rip,
                    title,
                    Some(total),
                    probed_depth,
                    encode_options,
                    |_start, count| {
                        while pending.len() < count {
                            if next_sample_idx < total {
                                let idx = next_sample_idx;
                                next_sample_idx += 1;
                                let raw = mp4::read_sample(&mut stream_file, &video, idx)?;
                                let produced = match &mut streamer {
                                    HevcMp4Streamer::Hvcc(d) => d.push_native(&raw)?,
                                    HevcMp4Streamer::AnnexB(d) => {
                                        let kf = video.sync_samples.is_empty()
                                            || video.sync_samples.contains(&((idx + 1) as u32));
                                        let au = hevc::hvcc_to_annexb_clean(
                                            &raw,
                                            Some(&video.avcc_record),
                                            kf || idx == 0,
                                        );
                                        d.push_annexb_native(&au)?
                                    }
                                };
                                pending.extend(produced);
                            } else if !flushed {
                                flushed = true;
                                let tail = match &mut streamer {
                                    HevcMp4Streamer::Hvcc(d) => d.flush_native(),
                                    HevcMp4Streamer::AnnexB(d) => d.flush_native(),
                                };
                                pending.extend(tail);
                                break;
                            } else {
                                break;
                            }
                        }
                        let take = count.min(pending.len());
                        let mut batch = Vec::with_capacity(take);
                        for _ in 0..take {
                            let fr = pending.pop_front().unwrap();
                            batch.push(hevc_native_to_mxf_frame(fr));
                        }
                        Ok(batch)
                    },
                    audio_streams,
                )
            } else {
                Err(format!(
                    "Transcoding MP4 video codec {:?} to MXF is not supported in-process; use video_codec=\"copy\"",
                    video.codec
                ))
            }
        }
        SourceKind::Mpeg2Elementary => {
            // Stream MPEG-2 ES directly from disk via BufReader<File> + Mpeg2Reader
            // without ever calling fs::read or buffering all decoded pictures!
            let seq = probe_mpeg2_sequence_header_streaming(source)?;
            let edit_rate = Rational::new(seq.frame_rate_num as i32, seq.frame_rate_den as i32);
            let audio_streams =
                conform_audio_streams(extra_audio_streams, target_audio_codec, audio_layout)?;

            let file = File::open(source).map_err(|e| format!("Open MPEG-2 ES: {e}"))?;
            let mut buf_reader = BufReader::with_capacity(64 * 1024, file);
            let mut mpeg2_reader = Box::new(mpeg2::Mpeg2Reader::new());
            let mut pending: VecDeque<mpeg2::DecodedFrame> = VecDeque::new();
            let mut read_buf = vec![0u8; 64 * 1024];
            let mut eof = false;

            mxf::encode_streaming_to_mxf_with_plan(
                output,
                seq.width as u32,
                seq.height as u32,
                edit_rate,
                vcodec,
                bitrate_kbps,
                color_space,
                start_tc,
                kag_size,
                index_mode,
                body_interval,
                include_system_item,
                write_rip,
                title,
                None,
                8,
                encode_options,
                |_start, count| {
                    while pending.len() < count {
                        let pics = mpeg2_reader
                            .next_pictures()
                            .map_err(|e| format!("Decode MPEG-2: {e}"))?;
                        if !pics.is_empty() {
                            pending.extend(pics);
                            continue;
                        }
                        if eof {
                            break;
                        }
                        let n = buf_reader
                            .read(&mut read_buf)
                            .map_err(|e| format!("Read MPEG-2 ES chunk: {e}"))?;
                        if n == 0 {
                            eof = true;
                            mpeg2_reader.finish();
                        } else {
                            mpeg2_reader.push(&read_buf[..n]);
                        }
                    }
                    let take = count.min(pending.len());
                    let mut batch = Vec::with_capacity(take);
                    for _ in 0..take {
                        let f = pending.pop_front().unwrap();
                        batch.push(MxfNativeVideoFrame::Yuv420p8 {
                            width: f.width,
                            height: f.height,
                            y: f.y,
                            u: f.cb,
                            v: f.cr,
                        });
                    }
                    Ok(batch)
                },
                audio_streams,
            )
        }
        SourceKind::Matroska => {
            // Stream Matroska (.mkv) via MkvStreamReader (BufReader<File>, O(1 block) RAM)
            // without reading the whole file or collecting all blocks in memory!
            let mut mkv_reader = mkv::MkvStreamReader::open(source)?;
            let tracks = mkv_reader.tracks().to_vec();
            let vtrk = tracks
                .iter()
                .find(|t| t.track_type == 1)
                .cloned()
                .ok_or("Matroska source has no video track")?;
            let fps = if vtrk.default_duration_ns > 0 {
                ((1_000_000_000u64 + vtrk.default_duration_ns / 2) / vtrk.default_duration_ns)
                    .max(1) as i32
            } else {
                25
            };
            let edit_rate = Rational::new(fps, 1);

            let mut source_audio = Vec::new();
            for (idx, atrk) in tracks.iter().filter(|t| t.track_type == 2).enumerate() {
                if audio_layout
                    .target_track_count
                    .is_some_and(|lim| source_audio.len() >= lim)
                {
                    break;
                }
                let st = MkvAudioStreamSource::open(source, atrk)?;
                source_audio.push(OpenedAudioStream {
                    name: if atrk.name.trim().is_empty() {
                        format!("Sound {}", idx + 1)
                    } else {
                        atrk.name.clone()
                    },
                    codec: target_audio_codec,
                    sample_rate: atrk.sample_rate.max(8_000),
                    channels: u32::from(atrk.channels.max(1)),
                    source: Box::new(st),
                });
            }
            source_audio.extend(extra_audio_streams);
            let audio_streams =
                conform_audio_streams(source_audio, target_audio_codec, audio_layout)?;

            let vtrack_num = vtrk.track_number;

            if vtrk.codec_id == "V_MPEG4/ISO/AVC" {
                let mut dec = Box::new(h264::BaselineH264Decoder::from_avcc(&vtrk.codec_private)?);
                mxf::encode_streaming_to_mxf_with_plan(
                    output,
                    vtrk.width,
                    vtrk.height,
                    edit_rate,
                    vcodec,
                    bitrate_kbps,
                    color_space,
                    start_tc,
                    kag_size,
                    index_mode,
                    body_interval,
                    include_system_item,
                    write_rip,
                    title,
                    None,
                    8,
                    encode_options,
                    |_start, count| {
                        let mut batch = Vec::with_capacity(count.min(256));
                        while batch.len() < count {
                            let Some(blk) = mkv_reader.next_block_for_track(vtrack_num)? else {
                                break;
                            };
                            let f = dec.decode_avcc_sample(&blk.data)?;
                            batch.push(MxfNativeVideoFrame::Yuv420p8 {
                                width: f.width,
                                height: f.height,
                                y: f.y,
                                u: f.u,
                                v: f.v,
                            });
                        }
                        Ok(batch)
                    },
                    audio_streams,
                )
            } else if vtrk.codec_id == "V_FFV1" {
                let codec_priv = vtrk.codec_private.clone();
                let vw = vtrk.width as usize;
                let vh = vtrk.height as usize;
                mxf::encode_streaming_to_mxf_with_plan(
                    output,
                    vtrk.width,
                    vtrk.height,
                    edit_rate,
                    vcodec,
                    bitrate_kbps,
                    color_space,
                    start_tc,
                    kag_size,
                    index_mode,
                    body_interval,
                    include_system_item,
                    write_rip,
                    title,
                    None,
                    8,
                    encode_options,
                    |_start, count| {
                        let mut raw_blocks = Vec::with_capacity(count.min(256));
                        while raw_blocks.len() < count {
                            let Some(blk) = mkv_reader.next_block_for_track(vtrack_num)? else {
                                break;
                            };
                            raw_blocks.push(blk.data);
                        }
                        if raw_blocks.is_empty() {
                            return Ok(Vec::new());
                        }
                        let n = raw_blocks.len();
                        let eff_w = workers.min(n).max(1);
                        if eff_w <= 1 {
                            let mut batch = Vec::with_capacity(n);
                            for data in &raw_blocks {
                                let (y, u, v) = crate::media_pipeline::ffv1::decode_ffv1_frame(
                                    &codec_priv,
                                    data,
                                    vw,
                                    vh,
                                )?;
                                batch.push(MxfNativeVideoFrame::Yuv420p8 {
                                    width: vw,
                                    height: vh,
                                    y,
                                    u,
                                    v,
                                });
                            }
                            return Ok(batch);
                        }
                        let mut decoded: Vec<R<MxfNativeVideoFrame>> =
                            (0..n).map(|_| Err("uninitialized".into())).collect();
                        let chunk = n.div_ceil(eff_w);
                        std::thread::scope(|scope| {
                            let mut handles = Vec::new();
                            for (ci, out_chunk) in decoded.chunks_mut(chunk).enumerate() {
                                let base = ci * chunk;
                                let in_chunk = &raw_blocks[base..base + out_chunk.len()];
                                let priv_ref = &codec_priv;
                                handles.push(scope.spawn(move || {
                                    for (slot, data) in out_chunk.iter_mut().zip(in_chunk.iter()) {
                                        *slot = crate::media_pipeline::ffv1::decode_ffv1_frame(
                                            priv_ref,
                                            data,
                                            vw,
                                            vh,
                                        )
                                        .map(|(y, u, v)| MxfNativeVideoFrame::Yuv420p8 {
                                            width: vw,
                                            height: vh,
                                            y,
                                            u,
                                            v,
                                        });
                                    }
                                }));
                            }
                            for h in handles {
                                let _ = h.join();
                            }
                        });
                        decoded.into_iter().collect()
                    },
                    audio_streams,
                )
            } else if vtrk.codec_id == "V_MPEGH/ISO/HEVC" {
                let mut hvcc_dec = Box::new(hevc::dec::HvccStreamDecoder::from_hvcc(&vtrk.codec_private)?);
                let depth = hvcc_dec.bit_depth().unwrap_or(8);
                let mut pending: VecDeque<hevc::dec::DecodedHevcNativeFrame> = VecDeque::new();
                let mut flushed = false;
                mxf::encode_streaming_to_mxf_with_plan(
                    output,
                    vtrk.width,
                    vtrk.height,
                    edit_rate,
                    vcodec,
                    bitrate_kbps,
                    color_space,
                    start_tc,
                    kag_size,
                    index_mode,
                    body_interval,
                    include_system_item,
                    write_rip,
                    title,
                    None,
                    depth,
                    encode_options,
                    |_start, count| {
                        while pending.len() < count {
                            if let Some(blk) = mkv_reader.next_block_for_track(vtrack_num)? {
                                pending.extend(hvcc_dec.push_native(&blk.data)?);
                            } else if !flushed {
                                flushed = true;
                                pending.extend(hvcc_dec.flush_native());
                                break;
                            } else {
                                break;
                            }
                        }
                        let take = count.min(pending.len());
                        let mut batch = Vec::with_capacity(take);
                        for _ in 0..take {
                            batch.push(hevc_native_to_mxf_frame(pending.pop_front().unwrap()));
                        }
                        Ok(batch)
                    },
                    audio_streams,
                )
            } else if vtrk.codec_id == "V_MPEG2" {
                let mut mpeg2_reader = Box::new(mpeg2::Mpeg2Reader::new());
                let mut pending: VecDeque<mpeg2::DecodedFrame> = VecDeque::new();
                let mut eof = false;
                mxf::encode_streaming_to_mxf_with_plan(
                    output,
                    vtrk.width,
                    vtrk.height,
                    edit_rate,
                    vcodec,
                    bitrate_kbps,
                    color_space,
                    start_tc,
                    kag_size,
                    index_mode,
                    body_interval,
                    include_system_item,
                    write_rip,
                    title,
                    None,
                    8,
                    encode_options,
                    |_start, count| {
                        while pending.len() < count {
                            let pics = mpeg2_reader
                                .next_pictures()
                                .map_err(|e| format!("Decode MKV MPEG-2: {e}"))?;
                            if !pics.is_empty() {
                                pending.extend(pics);
                                continue;
                            }
                            if eof {
                                break;
                            }
                            if let Some(blk) = mkv_reader.next_block_for_track(vtrack_num)? {
                                mpeg2_reader.push(&blk.data);
                            } else {
                                eof = true;
                                mpeg2_reader.finish();
                            }
                        }
                        let take = count.min(pending.len());
                        let mut batch = Vec::with_capacity(take);
                        for _ in 0..take {
                            let f = pending.pop_front().unwrap();
                            batch.push(MxfNativeVideoFrame::Yuv420p8 {
                                width: f.width,
                                height: f.height,
                                y: f.y,
                                u: f.cb,
                                v: f.cr,
                            });
                        }
                        Ok(batch)
                    },
                    audio_streams,
                )
            } else {
                Err(format!(
                    "Unsupported MKV video codec {} for MXF wrap",
                    vtrk.codec_id
                ))
            }
        }
        other => Err(format!(
            "Source format {:?} is not yet directly decoded for MXF wrap",
            other
        )),
    }
}

fn hevc_native_to_mxf_frame(fr: hevc::dec::DecodedHevcNativeFrame) -> MxfNativeVideoFrame {
    if fr.depth > 8 {
        MxfNativeVideoFrame::Yuv420p10 {
            width: fr.width,
            height: fr.height,
            y10: fr.y,
            u10: fr.u,
            v10: fr.v,
        }
    } else {
        MxfNativeVideoFrame::Yuv420p8 {
            width: fr.width,
            height: fr.height,
            y: fr.y.into_iter().map(|v| v.min(255) as u8).collect(),
            u: fr.u.into_iter().map(|v| v.min(255) as u8).collect(),
            v: fr.v.into_iter().map(|v| v.min(255) as u8).collect(),
        }
    }
}

/// Streaming RIFF WAVE PCM reader backed by `BufReader<File>` preserving full
/// 16-bit, 24-bit, 32-bit int, and 32-bit float precision without loading the file.
struct WavAudioStreamSource {
    reader: BufReader<File>,
    channels: usize,
    audio_fmt: u16,
    bits: u16,
    remaining_bytes: u64,
}

impl MxfPcmChunkSource for WavAudioStreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        if self.remaining_bytes == 0 {
            return Ok(Vec::new());
        }
        let bytes_per_sample = usize::from(self.bits / 8);
        let frame_bytes = bytes_per_sample * self.channels;
        if frame_bytes == 0 {
            return Ok(Vec::new());
        }
        let want_bytes = (max_frames.max(1) * frame_bytes).min(self.remaining_bytes as usize);
        let aligned_bytes = (want_bytes / frame_bytes) * frame_bytes;
        if aligned_bytes == 0 {
            self.remaining_bytes = 0;
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; aligned_bytes];
        let mut filled = 0usize;
        while filled < aligned_bytes {
            let n = self
                .reader
                .read(&mut raw[filled..])
                .map_err(|e| format!("Read WAV audio stream: {e}"))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        let valid = (filled / frame_bytes) * frame_bytes;
        self.remaining_bytes = self.remaining_bytes.saturating_sub(filled as u64);
        if valid == 0 {
            self.remaining_bytes = 0;
            return Ok(Vec::new());
        }
        let slice = &raw[..valid];
        let pcm = match (self.audio_fmt, self.bits) {
            (1, 16) => slice
                .chunks_exact(2)
                .map(|c| i32::from(i16::from_le_bytes([c[0], c[1]])) << 16)
                .collect(),
            (1, 24) => slice
                .chunks_exact(3)
                .map(|c| {
                    let sign = if (c[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                    i32::from_le_bytes([c[0], c[1], c[2], sign]) << 8
                })
                .collect(),
            (1, 32) => slice
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            (3, 32) => slice
                .chunks_exact(4)
                .map(|c| {
                    let v = f64::from(f32::from_le_bytes(c.try_into().unwrap()).clamp(-1.0, 1.0));
                    (v * 2_147_483_647.0).round() as i32
                })
                .collect(),
            _ => {
                return Err(format!(
                    "Unsupported WAV format={} bits={}",
                    self.audio_fmt, self.bits
                ))
            }
        };
        Ok(pcm)
    }
}

/// Streaming external AC-3 file reader backed by `BufReader<File>` + `Ac3StreamDecoder`.
struct FileAc3StreamSource {
    reader: BufReader<File>,
    channels: usize,
    decoder: ac3::Ac3StreamDecoder,
    pending_bytes: Vec<u8>,
    pcm_queue: VecDeque<i32>,
    eof: bool,
}

impl MxfPcmChunkSource for FileAc3StreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let need_samples = max_frames.max(1) * self.channels;
        let mut buf = [0u8; 16 * 1024];
        while self.pcm_queue.len() < need_samples && !self.eof {
            let n = self
                .reader
                .read(&mut buf)
                .map_err(|e| format!("Read AC-3 file: {e}"))?;
            if n == 0 {
                self.eof = true;
            } else {
                self.pending_bytes.extend_from_slice(&buf[..n]);
            }
            let split = ac3::split_syncframes(&self.pending_bytes);
            if !split.frames.is_empty() {
                let mut decoded = Vec::new();
                let consumed = split.consumed;
                for frame in &split.frames {
                    self.decoder.decode_frames_full_i32(frame, &mut decoded)?;
                }
                self.pending_bytes.drain(..consumed);
                self.pcm_queue.extend(decoded);
            }
        }
        let take = need_samples.min(self.pcm_queue.len());
        Ok(self.pcm_queue.drain(..take).collect())
    }
}

/// Streaming external MP2 file reader backed by `BufReader<File>` + `Mp2Decoder`.
struct FileMp2StreamSource {
    reader: BufReader<File>,
    channels: usize,
    decoder: mp2::Mp2Decoder,
    pending_bytes: Vec<u8>,
    pcm_queue: VecDeque<i32>,
    eof: bool,
}

impl MxfPcmChunkSource for FileMp2StreamSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let need_samples = max_frames.max(1) * self.channels;
        let mut buf = [0u8; 16 * 1024];
        while self.pcm_queue.len() < need_samples && !self.eof {
            let n = self
                .reader
                .read(&mut buf)
                .map_err(|e| format!("Read MP2 file: {e}"))?;
            if n == 0 {
                self.eof = true;
            } else {
                self.pending_bytes.extend_from_slice(&buf[..n]);
            }
            let split = mp2::split_syncframes(&self.pending_bytes);
            if !split.frames.is_empty() {
                let mut floats = Vec::new();
                let consumed = split.consumed;
                for frame in &split.frames {
                    self.decoder.decode_frame(frame, &mut floats)?;
                }
                self.pending_bytes.drain(..consumed);
                self.pcm_queue.extend(floats.into_iter().map(|s| {
                    (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32
                }));
            }
        }
        let take = need_samples.min(self.pcm_queue.len());
        Ok(self.pcm_queue.drain(..take).collect())
    }
}

struct VecPcmChunkSource {
    channels: usize,
    samples: VecDeque<i32>,
}

impl MxfPcmChunkSource for VecPcmChunkSource {
    fn pull_interleaved_i32(&mut self, max_frames: usize) -> R<Vec<i32>> {
        let take = (max_frames.max(1) * self.channels).min(self.samples.len());
        Ok(self.samples.drain(..take).collect())
    }
}

/// Open an external WAV, AC-3, MP2, or FLAC audio file as a streaming full-scale
/// signed 32-bit PCM source preserving 24-bit and 32-bit/float precision.
fn open_audio_file_stream(path: &Path) -> R<(u32, u32, Box<dyn MxfPcmChunkSource>)> {
    let mut file = File::open(path).map_err(|e| format!("Open audio {}: {e}", path.display()))?;
    let mut header = [0u8; 64];
    let n = file
        .read(&mut header)
        .map_err(|e| format!("Probe audio {}: {e}", path.display()))?;
    let head = &header[..n];

    if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE" {
        return open_wav_stream(path);
    }
    if head.len() >= 2 && head[0] == 0x0B && head[1] == 0x77 {
        let info = ac3::parse_frame_header(head)
            .ok_or_else(|| format!("Invalid AC-3 header in {}", path.display()))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Rewind AC-3 {}: {e}", path.display()))?;
        return Ok((
            info.sample_rate.max(1),
            u32::from(info.channels.max(1)),
            Box::new(FileAc3StreamSource {
                reader: BufReader::with_capacity(64 * 1024, file),
                channels: usize::from(info.channels.max(1)),
                decoder: ac3::Ac3StreamDecoder::new(),
                pending_bytes: Vec::new(),
                pcm_queue: VecDeque::new(),
                eof: false,
            }),
        ));
    }
    if mp2::looks_like_mpeg_audio(head) {
        let info = mp2::parse_frame_header(head)
            .ok_or_else(|| format!("Invalid MP2 header in {}", path.display()))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Rewind MP2 {}: {e}", path.display()))?;
        return Ok((
            info.sample_rate.max(1),
            u32::from(info.channels.max(1)),
            Box::new(FileMp2StreamSource {
                reader: BufReader::with_capacity(64 * 1024, file),
                channels: usize::from(info.channels.max(1)),
                decoder: mp2::Mp2Decoder::new(),
                pending_bytes: Vec::new(),
                pcm_queue: VecDeque::new(),
                eof: false,
            }),
        ));
    }
    if head.len() >= 4 && &head[0..4] == b"fLaC" {
        let bytes = fs::read(path).map_err(|e| format!("Read FLAC {}: {e}", path.display()))?;
        let track = disc_library::audio_codecs::flac::decode_flac(&bytes)?;
        let pcm: VecDeque<i32> = track
            .samples
            .into_iter()
            .map(|s| (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
            .collect();
        return Ok((
            track.sample_rate.max(1),
            track.channels.max(1) as u32,
            Box::new(VecPcmChunkSource {
                channels: track.channels.max(1),
                samples: pcm,
            }),
        ));
    }
    Err(format!(
        "Unsupported external audio track format for {}",
        path.display()
    ))
}

fn open_wav_stream(path: &Path) -> R<(u32, u32, Box<dyn MxfPcmChunkSource>)> {
    let file = File::open(path).map_err(|e| format!("Open WAV {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Stat WAV {}: {e}", path.display()))?
        .len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut riff = [0u8; 12];
    reader
        .read_exact(&mut riff)
        .map_err(|e| format!("Read WAV header: {e}"))?;
    let mut sr = 48_000u32;
    let mut ch = 2u16;
    let mut bits = 16u16;
    let mut audio_fmt = 1u16;
    let mut data_offset: Option<(u64, u64)> = None;

    loop {
        let pos = reader
            .stream_position()
            .map_err(|e| format!("WAV position: {e}"))?;
        if pos + 8 > file_len {
            break;
        }
        let mut hdr = [0u8; 8];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| format!("Read WAV chunk header: {e}"))?;
        let id = &hdr[0..4];
        let size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        let body_pos = pos + 8;
        let end = body_pos.saturating_add(size).min(file_len);
        if id == b"fmt " && size >= 16 {
            let mut body = vec![0u8; size.min(64) as usize];
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("Read WAV fmt chunk: {e}"))?;
            audio_fmt = u16::from_le_bytes([body[0], body[1]]);
            ch = u16::from_le_bytes([body[2], body[3]]);
            sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            data_offset = Some((body_pos, end.saturating_sub(body_pos)));
            break;
        }
        let next = end + (size & 1);
        reader
            .seek(SeekFrom::Start(next))
            .map_err(|e| format!("Seek WAV chunk: {e}"))?;
    }

    let (off, data_len) = data_offset.ok_or("WAV file has no data chunk")?;
    if !matches!((audio_fmt, bits), (1, 16) | (1, 24) | (1, 32) | (3, 32)) {
        return Err(format!("Unsupported WAV format={audio_fmt} bits={bits}"));
    }
    reader
        .seek(SeekFrom::Start(off))
        .map_err(|e| format!("Seek WAV data: {e}"))?;
    Ok((
        sr.max(1),
        u32::from(ch.max(1)),
        Box::new(WavAudioStreamSource {
            reader,
            channels: usize::from(ch.max(1)),
            audio_fmt,
            bits,
            remaining_bytes: data_len,
        }),
    ))
}

/// Write a RIFF WAVE PCM file preserving native 16-bit, 24-bit, or 32-bit sample precision.
fn write_wav_pcm_native(
    path: &Path,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u32,
    pcm_full_i32: &[i32],
) -> R<()> {
    let bps: u16 = match bits_per_sample {
        24 => 24,
        32 => 32,
        _ => 16,
    };
    let bytes_per_sample = usize::from(bps / 8);
    let data_bytes = (pcm_full_i32.len() * bytes_per_sample) as u32;
    let byte_rate = sample_rate * u32::from(channels) * bytes_per_sample as u32;
    let block_align = channels * bytes_per_sample as u16;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bps.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    match bps {
        24 => {
            for &s in pcm_full_i32 {
                let v24 = s >> 8;
                let b = v24.to_le_bytes();
                out.extend_from_slice(&b[0..3]);
            }
        }
        32 => {
            for &s in pcm_full_i32 {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        _ => {
            for &s in pcm_full_i32 {
                let v16 = (s >> 16) as i16;
                out.extend_from_slice(&v16.to_le_bytes());
            }
        }
    }
    fs::write(path, &out).map_err(|e| format!("Write WAV {}: {e}", path.display()))
}

fn write_decoded_frame_image(frame: &mxf::DecodedMxfVideoFrame, out_path: &Path) -> R<()> {
    let rgb = color::yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, frame.width, frame.height)?;
    let ext = out_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "png" {
        let mut pixels = Vec::with_capacity(frame.width * frame.height);
        for px in rgb.chunks_exact(3) {
            pixels.push(u32::from_be_bytes([0, px[0], px[1], px[2]]));
        }
        // Write PNG with zero text/provenance chunks!
        let png = crate::snapshot_png::encode(frame.width, frame.height, &pixels, &[]);
        fs::write(out_path, &png).map_err(|e| format!("Write PNG {}: {e}", out_path.display()))
    } else {
        let header = format!("P6\n{} {}\n255\n", frame.width, frame.height);
        let mut out = Vec::with_capacity(header.len() + rgb.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&rgb);
        fs::write(out_path, &out).map_err(|e| format!("Write PPM {}: {e}", out_path.display()))
    }
}
