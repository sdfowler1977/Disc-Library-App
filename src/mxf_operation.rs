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

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::disc::R;
use crate::media_pipeline::{
    aac_lc, ac3, color, h264, hevc, mkv, mp2, mp4, mpeg2,
    mxf::{
        self, IndexMode, MxfAudioCodec, MxfAudioSamples, MxfColorSpace,
        MxfHighPrecisionAudioTrack, MxfNativeVideoFrame, MxfReader, MxfStreamingAudioTrack,
        MxfVideoCodec, MxfVideoTrackSpec, MxfWriter, MxfWriterConfig, Rational, SmpteTimecode,
    },
    prores,
    source::{self, SourceKind},
};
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

/// Full-precision decoded PCM audio track ready for layout conformance and MXF encoding.
struct LoadedPcmTrack {
    name: String,
    codec: MxfAudioCodec,
    sample_rate: u32,
    channels: u32,
    samples_full_i32: Vec<i32>,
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

    // Load optional external multi-track audio sources at full precision
    let mut extra_audio_loaded: Vec<LoadedPcmTrack> = Vec::new();
    if let Some(arr) = input.get("audio_sources").and_then(Value::as_array) {
        for (idx, item) in arr.iter().enumerate() {
            let apath = item
                .get("path")
                .and_then(Value::as_str)
                .or_else(|| item.as_str())
                .ok_or_else(|| format!("audio_sources[{idx}] requires a path"))?;
            let (sr, ch, pcm_full_i32) = load_audio_file_full_i32(Path::new(apath))?;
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
            extra_audio_loaded.push(LoadedPcmTrack {
                name: tname,
                codec: tcodec,
                sample_rate: sr,
                channels: ch,
                samples_full_i32: pcm_full_i32,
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
    // honoring audio_codec (copy OR transcode to pcm24/pcm16/mp2/ac3/etc.),
    // audio layout (audio_tracks/sample_rate/channels), audio_sources, and
    // stripping all non-playback metadata (H.264/HEVC SEI and AAC ID_FIL!).
    if copy_video && src_kind == SourceKind::Mp4 {
        let sum = wrap_mp4_copy_video_to_mxf(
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
            extra_audio_loaded,
        )?;
        return build_wrap_response(&source, &output, sum);
    }

    // Streaming multicore transcode preserving native bit depth (10-bit ProRes/HEVC,
    // 4:2:2 chroma, 24/32-bit PCM) without buffering all video frames in memory.
    let vcodec = target_vcodec.unwrap_or(MxfVideoCodec::ProRes422);
    let summary = transcode_source_streaming_to_mxf(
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
        extra_audio_loaded,
    )?;

    build_wrap_response(&source, &output, summary)
}

fn build_wrap_response(source: &Path, output: &Path, summary: mxf::MxfWriteSummary) -> R<Value> {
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
        "valid": report.is_valid(),
        "clean_metadata": report.clean_metadata,
        "findings": report.findings,
    }))
}

/// Apply runtime `audio_tracks`, `sample_rate`, and `channels` layout policy to
/// full-precision loaded PCM tracks without truncating to 16-bit.
fn conform_audio_tracks(
    mut tracks: Vec<LoadedPcmTrack>,
    default_codec: MxfAudioCodec,
    layout: &AudioLayoutPolicy,
    total_edit_units: usize,
    edit_rate: Rational,
) -> Vec<LoadedPcmTrack> {
    if let Some(target_n) = layout.target_track_count {
        if target_n == 0 {
            return Vec::new();
        }
        tracks.truncate(target_n);
    }

    for trk in &mut tracks {
        if let Some(target_ch) = layout.target_channels {
            if trk.channels != target_ch {
                trk.samples_full_i32 =
                    remap_pcm_channels_i32(&trk.samples_full_i32, trk.channels as usize, target_ch as usize);
                trk.channels = target_ch;
            }
        }
        if let Some(target_sr) = layout.target_sample_rate {
            if trk.sample_rate != target_sr {
                trk.samples_full_i32 = resample_pcm_i32(
                    &trk.samples_full_i32,
                    trk.channels as usize,
                    trk.sample_rate,
                    target_sr,
                );
                trk.sample_rate = target_sr;
            }
        }
    }

    if let Some(target_n) = layout.target_track_count {
        let pad_sr = layout.target_sample_rate.unwrap_or(layout.default_sample_rate);
        let pad_ch = layout.target_channels.unwrap_or(layout.default_channels);
        let total_frames: usize = (0..total_edit_units)
            .map(|eu| mxf::audio_samples_for_edit_unit(pad_sr, edit_rate, eu as u64))
            .sum();
        while tracks.len() < target_n {
            let idx = tracks.len() + 1;
            tracks.push(LoadedPcmTrack {
                name: format!("Sound {idx}"),
                codec: default_codec,
                sample_rate: pad_sr,
                channels: pad_ch,
                samples_full_i32: vec![0i32; total_frames * pad_ch as usize],
            });
        }
    }

    tracks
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

/// High-precision linear-interpolated sample-rate resampler on full-scale signed 32-bit PCM.
fn resample_pcm_i32(samples: &[i32], channels: usize, src_sr: u32, dst_sr: u32) -> Vec<i32> {
    if channels == 0 || src_sr == 0 || dst_sr == 0 || src_sr == dst_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let src_frames = samples.len() / channels;
    if src_frames <= 1 {
        return samples.to_vec();
    }
    let dst_frames = ((src_frames as u128 * u128::from(dst_sr) + u128::from(src_sr / 2))
        / u128::from(src_sr))
        .max(1) as usize;
    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let mut out = Vec::with_capacity(dst_frames * channels);
    for df in 0..dst_frames {
        let pos = df as f64 * ratio;
        let i0 = (pos.floor() as usize).min(src_frames - 1);
        let i1 = (i0 + 1).min(src_frames - 1);
        let frac = pos - i0 as f64;
        let b0 = i0 * channels;
        let b1 = i1 * channels;
        for c in 0..channels {
            let s0 = f64::from(samples[b0 + c]);
            let s1 = f64::from(samples[b1 + c]);
            let v = (s0 + (s1 - s0) * frac)
                .round()
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
            out.push(v);
        }
    }
    out
}

/// Decode all MP4 audio tracks into full-scale 32-bit PCM without 16-bit truncation.
fn decode_mp4_audio_tracks_full_i32(
    source: &Path,
    tracks: &[mp4::Mp4Track],
    target_audio_codec: MxfAudioCodec,
) -> R<Vec<LoadedPcmTrack>> {
    let mut file = File::open(source).map_err(|e| format!("Open MP4 audio: {e}"))?;
    let mut audio_out = Vec::new();
    for (idx, at) in tracks.iter().filter(|t| t.is_audio()).enumerate() {
        let mut samples_buf = Vec::new();
        let mut raw_packets = Vec::with_capacity(at.sizes.len());
        for i in 0..at.sizes.len() {
            let s = mp4::read_sample(&mut file, at, i)?;
            samples_buf.extend_from_slice(&s);
            raw_packets.push(s);
        }
        let pcm_full_i32 = if at.is_ac3 {
            let dec = ac3::decode_pcm(&samples_buf)?;
            let n = dec.planes.first().map(|p| p.len()).unwrap_or(0);
            let mut out = Vec::with_capacity(n * dec.planes.len());
            for f in 0..n {
                for p in &dec.planes {
                    out.push(i32::from(p.get(f).copied().unwrap_or(0)) << 16);
                }
            }
            out
        } else if at.codec == "mp4a" {
            let floats = aac_lc::decode_audio_with_rate(
                &raw_packets,
                usize::from(at.channels.max(1)),
                at.sample_rate.max(8_000),
            )?;
            floats
                .into_iter()
                .map(|s| (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
                .collect()
        } else if at.codec == ".mp2" {
            let dec = mp2::decode_pcm(&samples_buf)?;
            dec.samples
                .into_iter()
                .map(|s| (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
                .collect()
        } else {
            continue;
        };
        audio_out.push(LoadedPcmTrack {
            name: format!("Sound {}", idx + 1),
            codec: target_audio_codec,
            sample_rate: at.sample_rate.max(8_000),
            channels: u32::from(at.channels.max(1)),
            samples_full_i32: pcm_full_i32,
        });
    }
    Ok(audio_out)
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
    extra_audio_loaded: Vec<LoadedPcmTrack>,
) -> R<mxf::MxfWriteSummary> {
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
    let src_audio_tracks: Vec<&mp4::Mp4Track> = tracks.iter().filter(|t| t.is_audio()).collect();

    // Pure audio copy is used ONLY when explicitly requested (`audio_codec == "copy"`),
    // no extra audio sources are added, no sample-rate/channel conversion is required,
    // and requested track count does not require padding new tracks.
    let can_stream_copy_audio = copy_audio
        && extra_audio_loaded.is_empty()
        && audio_layout.target_sample_rate.is_none()
        && audio_layout.target_channels.is_none()
        && audio_layout
            .target_track_count
            .is_none_or(|n| n <= src_audio_tracks.len());

    let mut file = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;

    if can_stream_copy_audio {
        let keep_count = audio_layout
            .target_track_count
            .unwrap_or(src_audio_tracks.len());
        let kept = &src_audio_tracks[..keep_count];
        let mut audio_specs = Vec::with_capacity(kept.len());
        let mut audio_cursors = vec![0usize; kept.len()];
        for (idx, at) in kept.iter().enumerate() {
            let acodec = if at.is_ac3 {
                MxfAudioCodec::Ac3
            } else if at.codec == "mp4a" {
                MxfAudioCodec::Aac
            } else if at.codec == ".mp2" {
                MxfAudioCodec::Mp2
            } else {
                MxfAudioCodec::Pcm16Le
            };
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
                let mut pkt = Vec::new();
                while audio_cursors[ti] < total_a {
                    let ai = audio_cursors[ti];
                    let target_eu = ((ai * total_v) / total_a.max(1)).min(total_v - 1);
                    if target_eu > vi {
                        break;
                    }
                    let s = mp4::read_sample(&mut file, at, ai)?;
                    if at.codec == "mp4a" {
                        pkt.extend_from_slice(&aac_lc::strip_aac_non_playback_fill(&s));
                    } else {
                        pkt.extend_from_slice(&s);
                    }
                    audio_cursors[ti] += 1;
                }
                ap_owned.push(pkt);
            }
            let ap_refs: Vec<&[u8]> = ap_owned.iter().map(Vec::as_slice).collect();
            writer.write_content_package(Some(&payload), &ap_refs, kf)?;
        }

        return writer.finish();
    }

    // Video lossless copy + audio transcode/layout conformance honoring selected `audio_codec`!
    let mut loaded_audio = decode_mp4_audio_tracks_full_i32(source, &tracks, target_audio_codec)?;
    loaded_audio.extend(extra_audio_loaded);
    let conformed = conform_audio_tracks(
        loaded_audio,
        target_audio_codec,
        audio_layout,
        total_v,
        edit_rate,
    );

    let mut audio_specs = Vec::with_capacity(conformed.len());
    let mut audio_streams = Vec::with_capacity(conformed.len());
    for trk in &conformed {
        let hp = MxfHighPrecisionAudioTrack {
            track_name: trk.name.clone(),
            codec: trk.codec,
            sample_rate: trk.sample_rate,
            channels: trk.channels,
            samples: MxfAudioSamples::FullI32(&trk.samples_full_i32),
        };
        let (spec, stream) =
            MxfStreamingAudioTrack::from_high_precision(hp, total_v, edit_rate)?;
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
        let mut ap_owned = Vec::with_capacity(audio_streams.len());
        for st in &mut audio_streams {
            ap_owned.push(st.next_edit_unit_bytes(vi as u64, edit_rate)?);
        }
        let ap_refs: Vec<&[u8]> = ap_owned.iter().map(Vec::as_slice).collect();
        writer.write_content_package(Some(&payload), &ap_refs, kf)?;
    }

    writer.finish()
}

/// Streaming, multicore transcode of MXF, MP4, MKV, or MPEG-2 ES into MXF OP1a
/// preserving native bit depth (10-bit ProRes/HEVC, 4:2:2 chroma, 24/32-bit PCM)
/// and bounded resident memory.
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
    extra_audio_loaded: Vec<LoadedPcmTrack>,
) -> R<mxf::MxfWriteSummary> {
    match kind {
        SourceKind::Mxf => {
            let mut reader = MxfReader::open(source)?;
            let meta = reader.metadata().clone();
            let vid = meta.video.clone().ok_or("MXF source has no video track")?;
            let total = reader.edit_unit_count() as usize;
            let edit_rate = reader.edit_rate();
            let input_depth = (vid.component_depth as u8).max(8);

            // Decode audio tracks at FULL 32-bit precision (`pcm_full_i32`, never truncated to i16!)
            let mut source_audio = Vec::with_capacity(meta.audio_tracks.len());
            for ti in 0..meta.audio_tracks.len() {
                let a = reader.decode_audio_track(ti, 0, None)?;
                source_audio.push(LoadedPcmTrack {
                    name: a.track_name,
                    codec: target_audio_codec,
                    sample_rate: a.sample_rate,
                    channels: a.channels,
                    samples_full_i32: a.pcm_full_i32,
                });
            }
            source_audio.extend(extra_audio_loaded);
            let conformed = conform_audio_tracks(
                source_audio,
                target_audio_codec,
                audio_layout,
                total,
                edit_rate,
            );
            let hp_audio: Vec<MxfHighPrecisionAudioTrack<'_>> = conformed
                .iter()
                .map(|t| MxfHighPrecisionAudioTrack {
                    track_name: t.name.clone(),
                    codec: t.codec,
                    sample_rate: t.sample_rate,
                    channels: t.channels,
                    samples: MxfAudioSamples::FullI32(&t.samples_full_i32),
                })
                .collect();

            // Stream video in bounded batches preserving native 10-bit 4:2:2 / 8-bit 4:2:2!
            let is_intra_src = vid.codec.is_some_and(MxfVideoCodec::is_all_intra);
            let workers = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .max(1);
            let src_path = source.to_path_buf();

            mxf::encode_native_frames_to_mxf(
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
                total,
                input_depth,
                |start, count| {
                    if is_intra_src && workers > 1 && count >= 2 {
                        // Parallel intra-frame decode across CPU cores!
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
                        let mut batch = Vec::with_capacity(count);
                        for eu in start..start + count {
                            batch.push(reader.decode_video_frame(eu as u64)?.native);
                        }
                        Ok(batch)
                    }
                },
                hp_audio,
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

            let mut source_audio =
                decode_mp4_audio_tracks_full_i32(source, &tracks, target_audio_codec)?;
            source_audio.extend(extra_audio_loaded);
            let conformed = conform_audio_tracks(
                source_audio,
                target_audio_codec,
                audio_layout,
                total,
                edit_rate,
            );
            let hp_audio: Vec<MxfHighPrecisionAudioTrack<'_>> = conformed
                .iter()
                .map(|t| MxfHighPrecisionAudioTrack {
                    track_name: t.name.clone(),
                    codec: t.codec,
                    sample_rate: t.sample_rate,
                    channels: t.channels,
                    samples: MxfAudioSamples::FullI32(&t.samples_full_i32),
                })
                .collect();

            let workers = std::thread::available_parallelism()
                .map_or(1, usize::from)
                .max(1);
            let src_path = source.to_path_buf();

            if matches!(video.codec.as_str(), "avc1" | "avc3") {
                // Streaming bounded-batch H.264 decoder (with GOP-parallel decode when
                // multiple independent keyframes fall inside a batch!)
                let mut stream_file = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;
                let mut stream_dec = h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
                let mut decoded_cursor = 0usize;

                mxf::encode_native_frames_to_mxf(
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
                    total,
                    8,
                    |start, count| {
                        // Collect keyframes inside [start, start + count) to check if we can
                        // decode independent GOP spans in parallel across CPU cores.
                        let kf_starts: Vec<usize> = video
                            .sync_samples
                            .iter()
                            .filter_map(|&s| {
                                let idx = s.saturating_sub(1) as usize;
                                (idx >= start && idx < start + count).then_some(idx)
                            })
                            .collect();
                        if workers > 1 && kf_starts.len() >= 2 && kf_starts[0] == start {
                            // Partition [start..start+count) cleanly on exact keyframe boundaries!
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
                            let mut batch = Vec::with_capacity(count);
                            for part in span_results {
                                batch.extend(part?);
                            }
                            // Re-sync stateful decoder cursor if a subsequent batch needs it
                            decoded_cursor = start + count;
                            return Ok(batch);
                        }

                        // If a prior batch took the parallel path and next batch doesn't start on a KF,
                        // seek back to the nearest preceding keyframe and preroll cleanly.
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

                        let mut batch = Vec::with_capacity(count);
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
                    hp_audio,
                )
            } else if matches!(video.codec.as_str(), "apco" | "apcs" | "apcn" | "apch") {
                // Parallel streaming ProRes 10-bit 4:2:2 decode (NO 8-bit 4:2:0 loss!)
                mxf::encode_native_frames_to_mxf(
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
                    total,
                    input_depth,
                    |start, count| {
                        let mut raw_samples = Vec::with_capacity(count);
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
                    hp_audio,
                )
            } else if matches!(video.codec.as_str(), "hvc1" | "hev1") {
                // Streaming HEVC decode preserving native 8-bit or 10-bit depth
                let mut f = File::open(source).map_err(|e| format!("Open MP4: {e}"))?;
                let mut stream = Vec::new();
                for i in 0..total {
                    let raw = mp4::read_sample(&mut f, &video, i)?;
                    let kf = video.sync_samples.is_empty()
                        || video.sync_samples.contains(&((i + 1) as u32));
                    stream.extend_from_slice(&hevc::hvcc_to_annexb_clean(
                        &raw,
                        Some(&video.avcc_record),
                        kf || i == 0,
                    ));
                }
                let (_, _, _, frames) = hevc::dec::decode_annexb_native(&stream)?;
                let depth = frames.first().map_or(8, |fr| fr.depth);
                let total_dec = frames.len();
                mxf::encode_native_frames_to_mxf(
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
                    total_dec,
                    depth,
                    |start, count| {
                        Ok(frames[start..start + count]
                            .iter()
                            .map(|fr| {
                                if fr.depth > 8 {
                                    MxfNativeVideoFrame::Yuv420p10 {
                                        width: fr.width,
                                        height: fr.height,
                                        y10: fr.y.clone(),
                                        u10: fr.u.clone(),
                                        v10: fr.v.clone(),
                                    }
                                } else {
                                    MxfNativeVideoFrame::Yuv420p8 {
                                        width: fr.width,
                                        height: fr.height,
                                        y: fr.y.iter().map(|&v| v.min(255) as u8).collect(),
                                        u: fr.u.iter().map(|&v| v.min(255) as u8).collect(),
                                        v: fr.v.iter().map(|&v| v.min(255) as u8).collect(),
                                    }
                                }
                            })
                            .collect())
                    },
                    hp_audio,
                )
            } else {
                Err(format!(
                    "Transcoding MP4 video codec {:?} to MXF is not supported in-process; use video_codec=\"copy\"",
                    video.codec
                ))
            }
        }
        SourceKind::Mpeg2Elementary => {
            let es = fs::read(source).map_err(|e| format!("Read MPEG-2 ES: {e}"))?;
            let seq = mpeg2::find_sequence_header(&es)
                .ok_or("MPEG-2 stream has no sequence header")?;
            let decoded = mpeg2::decode_mpeg2(&es)
                .map_err(|e| format!("Decode MPEG-2: {e}"))?;
            let edit_rate = Rational::new(seq.frame_rate_num as i32, seq.frame_rate_den as i32);
            let total = decoded.len();
            let conformed = conform_audio_tracks(
                extra_audio_loaded,
                target_audio_codec,
                audio_layout,
                total,
                edit_rate,
            );
            let hp_audio: Vec<MxfHighPrecisionAudioTrack<'_>> = conformed
                .iter()
                .map(|t| MxfHighPrecisionAudioTrack {
                    track_name: t.name.clone(),
                    codec: t.codec,
                    sample_rate: t.sample_rate,
                    channels: t.channels,
                    samples: MxfAudioSamples::FullI32(&t.samples_full_i32),
                })
                .collect();
            mxf::encode_native_frames_to_mxf(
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
                total,
                8,
                |start, count| {
                    Ok(decoded[start..start + count]
                        .iter()
                        .map(|f| MxfNativeVideoFrame::Yuv420p8 {
                            width: f.width,
                            height: f.height,
                            y: f.y.clone(),
                            u: f.cb.clone(),
                            v: f.cr.clone(),
                        })
                        .collect())
                },
                hp_audio,
            )
        }
        SourceKind::Matroska => {
            let demux = mkv::read_mkv_media(source)?;
            let vtrk = demux
                .tracks
                .iter()
                .find(|t| t.track_type == 1)
                .ok_or("Matroska source has no video track")?;
            let vblocks: Vec<&mkv::MkvBlock> = demux
                .blocks
                .iter()
                .filter(|b| b.track_number == vtrk.track_number)
                .collect();
            let total = vblocks.len();
            let fps = if vtrk.default_duration_ns > 0 {
                ((1_000_000_000u64 + vtrk.default_duration_ns / 2) / vtrk.default_duration_ns)
                    .max(1) as i32
            } else {
                25
            };
            let edit_rate = Rational::new(fps, 1);
            let conformed = conform_audio_tracks(
                extra_audio_loaded,
                target_audio_codec,
                audio_layout,
                total,
                edit_rate,
            );
            let hp_audio: Vec<MxfHighPrecisionAudioTrack<'_>> = conformed
                .iter()
                .map(|t| MxfHighPrecisionAudioTrack {
                    track_name: t.name.clone(),
                    codec: t.codec,
                    sample_rate: t.sample_rate,
                    channels: t.channels,
                    samples: MxfAudioSamples::FullI32(&t.samples_full_i32),
                })
                .collect();

            if vtrk.codec_id == "V_MPEG4/ISO/AVC" {
                let mut dec = h264::BaselineH264Decoder::from_avcc(&vtrk.codec_private)?;
                mxf::encode_native_frames_to_mxf(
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
                    total,
                    8,
                    |start, count| {
                        let mut batch = Vec::with_capacity(count);
                        for blk in &vblocks[start..start + count] {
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
                    hp_audio,
                )
            } else if vtrk.codec_id == "V_FFV1" {
                mxf::encode_native_frames_to_mxf(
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
                    total,
                    8,
                    |start, count| {
                        let mut batch = Vec::with_capacity(count);
                        for blk in &vblocks[start..start + count] {
                            let (y, u, v) = crate::media_pipeline::ffv1::decode_ffv1_frame(
                                &vtrk.codec_private,
                                &blk.data,
                                vtrk.width as usize,
                                vtrk.height as usize,
                            )?;
                            batch.push(MxfNativeVideoFrame::Yuv420p8 {
                                width: vtrk.width as usize,
                                height: vtrk.height as usize,
                                y,
                                u,
                                v,
                            });
                        }
                        Ok(batch)
                    },
                    hp_audio,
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

/// Load a WAV, FLAC, AC-3, or MP2 audio file into full-scale signed 32-bit PCM
/// (`i32::MIN..=i32::MAX`), preserving full 24-bit and 32-bit/float precision!
fn load_audio_file_full_i32(path: &Path) -> R<(u32, u32, Vec<i32>)> {
    let bytes = fs::read(path).map_err(|e| format!("Read audio {}: {e}", path.display()))?;
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return parse_wav_full_i32(&bytes);
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        let track = disc_library::audio_codecs::flac::decode_flac(&bytes)?;
        let pcm: Vec<i32> = track
            .samples
            .into_iter()
            .map(|s| (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
            .collect();
        return Ok((track.sample_rate, track.channels as u32, pcm));
    }
    if bytes.len() >= 2 && bytes[0] == 0x0B && bytes[1] == 0x77 {
        let dec = ac3::decode_pcm(&bytes)?;
        let n = dec.planes.first().map(|p| p.len()).unwrap_or(0);
        let mut out = Vec::with_capacity(n * dec.planes.len());
        for f in 0..n {
            for p in &dec.planes {
                out.push(i32::from(p.get(f).copied().unwrap_or(0)) << 16);
            }
        }
        return Ok((dec.sample_rate, dec.channels as u32, out));
    }
    if mp2::looks_like_mpeg_audio(&bytes) {
        let dec = mp2::decode_pcm(&bytes)?;
        let pcm: Vec<i32> = dec
            .samples
            .into_iter()
            .map(|s| (f64::from(s.clamp(-1.0, 1.0)) * 2_147_483_647.0).round() as i32)
            .collect();
        return Ok((dec.sample_rate, dec.channels as u32, pcm));
    }
    Err(format!(
        "Unsupported external audio track format for {}",
        path.display()
    ))
}

fn parse_wav_full_i32(bytes: &[u8]) -> R<(u32, u32, Vec<i32>)> {
    let mut pos = 12usize;
    let mut sr = 48_000u32;
    let mut ch = 2u16;
    let mut bits = 16u16;
    let mut audio_fmt = 1u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        let body = &bytes[pos..end];
        if id == b"fmt " && body.len() >= 16 {
            audio_fmt = u16::from_le_bytes([body[0], body[1]]);
            ch = u16::from_le_bytes([body[2], body[3]]);
            sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            data = Some(body);
        }
        pos = end + (size & 1);
    }
    let raw = data.ok_or("WAV file has no data chunk")?;
    let pcm = match (audio_fmt, bits) {
        (1, 16) => raw
            .chunks_exact(2)
            .map(|c| i32::from(i16::from_le_bytes([c[0], c[1]])) << 16)
            .collect(),
        (1, 24) => raw
            .chunks_exact(3)
            .map(|c| {
                let sign = if (c[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let v24 = i32::from_le_bytes([c[0], c[1], c[2], sign]);
                v24 << 8
            })
            .collect(),
        (1, 32) => raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        (3, 32) => raw
            .chunks_exact(4)
            .map(|c| {
                let v = f64::from(f32::from_le_bytes(c.try_into().unwrap()).clamp(-1.0, 1.0));
                (v * 2_147_483_647.0).round() as i32
            })
            .collect(),
        _ => return Err(format!("Unsupported WAV format={audio_fmt} bits={bits}")),
    };
    Ok((sr.max(1), u32::from(ch.max(1)), pcm))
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
