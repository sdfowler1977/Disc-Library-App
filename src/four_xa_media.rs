// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! File operation shared by the operations panel, the command line and served
//! requests: import the audio tracks of a 4X movie container.

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::disc::R;
use crate::memory_budget::{self, ResourceMode};
use disc_library::four_xa;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Relaxed) {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}

fn count_u32(input: &Value, key: &str) -> R<Option<u32>> {
    input
        .get(key)
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| format!("{key} must be an unsigned 32-bit whole number"))
        })
        .transpose()
}

fn count(input: &Value, key: &str) -> R<Option<usize>> {
    input
        .get(key)
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("{key} must be an unsigned whole number"))
        })
        .transpose()
}

fn extension(path: &Path) -> R<String> {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
        .filter(|ext| !ext.is_empty())
        .ok_or_else(|| format!("Missing extension on {}", path.display()))
}

/// Name the imported audio would take beside its source when no output is given.
pub fn output_name(source: &Path) -> String {
    let stem = source
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("Audio");
    let suffix = match extension(source).unwrap_or_default().as_str() {
        "wav" | "wave" | "flac" | "alac" | "aif" | "aiff" | "aifc" | "mka" | "mkv" | "mp4"
        | "mov" | "m4a" | "m4b" | "m4v" => extension(source).unwrap_or_else(|_| "wav".into()),
        _ => "wav".into(),
    };
    format!("{stem}-4xa.{suffix}")
}

fn validate_output(source: &Path, output: &Path, overwrite: bool) -> R<()> {
    audio_io::refuse_parent_dir_segments(output, "output")?;
    if source == output {
        return Err("Output must differ from the source".into());
    }
    match output.symlink_metadata() {
        Ok(meta) => {
            if !meta.is_file() || !overwrite {
                return Err(format!(
                    "Output already exists or is not a regular file: {}",
                    output.display()
                ));
            }
            if disc_os_ffi::fs::same_file_identity(source, output) {
                return Err("Source and output must be different files".into());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    Ok(())
}

/// A delivery path beside the requested output, unique to this process so two
/// imports of one destination never share a half-written file. The extension
/// stays last because the writer resolves the format from it.
fn staged_sibling(output: &Path) -> PathBuf {
    let stem = output
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or("Audio");
    let suffix = match output.extension().and_then(|ext| ext.to_str()) {
        Some(ext) => format!(".{ext}"),
        None => String::new(),
    };
    output.with_file_name(format!("{stem}.{}-4xa{suffix}", std::process::id()))
}

/// Reject saved defaults that the operation cannot honour.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    if let Some(track) = values.get("track").filter(|value| !value.is_null()) {
        track
            .as_u64()
            .ok_or_else(|| "track must be an unsigned whole number".to_string())?;
    }
    if let Some(workers) = values.get("workers").filter(|value| !value.is_null()) {
        workers
            .as_u64()
            .ok_or_else(|| "workers must be an unsigned whole number".to_string())?;
    }
    Ok(())
}

fn resource_mode(input: &Value) -> R<ResourceMode> {
    match input["resource_mode"].as_str().filter(|&mode| mode != "auto") {
        None => Ok(memory_budget::effective_config().mode),
        Some(mode) => ResourceMode::parse_strict(mode).ok_or_else(|| "Invalid resource_mode".into()),
    }
}

pub(crate) fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let local = AtomicBool::new(false);
    let stop = cancel.unwrap_or(&local);
    check(stop)?;
    let path = |field: &str| {
        input[field]
            .as_str()
            .filter(|value| !value.trim().is_empty())
            .map(Path::new)
            .ok_or_else(|| format!("Provide a {field} path"))
    };
    let source = path("source")?;
    audio_io::refuse_parent_dir_segments(source, "source")?;
    if !source.is_file() {
        return Err(format!(
            "Missing 4X movie audio source or not a file: {}",
            source.display()
        ));
    }
    let action = input["action"].as_str().unwrap_or("render");
    let output = match action {
        "render" => Some(path("output")?),
        "analyze" if input.get("output").is_none() && input.get("overwrite").is_none() => None,
        "analyze" => return Err("Analysis does not take output or overwrite".into()),
        _ => return Err("Unknown 4X movie audio import action".into()),
    };
    let overwrite = input["overwrite"].as_bool().unwrap_or(false);
    let selected = count_u32(input, "track")?;
    let requested = count(input, "workers")?.unwrap_or(0);
    let workers = if requested == 0 {
        memory_budget::host_cpu_cores()
    } else {
        requested
    };
    let mode = resource_mode(input)?;
    let config = memory_budget::BudgetConfig {
        mode,
        ..memory_budget::effective_config()
    };
    let _budget = memory_budget::enter_local_config(config);
    if let Some(out) = &output {
        validate_output(source, out, overwrite)?;
    }
    let bytes = crate::conversion_resources::read(source)?;
    let container = four_xa::parse(&bytes)?;
    let selection: Vec<u32> = match selected {
        Some(track_id) => {
            if container.track(track_id).is_none() {
                return Err(format!(
                    "No audio stream {track_id} in this container; {} declared",
                    container.tracks.len()
                ));
            }
            vec![track_id]
        }
        None => container.populated().map(|track| track.id).collect(),
    };
    if selection.is_empty() {
        return Err("4X movie container carries no audio segments".into());
    }
    let mut audio = Vec::with_capacity(selection.len());
    let mut reports = Vec::with_capacity(selection.len());
    for track_id in selection {
        let track = container
            .track(track_id)
            .ok_or_else(|| format!("No audio stream {track_id} in this container"))?;
        let decoded = four_xa::decode(&bytes, &container, track_id, workers, Some(stop))?;
        let mut soundtrack = Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples);
        soundtrack.source_pcm_bits = Some(decoded.bit_depth);
        soundtrack.name = format!("4X audio stream {}", u64::from(track_id) + 1);
        let seconds = if decoded.sample_rate == 0 {
            0.0
        } else {
            decoded.frames as f64 / f64::from(decoded.sample_rate)
        };
        reports.push(json!({
            "track": track.id,
            "encoding": track.encoding.as_str(),
            "channels": decoded.channels,
            "sample_rate": decoded.sample_rate,
            "bit_depth": decoded.bit_depth,
            "frames": decoded.frames,
            "segments": track.segments.len(),
            "seconds": (seconds * 1000.0).round() / 1000.0,
            "participants": decoded.participants,
            "requested_workers": requested,
            "decode_us": decoded.elapsed_us,
        }));
        audio.push(soundtrack);
    }
    check(stop)?;
    let response = json!({
        "action": action,
        "source": source,
        "output": output,
        "audio_tracks": audio.len(),
        "resource_mode": mode.key(),
        "workers": workers,
        "requested_workers": requested,
        "tracks": reports,
    });
    let Some(out) = output else {
        return Ok(response);
    };
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let staged = staged_sibling(out);
    let receipt = match audio_io::write_media(&staged, &MediaProgram::audio_only(audio), None, 0) {
        Ok(receipt) => receipt,
        Err(e) => {
            let _ = std::fs::remove_file(&staged);
            return Err(e);
        }
    };
    let published = if overwrite {
        std::fs::rename(&staged, out)
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&staged, out)
    };
    if let Err(e) = published {
        let _ = std::fs::remove_file(&staged);
        return Err(e.to_string());
    }
    let mut verified = response;
    verified["output"] = json!(out);
    verified["output_format"] = json!(receipt.format.extension());
    verified["written_audio_tracks"] = json!(receipt.audio_tracks);
    check(stop)?;
    Ok(verified)
}

#[cfg(test)]
mod tests {
    /// The operations declaration carries a digest the command line verifies
    /// at startup, so adding a control must leave it current.
    #[test]
    fn operations_widget_declares_the_importer_with_a_current_digest() {
        let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
        let document: serde_json::Value = serde_json::from_str(raw).expect("declaration parses");
        let controls = &document["controls"]["four_xa_audio_import"];
        assert_eq!(controls["label"], "4X movie audio");
        assert_eq!(
            crate::capture_studio_widgets::canonical_digest(raw),
            document["content_digest"]
                .as_str()
                .expect("the declaration carries a digest"),
            "operations widget content_digest is stale"
        );
    }
}