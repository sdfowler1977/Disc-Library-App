//! Pure-Rust Sun/NeXT AU (`.au` / `.snd`) import.
//!
//! The operation detects the format by content (the `.snd` magic), decodes
//! G.711 mu-law, A-law, big-endian linear PCM (8/16/24/32-bit), IEEE
//! floating-point (32/64-bit) and the ADPCM family the NeXT table reserves
//! (G.726 at 2/3/4/5 bits per sample and G.722 64 kbit/s sub-band ADPCM)
//! while preserving the declared sample rate, channel count and sample
//! fidelity, carries the annotation title through to the output track, and
//! writes the result to any existing output format. Per-sample decoding is
//! spread across the host CPU cores by default (`workers: 0` uses every core);
//! an ADPCM payload is the one exception, decoding as a single sequential
//! range because its predictor state carries across every codeword. The
//! conversion schedule bounds concurrency and I/O. Malformed, truncated or
//! non-AU input is reported as a scoped error rather than guessed at. The
//! source and an existing output are never overwritten unless `overwrite` is
//! explicitly requested.

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::compute::ConversionSchedule;
use crate::memory_budget::{self, ResourceMode};
use disc_library::audio_codecs::{au, AudioFormat};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;

/// The resource modes accepted by the `resource_mode` field. `"auto"` keeps
/// the configured default; the remaining three map one-to-one onto
/// [`ResourceMode`].
const MODES: [&str; 4] = ["auto", "standard", "performance", "yolo"];

/// Every output format [`AudioFormat::parse`] accepts, plus `"auto"` for
/// "follow the output file extension".
const FORMATS: [&str; 15] = [
    "auto", "wav", "flac", "alac", "m4a", "mp4", "mov", "mp3", "mp2", "aac", "ac3", "aiff",
    "aifc", "ogg", "opus",
];

/// The published JSON schema for the CLI flag, served RPC tool and editor.
pub fn schema() -> Value {
    let path = json!({"type":"string","minLength":1});
    let count = json!({"type":"integer","minimum":0});
    json!({
        "type":"object","additionalProperties":false,"required":["source","output"],
        "properties":{
            "source":path,
            "output":path,
            "track":count,
            "format":{"type":"string","enum":FORMATS},
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            "workers":count,
            "resource_mode":{"type":"string","enum":MODES},
            "overwrite":{"type":"boolean"}
        }
    })
}

/// The runtime-configurable settings fields, shared by the CLI, served RPC
/// and editor. Parsed leniently so a missing field falls back to its default;
/// the published schema is the strict validation layer in front of it.
#[derive(Debug)]
struct Controls {
    format: Option<String>,
    track: usize,
    workers: usize,
    resource_mode: String,
    bitrate_kbps: u32,
    replace: bool,
}

fn one_of(label: &str, value: &Value, choices: &[&str]) -> R<String> {
    value
        .as_str()
        .and_then(|given| {
            choices
                .iter()
                .find(|choice| choice.eq_ignore_ascii_case(given))
                .copied()
        })
        .map(str::to_owned)
        .ok_or_else(|| format!("Provide {label} as one of {}", choices.join(", ")))
}

fn controls(x: &Value) -> R<Controls> {
    let format = match x.get("format").and_then(Value::as_str) {
        Some(given) if !given.eq_ignore_ascii_case("auto") => {
            AudioFormat::parse_option(given)?;
            Some(given.to_owned())
        }
        _ => None,
    };
    let track = usize::try_from(x["track"].as_u64().unwrap_or(0))
        .map_err(|_| "Expected an integer for track".to_owned())?;
    let workers = usize::try_from(x["workers"].as_u64().unwrap_or(0))
        .map_err(|_| "Expected an integer for workers".to_owned())?;
    let resource_mode = match x.get("resource_mode") {
        Some(value) if !value.is_null() => one_of("resource_mode", value, &MODES)?,
        _ => "auto".to_owned(),
    };
    let bitrate_kbps = u32::try_from(x["bitrate_kbps"].as_u64().unwrap_or(0))
        .map_err(|_| "Expected an integer for bitrate_kbps".to_owned())?;
    let replace = x["overwrite"].as_bool().unwrap_or(false);
    Ok(Controls {
        format,
        track,
        workers,
        resource_mode,
        bitrate_kbps,
        replace,
    })
}

#[derive(Debug)]
struct Request {
    source: PathBuf,
    output: PathBuf,
    controls: Controls,
}

fn required_path(x: &Value, key: &str) -> R<PathBuf> {
    let given = x[key]
        .as_str()
        .filter(|given| !given.trim().is_empty())
        .ok_or_else(|| format!("Provide a {key} file"))?;
    let path = Path::new(given);
    audio_io::refuse_parent_dir_segments(path, key)?;
    Ok(path.to_path_buf())
}

fn request(x: &Value) -> R<Request> {
    let source = required_path(x, "source")?;
    let output = required_path(x, "output")?;
    let controls = controls(x)?;
    Ok(Request {
        source,
        output,
        controls,
    })
}

/// Validate a saved operation-defaults document: it may only carry the
/// settings fields, each of which must already be a published default.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    let name = "au_import";
    crate::operation_contract::check(name, &Value::Object(values.clone()), true)?;
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|operation| operation.0 == name)
        .ok_or("Missing AU import settings")?
        .2;
    let mut merged: Value = serde_json::from_str(defaults).map_err(|e| e.to_string())?;
    for (key, value) in values {
        if merged.get(key).is_none() {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
        merged[key] = value.clone();
    }
    controls(&merged).map(|_| ())
}

/// Guard the destination before any decode work: the output must be new (or an
/// explicitly replaced regular file) and must differ from the source.
fn validate_destination(source: &Path, output: &Path, replace: bool) -> R<()> {
    crate::container_recording::reject_symlink_ancestors(output)?;
    if output.exists() || output.symlink_metadata().is_ok() {
        if !replace {
            return Err(format!("Output {} already exists", output.display()));
        }
        let metadata = output.symlink_metadata().map_err(|e| e.to_string())?;
        if metadata.file_type().is_symlink() {
            return Err(format!("Output {} is a symlink", output.display()));
        }
        if !metadata.is_file() {
            return Err(format!(
                "Output {} is not a regular file",
                output.display()
            ));
        }
    }
    if output == source {
        return Err("The output must differ from the source".to_owned());
    }
    Ok(())
}

/// Decode the AU payload across the schedule's worker pool. Each worker
/// decodes one frame-aligned byte range; concatenating the ranges in order
/// reproduces a whole-file decode bit-for-bit. An ADPCM payload is decoded as
/// one sequential range: its predictor state carries across every codeword, so
/// splitting the payload across workers would change the result.
fn decode_parallel(
    bytes: &[u8],
    header: &au::AuHeader,
    workers: usize,
    schedule: &ConversionSchedule,
) -> R<Vec<f32>> {
    let total = header.data_size as usize;
    if total == 0 {
        return Ok(Vec::new());
    }
    let ranges: Vec<(usize, usize)> = if header.adpcm.is_some() {
        vec![(0, total)]
    } else {
        let frame_bytes = header.bytes_per_sample.saturating_mul(header.channels);
        if frame_bytes == 0 {
            return Ok(Vec::new());
        }
        let total_frames = total / frame_bytes;
        let chunks = workers.max(1).min(total_frames);
        let frames_per_chunk = total_frames.div_ceil(chunks);
        let mut ranges = Vec::with_capacity(chunks);
        let mut start_frame = 0usize;
        while start_frame < total_frames {
            let end_frame = (start_frame + frames_per_chunk).min(total_frames);
            ranges.push((start_frame * frame_bytes, end_frame * frame_bytes));
            start_frame = end_frame;
        }
        ranges
    };
    let mut samples = Vec::with_capacity(header.frames().saturating_mul(header.channels));
    for part in schedule.ordered(ranges.len(), |index| {
        au::decode_range(bytes, header, ranges[index].0, ranges[index].1)
    }) {
        samples.extend(part?);
    }
    Ok(samples)
}

/// Import one Sun/NeXT AU file into an existing output format.
pub fn operation(x: &Value) -> R<Value> {
    crate::engine_cli::sync_memory_budget_settings()?;
    let request = request(x)?;

    let mut config = memory_budget::shared_config();
    if request.controls.resource_mode != "auto" {
        config.mode = ResourceMode::parse_strict(&request.controls.resource_mode)
            .ok_or_else(|| format!("Invalid resource_mode {}", request.controls.resource_mode))?;
    }
    let _local = memory_budget::enter_local_config(config);

    // Detect the format by content: a genuine AU file carries the `.snd`
    // magic regardless of whether it is named `.au` or `.snd`.
    let bytes = crate::conversion_resources::read(&request.source)?;
    if !au::looks_like_au(&bytes) {
        return Err(format!(
            "{} is not a Sun/NeXT AU file: expected the .snd magic for mu-law, A-law, PCM or float audio",
            request.source.display()
        ));
    }
    let header = au::parse(&bytes)?;
    if request.controls.track != 0 {
        return Err(format!(
            "Audio track {} does not exist; a Sun/NeXT AU file carries a single audio track",
            request.controls.track
        ));
    }
    validate_destination(&request.source, &request.output, request.controls.replace)?;

    // Resolve the output format and an explicit bitrate before decoding so a
    // wrong extension or an out-of-range bitrate fails as a scoped error.
    let format =
        AudioFormat::resolve_output(&request.output, request.controls.format.as_deref())?;
    if request.controls.bitrate_kbps != 0 {
        format.validate_bitrate_kbps(
            request.controls.bitrate_kbps,
            Some(header.channels),
            false,
        )?;
    }

    // Multicore by default: workers 0 means every available CPU core, bounded
    // by the measured memory budget policy.
    let workers = if request.controls.workers == 0 {
        memory_budget::host_cpu_cores()
    } else {
        request.controls.workers
    };
    let policy = memory_budget::shared_system_policy();
    let mut schedule = ConversionSchedule::new(
        workers,
        memory_budget::delivery_chunk_bytes(
            &policy,
            memory_budget::shared_io_chunk_bytes().unwrap_or(1 << 20),
        ),
    );
    schedule.memory_bytes = policy.system_ceiling();

    let (bits, float) = au::encoding_fidelity(header.encoding);
    let frames = header.frames();
    let duration_seconds = frames as f64 / f64::from(header.sample_rate.max(1));

    let (receipt, out_bytes) = schedule.run(|| {
        let samples = decode_parallel(&bytes, &header, workers, &schedule)?;
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err("AU contains a nonfinite audio sample".to_owned());
        }
        let mut sound = Soundtrack::new(header.sample_rate, header.channels, samples);
        sound.source_pcm_bits = bits;
        sound.source_pcm_float = float;
        if header.encoding == au::ENCODING_FLOAT64 {
            sound.source_f64_samples = au::decode_f64(&bytes)?;
        }
        if let Some((_, title)) = header
            .annotation_meta
            .iter()
            .find(|(key, _)| key == "title")
        {
            sound.name = title.clone();
        }
        let program = MediaProgram::audio_only(vec![sound]);
        if request.controls.replace && request.output.exists() {
            fs::remove_file(&request.output).map_err(|e| e.to_string())?;
        }
        let receipt = audio_io::write_media(
            &request.output,
            &program,
            request.controls.format.as_deref(),
            request.controls.bitrate_kbps,
        )?;
        let out_bytes = fs::metadata(&request.output).map_err(|e| e.to_string())?.len();
        Ok((receipt, out_bytes))
    })?;

    Ok(json!({
        "operation": "au_import",
        "source": request.source.display().to_string(),
        "output": request.output.display().to_string(),
        "format": receipt.format.extension(),
        "bytes": out_bytes,
        "audio_tracks": receipt.audio_tracks,
        "sample_rate": header.sample_rate,
        "channels": header.channels,
        "frames": frames,
        "duration_seconds": duration_seconds,
        "encoding": au::encoding_name(header.encoding),
        "bit_depth": bits,
        "float": float,
        "annotation": header.annotation,
        "workers": workers,
        "workers_used": schedule.observed_workers(),
        "resource_mode": config.mode.key(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_requires_both_paths_and_refuses_unknown_fields() {
        let schema = schema();
        assert_eq!(schema["required"], json!(["source", "output"]));
        assert_eq!(schema["additionalProperties"], json!(false));
        for key in [
            "source",
            "output",
            "track",
            "format",
            "bitrate_kbps",
            "workers",
            "resource_mode",
            "overwrite",
        ] {
            assert!(
                schema["properties"][key].is_object(),
                "missing published property {key}"
            );
        }
    }

    #[test]
    fn controls_default_to_all_cores_auto_mode_and_no_replace() {
        let controls = controls(&json!({})).unwrap();
        assert_eq!(controls.workers, 0);
        assert_eq!(controls.resource_mode, "auto");
        assert_eq!(controls.track, 0);
        assert_eq!(controls.bitrate_kbps, 0);
        assert!(!controls.replace);
        assert!(controls.format.is_none());
    }

    #[test]
    fn request_needs_both_source_and_output() {
        let err = request(&json!({"output": "out.wav"})).unwrap_err();
        assert!(err.contains("source"), "{err}");
        let err = request(&json!({"source": "in.au"})).unwrap_err();
        assert!(err.contains("output"), "{err}");
    }

    #[test]
    fn unknown_resource_mode_is_refused() {
        let err = controls(&json!({"resource_mode": "turbo"})).unwrap_err();
        assert!(err.contains("resource_mode"), "{err}");
    }

    #[test]
    fn output_must_differ_from_the_source() {
        let err = validate_destination(
            Path::new("au_import_unit_source.au"),
            Path::new("au_import_unit_source.au"),
            false,
        )
        .unwrap_err();
        assert!(err.contains("differ"), "{err}");
    }
}