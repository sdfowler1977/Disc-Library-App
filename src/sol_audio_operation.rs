//! In-house streaming import and decoding of SOL (.sol) audio.
//!
//! This operation wraps the library [`disc_library::sol_audio`] module: the
//! `analyze` action parses and reports a source header, while `import`
//! decodes the payload and publishes a .wav, .flac or .m4a copy through a
//! hidden staging file. Neither the source nor an existing output is
//! overwritten unless the caller asks for the replacement. The
//! `low_pass_filter` setting applies the format reference's low-pass filter
//! to the decoded samples; it is off unless the caller asks for it.
use crate::file_convert::{self, AudioTags};
use crate::memory_budget::{self, BudgetLease};
use disc_library::sol_audio::{self, PcmEndianness};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

fn io(e: std::io::Error) -> String {
    e.to_string()
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        Err("SOL import cancelled".into())
    } else {
        Ok(())
    }
}

fn path<'a>(x: &'a Value, key: &str) -> R<&'a Path> {
    let p = x[key]
        .as_str()
        .filter(|p| !p.trim().is_empty())
        .ok_or_else(|| format!("Provide a {key} file"))?;
    let p = Path::new(p);
    crate::audio_io::refuse_parent_dir_segments(p, key)?;
    Ok(p)
}

fn validate_destination(source: &Path, output: &Path, replace: bool) -> R<()> {
    crate::container_recording::reject_symlink_ancestors(output)?;
    if output.file_name().is_none() {
        return Err("Choose an output file".into());
    }
    match output.symlink_metadata() {
        Ok(meta) => {
            if !meta.is_file() {
                return Err("The output must be a regular file".into());
            }
            if !replace {
                return Err(format!("Output {} already exists", output.display()));
            }
            if source.canonicalize().map_err(io)? == output.canonicalize().map_err(io)? {
                return Err("The output must differ from the source".into());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(io(e)),
    }
    Ok(())
}

struct Stage(PathBuf);

impl Stage {
    fn new(output: &Path) -> R<Self> {
        use std::hash::BuildHasher;
        if let Some(dir) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(dir).map_err(io)?;
        }
        let id = std::collections::hash_map::RandomState::new().hash_one(output);
        let dir = output.with_file_name(format!(".sol-{id:016x}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&dir).map_err(io)?;
        Ok(Self(
            dir.join(output.file_name().ok_or("Missing output name")?),
        ))
    }

    fn publish(self, source: &Path, output: &Path, replace: bool, cancel: &AtomicBool) -> R<u64> {
        let file = File::options().write(true).open(&self.0).map_err(io)?;
        let bytes = file.metadata().map_err(io)?.len();
        if bytes == 0 {
            return Err("Empty SOL output".into());
        }
        file.sync_all().map_err(io)?;
        drop(file);
        validate_destination(source, output, replace)?;
        check(cancel)?;
        if replace {
            fs::rename(&self.0, output).map_err(io)?;
        } else {
            crate::queue::publish(&self.0, output)?;
        }
        Ok(bytes)
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(dir) = self.0.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

pub fn schema() -> Value {
    let count = json!({"type":"integer","minimum":0});
    let path = json!({"type":"string","minLength":1});
    json!({
        "type":"object", "additionalProperties":false, "required":["source"],
        "properties":{
            "action":{"type":"string","enum":["analyze","import"]},
            "source":path,"output":path,
            "pcm_endianness":{"type":"string","enum":["little_endian","little","le","big_endian","big","be"]},
            "workers":count,
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            "overwrite":{"type":"boolean"},
            "low_pass_filter":{"type":"boolean"}
        }
    })
}

fn parse_controls(x: &Value) -> R<()> {
    match x["action"].as_str().unwrap_or("analyze") {
        "analyze" | "import" => (),
        _ => return Err("Unknown SOL import action".into()),
    }
    if let Some(value) = x["pcm_endianness"].as_str() {
        PcmEndianness::from_option(value)?;
    }
    usize::try_from(x["workers"].as_u64().unwrap_or(0))
        .map_err(|_| "Invalid workers".to_string())?;
    u32::try_from(x["bitrate_kbps"].as_u64().unwrap_or(0))
        .map_err(|_| "Invalid bitrate_kbps".to_string())?;
    Ok(())
}

pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    let name = sol_audio::OPERATION;
    crate::operation_contract::check(name, &Value::Object(values.clone()), true)?;
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == name)
        .ok_or("Missing SOL import settings")?
        .2;
    let mut merged: Value = serde_json::from_str(defaults).map_err(|e| e.to_string())?;
    for (k, v) in values {
        if merged.get(k).is_none() {
            return Err(format!(
                "Provide {k} with the operation, not as a saved default"
            ));
        }
        merged[k] = v.clone();
    }
    parse_controls(&merged)
}

/// The output extensions this import publishes, lower-cased.
fn output_format(output: &Path) -> R<String> {
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match ext.as_str() {
        "wav" | "flac" | "m4a" => Ok(ext),
        other => Err(format!(
            "Choose .wav, .flac or .m4a for the imported output, not .{other}"
        )),
    }
}

pub(crate) fn operation(input: &Value, stop: Option<&AtomicBool>) -> R<Value> {
    let token = crate::net::operation_token();
    let local = AtomicBool::new(false);
    let cancel = stop.or(token.as_deref()).unwrap_or(&local);
    check(cancel)?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let limits = memory_budget::shared_system_policy().runtime_limits();
    let endianness = match input["pcm_endianness"].as_str() {
        Some(value) => PcmEndianness::from_option(value)?,
        None => PcmEndianness::default(),
    };
    let workers =
        usize::try_from(input["workers"].as_u64().unwrap_or(0)).map_err(|_| "Invalid workers")?;
    let workers = if workers == 0 {
        limits.cpu_cores
    } else {
        workers
    };
    let replace = input["overwrite"].as_bool().unwrap_or(false);
    let low_pass_filter = input["low_pass_filter"].as_bool().unwrap_or(false);
    let bitrate =
        u32::try_from(input["bitrate_kbps"].as_u64().unwrap_or(0)).map_err(|_| "Invalid bitrate_kbps")?;
    let action = input["action"].as_str().unwrap_or("analyze");
    let source = path(input, "source")?;
    let output = match action {
        // The registry defaults always carry workers and a zero bitrate, so
        // the guard looks at what the caller actually asked for, not at key
        // presence alone.
        "analyze"
            if input.get("output").is_some()
                || input["overwrite"].as_bool().unwrap_or(false)
                || input["bitrate_kbps"].as_u64().unwrap_or(0) != 0 =>
        {
            return Err("Analysis does not write output".into())
        }
        "analyze" => None,
        "import" => Some(path(input, "output")?),
        _ => return Err("Unknown SOL import action".into()),
    };
    let header = sol_audio::probe_file(source, endianness)?;
    let mut result = json!({
        "operation": sol_audio::OPERATION,
        "action": action,
        "source": source,
        "version": header.version,
        "header_version": header.header_version.label(),
        "flags": header.flags,
        "sample_rate": header.sample_rate,
        "channels": header.channels,
        "encoding": header.encoding.label(),
        "data_start": header.data_start,
        "data_size": header.data_size,
        "trailing_bytes": header.trailing_bytes,
        "frames": header.frames(),
        "duration_ms": header.duration_ms(),
        "pcm_endianness": endianness.label(),
        "low_pass_filter": low_pass_filter,
        "workers": workers,
    });
    if action == "analyze" {
        return Ok(result);
    }
    let output = output.ok_or_else(|| "Provide an output path".to_string())?;
    let format = output_format(output)?;
    validate_destination(source, output, replace)?;
    // Decoded 8-bit DPCM payloads expand to four bytes per payload byte.
    let _lease = BudgetLease::reserve(
        "sol audio import",
        header.data_size.saturating_mul(4).saturating_add(1 << 20),
        memory_budget::effective_config().mode.is_yolo(),
    )?;
    let mut track =
        sol_audio::decode_file(source, endianness, workers, limits.io_chunk_bytes, cancel)?;
    check(cancel)?;
    if low_pass_filter {
        // The reference filter averages each sample with the one two
        // positions later. The samples are interleaved, so two positions
        // apart is the same channel of the next frame.
        sol_audio::apply_low_pass_filter(&mut track.samples);
    }
    let pcm: Vec<i32> = track.samples.iter().map(|&s| i32::from(s)).collect();
    let mut tags = AudioTags::default();
    tags.title = source
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stage = Stage::new(output)?;
    match format.as_str() {
        "wav" => {
            file_convert::write_wav_with_tags(
                &stage.0,
                track.sample_rate(),
                track.channels(),
                16,
                &pcm,
                Some(&tags),
            )?;
        }
        "flac" => {
            file_convert::write_flac_with_tags(
                &stage.0,
                track.sample_rate(),
                track.channels(),
                16,
                &pcm,
                Some(&tags),
            )?;
        }
        // The extension check above admits only .wav, .flac and .m4a.
        _ => {
            let kbps = if bitrate == 0 { 256 } else { bitrate };
            file_convert::write_m4a_from_pcm(
                &stage.0,
                track.sample_rate(),
                track.channels(),
                &pcm,
                kbps,
                None,
                None,
                &tags,
            )?;
            result["bitrate_kbps"] = json!(kbps);
        }
    }
    result["output"] = json!(output);
    result["format"] = json!(format);
    result["frames"] = json!(track.frames());
    result["samples"] = json!(pcm.len());
    result["duration_ms"] = json!(u64::try_from(track.frames())
        .unwrap_or(0)
        .saturating_mul(1000)
        / u64::from(track.sample_rate().max(1)));
    check(cancel)?;
    result["bytes"] = json!(stage.publish(source, output, replace, cancel)?);
    Ok(result)
}