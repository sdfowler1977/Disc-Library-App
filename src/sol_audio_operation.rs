//! In-house streaming import and decoding of SOL (`.sol`, `.aud`, `.sfx`) audio.
//!
//! This operation wraps the library [`disc_library::sol_audio`] module: the
//! `analyze` action parses and reports a source header (and every sequential
//! record in `.aud`/`.sfx` resource collections), while `import` decodes the
//! selected record and publishes a .wav, .flac or .m4a copy through a hidden
//! staging file. Neither the source nor an existing output is overwritten
//! unless the caller asks for the replacement. The `low_pass_filter` setting
//! applies the format reference's low-pass filter to the decoded samples; it
//! is off unless the caller asks for it.
use crate::file_convert::{self, AudioTags};
use crate::memory_budget::{self, BudgetLease};
use disc_library::audio_codecs::AudioFormat;
use disc_library::sol_audio::{self, PcmEndianness, SolHeader};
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
        #[cfg_attr(not(unix), allow(unused_mut))]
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
            "record_index":count,
            "pcm_endianness":{"type":"string","enum":["little_endian","little","le","big_endian","big","be"]},
            "workers":count,
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            "overwrite":{"type":"boolean"},
            "low_pass_filter":{"type":"boolean"}
        }
    })
}

fn parse_usize_field(x: &Value, key: &str) -> R<usize> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}

fn parse_u32_field(x: &Value, key: &str) -> R<u32> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}

fn parse_bool_field(x: &Value, key: &str) -> R<bool> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(value) => value.as_bool().ok_or_else(|| format!("Invalid {key}")),
    }
}

fn parse_controls(x: &Value) -> R<()> {
    match x.get("action") {
        None | Some(Value::Null) => (),
        Some(value) => match value.as_str() {
            Some("analyze" | "import") => (),
            _ => return Err("Unknown SOL import action".into()),
        },
    }
    match x.get("pcm_endianness") {
        None | Some(Value::Null) => (),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| "Invalid pcm_endianness".to_string())?;
            PcmEndianness::from_option(text)?;
        }
    }
    parse_usize_field(x, "record_index")?;
    parse_usize_field(x, "workers")?;
    parse_u32_field(x, "bitrate_kbps")?;
    parse_bool_field(x, "overwrite")?;
    parse_bool_field(x, "low_pass_filter")?;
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

/// Peak live host-memory bytes held across decode, widening (`Vec<i16>` ->
/// `Vec<i32>`), and encoding for importing one SOL record.
///
/// Every component derives from exact buffer sizes and format standards:
/// - Decode stage: record payload bytes (`header.data_size`) + `Vec<i16>` (and
///   parallel chunk buffers for multi-task PCM decode).
/// - Widen stage: co-resident `Vec<i16>` (`2 * S` bytes) + `Vec<i32>`
///   (`4 * S` bytes) = `6 * S` bytes (`12 * N` bytes for 8-bit DPCM).
/// - Encode stage (after dropping `Vec<i16>`):
///   - WAV: `Vec<i32>` + `file_convert::write_wav_input`'s 4096-frame block
///     buffer.
///   - FLAC: `Vec<i32>` + RFC 9639 4096-frame block workspace.
///   - M4A: `Vec<i32>` + `file_convert::write_m4a_from_pcm`'s `Vec<i16>`,
///     resampled `Vec<i16>` (when sample rate is not 32/44.1/48 kHz, padded to
///     ISO/IEC 14496-3 1024-sample AAC-LC frames), and encoded `Vec<Vec<u8>>`
///     bounded by ISO/IEC 14496-3 max AAC-LC frame size (6144 bits = 768 bytes
///     per channel) or the requested bitrate.
fn estimate_import_peak_bytes(
    header: &SolHeader,
    workers: usize,
    format: &str,
    bitrate_kbps: u32,
) -> u64 {
    let decode_peak = sol_audio::decode_record_peak_bytes(header, workers);
    let sample_count = header.decoded_sample_count();
    let i16_bytes = header.decoded_i16_bytes();
    let i32_bytes = sample_count.saturating_mul(std::mem::size_of::<i32>() as u64);
    let widen_peak = i16_bytes.saturating_add(i32_bytes);
    let channels = u64::from(header.channels.max(1));

    let encode_peak = match format {
        "wav" => {
            // `file_convert::write_wav_input` writes 4096-frame 16-bit chunks
            // plus a RIFF/fmt/LIST header.
            let chunk_bytes = 4096u64
                .saturating_mul(channels)
                .saturating_mul(std::mem::size_of::<i16>() as u64);
            i32_bytes.saturating_add(chunk_bytes)
        }
        "flac" => {
            // RFC 9639 default 4096-sample FLAC block workspace in
            // `file_convert::write_flac_input`.
            let block_bytes = 4096u64
                .saturating_mul(channels)
                .saturating_mul(std::mem::size_of::<i32>() as u64)
                .saturating_mul(2);
            i32_bytes.saturating_add(block_bytes)
        }
        _ => {
            // `file_convert::write_m4a_from_pcm` holds `pcm32`, converts to
            // `pcm16`, resamples unsupported rates to 48 kHz padded to
            // ISO/IEC 14496-3 1024-sample AAC-LC frames, and collects all
            // encoded frames in `Vec<Vec<u8>>`.
            let src_sr = u64::from(header.sample_rate.max(1));
            let out_sr: u64 = if matches!(header.sample_rate, 32_000 | 44_100 | 48_000) {
                src_sr
            } else {
                48_000
            };
            let out_frames = if out_sr == src_sr {
                header.frames()
            } else {
                header.frames().saturating_mul(out_sr).div_ceil(src_sr)
            };
            let padded_frames = out_frames.div_ceil(1024).saturating_mul(1024);
            let resampled_i16_bytes = padded_frames
                .saturating_mul(channels)
                .saturating_mul(std::mem::size_of::<i16>() as u64);
            let aac_frame_count = padded_frames / 1024;
            let target_frame_bytes = u64::from(bitrate_kbps)
                .saturating_mul(1000)
                .saturating_mul(1024)
                .div_ceil(8u64.saturating_mul(out_sr));
            // ISO/IEC 14496-3 maximum AAC-LC raw data block size: 6144 bits
            // (768 bytes) per channel.
            let max_frame_bytes = target_frame_bytes.max(channels.saturating_mul(768));
            let encoded_bytes = aac_frame_count.saturating_mul(
                max_frame_bytes.saturating_add(std::mem::size_of::<Vec<u8>>() as u64),
            );
            i32_bytes
                .saturating_add(i16_bytes)
                .saturating_add(resampled_i16_bytes)
                .saturating_add(encoded_bytes)
        }
    };

    decode_peak.max(widen_peak).max(encode_peak)
}

pub(crate) fn operation(input: &Value, stop: Option<&AtomicBool>) -> R<Value> {
    let token = crate::net::operation_token();
    let local = AtomicBool::new(false);
    let cancel = stop.or(token.as_deref()).unwrap_or(&local);
    check(cancel)?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let limits = memory_budget::shared_system_policy().runtime_limits();
    let endianness = match input.get("pcm_endianness") {
        None | Some(Value::Null) => PcmEndianness::default(),
        Some(value) => PcmEndianness::from_option(
            value
                .as_str()
                .ok_or_else(|| "Invalid pcm_endianness".to_string())?,
        )?,
    };
    let record_index = parse_usize_field(input, "record_index")?;
    let workers = parse_usize_field(input, "workers")?;
    let workers = if workers == 0 {
        limits.cpu_cores
    } else {
        workers
    };
    let replace = parse_bool_field(input, "overwrite")?;
    let low_pass_filter = parse_bool_field(input, "low_pass_filter")?;
    let bitrate = parse_u32_field(input, "bitrate_kbps")?;
    let action = match input.get("action") {
        None | Some(Value::Null) => "analyze",
        Some(value) => value
            .as_str()
            .ok_or_else(|| "Unknown SOL import action".to_string())?,
    };
    let source = path(input, "source")?;
    let output = match action {
        // Saved encoding-only bitrate_kbps defaults are omitted during request
        // merge for analyze, while explicit request values still arrive here
        // and are rejected.
        "analyze" if input.get("output").is_some() || replace || bitrate != 0 => {
            return Err("Analysis does not write output".into())
        }
        "analyze" => None,
        "import" => Some(path(input, "output")?),
        _ => return Err("Unknown SOL import action".into()),
    };
    let container = sol_audio::probe_container_file(source, endianness)?;
    let selected = container.record(record_index)?;
    let header = selected.header;
    let records_summary: Vec<Value> = container
        .records
        .iter()
        .map(|rec| {
            json!({
                "index": rec.index,
                "offset": rec.offset,
                "version": rec.header.version,
                "header_version": rec.header.header_version.label(),
                "flags": rec.header.flags,
                "sample_rate": rec.header.sample_rate,
                "channels": rec.header.channels,
                "encoding": rec.header.encoding.label(),
                "data_start": rec.header.data_start,
                "data_size": rec.header.data_size,
                "frames": rec.header.frames(),
                "duration_ms": rec.header.duration_ms(),
            })
        })
        .collect();
    let mut result = json!({
        "operation": sol_audio::OPERATION,
        "action": action,
        "source": source,
        "record_count": container.records.len(),
        "record_index": record_index,
        "records": records_summary,
        "version": header.version,
        "header_version": header.header_version.label(),
        "flags": header.flags,
        "sample_rate": header.sample_rate,
        "channels": header.channels,
        "encoding": header.encoding.label(),
        "data_start": header.data_start,
        "data_size": header.data_size,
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
    if format == "m4a" {
        if bitrate == 0 {
            return Err(
                "Provide a positive bitrate_kbps for .m4a output (or save a default bitrate_kbps for sol_audio_import)"
                    .into(),
            );
        }
        AudioFormat::M4a.validate_bitrate_kbps(
            bitrate,
            Some(usize::from(header.channels)),
            false,
        )?;
    }
    validate_destination(source, output, replace)?;
    let yolo = memory_budget::effective_config().mode.is_yolo();
    let peak_bytes = estimate_import_peak_bytes(&header, workers, &format, bitrate);
    let mut lease = BudgetLease::reserve("sol audio import", peak_bytes, yolo)?;
    let mut track = sol_audio::decode_record_file(
        source,
        record_index,
        endianness,
        workers,
        limits.io_chunk_bytes,
        cancel,
    )?;
    check(cancel)?;
    if track.frames() == 0 || track.samples.is_empty() {
        return Err("SOL record decoded to zero audio frames".into());
    }
    if low_pass_filter {
        // The reference filter averages each sample with the one two
        // positions later. The samples are interleaved, so two positions
        // apart is the same channel of the next frame.
        sol_audio::apply_low_pass_filter(&mut track.samples);
    }
    let actual_widen_bytes = (track.samples.capacity() as u64)
        .saturating_mul(std::mem::size_of::<i16>() as u64)
        .saturating_add(
            (track.samples.len() as u64).saturating_mul(std::mem::size_of::<i32>() as u64),
        );
    if actual_widen_bytes > lease.reserved_bytes() {
        lease.resize("sol audio import", actual_widen_bytes, yolo)?;
    }
    let mut pcm = Vec::with_capacity(track.samples.len());
    pcm.extend(track.samples.iter().map(|&s| i32::from(s)));
    let sample_rate = track.sample_rate();
    let channels = track.channels();
    let frames = track.frames();
    let workers_used = track.workers_used;
    // Release the decoded i16 buffer before encoding so it is not co-resident
    // with the output writer's buffers.
    drop(track);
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
                sample_rate,
                channels,
                16,
                &pcm,
                Some(&tags),
            )?;
        }
        "flac" => {
            file_convert::write_flac_with_tags(
                &stage.0,
                sample_rate,
                channels,
                16,
                &pcm,
                Some(&tags),
            )?;
        }
        // The extension check above admits only .wav, .flac and .m4a.
        _ => {
            file_convert::write_m4a_from_pcm(
                &stage.0,
                sample_rate,
                channels,
                &pcm,
                bitrate,
                None,
                None,
                &tags,
            )?;
            result["bitrate_kbps"] = json!(bitrate);
        }
    }
    result["output"] = json!(output);
    result["format"] = json!(format);
    result["frames"] = json!(frames);
    result["samples"] = json!(pcm.len());
    result["workers_used"] = json!(workers_used);
    result["duration_ms"] = json!(
        u64::try_from(frames).unwrap_or(0).saturating_mul(1000) / u64::from(sample_rate.max(1))
    );
    check(cancel)?;
    result["bytes"] = json!(stage.publish(source, output, replace, cancel)?);
    Ok(result)
}
