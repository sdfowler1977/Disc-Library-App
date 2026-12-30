//! Audio bandwidth extension for standalone recordings and movie tracks.
//! All public entry points resolve the same operation document before dispatch.

mod compute;
mod delivery;
mod spectrum;

use crate::{
    audio_io::{self, MediaProgram},
    audio_mastering::Soundtrack,
    conversion_resources::{self, Profile},
    memory_budget::{self, ResourceMode},
};
use compute::ComputeSession;
use disc_library::audio_codecs::AudioFormat;
use serde_json::{json, Map, Value};
use spectrum::Spectrum;
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

type R<T> = Result<T, String>;

#[derive(serde::Deserialize)]
struct Options {
    sample_rate: u32,
    strength: f64,
    crossover_hz: f64,
    threshold_db: f64,
    fft_size: usize,
    gpu_fft_threshold: usize,
    gpu_batch_frames: usize,
    sinc_radius: usize,
    harmonic_decay: f64,
    bitrate_kbps: u32,
    preview_track: usize,
    preview_start_s: f64,
    preview_duration_s: f64,
    workers: usize,
    resource_mode: String,
}

impl Options {
    fn parse(input: Value) -> R<Self> {
        let options: Self = serde_json::from_value(input).map_err(|e| e.to_string())?;
        if options.sample_rate == 0 {
            return Err("sample_rate must be positive".into());
        }
        if !(0.0..=1.0).contains(&options.strength) {
            return Err("strength must be between 0 and 1".into());
        }
        if options.crossover_hz < 0.0
            || options.crossover_hz >= f64::from(options.sample_rate) * 0.5
        {
            return Err(
                "crossover_hz must be zero (auto) or below the output Nyquist frequency".into(),
            );
        }
        if options.threshold_db >= 0.0 {
            return Err("threshold_db must be negative".into());
        }
        if !options.fft_size.is_power_of_two() || options.fft_size < 8 {
            return Err("fft_size must be a power of two with at least 8 bins".into());
        }
        if options.gpu_fft_threshold == 0 {
            return Err("gpu_fft_threshold must be positive".into());
        }
        if options.sinc_radius < 2 {
            return Err("sinc_radius must span at least two samples".into());
        }
        if options.harmonic_decay <= 0.0 {
            return Err("harmonic_decay must be positive".into());
        }
        if options.preview_start_s < 0.0 || options.preview_duration_s <= 0.0 {
            return Err(
                "preview_start_s must be nonnegative and preview_duration_s positive".into(),
            );
        }
        Ok(options)
    }
}

pub(crate) fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    // Consent to replace an output belongs exclusively to this invocation.
    if fields.contains_key("overwrite") {
        return Err("Provide overwrite only with the operation".into());
    }
    let (_, _, built_in) = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == "audio_bandwidth_extension")
        .ok_or("Missing audio defaults")?;
    let mut values: Map<String, Value> =
        serde_json::from_str(built_in).map_err(|e| e.to_string())?;
    values.extend(fields.clone());
    Options::parse(Value::Object(values)).map(|_| ())
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) {
        Err("Audio bandwidth extension cancelled".into())
    } else {
        Ok(())
    }
}

fn path<'a>(input: &'a Value, key: &str) -> R<&'a Path> {
    let value = input[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("Provide a {key} path"))?;
    let path = Path::new(value);
    audio_io::refuse_parent_dir_segments(path, key)?;
    Ok(path)
}

fn working_bytes(size: u64, options: &Options, workers: usize) -> R<u64> {
    // Shared FFT plan and window plus overlapping input, output and power
    // spectra per worker. Check the physical backing even in unbudgeted mode.
    let bytes = (options.fft_size as u128)
        .checked_mul(48 * (workers as u128 + 1))
        .and_then(|v| v.checked_add(size as u128))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or("Audio working size overflow")?;
    let free = memory_budget::measure_system().system_available;
    if free != 0 && bytes > free {
        return Err(format!(
            "Audio needs {bytes} bytes, exceeding available memory"
        ));
    }
    Ok(bytes)
}

pub(crate) fn operation(input: &Value, stop: &AtomicBool) -> R<Value> {
    check(stop)?;
    let source = path(input, "source")?;
    let options = Options::parse(input.clone())?;
    let action = input["action"].as_str().unwrap_or("render");
    let preview = action == "preview";
    let target = match action {
        "analyze" => None,
        "render" | "preview" => Some(delivery::Target::new(
            source,
            path(input, "output")?,
            input["overwrite"].as_bool().unwrap_or(false),
            preview,
            options.bitrate_kbps,
        )?),
        _ => return Err(format!("Unknown audio bandwidth action {action}")),
    };
    let mut config = memory_budget::shared_config();
    if options.resource_mode != "auto" {
        config.mode =
            ResourceMode::parse_strict(&options.resource_mode).ok_or("Invalid resource_mode")?;
    }
    let _local = memory_budget::enter_local_config(config);
    let mut profile = Profile::current(config);
    if options.workers != 0 {
        profile.workers = options.workers;
    } else if profile.mode.is_yolo() {
        profile.workers = memory_budget::host_cpu_cores();
    }
    let (bytes, estimate) = conversion_resources::audio_footprint(source);
    let job = profile.admit(
        working_bytes(estimate, &options, profile.workers)?,
        usize::MAX,
        bytes,
    )?;
    if options.workers != 0 && job.schedule.workers != options.workers {
        return Err("Insufficient memory for the requested workers".into());
    }
    job.schedule.run(|| {
        let (mut program, mut flags) = audio_io::read_media_container_order(source)?;
        check(stop)?;
        let video_size = delivery::picture(
            source,
            &program,
            target.as_ref().filter(|_| !preview).map(|t| t.format),
        )?;
        let video = video_size.is_some() && !preview;
        if preview {
            if options.preview_track >= program.audio.len() {
                return Err("preview_track does not exist".into());
            }
            let mut track = program.audio.remove(options.preview_track);
            let rate = track.sample_rate as f64;
            let begin = (options.preview_start_s * rate).round() as usize;
            let count = (options.preview_duration_s * rate).round() as usize;
            let end = begin.saturating_add(count).min(track.frames());
            if begin >= end {
                return Err("Preview interval is outside the soundtrack".into());
            }
            let range = begin * track.channels..end * track.channels;
            track.samples = track.samples[range.clone()].to_vec();
            track.source_f64_samples = track.source_f64_samples.map(|data| data[range].to_vec());
            program = MediaProgram::audio_only(vec![track]);
            flags = vec![true];
        }
        if let Some(out) = &target {
            out.validate(source, &program, options.sample_rate, video)?;
            let mut cost = estimate;
            for track in &program.audio {
                let frames =
                    spectrum::frames(track.frames(), track.sample_rate, options.sample_rate)?;
                let samples = (frames as u64).saturating_mul(track.channels as u64);
                // Decoded planes, two f64 paths, encoded container and independent decode.
                cost = cost.saturating_add(samples.saturating_mul(if preview { 72 } else { 40 }));
            }
            job.ensure(working_bytes(cost, &options, job.schedule.workers)?)?;
        }
        let requires_f64 = program
            .audio
            .iter()
            .any(|track| track.source_f64_samples.is_some());
        let budget_policy = config.to_policy(memory_budget::measure_system());
        let compute = ComputeSession::discover(
            options.fft_size,
            options.gpu_fft_threshold,
            options.gpu_batch_frames,
            requires_f64,
            budget_policy,
        );
        let engine = Spectrum::new(&options, &job.schedule, &compute, stop);
        let mut tracks = Vec::new();
        for (i, track) in program.audio.iter_mut().enumerate() {
            check(stop)?;
            let edge = engine.edge(track)?;
            let crossover = if options.crossover_hz == 0.0 {
                edge
            } else {
                options.crossover_hz
            };
            let mut report = json!({
                "track": if preview {options.preview_track} else {i},
                "name":track.name, "language":String::from_utf8_lossy(&track.language),
                "default":flags[i], "channels":track.channels, "input_frames":track.frames(),
                "input_sample_rate":track.sample_rate, "duration_s":track.duration(),
                "detected_bandwidth_hz":edge, "crossover_hz":crossover
            });
            if let Some(out) = &target {
                let mut dry = engine.resample(track)?;
                let high = engine.extend(&dry, track.channels, crossover, edge)?;
                mix(
                    track,
                    &mut dry,
                    high,
                    preview,
                    out.format,
                    &mut report,
                    stop,
                )?;
                track.sample_rate = options.sample_rate;
                report["output_frames"] = json!(track.frames());
                report["output_sample_rate"] = json!(track.sample_rate);
            }
            tracks.push(report);
        }
        let mut receipt = json!({
            "action":action, "source":source, "tracks":tracks, "sample_rate":options.sample_rate,
            "strength":options.strength, "video_size":video_size, "workers":job.schedule.workers,
            "workers_used":job.schedule.observed_workers(), "resource_mode":job.profile.mode.key(),
            "fft_size":options.fft_size, "gpu_fft_threshold":options.gpu_fft_threshold,
            "gpu_batch_frames":options.gpu_batch_frames,
            "threshold_db":options.threshold_db,
            "harmonic_decay":options.harmonic_decay, "sinc_radius":options.sinc_radius,
            "bitrate_kbps":options.bitrate_kbps,
            "compute":compute.receipt(engine.execution_isa())
        });
        if let Some(out) = target {
            receipt["video_preserved"] = json!(video);
            receipt["output"] = json!(out.path);
            receipt["format"] = json!(out.format.extension());
            if preview {
                receipt["preview_start_s"] = json!(options.preview_start_s);
                receipt["comparison_split_frame"] = json!(program.audio[0].frames() / 2);
            }
            receipt["bytes"] = json!(out.publish(source, &program, &flags, video, stop)?);
        } else {
            check(stop)?;
        }
        Ok(receipt)
    })
}

fn mix(
    track: &mut Soundtrack,
    dry: &mut Vec<f64>,
    high: Vec<f64>,
    preview: bool,
    format: AudioFormat,
    report: &mut Value,
    stop: &AtomicBool,
) -> R<()> {
    let mut energy = 0.0;
    let mut peak = 0.0f64;
    if preview {
        dry.try_reserve_exact(dry.len())
            .map_err(|e| e.to_string())?;
        dry.extend_from_within(..);
    }
    let start = dry.len() - high.len();
    let length = high.len();
    for (i, (original, added)) in dry[start..].iter_mut().zip(high).enumerate() {
        if i % 65536 == 0 {
            check(stop)?;
        }
        energy += added * added;
        // Do not change a negative zero in unprocessed floating-point PCM.
        if added != 0.0 {
            *original += added;
        }
        if !original.is_finite() {
            return Err("Nonfinite audio sample".into());
        }
        peak = peak.max(original.abs());
    }
    // Float WAV retains headroom. For integer codecs a single linked gain
    // preserves channel balance and avoids clipping the newly added peaks.
    let gain = if format == AudioFormat::Wav {
        1.0
    } else {
        1.0 / peak.max(1.0)
    };
    track.samples.clear();
    track
        .samples
        .try_reserve_exact(dry.len())
        .map_err(|e| e.to_string())?;
    track.samples.extend(dry.iter().map(|&s| (s * gain) as f32));
    track.source_f64_samples = if track.source_f64_samples.is_some() && format == AudioFormat::Wav {
        Some(std::mem::take(dry))
    } else {
        None
    };
    report["added_rms"] = json!((energy / length as f64).sqrt() * gain);
    report["gain"] = json!(gain);
    Ok(())
}

#[cfg(test)]
mod tests;
